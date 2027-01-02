//! EVB: decoded and drawn raster images retained across the tiles of one page slice.
//!
//! Upstream hayro decodes, resamples and expands every image to an RGBA8
//! pixmap on each render. A tile session renders the same page many times, so
//! the slice keeps, per image, either its decoded pixels or the pixmap it drew
//! at the current zoom. The cache belongs to one `SinglePageSlice`: opening
//! another slice drops it, so a changed source is never served stale.

use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

use super::resample::PackedBilevel;
use crate::bands::ImageBudget;
use hayro_interpret::hayro_syntax::object::dict::keys::{COLORSPACE, CS, MASK, SMASK};
use hayro_interpret::hayro_syntax::object::{Name, Object, Stream};
use hayro_interpret::hayro_syntax::Filter;
use hayro_interpret::util::x_y_advances;
use hayro_interpret::{CacheKey, ImageData, LumaData, RasterImage, StencilImage, Stop};
use kurbo::Affine;
use rustc_hash::FxHashMap;
use vello_cpu::peniko::ImageQuality;
use vello_cpu::Pixmap;
use zune_jpeg::ScanlineCheckpoint;

/// Default byte budget for everything one page slice retains here.
const DEFAULT_IMAGE_CACHE_BYTES: usize = 24 * 1024 * 1024;
/// Maximum byte size of a single whole RGBA8 pixmap built eagerly instead of
/// cropping to the tile's visible region. Capping at 16 MiB keeps Retina 2x
/// full-page scans (~8–12 MiB) cached across tiles while still avoiding a
/// 46 MB full-res RGBA8 expansion when zoomed in on a 300 dpi scan.
pub(crate) const MAX_WHOLE_PIXMAP_BYTES: usize = 16 * 1024 * 1024;

/// A stencil mask decoded by hayro or directly into packed 1-bit rows.
pub(crate) enum DecodedStencil {
    Packed(PackedBilevel),
    Luma(LumaData),
}

impl DecodedStencil {
    pub(crate) fn byte_len(&self) -> usize {
        match self {
            Self::Packed(p) => p.byte_len(),
            Self::Luma(l) => l.data.capacity(),
        }
    }

    pub(crate) fn width(&self) -> u32 {
        match self {
            Self::Packed(p) => p.width,
            Self::Luma(l) => l.width,
        }
    }

    pub(crate) fn height(&self) -> u32 {
        match self {
            Self::Packed(p) => p.height,
            Self::Luma(l) => l.height,
        }
    }

    pub(crate) fn scale_factors(&self) -> (f32, f32) {
        match self {
            Self::Packed(p) => p.scale_factors,
            Self::Luma(l) => l.scale_factors,
        }
    }
}

/// A raster image decoded by hayro or directly into compact 1-bit packed gray.
#[derive(Clone)]
pub(crate) enum DecodedRaster {
    Standard {
        image: ImageData,
        alpha: Option<LumaData>,
        /// The decoded rows. The others are blank.
        rows: Range<u32>,
    },
    PackedGray(PackedBilevel),
}

impl DecodedRaster {
    pub(crate) fn byte_len(&self) -> usize {
        match self {
            Self::Standard { image, alpha, .. } => {
                let image = match image {
                    ImageData::Rgb(rgb) => rgb.data.capacity(),
                    ImageData::Luma(luma) => luma.data.capacity(),
                };
                image + alpha.as_ref().map_or(0, |alpha| alpha.data.capacity())
            }
            Self::PackedGray(p) => p.byte_len(),
        }
    }

    pub(crate) fn scale_factors(&self) -> (f32, f32) {
        match self {
            Self::Standard { image, .. } => image.scale_factors(),
            Self::PackedGray(p) => p.scale_factors,
        }
    }

    /// The decoded rows, counted in the `stated` height of the page's picture.
    pub(crate) fn rows(&self, stated: u32) -> Range<u32> {
        let Self::Standard { image, rows, .. } = self else {
            return 0..stated;
        };
        let height = u64::from(image.height());
        let scale = |row: u32| u64::from(row) * u64::from(stated);
        scale(rows.start).div_ceil(height) as u32..(scale(rows.end) / height) as u32
    }

    pub(crate) fn is_whole(&self) -> bool {
        self.rows(1) == (0..1)
    }

    /// Puts rows decoded alone in their place among those of `old`, which has
    /// the same size, or among blank ones if there is a gap between them.
    pub(crate) fn join(&mut self, old: Option<Self>) {
        let Self::Standard { image, rows, .. } = self else {
            return;
        };
        let (data, height) = plane(image);
        if *rows == (0..*height) {
            return;
        }
        let (row, top) = (data.len() / rows.len(), rows.start as usize);
        let mut whole = match old {
            Some(Self::Standard {
                mut image,
                rows: held,
                ..
            }) if held.start <= rows.end && rows.start <= held.end => {
                *rows = held.start.min(rows.start)..held.end.max(rows.end);
                std::mem::take(plane(&mut image).0)
            }
            _ => vec![0; row * *height as usize],
        };
        whole[top * row..][..data.len()].copy_from_slice(data);
        *data = whole;
    }
}

/// The samples of an image and its height.
pub(crate) fn plane(image: &mut ImageData) -> (&mut Vec<u8>, &mut u32) {
    match image {
        ImageData::Rgb(rgb) => (&mut rgb.data, &mut rgb.height),
        ImageData::Luma(luma) => (&mut luma.data, &mut luma.height),
    }
}

/// Compact pixel storage for a cached drawn image at one zoom scale.
/// Storing opaque `Luma` (1 B/px) and `Rgb` (3 B/px) planes avoids eager full-page
/// RGBA8 expansion on tile 0 and lets 2x–3x scans fit in the cache budget.
pub(crate) enum DrawnPixels {
    Luma {
        data: Arc<Vec<u8>>,
        width: u16,
        height: u16,
    },
    Rgb {
        data: Arc<Vec<u8>>,
        width: u16,
        height: u16,
    },
    Pixmap(Arc<Pixmap>),
}

impl DrawnPixels {
    pub(crate) fn width(&self) -> u16 {
        match self {
            Self::Luma { width, .. } | Self::Rgb { width, .. } => *width,
            Self::Pixmap(p) => p.width(),
        }
    }

    pub(crate) fn height(&self) -> u16 {
        match self {
            Self::Luma { height, .. } | Self::Rgb { height, .. } => *height,
            Self::Pixmap(p) => p.height(),
        }
    }

    pub(crate) fn byte_len(&self) -> usize {
        match self {
            Self::Luma { data, .. } | Self::Rgb { data, .. } => data.capacity(),
            Self::Pixmap(p) => usize::from(p.width()) * usize::from(p.height()) * 4,
        }
    }
}

/// The whole pixels upstream draws for an image at one scale, with
/// what is needed to draw it again exactly as upstream would.
pub(crate) struct DrawnImage {
    pub(crate) pixels: DrawnPixels,
    pub(crate) quality: ImageQuality,
    /// Whether `pixels` may contain non-opaque pixels.
    pub(crate) may_have_transparency: bool,
    /// The decoded image's `scale_factors`.
    pub(crate) scale: Affine,
    /// Upstream's `additional_transform`: resampling and Type 3 padding.
    pub(crate) additional: Affine,
}

/// How a JPX stream's decoded resolution depends on the draw's target dimensions.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum JpxKey {
    None,
    /// Fallback exact target dimensions when the JPX SIZ header wasn't parsed.
    Exact(u32, u32),
    /// Exact `hayro-jpeg2000` `skipped_resolution_levels` for `(main, mask)`.
    Levels(u8, u8),
}

/// Identity of one decoded image or stencil within the slice.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ImageKey {
    stream: u128,
    /// JPX decodes at the resolution level nearest the drawn size.
    jpx: JpxKey,
    /// Distinguishes stencil mask decodes from raster decodes of the same stream.
    is_stencil: bool,
}

/// An image drawn at one `(x_scale, y_scale)` magnitude; translation and
/// 90°/180°/270° orthogonal rotations share the same resampled pixel buffer.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DrawnKey {
    image: ImageKey,
    x_scale: u64,
    y_scale: u64,
    /// Solid fill color for stencil masks (`None` for raster images).
    solid_color: Option<[u8; 3]>,
    /// Type 3 glyph images carry a transparent border.
    padded: bool,
    phase: Option<(u64, u64)>,
}

impl DrawnKey {
    pub(crate) fn new(
        image: ImageKey,
        transform: Affine,
        padded: bool,
        phase: Option<(f64, f64)>,
        solid_color: Option<[u8; 3]>,
    ) -> Self {
        let (x, y) = x_y_advances(&transform);
        Self {
            image,
            x_scale: x.length().to_bits(),
            y_scale: y.length().to_bits(),
            solid_color,
            padded,
            phase: phase.map(|(x, y)| (x.to_bits(), y.to_bits())),
        }
    }

    pub(crate) fn image(self) -> ImageKey {
        self.image
    }
}

enum Held {
    Raster(Rc<DecodedRaster>),
    Stencil(Rc<DecodedStencil>),
}

struct Entry<T> {
    value: Rc<T>,
    bytes: usize,
    last_used: u64,
}

/// Least-recently-used decoded and drawn images under one byte budget.
pub(crate) struct ImageCache {
    decoded: FxHashMap<ImageKey, Entry<DecodedRaster>>,
    decoded_stencils: FxHashMap<ImageKey, Entry<DecodedStencil>>,
    drawn: FxHashMap<DrawnKey, Entry<DrawnImage>>,
    jpeg_checkpoints: FxHashMap<(u128, bool), Entry<Vec<ScanlineCheckpoint>>>,
    /// Cached JPX codestream SIZ dimensions `(img_w, img_h)` per stream key so
    /// nearby zoom levels sharing the same `skipped_resolution_levels` hit cache.
    jpx_dims: FxHashMap<u128, Option<(u32, u32)>>,
    bytes: usize,
    max_bytes: usize,
    clock: u64,
    /// Whether a picture larger than the whole budget stays for the next tile.
    hold: bool,
    held: Option<(ImageKey, Held)>,
    /// Transfer functions come from the graphics state at the draw, so a page
    /// that sets any decodes the same stream differently per draw.
    enabled: bool,
    /// Current request's stop handle; nothing enters the cache once triggered.
    stop: Stop,
}

impl ImageCache {
    pub(crate) fn new(page_sets_transfer_functions: bool, budget: &ImageBudget) -> Self {
        let cache_bytes = budget.cache_bytes;
        Self {
            stop: budget.stop.clone(),
            decoded: FxHashMap::default(),
            decoded_stencils: FxHashMap::default(),
            drawn: FxHashMap::default(),
            jpeg_checkpoints: FxHashMap::default(),
            jpx_dims: FxHashMap::default(),
            bytes: 0,
            max_bytes: cache_bytes.unwrap_or(DEFAULT_IMAGE_CACHE_BYTES),
            clock: 0,
            hold: false,
            held: None,
            enabled: !page_sets_transfer_functions,
        }
    }

    fn jpx_stream_dims(&mut self, stream: &Stream<'_>) -> Option<(u32, u32)> {
        let id = stream.cache_key();
        if let Some(&dims) = self.jpx_dims.get(&id) {
            return dims;
        }
        let dims = parse_jpx_codestream_dims(stream).map(|(w, h, _)| (w, h));
        self.jpx_dims.insert(id, dims);
        dims
    }

    /// The key for `raster` drawn at `target`, or `None` when its decoded
    /// pixels can depend on the draw site.
    pub(crate) fn key(&mut self, raster: &RasterImage<'_>, target: (u32, u32)) -> Option<ImageKey> {
        if !self.enabled {
            return None;
        }
        let stream = raster.stream();
        let dict = stream.dict();
        // Inline images have no object number, and hashing their data would
        // cost about as much as decoding them.
        dict.obj_id()?;
        // A color space named by the image resolves through the resources in
        // scope at the draw (hayro#1311 compatibility), so it is per draw.
        if let Some(Object::Name(name)) = dict
            .get::<Object<'_>>(CS)
            .or_else(|| dict.get::<Object<'_>>(COLORSPACE))
        {
            if !is_device_color_space(&name) {
                return None;
            }
        }
        // Hayro selects a JPX resolution for the color and mask streams
        // independently, using the same target dimensions for both.
        let main_jpx = stream.filters().contains(&Filter::JpxDecode);
        let mask_stream = dict
            .get::<Stream<'_>>(SMASK)
            .or_else(|| dict.get::<Stream<'_>>(MASK))
            .filter(|mask| mask.filters().contains(&Filter::JpxDecode));
        let jpx = if !main_jpx && mask_stream.is_none() {
            JpxKey::None
        } else {
            let main_level = if main_jpx {
                self.jpx_stream_dims(stream)
                    .map(|(w, h)| jpx_skip_level(w, h, target))
            } else {
                Some(0)
            };
            let mask_level = match mask_stream.as_ref() {
                Some(ms) => self
                    .jpx_stream_dims(ms)
                    .map(|(w, h)| jpx_skip_level(w, h, target)),
                None => Some(0),
            };
            match (main_level, mask_level) {
                (Some(ml), Some(kl)) => JpxKey::Levels(ml, kl),
                _ => JpxKey::Exact(target.0, target.1),
            }
        };
        Some(ImageKey {
            stream: raster.cache_key(),
            jpx,
            is_stencil: false,
        })
    }

    /// The key for `stencil` drawn at `target`, or `None` for inline stencils
    /// or pages with transfer functions.
    pub(crate) fn stencil_key(
        &mut self,
        stencil: &StencilImage<'_, '_>,
        target: (u32, u32),
    ) -> Option<ImageKey> {
        if !self.enabled {
            return None;
        }
        let stream = stencil.stream();
        stream.dict().obj_id()?;
        let uses_jpx = stream.filters().contains(&Filter::JpxDecode);
        let jpx = if !uses_jpx {
            JpxKey::None
        } else {
            match self.jpx_stream_dims(stream) {
                Some((w, h)) => JpxKey::Levels(jpx_skip_level(w, h, target), 0),
                None => JpxKey::Exact(target.0, target.1),
            }
        };
        Some(ImageKey {
            stream: stencil.cache_key(),
            jpx,
            is_stencil: true,
        })
    }

    /// Whether a pixmap of `bytes` may be built whole and retained.
    pub(crate) fn fits(&self, bytes: usize) -> bool {
        bytes <= self.max_bytes.min(MAX_WHOLE_PIXMAP_BYTES)
    }

    /// Whether a JPEG 2000 picture stays here whole, as large as it is decoded.
    pub(crate) fn keeps_jpx(&self, key: ImageKey, width: u32, height: u32) -> bool {
        let JpxKey::Levels(level, _) = key.jpx else {
            return false;
        };
        let side = |full: u32| u64::from(full).div_ceil(1 << level);
        let bytes = side(width).saturating_mul(side(height)).saturating_mul(3);
        bytes <= self.max_bytes as u64
    }

    /// Whether page-level transfer functions allow caching and direct bilevel decoding.
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn decoded(&mut self, key: ImageKey) -> Option<Rc<DecodedRaster>> {
        self.clock += 1;
        if let Some(entry) = self.decoded.get_mut(&key) {
            entry.last_used = self.clock;
            return Some(entry.value.clone());
        }
        if let Some(Held::Raster(held)) = self.held(key) {
            return Some(held.clone());
        }
        None
    }

    /// Gives up a decoded image, to add rows to it.
    pub(crate) fn take_decoded(&mut self, key: ImageKey) -> Option<Rc<DecodedRaster>> {
        if let Some(entry) = self.decoded.remove(&key) {
            self.bytes -= entry.bytes;
            return Some(entry.value);
        }
        match self.held.take()? {
            (held, Held::Raster(raster)) if held == key => Some(raster),
            _ => None,
        }
    }

    pub(crate) fn insert_decoded(
        &mut self,
        key: ImageKey,
        value: DecodedRaster,
    ) -> Rc<DecodedRaster> {
        let bytes = value.byte_len();
        let value = Rc::new(value);
        if self.make_room(bytes) {
            self.clock += 1;
            let entry = Entry {
                value: value.clone(),
                bytes,
                last_used: self.clock,
            };
            self.decoded.insert(key, entry);
            self.bytes += bytes;
        } else if self.hold {
            self.held = Some((key, Held::Raster(value.clone())));
        }
        value
    }

    pub(crate) fn decoded_stencil(&mut self, key: ImageKey) -> Option<Rc<DecodedStencil>> {
        self.clock += 1;
        if let Some(entry) = self.decoded_stencils.get_mut(&key) {
            entry.last_used = self.clock;
            return Some(entry.value.clone());
        }
        if let Some(Held::Stencil(held)) = self.held(key) {
            return Some(held.clone());
        }
        None
    }

    pub(crate) fn insert_decoded_stencil(
        &mut self,
        key: ImageKey,
        value: DecodedStencil,
    ) -> Rc<DecodedStencil> {
        let bytes = value.byte_len();
        let value = Rc::new(value);
        if self.make_room(bytes) {
            self.clock += 1;
            let entry = Entry {
                value: value.clone(),
                bytes,
                last_used: self.clock,
            };
            self.decoded_stencils.insert(key, entry);
            self.bytes += bytes;
        } else if self.hold {
            self.held = Some((key, Held::Stencil(value.clone())));
        }
        value
    }

    pub(crate) fn drawn(&mut self, key: DrawnKey) -> Option<Rc<DrawnImage>> {
        self.clock += 1;
        let entry = self.drawn.get_mut(&key)?;
        entry.last_used = self.clock;
        Some(entry.value.clone())
    }

    pub(crate) fn begin_request(&mut self, stop: &Stop) {
        self.stop.clone_from(stop);
    }

    /// Drop the decoded pixels `key` was drawn from.
    pub(crate) fn release_decoded(&mut self, key: DrawnKey) {
        if let Some(decoded) = self.decoded.remove(&key.image) {
            self.bytes -= decoded.bytes;
        }
        if let Some(decoded) = self.decoded_stencils.remove(&key.image) {
            self.bytes -= decoded.bytes;
        }
    }

    /// Whether the decoded source for `image` and a new `drawn_bytes` pixmap can
    /// coexist within the cache budget (avoiding a re-decode on the next zoom).
    pub(crate) fn can_retain_decoded_with_drawn(
        &self,
        image: ImageKey,
        drawn_bytes: usize,
    ) -> bool {
        let decoded_bytes = self
            .decoded
            .get(&image)
            .map(|e| e.bytes)
            .or_else(|| self.decoded_stencils.get(&image).map(|e| e.bytes))
            .unwrap_or(0);
        decoded_bytes.saturating_add(drawn_bytes) <= self.max_bytes
    }

    /// Retain a whole drawn pixmap. Keeps its decoded source cached alongside it
    /// whenever both fit within `max_bytes` so subsequent zoom changes avoid
    /// re-decoding the compressed stream; under budget pressure, stale entries
    /// (and, if necessary, the decoded source itself) are evicted strictly within
    /// `max_bytes`.
    pub(crate) fn insert_drawn(&mut self, key: DrawnKey, value: DrawnImage) {
        if self.stop.happened() || self.stop.wanted() {
            return;
        }
        let bytes = value.pixels.byte_len();
        if bytes > self.max_bytes {
            return;
        }
        if let Some(prev) = self.drawn.remove(&key) {
            self.bytes -= prev.bytes;
        }
        // Keep the decoded source warm if both fit together; otherwise drop it
        // first so we don't needlessly evict other cached entries only to evict
        // the decoded source right after.
        let keep_decoded = self.can_retain_decoded_with_drawn(key.image, bytes);
        if !keep_decoded {
            self.release_decoded(key);
        } else {
            self.clock += 1;
            if let Some(entry) = self.decoded.get_mut(&key.image) {
                entry.last_used = self.clock;
            }
            if let Some(entry) = self.decoded_stencils.get_mut(&key.image) {
                entry.last_used = self.clock;
            }
        }
        if self.make_room(bytes) {
            self.clock += 1;
            let entry = Entry {
                value: Rc::new(value),
                bytes,
                last_used: self.clock,
            };
            self.drawn.insert(key, entry);
            self.bytes += bytes;
        }
    }

    /// Evict least recently used entries until `bytes` more fit. An entry
    /// larger than the whole budget is used once without being retained.
    fn make_room(&mut self, bytes: usize) -> bool {
        fn oldest<K: Copy, V>(map: &FxHashMap<K, Entry<V>>) -> Option<(K, u64)> {
            map.iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(&k, e)| (k, e.last_used))
        }
        if bytes > self.max_bytes {
            return false;
        }
        while self.bytes + bytes > self.max_bytes {
            let dec = oldest(&self.decoded);
            let stn = oldest(&self.decoded_stencils);
            let drw = oldest(&self.drawn);
            let cps = oldest(&self.jpeg_checkpoints);
            let victim = [
                dec.map(|(_, u)| (0u8, u)),
                stn.map(|(_, u)| (1, u)),
                drw.map(|(_, u)| (2, u)),
                cps.map(|(_, u)| (3, u)),
            ]
            .into_iter()
            .flatten()
            .min_by_key(|&(_, u)| u);
            let freed = match victim.map(|(i, _)| i) {
                Some(0) => dec
                    .and_then(|(k, _)| self.decoded.remove(&k))
                    .map(|e| e.bytes),
                Some(1) => stn
                    .and_then(|(k, _)| self.decoded_stencils.remove(&k))
                    .map(|e| e.bytes),
                Some(2) => drw
                    .and_then(|(k, _)| self.drawn.remove(&k))
                    .map(|e| e.bytes),
                Some(3) => cps
                    .and_then(|(k, _)| self.jpeg_checkpoints.remove(&k))
                    .map(|e| e.bytes),
                _ => None,
            };
            let Some(freed) = freed else {
                return false;
            };
            self.bytes -= freed;
        }
        true
    }

    pub(crate) fn jpeg_checkpoint(
        &mut self,
        key: (u128, bool),
        row: usize,
    ) -> Option<ScanlineCheckpoint> {
        self.clock += 1;
        let entry = self.jpeg_checkpoints.get_mut(&key)?;
        entry.last_used = self.clock;
        let idx = entry.value.partition_point(|cp| cp.usable_from() <= row);
        idx.checked_sub(1).map(|i| entry.value[i])
    }

    pub(crate) fn jpeg_checkpoint_for_mcu(
        &mut self,
        key: (u128, bool),
        mcu_row: usize,
    ) -> Option<ScanlineCheckpoint> {
        self.clock += 1;
        let entry = self.jpeg_checkpoints.get_mut(&key)?;
        entry.last_used = self.clock;
        let idx = entry.value.partition_point(|cp| cp.mcu_row() <= mcu_row);
        idx.checked_sub(1).map(|i| entry.value[i])
    }

    pub(crate) fn record_jpeg_checkpoints(
        &mut self,
        key: (u128, bool),
        added: &[ScanlineCheckpoint],
    ) {
        if added.is_empty() {
            return;
        }
        let mut items = match self.jpeg_checkpoints.remove(&key) {
            Some(prev) => {
                self.bytes -= prev.bytes;
                Rc::try_unwrap(prev.value).unwrap_or_else(|rc| (*rc).clone())
            }
            None => Vec::new(),
        };
        items.extend_from_slice(added);
        items.sort_unstable_by_key(ScanlineCheckpoint::mcu_row);
        items.dedup_by_key(|cp| cp.mcu_row());
        items.shrink_to_fit();
        let bytes = items.capacity() * std::mem::size_of::<ScanlineCheckpoint>();
        if self.make_room(bytes) {
            self.clock += 1;
            self.jpeg_checkpoints.insert(
                key,
                Entry {
                    value: Rc::new(items),
                    bytes,
                    last_used: self.clock,
                },
            );
            self.bytes += bytes;
        }
    }

    /// Keeps the last oversized picture decoded until `hold` is false.
    pub(crate) fn hold_oversized(&mut self, hold: bool) {
        self.hold = hold;
        if !hold {
            self.held = None;
        }
    }

    /// Called only after the ordinary cache missed. An unproved allocation
    /// may need the held plane's room; release it before decoding.
    fn held(&mut self, key: ImageKey) -> Option<&Held> {
        if self.held.as_ref().is_some_and(|(held, _)| *held != key) {
            self.held = None;
        }
        self.held.as_ref().map(|(_, held)| held)
    }

    #[cfg(test)]
    pub(crate) fn set_budget(&mut self, max_bytes: usize) {
        self.decoded.clear();
        self.decoded_stencils.clear();
        self.drawn.clear();
        self.jpeg_checkpoints.clear();
        self.bytes = 0;
        self.max_bytes = max_bytes;
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.bytes
            + self.held.as_ref().map_or(0, |(_, held)| match held {
                Held::Raster(raster) => raster.byte_len(),
                Held::Stencil(stencil) => stencil.byte_len(),
            })
    }

    #[cfg(test)]
    pub(crate) fn entry_counts(&self) -> (usize, usize) {
        (
            self.decoded.len() + self.decoded_stencils.len(),
            self.drawn.len(),
        )
    }
}

fn is_device_color_space(name: &Name<'_>) -> bool {
    matches!(
        name.as_ref(),
        b"DeviceGray" | b"G" | b"DeviceRGB" | b"RGB" | b"DeviceCMYK" | b"CMYK"
    )
}

/// Exact `hayro-jpeg2000` `skipped_resolution_levels` pre-clamp exponent.
#[inline]
fn jpx_skip_level(img_w: u32, img_h: u32, target: (u32, u32)) -> u8 {
    let wl = img_w
        .checked_div(target.0)
        .and_then(|v| v.checked_ilog2())
        .unwrap_or(0);
    let hl = img_h
        .checked_div(target.1)
        .and_then(|v| v.checked_ilog2())
        .unwrap_or(0);
    wl.min(hl) as u8
}

/// Extract the full-resolution codestream `(image_width, image_height)` from a
/// single-filter `JPXDecode` stream's SIZ marker, matching `hayro-jpeg2000`.
pub(crate) fn parse_jpx_codestream_dims(stream: &Stream<'_>) -> Option<(u32, u32, usize)> {
    let filters = stream.filters();
    if filters.len() != 1 || filters[0] != Filter::JpxDecode {
        return None;
    }
    let raw = stream.raw_data();
    let codestream = locate_j2k_codestream(&raw)?;
    parse_j2k_siz_dims(codestream)
}

fn locate_j2k_codestream(data: &[u8]) -> Option<&[u8]> {
    if data.starts_with(&[0xFF, 0x4F, 0xFF, 0x51]) {
        return Some(data);
    }
    // JP2 file format signature box (12 bytes).
    const JP2_SIG: [u8; 12] = [
        0x00, 0x00, 0x00, 0x0C, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ];
    if !data.starts_with(&JP2_SIG) {
        return None;
    }
    let mut pos = 0usize;
    for _ in 0..64 {
        if pos + 8 > data.len() {
            return None;
        }
        let lbox = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let tbox = &data[pos + 4..pos + 8];
        let (hdr_len, box_end) = if lbox == 0 {
            (8usize, data.len())
        } else if lbox == 1 {
            if pos + 16 > data.len() {
                return None;
            }
            let xl = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            let len = usize::try_from(xl).ok()?;
            if len < 16 {
                return None;
            }
            (16usize, pos.checked_add(len)?)
        } else {
            let len = lbox as usize;
            if len < 8 {
                return None;
            }
            (8usize, pos.checked_add(len)?)
        };
        if box_end > data.len() {
            return None;
        }
        if tbox == b"jp2c" {
            let payload = &data[pos + hdr_len..box_end];
            return payload
                .starts_with(&[0xFF, 0x4F, 0xFF, 0x51])
                .then_some(payload);
        }
        pos = box_end;
    }
    None
}

fn parse_j2k_siz_dims(cs: &[u8]) -> Option<(u32, u32, usize)> {
    // SOC (2) + SIZ (2) + Lsiz (2) + Rsiz (2) + 8*u32 (32) + Csiz (2) = 42 bytes minimum.
    if cs.len() < 42 || !cs.starts_with(&[0xFF, 0x4F, 0xFF, 0x51]) {
        return None;
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_be_bytes([cs[off], cs[off + 1], cs[off + 2], cs[off + 3]])
    };
    let xsiz = read_u32(8);
    let ysiz = read_u32(12);
    let xosiz = read_u32(16);
    let yosiz = read_u32(20);
    let csiz = u16::from_be_bytes([cs[40], cs[41]]) as usize;
    if csiz == 0 || xosiz >= xsiz || yosiz >= ysiz {
        return None;
    }
    let comp_end = 42usize.checked_add(csiz.checked_mul(3)?)?;
    if comp_end > cs.len() {
        return None;
    }
    let hr0 = cs[43];
    let vr0 = cs[44];
    let mut same_res = true;
    for i in 0..csiz {
        let base = 42 + i * 3;
        let precision = (cs[base] & 0x7F) + 1;
        let hr = cs[base + 1];
        let vr = cs[base + 2];
        if precision > 38 || hr == 0 || vr == 0 {
            return None;
        }
        same_res &= hr == hr0 && vr == vr0;
    }
    let x_shrink = if same_res { u64::from(hr0) } else { 1 };
    let y_shrink = if same_res { u64::from(vr0) } else { 1 };
    let w = (u64::from(xsiz).div_ceil(x_shrink) as u32)
        .checked_sub(u64::from(xosiz).div_ceil(x_shrink) as u32)?;
    let h = (u64::from(ysiz).div_ceil(y_shrink) as u32)
        .checked_sub(u64::from(yosiz).div_ceil(y_shrink) as u32)?;
    (w > 0 && h > 0).then_some((w, h, csiz))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayro_interpret::LumaData;

    fn decoded(bytes: usize) -> DecodedRaster {
        DecodedRaster::Standard {
            image: ImageData::Luma(LumaData {
                data: vec![0; bytes],
                width: bytes as u32,
                height: 1,
                interpolate: false,
                scale_factors: (1.0, 1.0),
            }),
            alpha: None,
            rows: 0..1,
        }
    }

    fn key(stream: u128) -> ImageKey {
        ImageKey {
            stream,
            jpx: JpxKey::None,
            is_stencil: false,
        }
    }

    fn drawn(width: u16) -> DrawnImage {
        DrawnImage {
            pixels: DrawnPixels::Pixmap(Arc::new(Pixmap::new(width, 1))),
            quality: ImageQuality::Low,
            may_have_transparency: false,
            scale: Affine::IDENTITY,
            additional: Affine::IDENTITY,
        }
    }

    #[test]
    fn a_jpx_picture_is_kept_whole_as_large_as_it_is_decoded() {
        let keeps = |max_bytes: usize, jpx| {
            let budget = ImageBudget::new(0, || false).with_cache_bytes(max_bytes);
            let key = ImageKey {
                stream: 1,
                jpx,
                is_stencil: false,
            };
            ImageCache::new(false, &budget).keeps_jpx(key, 101, 50)
        };
        assert!(keeps(101 * 50 * 3, JpxKey::Levels(0, 0)));
        assert!(!keeps(101 * 50 * 3 - 1, JpxKey::Levels(0, 0)));
        assert!(keeps(51 * 25 * 3, JpxKey::Levels(1, 0)));
        assert!(!keeps(51 * 25 * 3 - 1, JpxKey::Levels(1, 0)));
        // Not JPEG 2000, or no telling how large it is decoded.
        assert!(!keeps(usize::MAX, JpxKey::None));
        assert!(!keeps(usize::MAX, JpxKey::Exact(101, 50)));
    }

    #[test]
    fn decoded_image_and_alpha_charge_their_allocations() {
        let mut cache = ImageCache::new(false, &ImageBudget::default());
        let mut raster = decoded(400);
        let DecodedRaster::Standard {
            image: ImageData::Luma(gray),
            alpha: alpha_slot,
            ..
        } = &mut raster
        else {
            unreachable!()
        };
        gray.data.reserve_exact(200);
        let mut alpha = gray.clone();
        alpha.data.reserve_exact(200);
        *alpha_slot = Some(alpha);
        // 800 visible bytes, but at least 1200 bytes retained.
        cache.set_budget(1100);
        cache.insert_decoded(key(1), raster);
        assert!(cache.decoded(key(1)).is_none());
    }

    #[test]
    fn cached_small_layers_do_not_evict_the_held_oversized_plane() {
        let mut cache = ImageCache::new(false, &ImageBudget::default().with_cache_bytes(1000));
        cache.hold_oversized(true);
        let mut large_decodes = 0;
        let mut small_decodes = 0;
        // The small plane is already cached when the large plane is retained.
        // On subsequent tiles, small cache hits must not discard it.
        for (stream, bytes) in [(2, 400), (1, 1200), (2, 400), (2, 400), (1, 1200)] {
            let key = key(stream);
            let image = cache.decoded(key).unwrap_or_else(|| {
                if stream == 1 {
                    large_decodes += 1;
                } else {
                    small_decodes += 1;
                }
                cache.insert_decoded(key, decoded(bytes))
            });
            assert_eq!(image.byte_len(), bytes);
        }
        assert_eq!((large_decodes, small_decodes), (1, 1));
        assert_eq!(cache.retained_bytes(), 1600);
        // A true unknown miss still releases the held plane before decoding.
        assert!(cache.decoded(key(3)).is_none());
        assert_eq!(cache.retained_bytes(), 400);
    }

    #[test]
    fn retained_bytes_stay_within_the_budget_by_evicting_the_least_recently_used() {
        let mut cache = ImageCache::new(false, &ImageBudget::default());
        cache.set_budget(1000);
        cache.insert_decoded(key(1), decoded(400));
        cache.insert_decoded(key(2), decoded(400));
        assert!(cache.decoded(key(1)).is_some());
        cache.insert_decoded(key(3), decoded(400));
        assert_eq!(cache.retained_bytes(), 800);
        assert!(
            cache.decoded(key(2)).is_none(),
            "least recently used goes first"
        );
        assert!(cache.decoded(key(1)).is_some() && cache.decoded(key(3)).is_some());

        // Larger than the budget: used once, not retained, nothing evicted.
        let oversized = cache.insert_decoded(key(4), decoded(1001));
        assert_eq!(oversized.byte_len(), 1001);
        assert_eq!(cache.retained_bytes(), 800);
        assert!(cache.decoded(key(4)).is_none());

        // A drawn pixmap retains its decoded source when both fit inside the
        // budget (evicting the oldest unrelated entry first).
        let at_zoom = DrawnKey::new(key(1), Affine::scale(0.5), false, None, None);
        cache.insert_drawn(at_zoom, drawn(100));
        assert!(cache.decoded(key(1)).is_some());
        assert!(cache.decoded(key(3)).is_none(), "oldest unrelated evicted");
        assert!(cache.drawn(at_zoom).is_some());
        assert_eq!(cache.retained_bytes(), 400 + 400);
        assert_eq!(cache.entry_counts(), (1, 1));
        // Translation does not change the key; scale does.
        assert!(cache
            .drawn(DrawnKey::new(
                key(1),
                Affine::new([0.5, 0.0, 0.0, 0.5, 7.0, 9.0]),
                false,
                None,
                None
            ))
            .is_some());
        assert!(cache
            .drawn(DrawnKey::new(key(1), Affine::scale(0.6), false, None, None))
            .is_none());

        // Under tight budget where decoded + drawn exceeds max_bytes, the
        // decoded source is evicted so total retained bytes never exceed budget.
        let large_zoom = DrawnKey::new(key(1), Affine::scale(0.8), false, None, None);
        cache.insert_drawn(large_zoom, drawn(200)); // 800 B + 400 B decoded > 1000 B
        assert!(cache.decoded(key(1)).is_none());
        assert!(cache.drawn(large_zoom).is_some());
        assert!(cache.retained_bytes() <= 1000);
        assert_eq!(cache.retained_bytes(), 800);
    }

    #[test]
    fn cancel_between_decode_and_insert_keeps_existing_and_completed_rows() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let budget =
            ImageBudget::new(1000, move || flag.load(Ordering::Relaxed)).with_cache_bytes(1000);
        let mut cache = ImageCache::new(false, &budget);

        let slice = |rows: Range<u32>, fill: u8| DecodedRaster::Standard {
            image: ImageData::Luma(LumaData {
                data: vec![fill; rows.len() * 10],
                width: 10,
                height: 4,
                interpolate: false,
                scale_factors: (1.0, 1.0),
            }),
            alpha: None,
            rows,
        };

        let mut top = slice(0..2, 1);
        top.join(None);
        cache.insert_decoded(key(1), top);
        assert_eq!(cache.decoded(key(1)).unwrap().rows(4), 0..2);

        // Next tile finishes decoding rows 2..4, then cancel arrives before insert.
        let mut bottom = slice(2..4, 2);
        cancel.store(true, Ordering::Relaxed);
        let old = cache.take_decoded(key(1));
        bottom.join(old.map(Rc::unwrap_or_clone));
        cache.insert_decoded(key(1), bottom);

        let kept = cache
            .decoded(key(1))
            .expect("old and newly completed rows stay cached");
        assert_eq!(kept.rows(4), 0..4);
        let DecodedRaster::Standard {
            image: ImageData::Luma(luma),
            ..
        } = &*kept
        else {
            unreachable!()
        };
        assert_eq!(&luma.data[..20], &[1; 20]);
        assert_eq!(&luma.data[20..], &[2; 20]);
    }
}
