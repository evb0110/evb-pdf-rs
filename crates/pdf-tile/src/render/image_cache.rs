//! EVB: decoded and drawn raster images retained across the tiles of one page slice.
//!
//! Upstream hayro decodes, resamples and expands every image to an RGBA8
//! pixmap on each render. A tile session renders the same page many times, so
//! the slice keeps, per image, either its decoded pixels or the pixmap it drew
//! at the current zoom. The cache belongs to one `SinglePageSlice`: opening
//! another slice drops it, so a changed source is never served stale.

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

    fn shrink_excess(&mut self) {
        if let Self::Luma(l) = self {
            trim_vec_slack(&mut l.data);
        }
    }
}

fn trim_vec_slack(buf: &mut Vec<u8>) {
    const MAX_SLACK: usize = 4 * 1024 * 1024;
    if buf.capacity().saturating_sub(buf.len()) > MAX_SLACK {
        buf.shrink_to_fit();
    }
}

/// A raster image decoded by hayro or directly into compact 1-bit packed gray.
pub(crate) enum DecodedRaster {
    Standard {
        image: ImageData,
        alpha: Option<LumaData>,
    },
    PackedGray(PackedBilevel),
}

impl DecodedRaster {
    pub(crate) fn byte_len(&self) -> usize {
        match self {
            Self::Standard { image, alpha } => {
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

    fn shrink_excess(&mut self) {
        if let Self::Standard { image, alpha } = self {
            match image {
                ImageData::Rgb(rgb) => trim_vec_slack(&mut rgb.data),
                ImageData::Luma(luma) => trim_vec_slack(&mut luma.data),
            }
            if let Some(alpha) = alpha {
                trim_vec_slack(&mut alpha.data);
            }
        }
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
}

impl DrawnKey {
    pub(crate) fn new(image: ImageKey, transform: Affine, padded: bool) -> Self {
        let (x, y) = x_y_advances(&transform);
        Self {
            image,
            x_scale: x.length().to_bits(),
            y_scale: y.length().to_bits(),
            solid_color: None,
            padded,
        }
    }

    pub(crate) fn new_stencil(
        image: ImageKey,
        transform: Affine,
        color: [u8; 3],
        padded: bool,
    ) -> Self {
        let (x, y) = x_y_advances(&transform);
        Self {
            image,
            x_scale: x.length().to_bits(),
            y_scale: y.length().to_bits(),
            solid_color: Some(color),
            padded,
        }
    }

    pub(crate) fn image(self) -> ImageKey {
        self.image
    }
}

#[derive(Clone)]
enum Held {
    Raster(Arc<DecodedRaster>),
    Stencil(Arc<DecodedStencil>),
}

/// Read-only snapshot of already-decoded pictures from the parent page's
/// cache, shared across helper strip threads without copying or re-decoding.
#[derive(Clone, Default)]
pub(crate) struct SharedDecoded {
    held: Option<(ImageKey, Held)>,
    rasters: Arc<[(ImageKey, Arc<DecodedRaster>)]>,
    stencils: Arc<[(ImageKey, Arc<DecodedStencil>)]>,
    prepare_bytes: usize,
}

impl SharedDecoded {
    pub(crate) fn is_empty(&self) -> bool {
        self.held.is_none() && self.rasters.is_empty() && self.stencils.is_empty()
    }

    /// Estimate of `Cost::prepare` bytes already satisfied by these decoded images.
    pub(crate) fn prepare_bytes(&self) -> usize {
        self.prepare_bytes
    }

    fn raster(&self, key: ImageKey) -> Option<Arc<DecodedRaster>> {
        if let Some((held_key, Held::Raster(raster))) = &self.held {
            if *held_key == key {
                return Some(Arc::clone(raster));
            }
        }
        self.rasters
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, raster)| Arc::clone(raster))
    }

    fn stencil(&self, key: ImageKey) -> Option<Arc<DecodedStencil>> {
        if let Some((held_key, Held::Stencil(stencil))) = &self.held {
            if *held_key == key {
                return Some(Arc::clone(stencil));
            }
        }
        self.stencils
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, stencil)| Arc::clone(stencil))
    }
}

fn raster_prepare_bytes(raster: &DecodedRaster) -> usize {
    let pixels = match raster {
        DecodedRaster::PackedGray(p) => usize::try_from(u64::from(p.width) * u64::from(p.height)),
        DecodedRaster::Standard { image, .. } => {
            let (w, h) = match image {
                ImageData::Rgb(rgb) => (rgb.width, rgb.height),
                ImageData::Luma(luma) => (luma.width, luma.height),
            };
            usize::try_from(u64::from(w) * u64::from(h))
        }
    }
    .unwrap_or(usize::MAX);
    raster.byte_len().saturating_add(pixels.saturating_mul(4))
}

fn stencil_prepare_bytes(stencil: &DecodedStencil) -> usize {
    let pixels = usize::try_from(u64::from(stencil.width()) * u64::from(stencil.height()))
        .unwrap_or(usize::MAX);
    stencil.byte_len().saturating_add(pixels.saturating_mul(4))
}

struct Entry<T> {
    value: Rc<T>,
    bytes: usize,
    last_used: u64,
}

struct SharedEntry<T> {
    value: Arc<T>,
    bytes: usize,
    last_used: u64,
}

/// Least-recently-used decoded and drawn images under one byte budget.
pub(crate) struct ImageCache {
    decoded: FxHashMap<ImageKey, SharedEntry<DecodedRaster>>,
    decoded_stencils: FxHashMap<ImageKey, SharedEntry<DecodedStencil>>,
    drawn: FxHashMap<DrawnKey, Entry<DrawnImage>>,
    /// Cached JPX codestream SIZ dimensions `(img_w, img_h)` per stream key so
    /// nearby zoom levels sharing the same `skipped_resolution_levels` hit cache.
    jpx_dims: FxHashMap<u128, Option<(u32, u32)>>,
    bytes: usize,
    max_bytes: usize,
    clock: u64,
    /// Whether a picture larger than the whole budget stays for the next tile.
    hold: bool,
    held: Option<(ImageKey, Held)>,
    /// Read-only decoded pictures lent by the parent page during parallel strip rendering.
    shared: SharedDecoded,
    /// Transfer functions come from the graphics state at the draw, so a page
    /// that sets any decodes the same stream differently per draw.
    enabled: bool,
    /// Whether the request in progress was cancelled. Its pictures may lack rows.
    stop: Stop,
}

impl ImageCache {
    #[cfg(test)]
    pub(crate) fn new(page_sets_transfer_functions: bool, budget: &ImageBudget) -> Self {
        Self::with_shared(
            page_sets_transfer_functions,
            budget,
            SharedDecoded::default(),
        )
    }

    pub(crate) fn with_shared(
        page_sets_transfer_functions: bool,
        budget: &ImageBudget,
        shared: SharedDecoded,
    ) -> Self {
        let cache_bytes = budget.cache_bytes;
        Self {
            stop: budget.stop.clone(),
            decoded: FxHashMap::default(),
            decoded_stencils: FxHashMap::default(),
            drawn: FxHashMap::default(),
            jpx_dims: FxHashMap::default(),
            bytes: 0,
            max_bytes: cache_bytes.unwrap_or(DEFAULT_IMAGE_CACHE_BYTES),
            clock: 0,
            hold: false,
            held: None,
            shared,
            enabled: !page_sets_transfer_functions,
        }
    }

    pub(crate) fn snapshot_shared(&self) -> SharedDecoded {
        let mut prepare_bytes = self.held.as_ref().map_or(0, |(_, held)| match held {
            Held::Raster(raster) => raster_prepare_bytes(raster),
            Held::Stencil(stencil) => stencil_prepare_bytes(stencil),
        });
        let rasters: Arc<[(ImageKey, Arc<DecodedRaster>)]> = self
            .decoded
            .iter()
            .map(|(k, entry)| {
                prepare_bytes = prepare_bytes.saturating_add(raster_prepare_bytes(&entry.value));
                (*k, Arc::clone(&entry.value))
            })
            .collect();
        let stencils: Arc<[(ImageKey, Arc<DecodedStencil>)]> = self
            .decoded_stencils
            .iter()
            .map(|(k, entry)| {
                prepare_bytes = prepare_bytes.saturating_add(stencil_prepare_bytes(&entry.value));
                (*k, Arc::clone(&entry.value))
            })
            .collect();
        SharedDecoded {
            held: self.held.clone(),
            rasters,
            stencils,
            prepare_bytes,
        }
    }

    pub(crate) fn shared_prepare_bytes(&self) -> usize {
        let mut prepare_bytes = self.held.as_ref().map_or(0, |(_, held)| match held {
            Held::Raster(raster) => raster_prepare_bytes(raster),
            Held::Stencil(stencil) => stencil_prepare_bytes(stencil),
        });
        for entry in self.decoded.values() {
            prepare_bytes = prepare_bytes.saturating_add(raster_prepare_bytes(&entry.value));
        }
        for entry in self.decoded_stencils.values() {
            prepare_bytes = prepare_bytes.saturating_add(stencil_prepare_bytes(&entry.value));
        }
        prepare_bytes
    }

    pub(crate) fn can_share_large_picture(&self, prepare_bytes: usize) -> bool {
        self.enabled && (self.hold || prepare_bytes / 2 <= self.max_bytes)
    }

    fn jpx_stream_dims(&mut self, stream: &Stream<'_>) -> Option<(u32, u32)> {
        let id = stream.cache_key();
        if let Some(&dims) = self.jpx_dims.get(&id) {
            return dims;
        }
        let dims = parse_jpx_codestream_dims(stream);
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

    /// Whether page-level transfer functions allow caching and direct bilevel decoding.
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn decoded(&mut self, key: ImageKey) -> Option<Arc<DecodedRaster>> {
        if let Some(shared) = self.shared.raster(key) {
            return Some(shared);
        }
        if let Some(entry) = self.decoded.get_mut(&key) {
            self.clock += 1;
            entry.last_used = self.clock;
            return Some(Arc::clone(&entry.value));
        }
        if let Some(Held::Raster(held)) = self.held(key) {
            return Some(Arc::clone(held));
        }
        None
    }

    pub(crate) fn insert_decoded(
        &mut self,
        key: ImageKey,
        mut value: DecodedRaster,
    ) -> Arc<DecodedRaster> {
        if self.stop.happened() {
            return Arc::new(value);
        }
        value.shrink_excess();
        let bytes = value.byte_len();
        let value = Arc::new(value);
        if self.make_room(bytes) {
            self.clock += 1;
            let entry = SharedEntry {
                value: Arc::clone(&value),
                bytes,
                last_used: self.clock,
            };
            self.decoded.insert(key, entry);
            self.bytes += bytes;
        } else if self.hold {
            self.held = Some((key, Held::Raster(Arc::clone(&value))));
        }
        value
    }

    pub(crate) fn decoded_stencil(&mut self, key: ImageKey) -> Option<Arc<DecodedStencil>> {
        if let Some(shared) = self.shared.stencil(key) {
            return Some(shared);
        }
        if let Some(entry) = self.decoded_stencils.get_mut(&key) {
            self.clock += 1;
            entry.last_used = self.clock;
            return Some(Arc::clone(&entry.value));
        }
        if let Some(Held::Stencil(held)) = self.held(key) {
            return Some(Arc::clone(held));
        }
        None
    }

    pub(crate) fn insert_decoded_stencil(
        &mut self,
        key: ImageKey,
        mut value: DecodedStencil,
    ) -> Arc<DecodedStencil> {
        if self.stop.happened() {
            return Arc::new(value);
        }
        value.shrink_excess();
        let bytes = value.byte_len();
        let value = Arc::new(value);
        if self.make_room(bytes) {
            self.clock += 1;
            let entry = SharedEntry {
                value: Arc::clone(&value),
                bytes,
                last_used: self.clock,
            };
            self.decoded_stencils.insert(key, entry);
            self.bytes += bytes;
        } else if self.hold {
            self.held = Some((key, Held::Stencil(Arc::clone(&value))));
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

    /// Drop the decoded pixels `key` was drawn from out of the normal budget.
    /// When the slice is holding a picture for zoom reuse and this decoded
    /// source exceeds half the cache budget (so it cannot coexist with a drawn
    /// pixmap), preserve it in the single `held` slot instead of forcing a full
    /// re-decode on the next zoom step.
    pub(crate) fn release_decoded(&mut self, key: DrawnKey) {
        if let Some(decoded) = self.decoded.remove(&key.image) {
            self.bytes -= decoded.bytes;
            if self.hold && decoded.bytes > self.max_bytes / 2 {
                self.held = Some((key.image, Held::Raster(decoded.value)));
            }
        }
        if let Some(decoded) = self.decoded_stencils.remove(&key.image) {
            self.bytes -= decoded.bytes;
            if self.hold && decoded.bytes > self.max_bytes / 2 {
                self.held = Some((key.image, Held::Stencil(decoded.value)));
            }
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
        let bytes = value.pixels.byte_len();
        if bytes > self.max_bytes || self.stop.happened() {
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
        if bytes > self.max_bytes {
            return false;
        }
        while self.bytes + bytes > self.max_bytes {
            let oldest_decoded = self
                .decoded
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, entry)| (*key, entry.last_used));
            let oldest_stencil = self
                .decoded_stencils
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, entry)| (*key, entry.last_used));
            let oldest_drawn = self
                .drawn
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, entry)| (*key, entry.last_used));

            let mut best_used = u64::MAX;
            let mut which = 0u8;
            if let Some((_, u)) = oldest_decoded {
                if u <= best_used {
                    best_used = u;
                    which = 1;
                }
            }
            if let Some((_, u)) = oldest_stencil {
                if u <= best_used {
                    best_used = u;
                    which = 2;
                }
            }
            if let Some((_, u)) = oldest_drawn {
                if u < best_used {
                    which = 3;
                }
            }
            let freed = match which {
                1 => oldest_decoded.and_then(|(k, _)| self.decoded.remove(&k).map(|e| e.bytes)),
                2 => oldest_stencil
                    .and_then(|(k, _)| self.decoded_stencils.remove(&k).map(|e| e.bytes)),
                3 => oldest_drawn.and_then(|(k, _)| self.drawn.remove(&k).map(|e| e.bytes)),
                _ => None,
            };
            let Some(freed) = freed else {
                return false;
            };
            self.bytes -= freed;
        }
        true
    }

    /// Keeps the last oversized picture decoded until `hold` is false.
    pub(crate) fn hold_oversized(&mut self, hold: bool) {
        self.hold = hold;
        if !hold {
            self.held = None;
        }
    }

    /// The held picture if it is `key`. Any other picture is about to be
    /// decoded, so the held one goes first: two are never held at once.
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
fn parse_jpx_codestream_dims(stream: &Stream<'_>) -> Option<(u32, u32)> {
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

fn parse_j2k_siz_dims(cs: &[u8]) -> Option<(u32, u32)> {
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
    (w > 0 && h > 0).then_some((w, h))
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
    fn decoded_image_and_alpha_charge_their_allocations() {
        let mut cache = ImageCache::new(false, &ImageBudget::default());
        let mut raster = decoded(400);
        let DecodedRaster::Standard {
            image: ImageData::Luma(gray),
            alpha: alpha_slot,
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
        let at_zoom = DrawnKey::new(key(1), Affine::scale(0.5), false);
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
                false
            ))
            .is_some());
        assert!(cache
            .drawn(DrawnKey::new(key(1), Affine::scale(0.6), false))
            .is_none());

        // Under tight budget where decoded + drawn exceeds max_bytes, the
        // decoded source is evicted so total retained bytes never exceed budget.
        let large_zoom = DrawnKey::new(key(1), Affine::scale(0.8), false);
        cache.insert_drawn(large_zoom, drawn(200)); // 800 B + 400 B decoded > 1000 B
        assert!(cache.decoded(key(1)).is_none());
        assert!(cache.drawn(large_zoom).is_some());
        assert!(cache.retained_bytes() <= 1000);
        assert_eq!(cache.retained_bytes(), 800);
    }

    #[test]
    fn shared_snapshot_lends_held_oversized_and_cached_images_by_arc() {
        let mut parent = ImageCache::new(false, &ImageBudget::default());
        parent.set_budget(1000);
        parent.hold_oversized(true);
        let small = parent.insert_decoded(key(1), decoded(400));
        let big = parent.insert_decoded(key(2), decoded(1500));
        assert!(parent.decoded(key(1)).is_some());
        // Looking up a cached small layer must not drop the held oversized plane.
        assert!(parent.decoded(key(2)).is_some());

        let snapshot = parent.snapshot_shared();
        assert!(!snapshot.is_empty());
        assert_eq!(snapshot.prepare_bytes(), parent.shared_prepare_bytes());

        let mut helper = ImageCache::with_shared(false, &ImageBudget::default(), snapshot);
        helper.set_budget(0);
        let lent_small = helper.decoded(key(1)).expect("shared small image");
        let lent_big = helper.decoded(key(2)).expect("shared oversized image");
        assert!(Arc::ptr_eq(&small, &lent_small));
        assert!(Arc::ptr_eq(&big, &lent_big));
    }

    #[test]
    fn insert_decoded_trims_large_excess_capacity_before_retaining() {
        let mut cache = ImageCache::new(false, &ImageBudget::default());
        cache.set_budget(1 << 20);
        cache.hold_oversized(true);
        let mut data = Vec::with_capacity(12 << 20);
        data.resize(2 << 20, 0x55);
        let raster = DecodedRaster::Standard {
            image: ImageData::Luma(LumaData {
                data,
                width: 2048,
                height: 1024,
                interpolate: false,
                scale_factors: (1.0, 1.0),
            }),
            alpha: None,
        };
        let retained = cache.insert_decoded(key(1), raster);
        assert!(
            retained.byte_len() < (4 << 20),
            "expected excess capacity trimmed, got {} bytes",
            retained.byte_len()
        );
    }

    #[test]
    fn displaced_large_decoded_image_moves_to_held_when_hold_is_enabled() {
        let mut cache = ImageCache::new(false, &ImageBudget::default());
        cache.set_budget(1000);
        cache.hold_oversized(true);
        // 800 B decoded fits in the 1000 B budget, then 400 B drawn displaces it.
        let src = cache.insert_decoded(key(1), decoded(800));
        let zoom1 = DrawnKey::new(key(1), Affine::scale(0.5), false);
        cache.insert_drawn(zoom1, drawn(100)); // 400 B pixmap
                                               // The decoded source moved to `held`, so the next zoom still hits by Arc.
        let again = cache.decoded(key(1)).expect("displaced scan stays held");
        assert!(Arc::ptr_eq(&src, &again));
        assert!(cache.drawn(zoom1).is_some());
        cache.hold_oversized(false);
        assert!(cache.decoded(key(1)).is_none());
    }
}
