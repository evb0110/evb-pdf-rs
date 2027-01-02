//! Large images whose exact layout is known before inflating a single byte.
//! The default reader does not opt in. The budget limits both validation of
//! distinct resources and replay of repeated draws in a tile.
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use evb_pdf_wasm_support::{NativeError, NativeErrorCode, MAX_DIRECT_PIXELS};
use hayro_interpret::hayro_syntax::object::{Array, Dict, Name, Object, ObjectIdentifier, Stream};
use hayro_interpret::{Image, InterpreterWarning, Stop, WarningSinkFn};
use zlib_rs::{Inflate, InflateFlush, Status};

use crate::codec_cut::{is_cut, planes};
use crate::validate::{
    damaged, flate_predictor, has_unit_pairs, over_picture_memory, parse_stream_filters, too_large,
    Inflater, StreamFilter,
};
use crate::{MAX_IMAGE_DECODED_BYTES, MAX_IMAGE_PIXELS};

pub(crate) mod jpeg;

/// Held by the one page beyond the default limits that jobs may have open.
static LARGE_PAGE: Mutex<()> = Mutex::new(());

type ReadRange = dyn Fn(u64, &mut [u8]) -> io::Result<()>;

struct FileImage {
    id: ObjectIdentifier,
    len: usize,
    read: Box<ReadRange>,
}

/// Caller limits on decoded image work and retention. The callback
/// checks the current request, including when the parsed slice is reused.
#[derive(Clone, Default)]
pub struct ImageBudget {
    max_bytes: usize,
    scan_work_bytes: usize,
    picture_bytes: usize,
    pub(crate) cache_bytes: Option<usize>,
    pub(crate) content_bytes: usize,
    job: bool,
    smaller_jpx: bool,
    /// Threads the caller lets a picture use. Without it, one for each core.
    cores: Option<usize>,
    /// Whether a picture of the job may lack detail.
    #[cfg(not(target_family = "wasm"))]
    less_detail: Arc<AtomicBool>,
    pub(crate) stop: Stop,
    file: Option<Rc<FileImage>>,
}

impl ImageBudget {
    /// Maximum aggregate sample bytes to validate on open or process in one tile.
    pub fn new(max_bytes: usize, cancelled: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self {
            max_bytes,
            scan_work_bytes: 0,
            picture_bytes: 0,
            cache_bytes: None,
            content_bytes: 0,
            job: false,
            smaller_jpx: true,
            cores: None,
            #[cfg(not(target_family = "wasm"))]
            less_detail: Arc::default(),
            stop: Stop::new(cancelled),
            file: None,
        }
    }

    /// Opt in to streaming one direct scan with its own sample-work bound.
    /// A single direct draw cannot replay a plane through arbitrary Forms.
    #[must_use]
    pub fn with_scan_bytes(mut self, bytes: usize) -> Self {
        self.scan_work_bytes = bytes;
        self
    }

    /// Peak memory for a direct picture, independent of cumulative row work.
    #[must_use]
    pub fn with_picture_bytes(mut self, bytes: usize) -> Self {
        self.picture_bytes = bytes;
        self
    }

    /// Whether the host supports preparing scans from a bounded file range.
    pub fn accepts_file_scans(&self) -> bool {
        !cfg!(any(target_family = "wasm", target_os = "android")) && self.scan_work_bytes != 0
    }

    /// Share the same limit between the slice writer and its consumer.
    #[must_use]
    pub fn slice_bytes(&self) -> usize {
        (self.picture_bytes / 8).max(crate::MAX_PDF_BYTES)
    }

    /// Leave room for the page slice and the visible pixmap.
    pub(crate) fn codec_bytes(&self) -> usize {
        self.picture_bytes
            .saturating_sub(self.slice_bytes() + MAX_IMAGE_DECODED_BYTES)
    }

    /// Set the LRU budget for decoded and drawn images in this page slice.
    /// This never changes the limit on eager whole-image pixmaps or decoding.
    #[must_use]
    pub fn with_cache_bytes(mut self, bytes: usize) -> Self {
        self.cache_bytes = Some(bytes);
        self
    }

    /// Let a page's instructions, or one form, pattern or font, have up to
    /// `bytes` decoded, where the default is [`crate::MAX_CONTENT_STREAM_BYTES`].
    /// Such a host also accepts pages of many more objects and pictures. The
    /// browser and Android builds keep their limits.
    #[must_use]
    pub fn with_content_bytes(mut self, bytes: usize) -> Self {
        if !cfg!(any(target_family = "wasm", target_os = "android")) {
            self.content_bytes = bytes;
        }
        self
    }

    /// Let one picture use up to `cores` threads, for a host that has something
    /// else to keep going, such as a window. By default it uses every core.
    /// Strips of a page of drawings keep their own number, four at most, or
    /// eight for a compiled one: a dense plan on four cores took a fifth longer
    /// with two.
    #[must_use]
    pub fn with_cores(mut self, cores: usize) -> Self {
        self.cores = Some(cores.max(1));
        self
    }

    /// The limits for a job that opens a page, draws it once and drops it.
    /// Jobs do this on many threads. A page beyond the default limits can take
    /// a gigabyte to draw, so opening one waits until no other thread has one
    /// open. A thread must not open a second page while it holds the first.
    #[must_use]
    pub fn for_job(picture_bytes: usize) -> Self {
        Self {
            job: true,
            smaller_jpx: false,
            // One direct scan is read a row at a time, as on the desktop.
            // Keep `max_bytes` at 0 (the 0.2.0 value) so non-direct images
            // inside Forms keep their ordinary size limits in jobs.
            picture_bytes,
            scan_work_bytes: picture_bytes.max(320 << 20),
            ..Self::default().with_content_bytes(256 << 20)
        }
    }

    /// Let a job read a JPEG 2000 picture beyond its memory at a smaller size,
    /// as a screen does. Not for one that writes pictures back to the document:
    /// it refuses such a page. [`crate::SinglePageSlice::may_lack_detail`]
    /// tells whether the job drew the picture larger than that.
    #[must_use]
    pub fn with_smaller_jpx(mut self) -> Self {
        self.smaller_jpx = true;
        self
    }

    // The web modules read no such picture.
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    pub(crate) fn takes_smaller_jpx(&self) -> bool {
        self.smaller_jpx
    }

    /// Whether pictures are for a file that is written, where nobody sees what
    /// they lack. The web modules have no jobs, and no bytes to spare for them.
    pub(crate) const fn is_job(&self) -> bool {
        !cfg!(target_family = "wasm") && self.job
    }

    /// Threads for one picture. A job draws a page on each core already.
    pub(crate) fn picture_cores(&self) -> usize {
        let cores = crate::cores();
        match self.cores {
            _ if self.is_job() => 1,
            Some(most) => most.min(cores),
            None => cores,
        }
    }

    /// Marks a picture of the job that may lack detail.
    pub(crate) fn note_less_detail(&self) {
        #[cfg(not(target_family = "wasm"))]
        self.less_detail.store(true, Ordering::Relaxed);
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn has_less_detail(&self) -> bool {
        self.less_detail.load(Ordering::Relaxed)
    }

    /// Waits for a job's turn to have a page beyond the default limits open.
    pub(crate) fn large_page_turn(&self) -> Option<MutexGuard<'static, ()>> {
        self.job
            .then(|| LARGE_PAGE.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Bind a single omitted stream to a host-owned range. Only the host
    /// supplies its identity and contents, never names or offsets in the PDF.
    /// The callback must read exactly the requested bytes relative to the
    /// start of this range from the same revision until the page is dropped.
    #[must_use]
    pub fn with_file_scan(
        mut self,
        object: u32,
        len: usize,
        read: impl Fn(u64, &mut [u8]) -> io::Result<()> + 'static,
    ) -> Self {
        self.file = Some(Rc::new(FileImage {
            id: ObjectIdentifier::new(object, 0),
            len,
            read: Box::new(read),
        }));
        self
    }

    /// Stop during a long source copy as well as during decoding.
    pub fn check(&self) -> Result<(), NativeError> {
        if self.stop.wanted() {
            return Err(cancelled());
        }
        Ok(())
    }
}

pub(crate) fn cancelled() -> NativeError {
    NativeError::new(NativeErrorCode::Timeout, "The request was cancelled")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Samples {
    Gray1,
    Gray8,
    Gray16,
    Rgb16,
    Indexed,
    Rgb,
    Cmyk,
}

impl Samples {
    fn from_dict(dict: &Dict<'_>) -> Option<Self> {
        let bits = dict.get::<u32>(b"BitsPerComponent")?;
        match dict.get::<Object<'_>>(b"ColorSpace")? {
            Object::Name(name) => match (name.as_ref(), bits) {
                (b"DeviceGray", 1) => Some(Self::Gray1),
                (b"DeviceGray", 8) => Some(Self::Gray8),
                (b"DeviceGray", 16) => Some(Self::Gray16),
                (b"DeviceRGB", 8) => Some(Self::Rgb),
                (b"DeviceRGB", 16) => Some(Self::Rgb16),
                (b"DeviceCMYK", 8) => Some(Self::Cmyk),
                _ => None,
            },
            Object::Array(array) if bits == 8 => {
                // Never decompress a lookup stream to discover the palette.
                let mut entries = array.iter::<Object<'_>>();
                let (
                    Some(Object::Name(kind)),
                    Some(Object::Name(base)),
                    Some(Object::Number(n)),
                    Some(Object::String(table)),
                    None,
                ) = (
                    entries.next(),
                    entries.next(),
                    entries.next(),
                    entries.next(),
                    entries.next(),
                )
                else {
                    return None;
                };
                let last = n.as_f32();
                (kind.as_ref() == b"Indexed"
                    && base.as_ref() == b"DeviceRGB"
                    && (0.0..=255.0).contains(&last)
                    && last.fract() == 0.0
                    && table.len() == (last as usize + 1) * 3)
                    .then_some(Self::Indexed)
            }
            _ => None,
        }
    }

    /// RGB or gray samples behind a colour profile or calibration.
    fn calibrated(dict: &Dict<'_>) -> Option<Self> {
        if dict.get::<u32>(b"BitsPerComponent")? != 8 {
            return None;
        }
        let array = dict.get::<Array<'_>>(b"ColorSpace")?;
        let mut entries = array.iter::<Object<'_>>();
        match (entries.next()?, entries.next()?) {
            (Object::Name(kind), Object::Stream(profile)) if kind.as_ref() == b"ICCBased" => {
                match profile.dict().get::<u32>(b"N")? {
                    1 => Some(Self::Gray8),
                    3 => Some(Self::Rgb),
                    _ => None,
                }
            }
            (Object::Name(kind), Object::Dict(_)) => match kind.as_ref() {
                b"CalGray" => Some(Self::Gray8),
                b"CalRGB" => Some(Self::Rgb),
                _ => None,
            },
            _ => None,
        }
    }

    pub(crate) fn channels(self) -> usize {
        match self {
            Self::Rgb | Self::Rgb16 => 3,
            Self::Cmyk => 4,
            _ => 1,
        }
    }

    fn bits(self) -> usize {
        match self {
            Self::Gray1 => 1,
            Self::Gray16 | Self::Rgb16 => 16,
            _ => 8,
        }
    }
}

/// One JPEG filter, with colours as the JPEG itself declares them.
fn is_plain_jpeg(dict: &Dict<'_>) -> bool {
    parse_stream_filters(dict).is_ok_and(|filters| {
        matches!(filters.as_slice(), [(StreamFilter::Dct, params)]
            if params.get::<u32>(b"ColorTransform").unwrap_or(1) == 1)
    })
}

/// Only unambiguous samples can take this path. Keep the original
/// placed-picture rules for Forms and their opacity masks.
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub width: u32,
    pub height: u32,
    pub samples: Samples,
    pub alpha: bool,
    /// Samples of a calibrated space, to be converted a row at a time.
    pub managed: bool,
    direct: bool,
    encoding: Encoding,
    invert: bool,
}

#[derive(Clone, Copy)]
enum Encoding {
    Flate { predictor: u32 },
    Jpeg,
    Progressive(u32),
}

impl Layout {
    fn plane(dict: &Dict<'_>, direct: bool) -> Option<Self> {
        let width = dict.get::<u32>(b"Width")?;
        let height = dict.get::<u32>(b"Height")?;
        if width.min(height) == 0
            || width.max(height) > u32::from(u16::MAX)
            || dict.get::<Name<'_>>(b"Subtype").as_deref() != Some(b"Image")
            || [
                b"ImageMask".as_slice(),
                b"Mask",
                b"SMaskInData",
                b"Matte",
                b"F",
                b"IM",
                b"I",
                b"CS",
                b"D",
                b"BPC",
                b"DP",
                b"W",
                b"H",
            ]
            .iter()
            .any(|k| dict.contains_key(k))
        {
            return None;
        }
        let jpeg = direct && is_plain_jpeg(dict);
        let calibrated = jpeg.then(|| Samples::calibrated(dict)).flatten();
        let managed = calibrated.is_some();
        let samples = calibrated.or_else(|| Samples::from_dict(dict))?;
        let alpha = dict.contains_key(b"SMask");
        if direct {
            if alpha
                || samples == Samples::Indexed && dict.contains_key(b"Decode")
                || !has_unit_pairs(dict, b"Decode", samples.channels(), true)
            {
                return None;
            }
        } else if !matches!(samples, Samples::Gray8 | Samples::Rgb)
            || dict.contains_key(b"Decode")
            || dict.contains_key(b"DecodeParms")
            || dict.get::<Name<'_>>(b"Filter").as_deref() != Some(b"FlateDecode")
        {
            return None;
        }
        if jpeg {
            let channels = samples.channels();
            if !matches!(samples, Samples::Rgb | Samples::Gray8)
                || !has_unit_pairs(dict, b"Decode", channels, false)
            {
                return None;
            }
            return Some(Self {
                width,
                height,
                samples,
                alpha,
                managed,
                direct,
                encoding: Encoding::Jpeg,
                invert: false,
            });
        }
        let predictor = flate_predictor(
            dict,
            width,
            samples.channels() as u32,
            samples.bits() as u32,
        )?;
        if !(matches!(predictor, 1 | 10..=15) || predictor == 2 && samples.bits() >= 8) {
            return None;
        }
        Some(Self {
            width,
            height,
            samples,
            alpha,
            managed,
            direct,
            encoding: Encoding::Flate { predictor },
            invert: !has_unit_pairs(dict, b"Decode", samples.channels(), false),
        })
    }

    pub fn row(self) -> usize {
        (self.width as usize * self.samples.channels() * self.samples.bits()).div_ceil(8)
    }

    pub fn resized(self, width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            ..self
        }
    }

    pub fn is_jpeg(self) -> bool {
        matches!(self.encoding, Encoding::Jpeg | Encoding::Progressive(_))
    }

    pub fn max_size(self) -> (u32, u32) {
        match self.encoding {
            Encoding::Progressive(d) => (self.width.div_ceil(d), self.height.div_ceil(d)),
            _ => (self.width, self.height),
        }
    }

    fn encoded_row(self) -> usize {
        self.row()
            + usize::from(matches!(
                self.encoding,
                Encoding::Flate { predictor: 10..=15 }
            ))
    }

    // Charge at least one byte per expanded sample on packed scans.
    pub fn bytes(self) -> Option<usize> {
        (self.encoded_row().max(self.width as usize)
            + usize::from(self.alpha) * self.width as usize)
            .checked_mul(self.height as usize)
    }
}

pub(crate) struct Bands {
    pub budget: ImageBudget,
    layouts: HashMap<ObjectIdentifier, Layout>,
    /// Largest safe JPEG 2000 level of the one direct scan.
    pub(crate) jpx: Option<(ObjectIdentifier, u32, u32)>,
    remaining: Cell<usize>,
    scan_remaining: Cell<usize>,
    // Vello holds pixmaps until the tile has been flushed, even on LRU eviction.
    pixmap_bytes: Cell<usize>,
    error: Cell<Option<NativeError>>,
    /// Pictures that were judged, and whether their data, or that of their
    /// mask, ends before their last row.
    partial: RefCell<HashMap<ObjectIdentifier, bool>>,
    /// Whether the current tile drew one that does.
    drew_partial: Cell<bool>,
    /// Whether the page's own instructions end early, so any tile can lack
    /// something.
    pub page_partial: bool,
    /// Whether the current tile lacks a picture that no codec could read.
    lost_picture: Arc<AtomicBool>,
    /// Shared with the threads that draw strips of the same page.
    pub lost_text: Arc<AtomicBool>,
    inflater: RefCell<Inflater>,
}

impl Bands {
    pub fn new(budget: ImageBudget) -> Self {
        Self {
            remaining: Cell::new(budget.max_bytes),
            scan_remaining: Cell::new(budget.scan_work_bytes),
            pixmap_bytes: Cell::new(0),
            inflater: RefCell::new(Inflater::new(budget.stop.clone())),
            budget,
            layouts: HashMap::new(),
            jpx: None,
            error: Cell::new(None),
            partial: RefCell::default(),
            drew_partial: Cell::new(false),
            page_partial: false,
            lost_picture: Arc::default(),
            lost_text: Arc::default(),
        }
    }

    /// For another thread that draws strips of the same page.
    pub fn with_partial(
        partial: HashMap<ObjectIdentifier, bool>,
        job: bool,
        lost_text: Arc<AtomicBool>,
        stop: Stop,
    ) -> Self {
        Self {
            lost_text,
            partial: RefCell::new(partial),
            ..Self::new(ImageBudget {
                job,
                // It is one of the page's threads itself.
                cores: Some(1),
                stop,
                ..ImageBudget::default()
            })
        }
    }

    pub fn partial(&self) -> HashMap<ObjectIdentifier, bool> {
        self.partial.borrow().clone()
    }

    pub fn mark_partial(&mut self, image: &Dict<'_>) {
        let marked = image.obj_id().map(|id| (id, true));
        self.partial.get_mut().extend(marked);
    }

    pub fn is_partial(&self, image: &Dict<'_>) -> bool {
        image
            .obj_id()
            .is_some_and(|id| self.partial.borrow().get(&id) == Some(&true))
    }

    /// Every draw of a picture passes here, even one that misses the tile:
    /// where rows are missing, nothing else tells that they were there.
    pub fn note_draw(&self, image: &Image<'_, '_>) {
        if self.budget.stop.wanted() {
            return;
        }
        let stream = image.stream();
        let id = stream.dict().obj_id();
        let known = id.and_then(|id| self.partial.borrow().get(&id).copied());
        let partial = known.unwrap_or_else(|| {
            let inflater = &mut self.inflater.borrow_mut();
            is_cut(stream, image.channels(), inflater, &self.budget)
                || planes(stream.dict())
                    .any(|plane| is_cut(&plane, Some(1), inflater, &self.budget))
        });
        if known.is_none() {
            // A cancelled request has not read the picture to its end.
            if let Err(error) = self.budget.check() {
                return self.fail(error);
            }
            if let Some(id) = id {
                self.partial.borrow_mut().insert(id, partial);
            }
        }
        if partial {
            self.drew_partial.set(true);
        }
    }

    /// The interpreter leaves out a picture that it cannot decode, a form past
    /// the draw limit, or text that it has no font for, and only tells it here.
    pub fn warning_sink(&self) -> WarningSinkFn {
        let picture = self.lost_picture.clone();
        let text = self.lost_text.clone();
        Arc::new(move |warning| match warning {
            InterpreterWarning::ImageDecodeFailure | InterpreterWarning::FormDrawLimitExceeded => {
                picture.store(true, Ordering::Relaxed)
            }
            InterpreterWarning::TextNotDrawn => text.store(true, Ordering::Relaxed),
            _ => {}
        })
    }

    /// Whether a partial picture was drawn, or one left out, since the last
    /// call. A page that lost instructions is always partial.
    pub fn take_drew_partial(&self) -> bool {
        self.lost_picture.swap(false, Ordering::Relaxed)
            | self.drew_partial.take()
            | self.page_partial
    }

    pub fn reuse(&mut self, budget: &ImageBudget) -> bool {
        // Keep the validation result only for the allowance that admitted it.
        if budget.file.is_some()
            || self.budget.max_bytes != budget.max_bytes
            || self.budget.scan_work_bytes != budget.scan_work_bytes
            || self.budget.picture_bytes != budget.picture_bytes
            || self.budget.cache_bytes != budget.cache_bytes
            || self.budget.content_bytes != budget.content_bytes
        {
            return false;
        }
        // The range belongs to the prepared page. Refresh only request state.
        self.budget.stop.clone_from(&budget.stop);
        self.inflater = RefCell::new(Inflater::new(budget.stop.clone()));
        true
    }

    pub fn is_file_scan(&self, dict: &Dict<'_>) -> bool {
        self.budget
            .file
            .as_ref()
            .is_some_and(|file| Some(file.id) == dict.obj_id())
    }

    pub fn has_file_scan(&self) -> bool {
        self.budget.file.is_some()
    }

    /// Takes the direct scan out of the rows, for the ordinary decoder.
    pub fn decode_scan_whole(&mut self) {
        self.layouts.retain(|_, layout| !layout.direct);
    }

    /// Rows are read one at a time, so memory does not grow with the picture.
    /// Only a host that names no picture memory has a fixed limit.
    fn max_direct_pixels(&self) -> u64 {
        if self.budget.codec_bytes() == 0 {
            MAX_DIRECT_PIXELS
        } else {
            u64::MAX
        }
    }

    pub fn check_file_scan(&self) -> Result<(), NativeError> {
        if self
            .budget
            .file
            .as_ref()
            .is_some_and(|file| !self.layouts.contains_key(&file.id))
        {
            return Err(too_large("Unvalidated file-backed scan"));
        }
        Ok(())
    }

    pub fn plane<'a>(&'a self, stream: &Stream<'a>) -> Plane<'a> {
        let file = self
            .budget
            .file
            .as_deref()
            .filter(|file| Some(file.id) == stream.dict().obj_id());
        Plane::new(stream, file, &self.budget)
    }

    pub fn is_empty(&self) -> bool {
        self.layouts.is_empty()
    }

    pub fn layout(&self, stream: &Stream<'_>) -> Option<Layout> {
        self.layouts.get(&stream.dict().obj_id()?).copied()
    }

    pub fn begin_tile(&self) {
        self.remaining.set(self.budget.max_bytes);
        self.scan_remaining.set(self.budget.scan_work_bytes);
        self.pixmap_bytes.set(0);
    }

    pub fn reserve_pixmap(&self, bytes: usize) -> Result<(), NativeError> {
        let total = self
            .pixmap_bytes
            .get()
            .checked_add(bytes)
            .filter(|&n| n <= MAX_IMAGE_DECODED_BYTES)
            .ok_or_else(|| too_large("Visible image regions exceed the tile pixmap budget"))?;
        self.pixmap_bytes.set(total);
        Ok(())
    }

    pub fn fail(&self, error: NativeError) {
        self.error.set(Some(self.error.take().unwrap_or(error)));
        self.remaining.set(0);
        self.scan_remaining.set(0);
    }

    pub fn finish_tile(&self) -> Result<(), NativeError> {
        let error = self.error.take();
        // Whatever else went wrong may come from the work that was left out.
        self.budget.check()?;
        error.map_or(Ok(()), Err)
    }

    pub fn charge(&self, layout: Layout) -> Result<(), NativeError> {
        self.budget.check()?;
        // JPEG work is limited by the single draw and its own source pixel ceiling.
        if layout.is_jpeg() {
            return Ok(());
        }
        let bytes = layout
            .bytes()
            .ok_or_else(|| too_large("Image byte count overflowed"))?;
        let remaining = if layout.direct {
            &self.scan_remaining
        } else {
            &self.remaining
        };
        remaining.set(
            remaining
                .get()
                .checked_sub(bytes)
                .ok_or_else(|| too_large("Image work exceeds the caller's byte budget"))?,
        );
        Ok(())
    }

    pub fn admit_jpeg(&mut self, stream: &Stream<'_>) -> Result<bool, NativeError> {
        let dict = stream.dict();
        let layout = Layout::plane(dict, true).filter(|layout| layout.is_jpeg());
        let (Some(layout), Some(id)) = (layout, dict.obj_id()) else {
            return Ok(false);
        };
        let Layout { width, height, .. } = layout;
        let pixels = u64::from(width) * u64::from(height);
        if pixels <= MAX_IMAGE_PIXELS {
            return Ok(false);
        }
        if pixels > self.max_direct_pixels() {
            return Err(too_large(format!(
                "Embedded JPEG image {width}x{height} ({pixels} px) exceeds the {MAX_DIRECT_PIXELS} px ceiling"
            )));
        }
        self.budget.check()?;
        let mut layout = layout;
        let data = jpeg::data(stream, layout);
        let mut decoder = jpeg::decoder(&data, layout, &self.budget.stop)?;
        if decoder.info().is_some_and(|info| info.sof.is_progressive()) {
            // Scanline output preserves a second set of i16 coefficients for
            // incremental scans. Scaled output keeps one plus i16 planes and RGB.
            let planes = decoder
                .raw_output()
                .layout()
                .ok_or_else(|| too_large("Invalid JPEG planes"))?;
            let coefficients: u64 = planes
                .iter()
                .map(|p| {
                    2 * p.width.next_multiple_of(32) as u64 * p.height.next_multiple_of(32) as u64
                })
                .sum();
            let limit = self.budget.codec_bytes() as u64;
            let divisor = if 2 * coefficients <= limit {
                1
            } else if self.budget.is_job() {
                return Err(over_picture_memory(
                    (width, height),
                    2 * coefficients,
                    limit,
                ));
            } else {
                [2, 4, 8]
                    .into_iter()
                    .find(|&d| {
                        let w = width.div_ceil(d).next_multiple_of(16);
                        let h = height.div_ceil(d).next_multiple_of(16);
                        coefficients + 9 * u64::from(w) * u64::from(h) <= limit
                    })
                    .ok_or_else(|| over_picture_memory((width, height), 2 * coefficients, limit))?
            };
            layout.encoding = Encoding::Progressive(divisor);
        }
        self.layouts.insert(id, layout);
        Ok(true)
    }

    /// Read both streams once and keep the rows that are there. A damaged scan
    /// is then drawn like a small one: its good rows, and nothing below them.
    pub fn admit(&mut self, stream: &Stream<'_>, direct: bool) -> Result<bool, NativeError> {
        let enabled = if direct {
            self.budget.accepts_file_scans()
        } else {
            self.budget.max_bytes != 0
        };
        if cfg!(target_family = "wasm") || !enabled {
            return Ok(false);
        }
        let dict = stream.dict();
        let Some(layout) = Layout::plane(dict, direct) else {
            return Ok(false);
        };
        let Encoding::Flate { predictor } = layout.encoding else {
            return Ok(false);
        };
        let Some(id) = dict.obj_id() else {
            return Ok(false);
        };
        let pixels = u64::from(layout.width) * u64::from(layout.height);
        if direct {
            // Bound expanded-pixel work independently of packed storage.
            if pixels > self.max_direct_pixels() {
                return Err(too_large("Direct scan exceeds its expanded pixel budget"));
            }
        }
        let external = self.is_file_scan(dict);
        if external
            && (!direct
                || !stream.raw_data().is_empty()
                || self
                    .budget
                    .file
                    .as_ref()
                    .is_some_and(|file| file.len > self.budget.scan_work_bytes))
        {
            return Err(too_large("Invalid file-backed scan"));
        }
        if !external
            && pixels <= MAX_IMAGE_PIXELS
            && layout.encoded_row() as u64 * u64::from(layout.height)
                <= MAX_IMAGE_DECODED_BYTES as u64
        {
            return Ok(false);
        }
        self.charge(layout)?;
        let mut scratch = vec![0; layout.encoded_row()];
        let mut good_rows = |source: &Stream<'_>, len: usize, png: bool| {
            let mut input = self.plane(source);
            for y in 0..layout.height {
                self.budget.check()?;
                if !input.read(&mut scratch[..len])? || png && scratch[0] > 4 {
                    return Ok::<_, NativeError>(y);
                }
            }
            Ok(layout.height)
        };
        let mut rows = good_rows(stream, layout.encoded_row(), predictor >= 10)?;
        if layout.alpha {
            let mask = dict
                .get::<Stream<'_>>(b"SMask")
                .ok_or_else(|| too_large("Missing image opacity plane"))?;
            if !Layout::plane(mask.dict(), false).is_some_and(|m| {
                m.width == layout.width
                    && m.height == layout.height
                    && m.samples == Samples::Gray8
                    && !m.alpha
                    && mask.dict().get::<bool>(b"Interpolate").unwrap_or(false)
                        == dict.get::<bool>(b"Interpolate").unwrap_or(false)
            }) {
                return Err(too_large(
                    "Image opacity plane does not match its color plane",
                ));
            }
            rows = rows.min(good_rows(&mask, layout.width as usize, false)?);
        }
        if rows == 0 {
            return Err(damaged("The Flate picture has no readable rows"));
        }
        if rows < layout.height {
            self.partial.get_mut().insert(id, true);
        }
        self.layouts.insert(id, layout.resized(layout.width, rows));
        Ok(true)
    }
}

/// A fixed-size output window over a single Flate stream.
pub(crate) struct Plane<'a> {
    data: Cow<'a, [u8]>,
    file: Option<&'a FileImage>,
    budget: &'a ImageBudget,
    start: usize,
    inflater: Inflate,
    done: bool,
    previous: Vec<u8>,
}

impl<'a> Plane<'a> {
    fn new(stream: &Stream<'a>, file: Option<&'a FileImage>, budget: &'a ImageBudget) -> Self {
        Self {
            data: stream.raw_data(),
            file,
            budget,
            start: 0,
            inflater: Inflate::new(true, 15),
            done: false,
            previous: Vec::new(),
        }
    }

    /// Damaged or missing data ends the stream after the samples before it.
    fn fill(&mut self, dst: &mut [u8]) -> Result<usize, NativeError> {
        self.budget.check()?;
        let start = self.inflater.total_in() as usize;
        if let Some(file) = &self.file {
            if start == self.start + self.data.len() && start < file.len {
                // The decoder can span an input window boundary at any point,
                // including in a predictor row or the final Adler checksum.
                // Even input that yields no samples must remain cancellable.
                self.budget.check()?;
                self.start = start;
                let buffer = self.data.to_mut();
                buffer.resize((file.len - start).min(64 * 1024), 0);
                (file.read)(start as u64, buffer).map_err(|e| {
                    NativeError::new(
                        NativeErrorCode::Io,
                        format!("Reading scan range failed: {e}"),
                    )
                })?;
            }
        }
        let before = self.inflater.total_out();
        let result =
            self.inflater
                .decompress(&self.data[start - self.start..], dst, InflateFlush::NoFlush);
        let written = (self.inflater.total_out() - before) as usize;
        let stalled = written == 0 && self.inflater.total_in() as usize == start;
        self.done = stalled || !matches!(result, Ok(Status::Ok | Status::BufError));
        Ok(written)
    }

    /// Whether the stream still had enough samples to fill `dst`.
    fn read(&mut self, mut dst: &mut [u8]) -> Result<bool, NativeError> {
        while !dst.is_empty() {
            if self.done {
                return Ok(false);
            }
            let n = self.fill(dst)?;
            dst = &mut dst[n..];
        }
        Ok(true)
    }

    /// A row that admission has already read once.
    pub fn read_known(&mut self, dst: &mut [u8]) -> Result<(), NativeError> {
        if self.read(dst)? {
            Ok(())
        } else {
            Err(damaged("The Flate picture changed while it was drawn"))
        }
    }

    /// Undo a single TIFF/PNG predictor. A cropped tile still needs the
    /// preceding *unfiltered* row, including the part above the visible band.
    pub fn read_row(&mut self, layout: Layout, row: &mut [u8]) -> Result<(), NativeError> {
        let mut tag = [0];
        let Encoding::Flate { predictor } = layout.encoding else {
            unreachable!("Flate plane with a JPEG layout");
        };
        let png = predictor >= 10;
        if png {
            self.read_known(&mut tag)?;
        } else if predictor == 2 {
            tag[0] = 1;
        }
        self.read_known(row)?;
        let step = (layout.samples.channels() * layout.samples.bits()).div_ceil(8);
        if png {
            self.previous.resize(row.len(), 0);
        }
        match tag[0] {
            0 => {}
            // TIFF differences are per sample. PNG Sub acts on individual bytes.
            1 if !png && layout.samples.bits() == 16 => {
                for i in (step..row.len()).step_by(2) {
                    let left = u16::from_be_bytes([row[i - step], row[i - step + 1]]);
                    let value = u16::from_be_bytes([row[i], row[i + 1]]).wrapping_add(left);
                    row[i..i + 2].copy_from_slice(&value.to_be_bytes());
                }
            }
            1 => {
                for i in step..row.len() {
                    row[i] = row[i].wrapping_add(row[i - step]);
                }
            }
            2 => {
                for (v, &up) in row.iter_mut().zip(&self.previous) {
                    *v = v.wrapping_add(up);
                }
            }
            3 | 4 => {
                for i in 0..row.len() {
                    let left = if i < step { 0 } else { row[i - step] };
                    let up = self.previous[i];
                    let prediction = if tag[0] == 3 {
                        ((u16::from(left) + u16::from(up)) / 2) as u8
                    } else {
                        let corner = if i < step { 0 } else { self.previous[i - step] };
                        paeth(left, up, corner)
                    };
                    row[i] = row[i].wrapping_add(prediction);
                }
            }
            _ => return Err(damaged("Invalid PNG image predictor")),
        }
        if png {
            self.previous.copy_from_slice(row);
        }
        if layout.invert {
            for v in row {
                *v = !*v;
            }
        }
        Ok(())
    }
}

fn paeth(left: u8, up: u8, corner: u8) -> u8 {
    let p = i16::from(left) + i16::from(up) - i16::from(corner);
    let a = p.abs_diff(i16::from(left));
    let b = p.abs_diff(i16::from(up));
    let c = p.abs_diff(i16::from(corner));
    if a <= b && a <= c {
        left
    } else if b <= c {
        up
    } else {
        corner
    }
}
