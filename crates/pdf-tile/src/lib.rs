//! Single-page PDF tile rasterizer for EVB Viewer (`rlib` and browser WASM `cdylib`).
//!
//! Renders self-contained single-page PDF slices (page content only, zero external resources)
//! into straight RGBA8 tiles under a caller-supplied 6-element PDF-to-target affine matrix.

#![deny(unsafe_code)]

mod bands;
mod codec_cut;
#[cfg(all(test, not(target_family = "wasm")))]
mod codec_diff_tests;
mod drawing;
mod render;
mod validate;
mod view;
#[cfg(any(test, all(target_family = "wasm", target_os = "unknown")))]
mod wasm;

pub use bands::ImageBudget;
pub use codec_cut::CodecData;
use std::fmt;
use std::sync::{Arc, MutexGuard};
pub use view::ViewRect;

#[cfg(not(target_family = "wasm"))]
pub use hayro_interpret::font::{
    CjkCollection, FontData, SystemFont, SystemFontFn, SystemFontQuery,
};

use evb_pdf_wasm_support::{NativeError, NativeErrorCode};
use hayro_interpret::hayro_syntax::{DecryptionError, LoadPdfError, Pdf, PdfData};
use hayro_interpret::{InterpreterSettings, RenderContent, Stop};
use vello_cpu::color::palette::css::{TRANSPARENT, WHITE};
use vello_cpu::peniko::ImageAlphaType;
use vello_cpu::{
    Pixmap, PixmapMut, RasterizerSettings, RenderContext, RenderSettings as VelloRenderSettings,
    Resources, TargetInit,
};

use crate::render::{
    render_tile_into, RenderCache, RenderSettings as HayroRenderSettings, TileRenderOutput,
};
use crate::validate::{damaged, invalid_request, too_large};

/// Binary request magic (`EVPT`).
pub const REQUEST_MAGIC: &[u8; 4] = b"EVPT";
/// Binary request ABI version.
pub const REQUEST_VERSION: u32 = 1;
/// Operation 1: open a single-page PDF slice from bytes `12..end`.
pub const OP_OPEN: u32 = 1;
/// Operation 2: render one tile from the open slice (exact 72-byte request).
pub const OP_RENDER: u32 = 2;
/// Operation 3: close the open slice and release retained state (exact 12-byte request).
pub const OP_CLOSE: u32 = 3;

/// Fixed 12-byte request header: magic (4), LE u32 version (4), LE u32 operation (4).
pub const REQUEST_HEADER_BYTES: usize = 12;
/// Exact byte length of an `OP_RENDER` request: 12-byte header + width + height + bg + 6 * f64.
pub const RENDER_REQUEST_BYTES: usize = 72;

/// Default raw single-page PDF slice limit, also used by the browser.
pub const MAX_PDF_BYTES: usize = 64 * 1024 * 1024;
/// Hard maximum pixels per tile (8,500,000 px = 34,000,000 RGBA8 bytes),
/// allowing 108% Retina Letter/A4 (~4.1 MP) and 4K (~8.3 MP) pages to render
/// in a single tile without splitting and re-interpreting the page.
pub const MAX_TILE_PIXELS: u32 = 8_500_000;
/// Vello rounds output spans up to 128-pixel depth buckets in a u16.
pub const MAX_TILE_WIDTH: u32 = 65_408;
/// The vertical span only needs rounding to a four-pixel tile in a u16.
pub const MAX_TILE_HEIGHT: u32 = 65_532;

/// General pixel limit for an Image XObject or mask. Some direct scans have separate limits.
pub const MAX_IMAGE_PIXELS: u64 = 64_000_000;
/// One unmasked, single-use bilevel fax scan can stay in the renderer's
/// one-channel path, including A3 pages scanned at 600 DPI.
const MAX_FAX_PIXELS: u64 = 80_000_000;
/// Allow the same number of 8-bit samples for RGB (32 MP) and CMYK (24 MP).
/// The latter also needs an out-of-place three-channel conversion buffer.
const MAX_FLATE_SCAN_SAMPLES: u64 = 96_000_000;
/// Up to 16 MB of additional RGBA pixmaps, including mask and repeat draws.
const MAX_LARGE_SCAN_SIBLING_PIXELS: u64 = 4_000_000;
/// Maximum decoded bytes for ordinary page content, a Form or a Pattern (16 MiB).
/// Large line drawings must fit their remaining PDF instructions within this
/// same limit after bounded streaming compilation of the page's strokes.
pub const MAX_CONTENT_STREAM_BYTES: usize = 16 * 1024 * 1024;
/// Maximum cumulative decoded non-image stream bytes scanned for one page (64 MiB).
pub const MAX_TOTAL_DECODED_BYTES: usize = 64 * 1024 * 1024;
/// General decoded byte limit for one Flate/LZW/RunLength image (64 MiB).
pub const MAX_IMAGE_DECODED_BYTES: usize = 64 * 1024 * 1024;
/// Maximum cumulative decoded image stream bytes scanned for one page (128 MiB).
pub const MAX_TOTAL_IMAGE_DECODED_BYTES: usize = 128 * 1024 * 1024;
/// Maximum resource dictionaries/streams traversed on one page.
pub const MAX_RESOURCE_OBJECTS: usize = 4_096;
/// Maximum nesting depth of page resource traversal.
pub const MAX_RESOURCE_DEPTH: u32 = 16;
/// Maximum number of content streams in one page's `/Contents` array.
pub const MAX_CONTENT_STREAMS: usize = 512;
/// Maximum filter pipeline length on a single stream.
pub const MAX_STREAM_FILTERS: usize = 4;

/// Maximum distinct linear 2x2 transform matrices (`[a, b, c, d]`) rendered before the
/// slice's size-keyed text caches are cleared.
///
/// Hayro's `outline_cache` and `hinting_cache` are keyed by `ppem` (derived from the linear
/// transform, independent of tile translation `[e, f]`) and have no internal eviction.
/// Translated tiles at the same zoom/rotation share one linear key without clears;
/// multi-scale sweeps clear them at this ceiling so retained cache memory stays bounded.
/// Parsed fonts and objects and the image cache (with its own byte budget) survive the clear.
const MAX_CACHED_LINEAR_TRANSFORMS: usize = 4;
/// Tiles larger than this are drawn in halves if one replay is not enough.
const MIN_SPLIT_TILE: u32 = 256;

#[cfg(not(target_family = "wasm"))]
static SYSTEM_FONTS: std::sync::OnceLock<SystemFontFn> = std::sync::OnceLock::new();

/// Lend shapes to text whose font the PDF does not carry, on every page that
/// this process draws from now on. The host sets this once, so that the screen,
/// a print and an exported picture agree. It is asked once for each character
/// of a font on a page, from any thread that draws.
///
/// Without it such text has only the built-in Latin fonts, as in the browser.
#[cfg(not(target_family = "wasm"))]
pub fn set_system_fonts(fonts: SystemFontFn) {
    let _ = SYSTEM_FONTS.set(fonts);
}

/// Tile backdrop mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum TileBackground {
    /// Transparent `[0, 0, 0, 0]` backdrop; output is straight (unpremultiplied) RGBA8.
    Transparent = 0,
    /// Opaque white `[255, 255, 255, 255]` backdrop; every pixel has `a == 255`.
    OpaqueWhite = 1,
}

/// How to draw this tile. Passing a background alone keeps grid-fitted text and scans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileOptions {
    pub background: TileBackground,
    /// Keep reduced scans at their exact display positions.
    pub exact_placement: bool,
    /// Fit glyphs and baselines to the pixel grid. Without it they keep their original outlines
    /// and exact positions, which is softer on a coarse screen.
    pub fitted_text: bool,
}

impl From<TileBackground> for TileOptions {
    fn from(background: TileBackground) -> Self {
        Self {
            background,
            exact_placement: false,
            fitted_text: true,
        }
    }
}

impl TileBackground {
    fn from_flag(flag: u32) -> Result<Self, NativeError> {
        match flag {
            0 => Ok(Self::Transparent),
            1 => Ok(Self::OpaqueWhite),
            _ => Err(invalid_request(format!(
                "Invalid PDF tile background flag: {flag} (expected 0 or 1)"
            ))),
        }
    }
}

// Type 3 font dictionaries in the cache borrow the parsed PDF. Keep the
// owner pinned and drop the dependent first, including on replacement.
self_cell::self_cell! {
    struct CachedPdf {
        owner: Arc<Pdf>,
        #[not_covariant]
        dependent: RenderCache,
    }
}

/// Threads that can run at the same time. The browser build has one. Asked once:
/// Linux reads several files for the answer, which every tile would wait for.
fn cores() -> usize {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if cfg!(target_family = "wasm") {
        return 1;
    }
    *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1, std::num::NonZero::get))
}

/// The straight RGBA8 pixels of a page or a part of it.
///
/// The rows that a damaged picture still has are worth looking at. A file
/// must not get them as if they were the whole picture.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rendered {
    Complete(Vec<u8>),
    /// The page draws a picture whose data ends early, or lacks one that cannot
    /// be read. What is lost is blank.
    Partial(Vec<u8>),
}

impl Rendered {
    fn new(pixels: Vec<u8>, partial: bool) -> Self {
        if partial {
            Self::Partial(pixels)
        } else {
            Self::Complete(pixels)
        }
    }

    /// For everything that is stored, exported or analyzed.
    pub fn complete(self) -> Result<Vec<u8>, NativeError> {
        match self {
            Self::Complete(pixels) => Ok(pixels),
            Self::Partial(_) => Err(damaged("A picture on the page lacks a part of its data")),
        }
    }

    /// For a screen, which must also tell the reader that rows are missing.
    #[must_use]
    pub fn shown(self) -> (Vec<u8>, bool) {
        match self {
            Self::Complete(pixels) => (pixels, false),
            Self::Partial(pixels) => (pixels, true),
        }
    }
}

/// Reusable `vello_cpu` rasterizer scratch state shared across slices within
/// a `TileSession` so page transitions do not drop and reallocate tile buffers.
#[derive(Default)]
struct RenderScratch {
    ctx: Option<RenderContext>,
    resources: Resources,
}

/// Parsed, validated single-page PDF slice with retained rasterizer scratch state.
///
/// Renders page content only (`RenderContent::PAGE`; EVB flattens visible appearances into
/// page content before calling this crate) with zero external resource access.
pub struct SinglePageSlice {
    pdf: CachedPdf,
    drawing: Option<Arc<drawing::Drawing>>,
    /// The last view, while its tiles are requested.
    view: Option<view::ViewPicture>,
    cost: view::Cost,
    page_content_bytes: usize,
    cached_linear_transforms: Vec<[f64; 4]>,
    scratch: RenderScratch,
    reuse_context: bool,
    _large_page_turn: Option<MutexGuard<'static, ()>>,
}

impl fmt::Debug for SinglePageSlice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SinglePageSlice").finish_non_exhaustive()
    }
}

impl SinglePageSlice {
    /// Parse and validate an owned single-page PDF slice buffer.
    pub fn open(pdf_bytes: Vec<u8>) -> Result<Self, NativeError> {
        Self::open_pdf_data(PdfData::from(pdf_bytes))
    }

    /// Parse and validate a shared single-page PDF slice buffer without copying its bytes.
    pub(crate) fn open_pdf_data(pdf_data: PdfData) -> Result<Self, NativeError> {
        Self::open_data(pdf_data, ImageBudget::default())
    }

    /// Parse an owned slice with a caller-supplied image work and cache budget.
    /// The budget can also opt in to streaming large Flate images.
    pub fn open_with_image_budget(
        pdf_bytes: Vec<u8>,
        budget: ImageBudget,
    ) -> Result<Self, NativeError> {
        Self::open_data(PdfData::from(pdf_bytes), budget)
    }

    fn open_data(pdf_data: PdfData, budget: ImageBudget) -> Result<Self, NativeError> {
        let len = pdf_data.as_ref().len();
        if len == 0 {
            return Err(invalid_request("Single-page PDF slice must be non-empty"));
        }
        let limit = budget.slice_bytes();
        if len > limit {
            return Err(too_large(format!(
                "Single-page PDF slice ({len} bytes) exceeds the {limit}-byte ceiling"
            )));
        }

        let pdf = Pdf::new(pdf_data).map_err(|err| match err {
            LoadPdfError::Decryption(DecryptionError::PasswordProtected) => NativeError::new(
                NativeErrorCode::NeedsPassword,
                "Single-page PDF slice requires a password",
            ),
            LoadPdfError::Decryption(detail) => NativeError::new(
                NativeErrorCode::Encrypted,
                format!("Failed to decrypt single-page PDF slice: {detail}"),
            ),
            LoadPdfError::Invalid => NativeError::new(
                NativeErrorCode::CorruptXref,
                "Invalid or unreadable single-page PDF slice",
            ),
        })?;

        let page_count = pdf.pages().len();
        if page_count == 0 {
            return Err(NativeError::new(
                NativeErrorCode::NoPages,
                "PDF slice contains no pages",
            ));
        }
        if page_count != 1 {
            return Err(invalid_request(format!(
                "Expected a single-page PDF slice, found {page_count} pages"
            )));
        }

        let stop = budget.stop.clone();
        let resources = validate::validate_page_resources(&pdf.pages()[0], budget, len);
        // Whatever else went wrong may come from the work that was left out.
        if stop.happened() {
            return Err(bands::cancelled());
        }
        let resources = resources?;

        Ok(Self {
            // Avoid pinning cropped pixmaps or large decoded sources across tiles.
            reuse_context: resources.bands.is_empty()
                && resources.max_image_pixels <= 4 * u64::from(MAX_TILE_PIXELS),
            cost: view::Cost {
                shares: resources.bands.is_empty() && !resources.sets_transfer_functions,
                drawing: resources
                    .drawing
                    .as_ref()
                    .map_or(0, drawing::Drawing::retained_bytes),
                prepare: resources.prepared_bytes,
                instructions: resources.instruction_bytes,
            },
            page_content_bytes: if resources.drawing.is_some() {
                0
            } else {
                resources.page_content_bytes
            },
            drawing: resources.drawing.map(Arc::new),
            view: None,
            pdf: CachedPdf::new(Arc::new(pdf), |_| {
                RenderCache::new(resources.sets_transfer_functions, resources.bands)
            }),
            cached_linear_transforms: Vec::with_capacity(MAX_CACHED_LINEAR_TRANSFORMS),
            scratch: RenderScratch::default(),
            _large_page_turn: resources.large_page_turn,
        })
    }

    /// Rebind a cached page to the next request's cancellation check. A changed
    /// allowance requires reopening the page and validating it under the new limit.
    #[must_use]
    pub fn reuse_with_image_budget(&mut self, budget: &ImageBudget) -> bool {
        self.pdf.with_dependent_mut(|_, cache| {
            let reused =
                std::rc::Rc::get_mut(&mut cache.bands).is_some_and(|bands| bands.reuse(budget));
            if reused {
                cache.image_cache.borrow_mut().begin_request(&budget.stop);
            }
            reused
        })
    }

    /// Rasterize one straight RGBA8 tile (`width * height * 4` bytes) from this slice.
    pub fn render_tile(
        &mut self,
        width: u32,
        height: u32,
        options: impl Into<TileOptions>,
        pdf_to_target: [f64; 6],
    ) -> Result<Rendered, NativeError> {
        let mut scratch = std::mem::take(&mut self.scratch);
        let result = self.render_tile_with_scratch(
            &mut scratch,
            width,
            height,
            options.into(),
            pdf_to_target,
        );
        if self.reuse_context {
            self.scratch = scratch;
        } else {
            self.scratch.resources = scratch.resources;
        }
        result
    }

    /// Whether a picture that a job drew since it opened the page may lack
    /// detail. All its rows are there, so the pixels are complete, but its
    /// JPEG ends without scans that add detail. An encoder can do that on
    /// purpose, or the file was cut there. Only the job can tell its user.
    /// A job can also have asked for [`ImageBudget::with_smaller_jpx`].
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn may_lack_detail(&self) -> bool {
        self.pdf
            .with_dependent(|_, cache| cache.bands.budget.has_less_detail())
    }

    /// Whether a page drawn since it was opened has text that is not in the
    /// pixels, because no font has its shapes. Known once one tile is drawn.
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn lacks_text(&self) -> bool {
        self.pdf.with_dependent(|_, cache| {
            (cache.bands.lost_text).load(std::sync::atomic::Ordering::Relaxed)
        })
    }

    fn render_tile_with_scratch(
        &mut self,
        scratch: &mut RenderScratch,
        width: u32,
        height: u32,
        options: TileOptions,
        pdf_to_target: [f64; 6],
    ) -> Result<Rendered, NativeError> {
        self.pdf
            .with_dependent(|_, cache| cache.bands.budget.check())?;
        let drew_partial =
            |page: &Self| (page.pdf).with_dependent(|_, cache| cache.bands.take_drew_partial());
        drew_partial(self);
        let pixels = self.render_pixels(scratch, width, height, options, pdf_to_target)?;
        Ok(Rendered::new(pixels, drew_partial(self)))
    }

    fn render_pixels(
        &mut self,
        scratch: &mut RenderScratch,
        width: u32,
        height: u32,
        options: TileOptions,
        pdf_to_target: [f64; 6],
    ) -> Result<Vec<u8>, NativeError> {
        let blends = |page: &Self| page.pdf.with_dependent(|_, cache| cache.blends.get());
        let blended = blends(self);
        let mut pixels = self.render_at_once(scratch, width, height, options, pdf_to_target)?;
        if pixels.is_none() && !blended && blends(self) {
            // The first blend came after an early part was painted. Now that it
            // is known, the scenes stay whole, and the tile may well fit.
            pixels = self.render_at_once(scratch, width, height, options, pdf_to_target)?;
        }
        match pixels {
            Some(pixels) => Ok(pixels),
            None => self.render_halves(scratch, width, height, options, pdf_to_target),
        }
    }

    /// Draws a tile on which a compiled drawing puts too much at once.
    fn render_halves(
        &mut self,
        scratch: &mut RenderScratch,
        width: u32,
        height: u32,
        options: TileOptions,
        pdf_to_target: [f64; 6],
    ) -> Result<Vec<u8>, NativeError> {
        if width.max(height) <= MIN_SPLIT_TILE {
            return Err(too_large("Drawing exceeds the tile replay budget"));
        }
        let mut matrix = pdf_to_target;
        if width <= height {
            let top = height / 2;
            let mut pixels = self.render_pixels(scratch, width, top, options, matrix)?;
            matrix[5] -= f64::from(top);
            pixels.extend(self.render_pixels(scratch, width, height - top, options, matrix)?);
            return Ok(pixels);
        }
        let left = width / 2;
        let first = self.render_pixels(scratch, left, height, options, matrix)?;
        matrix[4] -= f64::from(left);
        let second = self.render_pixels(scratch, width - left, height, options, matrix)?;
        let mut pixels = Vec::with_capacity(first.len() + second.len());
        for (first, second) in first
            .chunks_exact(left as usize * 4)
            .zip(second.chunks_exact((width - left) as usize * 4))
        {
            pixels.extend_from_slice(first);
            pixels.extend_from_slice(second);
        }
        Ok(pixels)
    }

    /// None if a compiled drawing puts more on the tile than one replay may.
    fn render_at_once(
        &mut self,
        scratch: &mut RenderScratch,
        width: u32,
        height: u32,
        options: TileOptions,
        pdf_to_target: [f64; 6],
    ) -> Result<Option<Vec<u8>>, NativeError> {
        let TileOptions {
            background,
            exact_placement,
            fitted_text,
        } = options;
        let (w, h) = validate::validate_dimensions(width, height)?;
        let transform = validate::validate_matrix(pdf_to_target)?;

        let [a, b, c, d, _, _] = pdf_to_target;
        let linear_key = [a, b, c, d];
        if !self.cached_linear_transforms.contains(&linear_key) {
            if self.cached_linear_transforms.len() >= MAX_CACHED_LINEAR_TRANSFORMS {
                self.pdf
                    .with_dependent_mut(|_, cache| cache.clear_scale_caches());
                self.cached_linear_transforms.clear();
            }
            self.cached_linear_transforms.push(linear_key);
        }

        let (warning_sink, stop, cores) = self.pdf.with_dependent(|_, cache| {
            let budget = &cache.bands.budget;
            (
                cache.bands.warning_sink(),
                budget.stop.clone(),
                budget.picture_cores(),
            )
        });
        let interp_settings = InterpreterSettings {
            render_content: RenderContent::PAGE,
            warning_sink,
            #[cfg(not(target_family = "wasm"))]
            system_fonts: SYSTEM_FONTS.get().cloned(),
            stop,
            cores,
            ..InterpreterSettings::default()
        };
        let render_settings = HayroRenderSettings {
            force_image_interpolation: false,
            aliasing_threshold: None,
            exact_placement,
            fitted_text,
            glyph_caching: false,
        };

        let output = self
            .pdf
            .with_dependent(|pdf, cache| {
                cache.bands.begin_tile();
                let output = render_tile_into(
                    &pdf.pages()[0],
                    cache,
                    &interp_settings,
                    &render_settings,
                    &mut scratch.ctx,
                    w,
                    h,
                    background,
                    transform,
                    self.drawing.as_deref(),
                );
                cache.bands.finish_tile().map(|()| output)
            })
            .inspect_err(|_| scratch.ctx = None)?;
        let pixels = match output {
            TileRenderOutput::Direct(rgba) => rgba,
            TileRenderOutput::Vello {
                complete,
                bands,
                mut painted,
            } => {
                if !complete {
                    scratch.ctx = None;
                    return Ok(None);
                }
                let ctx = scratch
                    .ctx
                    .as_mut()
                    .expect("vello context initialized for vello output");
                // Free the large buffers of a tile that took several scenes.
                let keep = self.reuse_context && painted.is_none();
                let stop = (self.pdf).with_dependent(|_, cache| cache.bands.budget.stop.clone());
                let resources = &mut scratch.resources;
                let pixmap = paint(ctx, &mut painted, background, resources, bands, &stop);

                if stop.wanted() {
                    scratch.ctx = None;
                    return Err(bands::cancelled());
                }

                // A retained rasterizer can pin a large decoded image across tiles.
                // Keep the parsed page and font caches in either case.
                if !keep {
                    scratch.ctx = None;
                }
                if let Err(error) = self
                    .pdf
                    .with_dependent(|_, cache| cache.bands.budget.check())
                {
                    scratch.ctx = None;
                    return Err(error);
                }

                let alpha_type = match background {
                    TileBackground::Transparent => ImageAlphaType::Alpha,
                    TileBackground::OpaqueWhite => ImageAlphaType::AlphaPremultiplied,
                };
                std::mem::replace(pixmap, Pixmap::new(1, 1)).take_rgba8(alpha_type)
            }
        };

        Ok(Some(pixels))
    }

    /// Bytes this page keeps between tiles: its PDF, instructions or compiled
    /// drawing, and decoded pictures. The rasterizer's scratch state is not included.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        let pictures = self
            .pdf
            .with_dependent(|_, cache| cache.image_cache.borrow().retained_bytes());
        self.pdf.borrow_owner().data().as_ref().len()
            + self.page_content_bytes
            + self
                .drawing
                .as_ref()
                .map_or(0, |drawing| drawing.retained_bytes())
            + self.view.as_ref().map_or(0, view::ViewPicture::bytes)
            + pictures
    }

    /// While `hold` is true, the last picture too large for the cache budget
    /// stays decoded between tiles, so a run of tiles decodes it once. The
    /// caller ends the run with `false`, which frees the picture.
    pub fn hold_oversized_picture(&self, hold: bool) {
        self.pdf.with_dependent(|_, cache| {
            cache.image_cache.borrow_mut().hold_oversized(hold);
        });
    }

    /// Names the tiles that will follow the next one, from its corner. If the next one
    /// has to decode rows of a picture, it decodes those of all of them, but draws only
    /// itself. Its pixels are the same.
    pub fn expect_tiles(&self, coming: Option<ViewRect>) {
        self.pdf.with_dependent(|_, cache| {
            cache.image_cache.borrow_mut().expect(coming);
        });
    }

    #[cfg(test)]
    pub(crate) fn pdf_data_ptr(&self) -> *const u8 {
        self.pdf.borrow_owner().data().as_ref().as_ptr()
    }

    #[cfg(test)]
    pub(crate) fn cached_linear_transform_count(&self) -> usize {
        self.cached_linear_transforms.len()
    }

    /// Shrink the image budget so tests reach the tile-region path with small images.
    #[cfg(test)]
    pub(crate) fn set_image_budget(&mut self, max_bytes: usize) {
        self.pdf
            .with_dependent(|_, cache| cache.image_cache.borrow_mut().set_budget(max_bytes));
    }

    /// Retained image bytes and the number of decoded and drawn entries.
    #[cfg(test)]
    pub(crate) fn image_cache_stats(&self) -> (usize, usize, usize) {
        self.pdf.with_dependent(|_, cache| {
            let images = cache.image_cache.borrow();
            let (decoded, drawn) = images.entry_counts();
            (images.retained_bytes(), decoded, drawn)
        })
    }
}

/// Stateful single-page tile rasterizer session speaking the `EVPT` v1 binary protocol.
#[derive(Default)]
pub struct TileSession {
    slice: Option<SinglePageSlice>,
    scratch: Option<RenderScratch>,
    drew_partial: bool,
}

impl TileSession {
    /// Create an empty session with no open slice.
    pub const fn new() -> Self {
        Self {
            slice: None,
            scratch: None,
            drew_partial: false,
        }
    }

    /// Drop any open slice and its retained rasterizer buffers.
    pub fn close(&mut self) {
        self.slice = None;
        self.scratch = None;
    }

    /// Whether the last request drew a picture whose data ends early. Its last
    /// rows are blank in the tile, see [`Rendered::Partial`].
    pub const fn drew_partial(&self) -> bool {
        self.drew_partial
    }

    /// Whether a single-page slice is currently open.
    pub fn is_open(&self) -> bool {
        self.slice.is_some()
    }

    /// Clear any previously open slice and open a new one from shared PDF bytes.
    #[cfg(any(test, all(target_family = "wasm", target_os = "unknown")))]
    pub(crate) fn open_pdf_data(&mut self, pdf_data: PdfData) -> Result<(), NativeError> {
        self.slice = None;
        self.slice = Some(SinglePageSlice::open_pdf_data(pdf_data)?);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn open_pdf_data_ptr(&self) -> Option<*const u8> {
        self.slice.as_ref().map(SinglePageSlice::pdf_data_ptr)
    }

    /// Dispatch one `EVPT` v1 binary request frame.
    pub fn handle_request(&mut self, request: &[u8]) -> Result<Vec<u8>, NativeError> {
        let operation = request_operation(request)?;
        self.handle_operation(operation, request)
    }

    fn handle_operation(&mut self, operation: u32, request: &[u8]) -> Result<Vec<u8>, NativeError> {
        self.drew_partial = false;
        match operation {
            OP_OPEN => {
                // Always clear any previously open slice before validating/opening the new one.
                self.slice = None;
                let pdf_bytes = &request[REQUEST_HEADER_BYTES..];
                if pdf_bytes.is_empty() {
                    return Err(invalid_request("Single-page PDF slice must be non-empty"));
                }
                if pdf_bytes.len() > MAX_PDF_BYTES {
                    return Err(too_large(format!(
                        "Single-page PDF slice ({} bytes) exceeds the {MAX_PDF_BYTES}-byte ceiling",
                        pdf_bytes.len()
                    )));
                }
                let mut owned = Vec::new();
                owned.try_reserve_exact(pdf_bytes.len()).map_err(|_| {
                    too_large("Unable to allocate buffer for single-page PDF slice")
                })?;
                owned.extend_from_slice(pdf_bytes);
                self.slice = Some(SinglePageSlice::open(owned)?);
                Ok(Vec::new())
            }
            OP_RENDER => {
                if request.len() != RENDER_REQUEST_BYTES {
                    return Err(invalid_request(format!(
                        "PDF tile render request must be exactly {RENDER_REQUEST_BYTES} bytes, got {}",
                        request.len()
                    )));
                }
                let Some(slice) = self.slice.as_mut() else {
                    return Err(invalid_request("No single-page PDF slice is open"));
                };
                let width = read_u32_le(request, 12);
                let height = read_u32_le(request, 16);
                let background = TileBackground::from_flag(read_u32_le(request, 20))?;
                let matrix = [
                    read_f64_le(request, 24),
                    read_f64_le(request, 32),
                    read_f64_le(request, 40),
                    read_f64_le(request, 48),
                    read_f64_le(request, 56),
                    read_f64_le(request, 64),
                ];
                let scratch = self.scratch.get_or_insert_with(RenderScratch::default);
                let tile = slice.render_tile_with_scratch(
                    scratch,
                    width,
                    height,
                    background.into(),
                    matrix,
                )?;
                let (pixels, partial) = tile.shown();
                self.drew_partial = partial;
                Ok(pixels)
            }
            OP_CLOSE => {
                if request.len() != REQUEST_HEADER_BYTES {
                    return Err(invalid_request(format!(
                        "PDF tile close request must be exactly {REQUEST_HEADER_BYTES} bytes, got {}",
                        request.len()
                    )));
                }
                self.close();
                Ok(Vec::new())
            }
            _ => Err(invalid_request(format!(
                "Unsupported PDF tile operation: {operation}"
            ))),
        }
    }
}

fn request_operation(request: &[u8]) -> Result<u32, NativeError> {
    if request.len() < REQUEST_HEADER_BYTES {
        return Err(invalid_request("Truncated PDF tile request header"));
    }
    if &request[0..4] != REQUEST_MAGIC {
        return Err(invalid_request("Invalid PDF tile request magic"));
    }
    let version = read_u32_le(request, 4);
    if version != REQUEST_VERSION {
        return Err(invalid_request(format!(
            "Unsupported PDF tile request version: {version}"
        )));
    }
    Ok(read_u32_le(request, 8))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_f64_le(bytes: &[u8], offset: usize) -> f64 {
    f64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

pub(crate) fn acquire_context(
    slot: &mut Option<RenderContext>,
    width: u16,
    height: u16,
) -> &mut RenderContext {
    let new_pixels = usize::from(width) * usize::from(height);
    let should_replace = match slot {
        None => true,
        Some(ctx) => {
            let prev_pixels = usize::from(ctx.width()) * usize::from(ctx.height());
            prev_pixels > new_pixels.saturating_mul(4)
        }
    };

    if should_replace {
        *slot = Some(RenderContext::new_with(
            width,
            height,
            VelloRenderSettings {
                num_threads: 0,
                ..VelloRenderSettings::default()
            },
        ));
    } else if let Some(ctx) = slot.as_mut() {
        if ctx.width() == width && ctx.height() == height {
            ctx.reset();
        } else {
            ctx.reset_and_resize(width, height);
        }
    }

    slot.as_mut().expect("context initialized")
}

/// Paints the scene in `ctx` over what the tile already has, or over the
/// background.
fn paint<'a>(
    ctx: &mut RenderContext,
    painted: &'a mut Option<Pixmap>,
    background: TileBackground,
    resources: &mut Resources,
    bands: u16,
    stop: &Stop,
) -> &'a mut Pixmap {
    let target_init = match (&painted, background) {
        (Some(_), _) => TargetInit::SrcOver,
        (None, TileBackground::Transparent) => TargetInit::Clear(TRANSPARENT),
        (None, TileBackground::OpaqueWhite) => TargetInit::Clear(WHITE),
    };
    let pixmap = painted.get_or_insert_with(|| Pixmap::new(ctx.width(), ctx.height()));
    paint_bands(ctx, pixmap, target_init, resources, bands, stop);
    pixmap
}

/// Paints the scene in `ctx` over a picture of the same size. In several bands
/// it can be stopped between them. Each goes through all of the scene again,
/// but that is quick.
fn paint_bands(
    ctx: &mut RenderContext,
    pixmap: &mut Pixmap,
    target_init: TargetInit,
    resources: &mut Resources,
    bands: u16,
    stop: &Stop,
) {
    // The rasterizer works on rows of 4x4 cells.
    const CELL: u16 = 4;
    let settings = RasterizerSettings {
        target_init,
        ..RasterizerSettings::default()
    };
    let (width, height) = (ctx.width(), ctx.height());
    let rows = height.div_ceil(bands).next_multiple_of(CELL);
    ctx.flush();
    if rows >= height || !stop.is_possible() {
        if !stop.wanted() {
            ctx.render_with(pixmap, resources, settings);
        }
        return;
    }
    if let TargetInit::Clear(color) = target_init {
        pixmap.set_may_have_transparency(color.components[3] != 1.0);
    }
    let row_bytes = usize::from(width) * 4;
    let bands = pixmap.data_as_u8_slice_mut();
    for (index, band) in bands.chunks_mut(usize::from(rows) * row_bytes).enumerate() {
        if stop.wanted() {
            return;
        }
        let height = (band.len() / row_bytes) as u16;
        let target = PixmapMut::new(width, height, band).expect("the band has whole rows");
        let offset = (0, -(index as i32) * i32::from(rows));
        ctx.render_with(target, resources, RasterizerSettings { offset, ..settings });
    }
}

#[cfg(test)]
mod image_cache_tests;

#[cfg(test)]
mod layer_spans_tests;

#[cfg(test)]
mod cache_tests {
    use super::*;

    fn build_type3_and_text_pdf() -> Vec<u8> {
        // Type 3 font with one CharProc (/a drawing a filled box) + Helvetica text.
        let char_proc = b"600 0 0 0 600 600 d1 50 50 500 500 re f";
        let content =
            b"0 0 0 rg BT /F3 24 Tf 10 40 Td (aaa) Tj /F1 14 Tf 10 10 Td (Hello Cache!) Tj ET";
        let obj1 = format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            content.len(),
            std::str::from_utf8(content).unwrap()
        );
        let obj2 = format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            char_proc.len(),
            std::str::from_utf8(char_proc).unwrap()
        );
        let obj3 = "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 600 600] /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /a 2 0 R >> /Encoding << /Type /Encoding /Differences [97 /a] >> /FirstChar 97 /LastChar 97 /Widths [600] >>";
        let obj4 = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
        let obj5 = "<< /Type /Page /Parent 6 0 R /MediaBox [0 0 120 80] /Resources << /Font << /F3 3 0 R /F1 4 0 R >> >> /Contents 1 0 R >>";
        let obj6 = "<< /Type /Pages /Kids [5 0 R] /Count 1 >>";
        let obj7 = "<< /Type /Catalog /Pages 6 0 R >>";
        let objects = [obj1.as_str(), obj2.as_str(), obj3, obj4, obj5, obj6, obj7];

        let mut out = b"%PDF-1.7\n".to_vec();
        let mut offsets = vec![0usize];
        for (idx, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", idx + 1).as_bytes());
        }
        let xref = out.len();
        out.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes(),
        );
        for off in &offsets[1..] {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 7 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                offsets.len()
            )
            .as_bytes(),
        );
        out
    }

    #[test]
    fn render_cache_reuses_across_translated_tiles_handles_type3_and_bounds_scale_sweeps() {
        let pdf = build_type3_and_text_pdf();
        let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();

        // Repeated translated tiles share one linear transform key and match fresh slices bit-for-bit.
        for step in 0..12u32 {
            let matrix = [1.5, 0.0, 0.0, -1.5, -f64::from(step * 8), 120.0];
            let reused = slice
                .render_tile(64, 64, TileBackground::OpaqueWhite, matrix)
                .unwrap();
            let mut fresh = SinglePageSlice::open(pdf.clone()).unwrap();
            let expected = fresh
                .render_tile(64, 64, TileBackground::OpaqueWhite, matrix)
                .unwrap();
            assert_eq!(reused, expected, "translated tile {step} diverged");
            assert_eq!(slice.cached_linear_transform_count(), 1);
        }

        // Moving the SinglePageSlice after populating Type3 font cache entries stays sound.
        let moved_slice = Box::new(slice);
        let mut slice = *moved_slice;

        // Multi-scale zoom sweep resets the cache once MAX_CACHED_LINEAR_TRANSFORMS is exceeded.
        for i in 0..(MAX_CACHED_LINEAR_TRANSFORMS * 3) {
            let scale = 1.0 + (i as f64) * 0.25;
            let matrix = [scale, 0.0, 0.0, -scale, 0.0, 80.0 * scale];
            let reused = slice
                .render_tile(64, 64, TileBackground::Transparent, matrix)
                .unwrap();
            let mut fresh = SinglePageSlice::open(pdf.clone()).unwrap();
            let expected = fresh
                .render_tile(64, 64, TileBackground::Transparent, matrix)
                .unwrap();
            assert_eq!(reused, expected, "scale sweep step {i} diverged");
            assert!(
                slice.cached_linear_transform_count() <= MAX_CACHED_LINEAR_TRANSFORMS,
                "cache linear key count {} exceeded cap {MAX_CACHED_LINEAR_TRANSFORMS}",
                slice.cached_linear_transform_count()
            );
        }
    }
}
