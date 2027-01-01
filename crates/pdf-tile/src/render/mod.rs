//! Page renderer derived from `hayro` 0.10.0 (<https://github.com/LaurenzV/hayro>,
//! Apache-2.0 OR MIT, Copyright (c) The Hayro Authors).
//!
//! The modules in this directory are hayro's renderer, copied so the tile
//! renderer can own image decoding across tiles. Every change from upstream is
//! marked `EVB:`; everything else stays line-for-line comparable with hayro
//! 0.10.0 so upstream fixes can be carried over.

use fearless_simd::Level;
use glyph_cache::GlyphCache;
use hayro_interpret::font::{GlyphRun, HintingCache};
use hayro_interpret::hayro_syntax::page::Page;
use hayro_interpret::util::RectExt;
use hayro_interpret::Device;
use hayro_interpret::FillRule;
use hayro_interpret::InterpreterCache;
use hayro_interpret::InterpreterSettings;
use hayro_interpret::{interpret_page, ClipPath};
use hayro_interpret::{BlendMode, Context, DrawMode, DrawProps, ImageDrawProps, SoftMask};
use image_cache::ImageCache;
use kurbo::{Affine, BezPath, Rect};
use pic_scale::Scaler;
use rustc_hash::FxHashMap;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

use vello_cpu::color::palette::css::TRANSPARENT;
use vello_cpu::peniko::{Compose, Fill, Mix};
use vello_cpu::{peniko, Mask, Pixmap, RenderContext, Resources, TargetInit};

pub(crate) mod ccitt_fast;
mod clip;
mod direct;
mod glyph;
mod glyph_cache;
mod image;
pub(crate) mod image_cache;
mod jbig2_fast;
mod load;
mod mask;
mod paint;
mod path;
mod resample;
mod tiling;

pub(crate) use direct::{render_tile_into, TileRenderOutput};
#[cfg(test)]
pub(crate) use image::{
    force_disable_work_bounds_alpha, force_unbounded_alpha, take_alpha_layer_cost,
};

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LayerDiagnostics {
    pub(crate) unbounded_alpha_fractional_clip: u64,
    pub(crate) unbounded_alpha_soft_mask: u64,
    pub(crate) unbounded_alpha_blend: u64,
    pub(crate) unbounded_alpha_other: u64,
    pub(crate) bounded_alpha_integral_clip: u64,
    pub(crate) bounded_alpha_work_limit: u64,
    pub(crate) transparency_groups: u64,
    pub(crate) soft_mask_renders: u64,
    pub(crate) soft_mask_pixels: u64,
    pub(crate) known_integral_clip_walks: u64,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum AlphaFallbackReason {
    #[default]
    Other,
    FractionalClip,
    SoftMask,
    BlendMode,
}

#[cfg(test)]
thread_local! {
    static LAYER_DIAGNOSTICS: Cell<LayerDiagnostics> = const {
        Cell::new(LayerDiagnostics {
            unbounded_alpha_fractional_clip: 0,
            unbounded_alpha_soft_mask: 0,
            unbounded_alpha_blend: 0,
            unbounded_alpha_other: 0,
            bounded_alpha_integral_clip: 0,
            bounded_alpha_work_limit: 0,
            transparency_groups: 0,
            soft_mask_renders: 0,
            soft_mask_pixels: 0,
            known_integral_clip_walks: 0,
        })
    };
}

#[cfg(test)]
pub(crate) fn take_layer_diagnostics() -> LayerDiagnostics {
    LAYER_DIAGNOSTICS.with(|d| d.replace(LayerDiagnostics::default()))
}

#[cfg(test)]
pub(super) fn record_layer_diagnostic(f: impl FnOnce(&mut LayerDiagnostics)) {
    LAYER_DIAGNOSTICS.with(|d| {
        let mut value = d.get();
        f(&mut value);
        d.set(value);
    });
}

type OutlineCache = FxHashMap<(u128, u32), glyph::OutlineCacheEntry>;

pub(crate) struct GlobalState {
    bands: Rc<crate::bands::Bands>,
    // EVB: what the open scene holds until it is painted.
    load: load::Load,
    level: Level,
    outline_cache: Rc<RefCell<OutlineCache>>,
    glyph_cache: Rc<RefCell<GlyphCache>>,
    // EVB: decoded and drawn images shared by every render of the slice.
    image_cache: Rc<RefCell<ImageCache>>,
    // EVB: bounded 1D Hermite weight table cache shared across pan tiles.
    hermite_cache: Rc<RefCell<resample::HermiteWeightsCache>>,
    hinting_cache: HintingCache,
    scaler: Scaler,
    force_image_interpolation: bool,
    aliasing_threshold: Option<u8>,
    exact_placement: bool,
    fitted_text: bool,
    glyph_caching: bool,
}

impl GlobalState {
    fn image_phase(&self, transform: Affine) -> Option<(f64, f64)> {
        let [a, b, c, d, x, y] = transform.as_coeffs();
        // Whole-tile translations must give the filter and both caches the same phase.
        let phase = |v: f64| ((v - resample::Axis::edge(v)) * 65536.).round_ties_even() / 65536.;
        (self.exact_placement && a > 0. && d > 0. && b == 0. && c == 0.)
            .then(|| (phase(x), phase(y)))
    }

    /// Threads that may work on one picture.
    fn cores(&self) -> usize {
        self.bands.budget.picture_cores()
    }

    pub(crate) fn new(cache: &RenderCache<'_>, settings: &RenderSettings) -> Self {
        Self {
            level: Level::new(),
            bands: cache.bands.clone(),
            load: load::Load::default(),
            outline_cache: cache.outline_cache.clone(),
            glyph_cache: cache.glyph_cache.clone(),
            image_cache: cache.image_cache.clone(),
            hermite_cache: cache.hermite_cache.clone(),
            hinting_cache: cache.hinting_cache.clone(),
            scaler: Scaler::new(image::RESAMPLING_FUNCTION),
            force_image_interpolation: settings.force_image_interpolation,
            aliasing_threshold: settings.aliasing_threshold,
            exact_placement: settings.exact_placement,
            fitted_text: settings.fitted_text,
            glyph_caching: settings.glyph_caching,
        }
    }
}

pub(crate) struct Renderer<'a> {
    global: &'a GlobalState,
    pub(crate) ctx: &'a mut RenderContext,
    pub(crate) inside_pattern: bool,
    pub(crate) soft_mask_cache: FxHashMap<u128, Mask>,
    pub(crate) in_type3_glyph: bool,
    // Only the top-level tile device knows all clips already pushed on ctx.
    pub(super) bounded_alpha_clip: Option<Rect>,
    pub(super) allow_work_bounded_alpha: bool,
    #[cfg(test)]
    pub(super) alpha_fallback_reason: AlphaFallbackReason,
}

impl<'r> Renderer<'r> {
    pub(crate) fn new(ctx: &'r mut RenderContext, global: &'r GlobalState) -> Self {
        Self {
            global,
            ctx,
            inside_pattern: false,
            soft_mask_cache: FxHashMap::default(),
            in_type3_glyph: false,
            bounded_alpha_clip: None,
            allow_work_bounded_alpha: true,
            #[cfg(test)]
            alpha_fallback_reason: AlphaFallbackReason::Other,
        }
    }

    /// EVB: whether nobody wants the tile any more, so its pixels do not matter.
    fn stopped(&self) -> bool {
        self.global.bands.budget.stop.wanted()
    }

    /// EVB: paints this whole scene, which belongs to another one.
    fn paint_child(&mut self, pixmap: &mut Pixmap) {
        crate::paint_bands(
            self.ctx,
            pixmap,
            TargetInit::Clear(TRANSPARENT),
            &mut Resources::default(),
            self.global.load.bands(),
            &self.global.bands.budget.stop,
        );
    }

    fn misses_target(&self, bbox: Rect) -> bool {
        let target = Rect::new(0.0, 0.0, self.ctx.width() as f64, self.ctx.height() as f64);
        !bbox.overlaps(target)
    }

    fn child_context(&self, width: u16, height: u16) -> RenderContext {
        let mut ctx =
            RenderContext::new_with(width, height, derive_settings(self.ctx.render_settings()));
        ctx.set_aliasing_threshold(self.global.aliasing_threshold);
        ctx
    }

    fn apply_draw_props(&mut self, props: &DrawProps<'_>) {
        self.ctx.set_transform(props.transform);
        self.apply_soft_mask(props.soft_mask.as_ref());
        self.ctx
            .set_blend_mode(convert_blend_mode(props.blend_mode));
    }

    fn apply_image_props(&mut self, props: &ImageDrawProps<'_>) {
        self.ctx.set_transform(props.transform);
        self.apply_soft_mask(props.soft_mask.as_ref());
        self.ctx
            .set_blend_mode(convert_blend_mode(props.blend_mode));
    }
}

impl<'a, 'r> Device<'a> for Renderer<'r> {
    fn draw_image(&mut self, image: hayro_interpret::Image<'a, '_>, props: ImageDrawProps<'a>) {
        if self.global.bands.budget.stop.wanted() {
            return;
        }
        self.global.bands.note_draw(&image);
        if self.global.bands.budget.stop.wanted() {
            return;
        }
        Self::draw_pdf_image(self, image, props);
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        Self::push_clip_path(self, clip_path);
    }

    fn push_clip_rect(&mut self, rect: &Rect) {
        Self::push_clip_rect(self, rect);
    }

    fn push_transparency_group(
        &mut self,
        opacity: f32,
        mask: Option<SoftMask<'a>>,
        blend_mode: BlendMode,
        _: bool,
        _: bool,
    ) {
        Self::push_transparency_group(self, opacity, mask, blend_mode);
    }

    fn pop_clip(&mut self) {
        Self::pop_clip(self);
    }

    fn pop_transparency_group(&mut self) {
        Self::pop_transparency_group(self);
    }

    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, draw_mode: &DrawMode) {
        Self::draw_path(self, path, props, draw_mode);
    }

    fn draw_rect(&mut self, rect: &Rect, props: DrawProps<'a>, draw_mode: &DrawMode) {
        Self::draw_rect(self, rect, props, draw_mode);
    }

    fn draw_glyph_run(
        &mut self,
        glyph_run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        draw_mode: &DrawMode,
    ) {
        Self::draw_glyph_run(self, glyph_run, props, draw_mode);
    }

    fn needs_invisible_text(&self) -> bool {
        false
    }
}

/// A cache shared across renders of pages from the same PDF.
pub(crate) struct RenderCache<'a> {
    pub(crate) bands: Rc<crate::bands::Bands>,
    pub(crate) interpreter_cache: InterpreterCache<'a>,
    pub(crate) outline_cache: Rc<RefCell<OutlineCache>>,
    pub(crate) glyph_cache: Rc<RefCell<GlyphCache>>,
    pub(crate) hinting_cache: HintingCache,
    pub(crate) image_cache: Rc<RefCell<ImageCache>>,
    pub(crate) hermite_cache: Rc<RefCell<resample::HermiteWeightsCache>>,
    /// EVB: lazily detected full-crop-box opaque cover image (skipping occluded
    /// prior OCR text and content-stream parsing on every tile).
    pub(crate) cover_image: RefCell<Option<Option<direct::CoverImage>>>,
    /// EVB: the page blends with what is below it, so its scenes must stay whole.
    pub(crate) blends: Cell<bool>,
}

impl<'a> RenderCache<'a> {
    /// Create a new render cache.
    // EVB: whether the page sets transfer functions decides if images may be cached.
    pub(crate) fn new(page_sets_transfer_functions: bool, bands: crate::bands::Bands) -> Self {
        let image_cache = ImageCache::new(page_sets_transfer_functions, &bands.budget);
        Self {
            bands: Rc::new(bands),
            interpreter_cache: InterpreterCache::new(),
            outline_cache: Rc::new(RefCell::new(FxHashMap::default())),
            glyph_cache: Rc::new(RefCell::new(GlyphCache::default())),
            hinting_cache: HintingCache::new(),
            image_cache: Rc::new(RefCell::new(image_cache)),
            hermite_cache: Rc::new(RefCell::new(resample::HermiteWeightsCache::default())),
            cover_image: RefCell::new(None),
            blends: Cell::new(false),
        }
    }

    /// EVB: drop the caches keyed by text size (glyph outlines, rasterized
    /// glyphs, hinting instances), which have no eviction of their own, and keep
    /// the parsed fonts and objects and the image cache, which has its own
    /// byte budget.
    pub(crate) fn clear_scale_caches(&mut self) {
        self.outline_cache.borrow_mut().clear();
        self.glyph_cache.borrow_mut().clear();
        self.hermite_cache.borrow_mut().clear();
        self.hinting_cache = HintingCache::new();
    }
}

/// Settings for rendering a page.
#[derive(Clone, Copy)]
pub(crate) struct RenderSettings {
    /// Whether all images should forcibly be rendered with bilinear interpolation.
    pub force_image_interpolation: bool,
    /// Coverage threshold above which pixels are painted, or `None` for anti-aliasing.
    pub aliasing_threshold: Option<u8>,
    /// Keep reduced scans at their exact display positions.
    pub exact_placement: bool,
    /// Fit glyphs and baselines to the pixel grid.
    pub fitted_text: bool,
    /// Whether rasterized glyphs should be cached and reused.
    pub glyph_caching: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            force_image_interpolation: false,
            aliasing_threshold: None,
            exact_placement: false,
            fitted_text: true,
            glyph_caching: true,
        }
    }
}

/// Render a page into the given [`RenderContext`] with the given transform.
pub(crate) fn render_into<'a>(
    page: &'a Page<'a>,
    cache: &RenderCache<'a>,
    interpreter_settings: &InterpreterSettings,
    render_settings: &RenderSettings,
    ctx: &mut RenderContext,
    transform: Affine,
    // EVB: compact content and retained line runs for large drawings.
    drawing: Option<&crate::drawing::Drawing>,
) -> (bool, u16) {
    let target = Rect::new(0.0, 0.0, ctx.width() as f64, ctx.height() as f64);
    let mut state = Context::new(
        transform,
        target,
        &cache.interpreter_cache,
        page.xref(),
        interpreter_settings.clone(),
    );
    ctx.take_current_state();
    ctx.reset_mask();
    ctx.reset_filter_effect();
    ctx.set_aliasing_threshold(render_settings.aliasing_threshold);

    let global = GlobalState::new(cache, render_settings);
    let mut device = Renderer::new(ctx, &global);
    let crop_box = page.intersected_crop_box().to_kurbo();
    let [a, b, c, d, _, _] = transform.as_coeffs();
    let axis_aligned = (b == 0.0 && c == 0.0) || (a == 0.0 && d == 0.0);
    let mapped_crop_box = transform
        .transform_rect_bbox(crop_box)
        .inflate(1.0 / 256.0, 1.0 / 256.0);
    let clip_crop_box = !axis_aligned || !mapped_crop_box.contains_rect(target);

    if clip_crop_box {
        device.ctx.set_transform(transform);
        device.ctx.push_clip_rect(&crop_box);
    }

    // EVB: page.typed_operations() would inflate the original drawing in full.
    let complete = if let Some(drawing) = drawing {
        let mut replay = crate::drawing::Replay::new(
            drawing,
            transform,
            device.ctx.width(),
            device.ctx.height(),
            &interpreter_settings.stop,
        );
        hayro_interpret::interpret_with_continuation(
            hayro_interpret::hayro_syntax::content::TypedIter::new(&[]),
            page.resources(),
            &mut state,
            &mut device,
            &mut |device| {
                replay.next_program(|pixmap, transform| {
                    device.ctx.reset_mask();
                    device
                        .ctx
                        .set_blend_mode(convert_blend_mode(BlendMode::Normal));
                    device.ctx.set_paint_transform(Affine::IDENTITY);
                    device.draw_pixmap(
                        std::sync::Arc::new(pixmap),
                        peniko::ImageQuality::Low,
                        transform,
                    );
                })
            },
        );
        replay.complete()
    } else {
        interpret_page(page, &mut state, &mut device);
        true
    };

    if clip_crop_box {
        device.pop_clip();
    }
    (complete && !global.load.overflowed(), global.load.bands())
}

pub(crate) fn derive_settings(settings: &vello_cpu::RenderSettings) -> vello_cpu::RenderSettings {
    vello_cpu::RenderSettings {
        num_threads: 0,
        ..*settings
    }
}

fn convert_fill_rule(fill_rule: FillRule) -> Fill {
    match fill_rule {
        FillRule::NonZero => Fill::NonZero,
        FillRule::EvenOdd => Fill::EvenOdd,
    }
}

fn convert_blend_mode(blend_mode: BlendMode) -> peniko::BlendMode {
    let mix = match blend_mode {
        BlendMode::Normal => Mix::Normal,
        BlendMode::Multiply => Mix::Multiply,
        BlendMode::Screen => Mix::Screen,
        BlendMode::Overlay => Mix::Overlay,
        BlendMode::Darken => Mix::Darken,
        BlendMode::Lighten => Mix::Lighten,
        BlendMode::ColorDodge => Mix::ColorDodge,
        BlendMode::ColorBurn => Mix::ColorBurn,
        BlendMode::HardLight => Mix::HardLight,
        BlendMode::SoftLight => Mix::SoftLight,
        BlendMode::Difference => Mix::Difference,
        BlendMode::Exclusion => Mix::Exclusion,
        BlendMode::Hue => Mix::Hue,
        BlendMode::Saturation => Mix::Saturation,
        BlendMode::Color => Mix::Color,
        BlendMode::Luminosity => Mix::Luminosity,
    };

    peniko::BlendMode::new(mix, Compose::SrcOver)
}
