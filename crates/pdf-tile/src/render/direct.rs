//! EVB: direct single-image tile blitter that bypasses `vello_cpu` for opaque
//! axis-aligned raster scans (including scans with invisible OCR text).
//!
//! When a page tile draws at most one opaque axis-aligned nearest-neighbor
//! raster image covering the tile (or clipped only by the page's axis-aligned
//! crop box on an opaque white backdrop), this module avoids allocating or
//! running `vello_cpu::RenderContext` and its intermediate `Pixmap`, sampling
//! directly into the returned RGBA8 tile with `vello_cpu::PlainNNImagePainter`
//! bit-exact coordinate arithmetic. Any second draw, visible glyph, vector
//! path, clip, soft mask, or non-trivial transparency group lazily materializes
//! the deferred state into `vello_cpu` with zero visual change.

use std::rc::Rc;
use std::sync::Arc;

use fearless_simd::Level;
use hayro_interpret::font::GlyphRun;
use hayro_interpret::hayro_syntax::page::Page;
use hayro_interpret::util::{x_y_advances, RectExt};
use hayro_interpret::{
    interpret_page, BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, ImageData,
    ImageDrawProps, InterpreterSettings, SoftMask,
};
use kurbo::{Affine, BezPath, Point, Rect};
use rustc_hash::FxHashMap;
use vello_cpu::peniko::ImageQuality;
use vello_cpu::{Mask, PixelMetadata, Pixmap, RenderContext};

use super::image::{
    decode_raster_for_cache, div_255, expand_luma_row, expand_packed_to_luma, expand_rgb_row,
    plan_image_at, plan_packed_at, release_decoded_if_needed, resize_planes_with,
    visible_image_region_for, ImagePlan, ImagePlanes, Planes, RenderImageData,
};
use super::image_cache::{DecodedRaster, DrawnImage, DrawnKey};
use super::resample::resample_packed_bilevel_hermite_region;
use super::{convert_blend_mode, GlobalState, RenderCache, RenderSettings, Renderer};
use crate::TileBackground;

pub(crate) enum TileRenderOutput {
    /// Tile pixels produced directly without touching `vello_cpu`.
    Direct(Vec<u8>),
    /// Scene recorded into the acquired `vello_cpu::RenderContext`.
    Vello { complete: bool },
}

enum DirectSource {
    Pixmap(Arc<Pixmap>),
    Decoded(Rc<DecodedRaster>),
    OwnedLuma {
        data: Vec<u8>,
        width: u32,
        height: u32,
    },
    OwnedRgb {
        data: Vec<u8>,
        width: u32,
        height: u32,
    },
}

impl DirectSource {
    fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Pixmap(p) => (u32::from(p.width()), u32::from(p.height())),
            Self::Decoded(d) => match &**d {
                DecodedRaster::PackedGray(p) => (p.width, p.height),
                DecodedRaster::Standard { image, .. } => match image {
                    ImageData::Rgb(r) => (r.width, r.height),
                    ImageData::Luma(l) => (l.width, l.height),
                },
            },
            Self::OwnedLuma { width, height, .. } | Self::OwnedRgb { width, height, .. } => {
                (*width, *height)
            }
        }
    }

    /// Materialize into an `Arc<Pixmap>` if a subsequent draw forces `vello_cpu`.
    fn into_pixmap(self, level: Level) -> Arc<Pixmap> {
        match self {
            Self::Pixmap(p) => p,
            Self::Decoded(d) => {
                let (w, h, rgba) = match &*d {
                    DecodedRaster::PackedGray(p) => (
                        p.width,
                        p.height,
                        p.expand_rgba_region(0, 0, p.width, p.height, None),
                    ),
                    DecodedRaster::Standard { image, .. } => match image {
                        ImageData::Rgb(r) => (
                            r.width,
                            r.height,
                            ImagePlanes::Rgb(&r.data)
                                .expand(level, r.width, 0, 0, r.width, r.height),
                        ),
                        ImageData::Luma(l) => (
                            l.width,
                            l.height,
                            ImagePlanes::Luma(&l.data)
                                .expand(level, l.width, 0, 0, l.width, l.height),
                        ),
                    },
                };
                Arc::new(Pixmap::from_parts(
                    rgba,
                    w as u16,
                    h as u16,
                    PixelMetadata {
                        may_have_transparency: false,
                        ..Default::default()
                    },
                ))
            }
            Self::OwnedLuma {
                data,
                width,
                height,
            } => {
                let rgba = ImagePlanes::Luma(&data).expand(level, width, 0, 0, width, height);
                Arc::new(Pixmap::from_parts(
                    rgba,
                    width as u16,
                    height as u16,
                    PixelMetadata {
                        may_have_transparency: false,
                        ..Default::default()
                    },
                ))
            }
            Self::OwnedRgb {
                data,
                width,
                height,
            } => {
                let rgba = ImagePlanes::Rgb(&data).expand(level, width, 0, 0, width, height);
                Arc::new(Pixmap::from_parts(
                    rgba,
                    width as u16,
                    height as u16,
                    PixelMetadata {
                        may_have_transparency: false,
                        ..Default::default()
                    },
                ))
            }
        }
    }
}

struct CapturedImage {
    source: DirectSource,
    quality: ImageQuality,
    /// Transform mapping `source` pixel coordinates into device coordinates.
    transform: Affine,
    /// Full image rect in device coordinates (used for strip boundary matching).
    full_img_rect: Rect,
    /// Number of deferred no-op transparency groups open when captured.
    group_depth: u32,
    /// Optional cache entry to populate if materialized into `vello_cpu`.
    pending_drawn_cache: Option<(DrawnKey, Affine, Affine)>,
}

enum DirectState {
    Clean {
        noop_groups: u32,
    },
    Captured {
        noop_groups: u32,
        min_groups_since_capture: u32,
        image: Box<CapturedImage>,
    },
    Vello,
}

struct TileDevice<'a> {
    global: &'a GlobalState,
    ctx_slot: &'a mut Option<RenderContext>,
    soft_mask_cache: FxHashMap<u128, Mask>,
    width: u16,
    height: u16,
    background: TileBackground,
    /// Initial page crop-box clip if `clip_crop_box` was required.
    crop_box_clip: Option<(Affine, Rect)>,
    /// Axis-aligned mapped crop box usable by the direct blitter (on `OpaqueWhite`),
    /// or `None` when no crop clip is active. `direct_allowed` is `false` if the
    /// crop clip cannot be handled directly.
    direct_crop_rect: Option<Rect>,
    direct_allowed: bool,
    state: DirectState,
}

impl<'a> TileDevice<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        global: &'a GlobalState,
        ctx_slot: &'a mut Option<RenderContext>,
        width: u16,
        height: u16,
        background: TileBackground,
        transform: Affine,
        crop_box: Rect,
        clip_crop_box: bool,
    ) -> Self {
        let [_, b, c, _, _, _] = transform.as_coeffs();
        let (crop_box_clip, direct_crop_rect, direct_allowed) = if clip_crop_box {
            let can_direct_crop = background == TileBackground::OpaqueWhite && b == 0.0 && c == 0.0;
            let mapped = can_direct_crop.then(|| {
                let target = Rect::new(0.0, 0.0, f64::from(width), f64::from(height));
                transform
                    .transform_rect_bbox(crop_box)
                    .abs()
                    .intersect(target)
            });
            let safe_edges = mapped.is_some_and(|r| !r.is_zero_area() && crop_edges_safe(r));
            (
                Some((transform, crop_box)),
                safe_edges.then(|| mapped.unwrap()),
                safe_edges,
            )
        } else {
            (None, None, true)
        };

        Self {
            global,
            ctx_slot,
            soft_mask_cache: FxHashMap::default(),
            width,
            height,
            background,
            crop_box_clip,
            direct_crop_rect,
            direct_allowed,
            state: DirectState::Clean { noop_groups: 0 },
        }
    }

    #[inline]
    fn misses_target(&self, bbox: Rect) -> bool {
        let target = Rect::new(0.0, 0.0, f64::from(self.width), f64::from(self.height));
        !bbox.overlaps(target)
    }

    /// Ensure `vello_cpu::RenderContext` is initialized and contains any
    /// previously deferred crop clip, captured image, and open no-op groups.
    fn materialize_vello(&mut self) {
        if matches!(self.state, DirectState::Vello) {
            return;
        }
        let prev = std::mem::replace(&mut self.state, DirectState::Vello);
        let ctx = crate::acquire_context(self.ctx_slot, self.width, self.height);
        ctx.take_current_state();
        ctx.reset_mask();
        ctx.reset_filter_effect();
        ctx.set_aliasing_threshold(self.global.aliasing_threshold);

        if let Some((clip_transform, crop_box)) = self.crop_box_clip {
            ctx.set_transform(clip_transform);
            ctx.push_clip_rect(&crop_box);
        }

        match prev {
            DirectState::Clean { noop_groups } => {
                for _ in 0..noop_groups {
                    ctx.push_layer(
                        None,
                        Some(convert_blend_mode(BlendMode::Normal)),
                        Some(1.0),
                        None,
                        None,
                    );
                }
            }
            DirectState::Captured {
                noop_groups,
                min_groups_since_capture,
                image,
            } => {
                for _ in 0..image.group_depth {
                    ctx.push_layer(
                        None,
                        Some(convert_blend_mode(BlendMode::Normal)),
                        Some(1.0),
                        None,
                        None,
                    );
                }
                let pixmap = image.source.into_pixmap(self.global.level);
                if let Some((key, scale, additional)) = image.pending_drawn_cache {
                    self.global.image_cache.borrow_mut().insert_drawn(
                        key,
                        DrawnImage {
                            pixmap: pixmap.clone(),
                            quality: image.quality,
                            may_have_transparency: false,
                            scale,
                            additional,
                        },
                    );
                }
                ctx.reset_mask();
                ctx.set_blend_mode(convert_blend_mode(BlendMode::Normal));
                ctx.set_paint_transform(Affine::IDENTITY);
                ctx.set_aliasing_threshold(Some(1));
                let mut renderer = Renderer::new(ctx, self.global);
                renderer.draw_pixmap(pixmap, image.quality, image.transform);
                ctx.set_aliasing_threshold(self.global.aliasing_threshold);

                for _ in 0..(image.group_depth - min_groups_since_capture) {
                    ctx.pop_layer();
                }
                for _ in 0..(noop_groups - min_groups_since_capture) {
                    ctx.push_layer(
                        None,
                        Some(convert_blend_mode(BlendMode::Normal)),
                        Some(1.0),
                        None,
                        None,
                    );
                }
            }
            DirectState::Vello => unreachable!(),
        }
    }

    #[inline]
    fn with_renderer<R>(&mut self, f: impl FnOnce(&mut Renderer<'_>) -> R) -> R {
        self.materialize_vello();
        let ctx = self.ctx_slot.as_mut().expect("vello context initialized");
        let mut renderer = Renderer::new(ctx, self.global);
        std::mem::swap(&mut renderer.soft_mask_cache, &mut self.soft_mask_cache);
        let result = f(&mut renderer);
        std::mem::swap(&mut renderer.soft_mask_cache, &mut self.soft_mask_cache);
        result
    }

    fn qualifies_direct(
        &self,
        quality: ImageQuality,
        transform: Affine,
        full_img_rect: Rect,
    ) -> bool {
        if !self.direct_allowed {
            return false;
        }
        let [_, b, c, _, _, _] = transform.as_coeffs();
        if b != 0.0 || c != 0.0 {
            return false;
        }
        if effective_quality(quality, transform) != ImageQuality::Low {
            return false;
        }
        if !transform.inverse().is_finite() {
            return false;
        }
        let target = Rect::new(0.0, 0.0, f64::from(self.width), f64::from(self.height));
        let clip = self.direct_crop_rect.unwrap_or(target);
        // `aliasing_threshold = Some(1)` snaps coverage >= 0.5/255 (~0.002 px)
        // to 255, so a 1e-5 px tolerance handles `f64` matrix round-trip error
        // (e.g. `scale * (1/scale) = 0.9999999999999999`) with 200x margin.
        const EPS: f64 = 1e-5;
        full_img_rect.x0 <= clip.x0 + EPS
            && full_img_rect.y0 <= clip.y0 + EPS
            && full_img_rect.x1 >= clip.x1 - EPS
            && full_img_rect.y1 >= clip.y1 - EPS
    }

    fn handle_raster_while_clean(
        &mut self,
        r: hayro_interpret::RasterImage<'_>,
        props: ImageDrawProps<'_>,
        noop_groups: u32,
    ) {
        let local = Rect::new(0.0, 0.0, f64::from(r.width()), f64::from(r.height()));
        if self.misses_target(props.transform.transform_rect_bbox(local)) {
            return;
        }
        let [_, b, c, _, _, _] = props.transform.as_coeffs();
        if !self.direct_allowed
            || props.soft_mask.is_some()
            || props.blend_mode != BlendMode::Normal
            || b != 0.0
            || c != 0.0
        {
            self.with_renderer(|renderer| {
                renderer.draw_pdf_image(hayro_interpret::Image::Raster(r), props);
            });
            return;
        }

        let transform = props.transform;
        let (x, y) = x_y_advances(&transform);
        let target_width = (x.length() * f64::from(r.width())).ceil() as u32;
        let target_height = (y.length() * f64::from(r.height())).ceil() as u32;
        let target = (target_width, target_height);

        let key = self.global.image_cache.borrow_mut().key(&r, target);
        let drawn_key = key.map(|key| DrawnKey::new(key, transform, false));
        let drawn = drawn_key.and_then(|key| self.global.image_cache.borrow_mut().drawn(key));
        if let Some(drawn) = drawn {
            let final_transform = transform * drawn.scale * drawn.additional;
            let full_img_rect = final_transform.transform_rect_bbox(Rect::new(
                0.0,
                0.0,
                f64::from(drawn.pixmap.width()),
                f64::from(drawn.pixmap.height()),
            ));
            if !drawn.may_have_transparency
                && self.qualifies_direct(drawn.quality, final_transform, full_img_rect)
            {
                self.state = DirectState::Captured {
                    noop_groups,
                    min_groups_since_capture: noop_groups,
                    image: Box::new(CapturedImage {
                        source: DirectSource::Pixmap(drawn.pixmap.clone()),
                        quality: drawn.quality,
                        transform: final_transform,
                        full_img_rect,
                        group_depth: noop_groups,
                        pending_drawn_cache: None,
                    }),
                };
            } else {
                self.with_renderer(|renderer| {
                    renderer.draw_cached_drawn_raster(&props, &drawn);
                });
            }
            return;
        }

        let cached = key.and_then(|key| self.global.image_cache.borrow_mut().decoded(key));
        let decoded = match cached {
            Some(decoded) => decoded,
            None => {
                let Some(decoded) = decode_raster_for_cache(self.global, &r, target) else {
                    return;
                };
                match key {
                    Some(key) => self
                        .global
                        .image_cache
                        .borrow_mut()
                        .insert_decoded(key, decoded),
                    None => Rc::new(decoded),
                }
            }
        };

        let (sx, sy) = decoded.scale_factors();
        let scale = Affine::scale_non_uniform(f64::from(sx), f64::from(sy));
        let cur_transform = transform * scale;

        let plan_opt: Option<ImagePlan> = match &*decoded {
            DecodedRaster::PackedGray(packed) => Some(plan_packed_at(
                self.global,
                cur_transform,
                false,
                packed,
                false,
            )),
            DecodedRaster::Standard { image, alpha } => {
                if alpha.is_some() {
                    None
                } else {
                    plan_image_at(
                        self.global,
                        cur_transform,
                        false,
                        &RenderImageData::from(image),
                        None,
                    )
                }
            }
        };

        let Some(plan) = plan_opt else {
            self.with_renderer(|renderer| {
                renderer.draw_already_decoded_raster(&props, decoded, drawn_key);
            });
            return;
        };

        let image_transform = plan.cur_transform * plan.additional_transform;
        let full_img_rect = image_transform.transform_rect_bbox(Rect::new(
            0.0,
            0.0,
            f64::from(plan.size.0),
            f64::from(plan.size.1),
        ));

        if plan.may_have_transparency
            || plan.padded
            || !self.qualifies_direct(plan.quality, image_transform, full_img_rect)
        {
            self.with_renderer(|renderer| {
                renderer.draw_already_decoded_raster(&props, decoded, drawn_key);
            });
            return;
        }

        // Branch 1: Unscaled (!plan.needs_resize) -> sample directly from decoded
        // planes without allocating an intermediate RGBA8 Pixmap.
        if !plan.needs_resize {
            let pending_drawn_cache = if plan.whole {
                drawn_key.map(|k| (k, scale, plan.additional_transform))
            } else {
                None
            };
            self.state = DirectState::Captured {
                noop_groups,
                min_groups_since_capture: noop_groups,
                image: Box::new(CapturedImage {
                    source: DirectSource::Decoded(decoded),
                    quality: plan.quality,
                    transform: image_transform,
                    full_img_rect,
                    group_depth: noop_groups,
                    pending_drawn_cache,
                }),
            };
            return;
        }

        // Branch 2: Downscaled & whole -> resample, optionally cache drawn Pixmap
        // for fast subsequent pan tiles at this zoom, and capture.
        if plan.whole {
            let (w, h) = plan.size;
            let resized = match &*decoded {
                DecodedRaster::PackedGray(packed) => {
                    let luma = resample_packed_bilevel_hermite_region(packed, w, h, None)
                        .unwrap_or_else(|| {
                            let full = expand_packed_to_luma(packed);
                            let full_luma = hayro_interpret::LumaData {
                                data: full,
                                width: packed.width,
                                height: packed.height,
                                interpolate: packed.interpolate,
                                scale_factors: packed.scale_factors,
                            };
                            match resize_planes_with(
                                self.global,
                                &RenderImageData::Luma(&full_luma),
                                None,
                                &plan,
                            ) {
                                Planes::Luma(data) => data,
                                _ => unreachable!(),
                            }
                        });
                    Planes::Luma(luma)
                }
                DecodedRaster::Standard { image, .. } => {
                    resize_planes_with(self.global, &RenderImageData::from(image), None, &plan)
                }
            };
            let key_pair = drawn_key.map(|k| (k, scale));
            release_decoded_if_needed(self.global, key_pair, &plan);
            drop(decoded);

            let source = if let Some((k, s)) = key_pair {
                let rgba = ImagePlanes::from(&resized).expand(self.global.level, w, 0, 0, w, h);
                let pixmap = Arc::new(Pixmap::from_parts(
                    rgba,
                    w as u16,
                    h as u16,
                    PixelMetadata {
                        may_have_transparency: false,
                        ..Default::default()
                    },
                ));
                self.global.image_cache.borrow_mut().insert_drawn(
                    k,
                    DrawnImage {
                        pixmap: pixmap.clone(),
                        quality: plan.quality,
                        may_have_transparency: false,
                        scale: s,
                        additional: plan.additional_transform,
                    },
                );
                DirectSource::Pixmap(pixmap)
            } else {
                match resized {
                    Planes::Luma(data) => DirectSource::OwnedLuma {
                        data,
                        width: w,
                        height: h,
                    },
                    Planes::Rgb(data) => DirectSource::OwnedRgb {
                        data,
                        width: w,
                        height: h,
                    },
                    _ => unreachable!(),
                }
            };

            self.state = DirectState::Captured {
                noop_groups,
                min_groups_since_capture: noop_groups,
                image: Box::new(CapturedImage {
                    source,
                    quality: plan.quality,
                    transform: image_transform,
                    full_img_rect,
                    group_depth: noop_groups,
                    pending_drawn_cache: None,
                }),
            };
            return;
        }

        // Branch 3: Downscaled & !plan.whole (cropped ROI).
        let Some((x0, y0, x1, y1)) = visible_image_region_for(
            self.width,
            self.height,
            image_transform,
            plan.size.0,
            plan.size.1,
        ) else {
            return;
        };
        let crop_w = x1 - x0;
        let crop_h = y1 - y0;
        let crop_transform = image_transform * Affine::translate((f64::from(x0), f64::from(y0)));
        if !crop_transform.inverse().is_finite() {
            self.with_renderer(|renderer| {
                renderer.draw_already_decoded_raster(&props, decoded, drawn_key);
            });
            return;
        }

        let source_opt = match &*decoded {
            DecodedRaster::PackedGray(packed) => resample_packed_bilevel_hermite_region(
                packed,
                plan.size.0,
                plan.size.1,
                Some((x0, y0, x1, y1)),
            )
            .map(|data| DirectSource::OwnedLuma {
                data,
                width: crop_w,
                height: crop_h,
            }),
            DecodedRaster::Standard { image, .. } => match image {
                ImageData::Luma(luma) => super::resample::resample_luma_hermite_region(
                    &luma.data,
                    luma.width,
                    luma.height,
                    plan.size.0,
                    plan.size.1,
                    (x0, y0, x1, y1),
                )
                .map(|data| DirectSource::OwnedLuma {
                    data,
                    width: crop_w,
                    height: crop_h,
                }),
                ImageData::Rgb(rgb) => super::resample::resample_rgb_hermite_region(
                    &rgb.data,
                    rgb.width,
                    rgb.height,
                    plan.size.0,
                    plan.size.1,
                    (x0, y0, x1, y1),
                )
                .map(|data| DirectSource::OwnedRgb {
                    data,
                    width: crop_w,
                    height: crop_h,
                }),
            },
        };

        let Some(source) = source_opt else {
            self.with_renderer(|renderer| {
                renderer.draw_already_decoded_raster(&props, decoded, drawn_key);
            });
            return;
        };

        self.state = DirectState::Captured {
            noop_groups,
            min_groups_since_capture: noop_groups,
            image: Box::new(CapturedImage {
                source,
                quality: plan.quality,
                transform: crop_transform,
                full_img_rect,
                group_depth: noop_groups,
                pending_drawn_cache: None,
            }),
        };
    }

    fn finish(self) -> TileRenderOutput {
        match self.state {
            DirectState::Clean { .. } => {
                let fill = match self.background {
                    TileBackground::Transparent => 0u8,
                    TileBackground::OpaqueWhite => 255u8,
                };
                TileRenderOutput::Direct(vec![
                    fill;
                    usize::from(self.width) * usize::from(self.height) * 4
                ])
            }
            DirectState::Captured { image, .. } => {
                let bytes = blit_direct_nn(
                    self.global.level,
                    &image,
                    self.width,
                    self.height,
                    self.direct_crop_rect,
                );
                TileRenderOutput::Direct(bytes)
            }
            DirectState::Vello => {
                if self.crop_box_clip.is_some() {
                    let ctx = self.ctx_slot.as_mut().expect("vello context initialized");
                    ctx.pop_clip();
                }
                TileRenderOutput::Vello { complete: true }
            }
        }
    }
}

impl<'a> Device<'a> for TileDevice<'_> {
    fn draw_image(&mut self, image: hayro_interpret::Image<'a, '_>, props: ImageDrawProps<'a>) {
        if let DirectState::Clean { noop_groups } = self.state {
            if let hayro_interpret::Image::Raster(r) = image {
                self.handle_raster_while_clean(r, props, noop_groups);
                return;
            }
        }
        // Off-tile images have no effect; skip without materializing Vello.
        let local = Rect::new(
            0.0,
            0.0,
            f64::from(image.width()),
            f64::from(image.height()),
        );
        if self.misses_target(props.transform.transform_rect_bbox(local)) {
            return;
        }
        self.with_renderer(|renderer| renderer.draw_pdf_image(image, props));
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        self.with_renderer(|renderer| renderer.push_clip_path(clip_path));
    }

    fn push_clip_rect(&mut self, rect: &Rect) {
        self.with_renderer(|renderer| renderer.push_clip_rect(rect));
    }

    fn push_transparency_group(
        &mut self,
        opacity: f32,
        mask: Option<SoftMask<'a>>,
        blend_mode: BlendMode,
        _: bool,
        _: bool,
    ) {
        let is_noop = opacity == 1.0 && mask.is_none() && blend_mode == BlendMode::Normal;
        if is_noop {
            match &mut self.state {
                DirectState::Clean { noop_groups } | DirectState::Captured { noop_groups, .. } => {
                    *noop_groups += 1;
                    return;
                }
                DirectState::Vello => {}
            }
        }
        self.with_renderer(|renderer| {
            renderer.push_transparency_group(opacity, mask, blend_mode);
        });
    }

    fn pop_clip(&mut self) {
        self.with_renderer(|renderer| renderer.pop_clip());
    }

    fn pop_transparency_group(&mut self) {
        match &mut self.state {
            DirectState::Clean { noop_groups } if *noop_groups > 0 => {
                *noop_groups -= 1;
                return;
            }
            DirectState::Captured {
                noop_groups,
                min_groups_since_capture,
                ..
            } if *noop_groups > 0 => {
                *noop_groups -= 1;
                *min_groups_since_capture = (*min_groups_since_capture).min(*noop_groups);
                return;
            }
            _ => {}
        }
        self.with_renderer(|renderer| renderer.pop_transparency_group());
    }

    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, draw_mode: &DrawMode) {
        match draw_mode {
            DrawMode::Invisible => return,
            DrawMode::Fill(_)
                if self.misses_target(props.transform.transform_rect_bbox(path.control_box())) =>
            {
                return;
            }
            _ => {}
        }
        self.with_renderer(|renderer| renderer.draw_path(path, props, draw_mode));
    }

    fn draw_rect(&mut self, rect: &Rect, props: DrawProps<'a>, draw_mode: &DrawMode) {
        match draw_mode {
            DrawMode::Invisible => return,
            DrawMode::Fill(_) if self.misses_target(props.transform.transform_rect_bbox(*rect)) => {
                return;
            }
            _ => {}
        }
        self.with_renderer(|renderer| renderer.draw_rect(rect, props, draw_mode));
    }

    fn draw_glyph_run(
        &mut self,
        glyph_run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        draw_mode: &DrawMode,
    ) {
        if matches!(draw_mode, DrawMode::Invisible) || glyph_run.glyphs().is_empty() {
            return;
        }
        self.with_renderer(|renderer| renderer.draw_glyph_run(glyph_run, props, draw_mode));
    }

    fn needs_invisible_text(&self) -> bool {
        false
    }
}

/// Top-level page tile renderer with lazy `vello_cpu` initialization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_tile_into<'a>(
    page: &'a Page<'a>,
    cache: &RenderCache<'a>,
    interpreter_settings: &InterpreterSettings,
    render_settings: &RenderSettings,
    ctx_slot: &mut Option<RenderContext>,
    width: u16,
    height: u16,
    background: TileBackground,
    transform: Affine,
    drawing: Option<&crate::drawing::Drawing>,
) -> TileRenderOutput {
    if drawing.is_some() {
        let ctx = crate::acquire_context(ctx_slot, width, height);
        let complete = super::render_into(
            page,
            cache,
            interpreter_settings,
            render_settings,
            ctx,
            transform,
            drawing,
        );
        return TileRenderOutput::Vello { complete };
    }

    let target = Rect::new(0.0, 0.0, f64::from(width), f64::from(height));
    let mut state = Context::new(
        transform,
        target,
        &cache.interpreter_cache,
        page.xref(),
        interpreter_settings.clone(),
    );

    let global = GlobalState::new(cache, render_settings);
    let crop_box = page.intersected_crop_box().to_kurbo();
    let [a, b, c, d, _, _] = transform.as_coeffs();
    let axis_aligned = (b == 0.0 && c == 0.0) || (a == 0.0 && d == 0.0);
    let mapped_crop_box = transform
        .transform_rect_bbox(crop_box)
        .inflate(1.0 / 256.0, 1.0 / 256.0);
    let clip_crop_box = !axis_aligned || !mapped_crop_box.contains_rect(target);

    let mut device = TileDevice::new(
        &global,
        ctx_slot,
        width,
        height,
        background,
        transform,
        crop_box,
        clip_crop_box,
    );
    interpret_page(page, &mut state, &mut device);
    device.finish()
}

/// Match `vello_common::encode::Image::encode_into` quality promotion.
fn effective_quality(quality: ImageQuality, transform: Affine) -> ImageQuality {
    if quality != ImageQuality::Medium {
        return quality;
    }
    let c = transform.as_coeffs();
    if (c[0] - 1.0).abs() < 1e-6
        && c[1].abs() < 1e-6
        && c[2].abs() < 1e-6
        && (c[3] - 1.0).abs() < 1e-6
        && (c[4] - c[4].floor()).abs() < 1e-6
        && (c[5] - c[5].floor()).abs() < 1e-6
    {
        ImageQuality::Low
    } else {
        quality
    }
}

/// Avoid fractional crop edges within 1% of an integer boundary where `rect::render`
/// and `strip::render` (`aliasing_threshold = Some(1)`) could disagree on 1-alpha slivers.
fn crop_edges_safe(r: Rect) -> bool {
    for edge in [r.x0, r.y0, r.x1, r.y1] {
        let f = edge - edge.floor();
        if f != 0.0 && !(0.01..=0.99).contains(&f) {
            return false;
        }
    }
    true
}

fn fill_sx_span(inv: Affine, x_adv: f32, max_x: f32, sx: &mut [u32], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let mut cur = (inv * Point::new(start as f64 + 0.5, 0.5)).x as f32;
    for slot in &mut sx[start..end] {
        *slot = cur.min(max_x).max(0.0) as u32;
        cur += x_adv;
    }
}

fn build_sx_table(
    inv: Affine,
    x_adv: f32,
    max_x: f32,
    width: usize,
    strip_rect: Rect,
    has_crop_clip: bool,
    wide_edge_row: bool,
) -> Vec<u32> {
    let mut sx = vec![0u32; width];
    let left_inside = has_crop_clip || strip_rect.x0 >= 0.0;
    let right_inside = has_crop_clip || strip_rect.x1 <= width as f64;
    if !left_inside && !right_inside {
        fill_sx_span(inv, x_adv, max_x, &mut sx, 0, width);
        return sx;
    }
    let left_tile = if left_inside {
        let px_x0 = (strip_rect.x0.max(0.0) as f32).floor() as usize;
        (px_x0 / 4) * 4
    } else {
        0
    };
    if wide_edge_row {
        fill_sx_span(inv, x_adv, max_x, &mut sx, left_tile.min(width), width);
        return sx;
    }
    let mid_start = if left_inside {
        (left_tile + 4).min(width)
    } else {
        0
    };
    let right_tile = if right_inside {
        let rx1 = strip_rect.x1.min(width as f64) as f32;
        ((rx1 as usize) / 4 * 4).min(width)
    } else {
        width
    };
    if left_inside {
        fill_sx_span(inv, x_adv, max_x, &mut sx, left_tile.min(width), mid_start);
    }
    if right_tile > mid_start {
        fill_sx_span(inv, x_adv, max_x, &mut sx, mid_start, right_tile);
    }
    if right_tile < width {
        fill_sx_span(inv, x_adv, max_x, &mut sx, right_tile, width);
    }
    sx
}

#[inline]
fn is_contiguous_unit_step(sx: &[u32]) -> bool {
    let Some(&first) = sx.first() else {
        return false;
    };
    let Some(last) = first.checked_add(sx.len() as u32 - 1) else {
        return false;
    };
    if sx[sx.len() - 1] != last {
        return false;
    }
    sx.iter().enumerate().all(|(i, &v)| v == first + i as u32)
}

#[inline]
fn axis_coverage(idx: usize, lo: f32, hi: f32) -> f32 {
    let px = idx as f32;
    (hi.min(px + 1.0) - lo.max(px)).clamp(0.0, 1.0)
}

/// Exact `vello_cpu::PlainNNImagePainter` blit directly from `CapturedImage`
/// into an RGBA8 buffer (`width * height * 4` bytes).
fn blit_direct_nn(
    level: Level,
    captured: &CapturedImage,
    width: u16,
    height: u16,
    crop_rect: Option<Rect>,
) -> Vec<u8> {
    let w = usize::from(width);
    let h = usize::from(height);
    let (src_w, src_h) = captured.source.dimensions();
    let inv = captured.transform.inverse();
    let coeffs = inv.as_coeffs();
    let x_adv = coeffs[0] as f32;
    let y_adv = coeffs[3] as f32;
    let max_x = src_w as f32 - 1.0;
    let max_y = src_h as f32 - 1.0;

    // Re-anchor y every 4 rows (Tile::HEIGHT = 4) matching PlainNNImagePainter.
    let mut sy_table = vec![0u32; h];
    let mut strip_y = 0usize;
    while strip_y < h {
        let base_y = (inv * Point::new(0.5, strip_y as f64 + 0.5)).y as f32;
        let rows_in_strip = (h - strip_y).min(4);
        for r in 0..rows_in_strip {
            sy_table[strip_y + r] = (r as f32).mul_add(y_adv, base_y).min(max_y).max(0.0) as u32;
        }
        strip_y += 4;
    }

    let strip_rect = crop_rect.unwrap_or(captured.full_img_rect);
    let sx_interior = build_sx_table(inv, x_adv, max_x, w, strip_rect, crop_rect.is_some(), false);
    let sx_edge = crop_rect.map(|r| build_sx_table(inv, x_adv, max_x, w, r, true, true));

    let interior_unit = is_contiguous_unit_step(&sx_interior);
    let interior_x0 = sx_interior.first().copied().unwrap_or(0) as usize;
    let edge_unit = sx_edge.as_deref().is_some_and(is_contiguous_unit_step);

    let (cx0, cy0, cx1, cy1) = match crop_rect {
        Some(r) => (r.x0 as f32, r.y0 as f32, r.x1 as f32, r.y1 as f32),
        None => (0.0, 0.0, w as f32, h as f32),
    };
    let has_x_crop = crop_rect.is_some() && (cx0 > 0.0 || cx1 < w as f32);
    let left_edge_end = if has_x_crop {
        (cx0.ceil().max(0.0) as usize).min(w)
    } else {
        0
    };
    let right_edge_start = if has_x_crop {
        (cx1.floor().max(0.0) as usize).min(w)
    } else {
        w
    };

    let row_bytes = w * 4;
    let mut out = vec![0u8; row_bytes * h];
    let mut prev_interior_sy: Option<u32> = None;

    for (y, &sy) in sy_table.iter().enumerate() {
        let dst_start = y * row_bytes;
        let y_cov = if crop_rect.is_some() {
            axis_coverage(y, cy0, cy1)
        } else {
            1.0
        };
        if y_cov == 0.0 {
            out[dst_start..dst_start + row_bytes].fill(255);
            prev_interior_sy = None;
            continue;
        }

        let tile_y0 = (y / 4 * 4) as f32;
        let tile_y1 = tile_y0 + 4.0;
        let is_edge_tile_row = crop_rect.is_some()
            && ((tile_y0 < cy0 && cy0 < tile_y1) || (tile_y0 < cy1 && cy1 < tile_y1));

        let reusable_interior_row = y_cov == 1.0 && !is_edge_tile_row;
        if reusable_interior_row && prev_interior_sy == Some(sy) {
            out.copy_within(dst_start - row_bytes..dst_start, dst_start);
            continue;
        }

        let (sx, is_unit) = if is_edge_tile_row {
            (sx_edge.as_deref().unwrap_or(&sx_interior), edge_unit)
        } else {
            (sx_interior.as_slice(), interior_unit)
        };
        let x0 = if is_edge_tile_row {
            sx.first().copied().unwrap_or(0) as usize
        } else {
            interior_x0
        };

        let dst_row = &mut out[dst_start..dst_start + row_bytes];
        sample_row(
            level,
            &captured.source,
            sy as usize,
            sx,
            is_unit,
            x0,
            dst_row,
        );

        // Apply exact vello_cpu layer blend only on pixels with partial coverage.
        if y_cov < 1.0 {
            for (x, px) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let x_cov = if has_x_crop {
                    axis_coverage(x, cx0, cx1)
                } else {
                    1.0
                };
                blend_edge_pixel_white(px, (x_cov * y_cov * 255.0 + 0.5) as u8);
            }
            prev_interior_sy = None;
        } else {
            if has_x_crop {
                let dst_px = dst_row.as_chunks_mut::<4>().0;
                for (x, px) in dst_px[..left_edge_end].iter_mut().enumerate() {
                    let x_cov = axis_coverage(x, cx0, cx1);
                    blend_edge_pixel_white(px, (x_cov * 255.0 + 0.5) as u8);
                }
                for (offset, px) in dst_px[right_edge_start..].iter_mut().enumerate() {
                    let x = right_edge_start + offset;
                    let x_cov = axis_coverage(x, cx0, cx1);
                    blend_edge_pixel_white(px, (x_cov * 255.0 + 0.5) as u8);
                }
            }
            prev_interior_sy = if reusable_interior_row {
                Some(sy)
            } else {
                None
            };
        }
    }

    out
}

#[inline(always)]
fn blend_edge_pixel_white(px: &mut [u8; 4], alpha: u8) {
    if alpha == 0 {
        *px = [255, 255, 255, 255];
    } else if alpha < 255 {
        let inv_a = 255 - alpha;
        let au = u16::from(alpha);
        px[0] = div_255(u16::from(px[0]) * au) as u8 + inv_a;
        px[1] = div_255(u16::from(px[1]) * au) as u8 + inv_a;
        px[2] = div_255(u16::from(px[2]) * au) as u8 + inv_a;
        px[3] = 255;
    }
}

#[inline]
fn sample_row(
    level: Level,
    source: &DirectSource,
    sy: usize,
    sx: &[u32],
    is_unit: bool,
    x0: usize,
    dst_row: &mut [u8],
) {
    let w = sx.len();
    match source {
        DirectSource::Pixmap(pixmap) => {
            let src_w = usize::from(pixmap.width());
            let data = pixmap.data_as_u8_slice();
            let src_row = &data[sy * src_w * 4..(sy + 1) * src_w * 4];
            if is_unit {
                dst_row.copy_from_slice(&src_row[x0 * 4..(x0 + w) * 4]);
            } else {
                let src_px = src_row.as_chunks::<4>().0;
                for (dst, &x) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(sx) {
                    *dst = src_px[x as usize];
                }
            }
        }
        DirectSource::OwnedRgb { data, width, .. } => {
            let src_w = *width as usize;
            let src_row = &data[sy * src_w * 3..(sy + 1) * src_w * 3];
            sample_rgb_row(level, src_row, sx, is_unit, x0, dst_row);
        }
        DirectSource::OwnedLuma { data, width, .. } => {
            let src_w = *width as usize;
            let src_row = &data[sy * src_w..(sy + 1) * src_w];
            sample_luma_row(level, src_row, sx, is_unit, x0, dst_row);
        }
        DirectSource::Decoded(decoded) => match &**decoded {
            DecodedRaster::Standard { image, .. } => match image {
                ImageData::Rgb(rgb) => {
                    let src_w = rgb.width as usize;
                    let src_row = &rgb.data[sy * src_w * 3..(sy + 1) * src_w * 3];
                    sample_rgb_row(level, src_row, sx, is_unit, x0, dst_row);
                }
                ImageData::Luma(luma) => {
                    let src_w = luma.width as usize;
                    let src_row = &luma.data[sy * src_w..(sy + 1) * src_w];
                    sample_luma_row(level, src_row, sx, is_unit, x0, dst_row);
                }
            },
            DecodedRaster::PackedGray(packed) => {
                if let Some(solid) = packed.row_uniform(sy) {
                    let px = [solid, solid, solid, 255];
                    dst_row.as_chunks_mut::<4>().0.fill(px);
                } else {
                    let row = &packed.data[sy * packed.stride..(sy + 1) * packed.stride];
                    for (dst, &x) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(sx) {
                        let xi = x as usize;
                        let bit = (row[xi >> 3] >> (7 - (xi & 7))) & 1;
                        let g = if bit != 0 { 255 } else { 0 };
                        *dst = [g, g, g, 255];
                    }
                }
            }
        },
    }
}

#[inline]
fn sample_rgb_row(
    level: Level,
    src_row: &[u8],
    sx: &[u32],
    is_unit: bool,
    x0: usize,
    dst_row: &mut [u8],
) {
    if is_unit {
        expand_rgb_row(level, &src_row[x0 * 3..(x0 + sx.len()) * 3], dst_row);
    } else {
        let src_px = src_row.as_chunks::<3>().0;
        for (dst, &x) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(sx) {
            let p = src_px[x as usize];
            *dst = [p[0], p[1], p[2], 255];
        }
    }
}

#[inline]
fn sample_luma_row(
    level: Level,
    src_row: &[u8],
    sx: &[u32],
    is_unit: bool,
    x0: usize,
    dst_row: &mut [u8],
) {
    if is_unit {
        expand_luma_row(level, &src_row[x0..x0 + sx.len()], dst_row);
    } else {
        for (dst, &x) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(sx) {
            let g = src_row[x as usize];
            *dst = [g, g, g, 255];
        }
    }
}
