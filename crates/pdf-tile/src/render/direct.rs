//! EVB: direct single-image tile blitter that bypasses `vello_cpu` for opaque
//! axis-aligned raster scans (including scans with invisible OCR text, white
//! margins, 90°/180°/270° orthogonal rotations, single solid-color stencils on
//! white, and opaque full-tile scans painted over hidden OCR text or backdrops).
//!
//! When a page tile draws at most one eligible nearest-neighbor raster or
//! solid-color stencil image (or an opaque full-tile raster overwrites earlier
//! unclipped draws), this module avoids allocating or running
//! `vello_cpu::RenderContext` and its intermediate `Pixmap`, sampling directly
//! into the returned RGBA8 tile with `vello_cpu::PlainNNImagePainter` /
//! `NNImagePainter` bit-exact coordinate arithmetic. Any subsequent visible
//! draw, glyph overlapping the tile, vector path, clip, soft mask, or
//! non-trivial transparency group lazily materializes the deferred state into
//! `vello_cpu` with zero visual change.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use fearless_simd::Level;
use hayro_interpret::font::GlyphRun;
use hayro_interpret::hayro_syntax::content::ops::TypedInstruction;
use hayro_interpret::hayro_syntax::object::dict::keys::{
    AIS, ANNOTS, BM, CA, CA_NS, D, FL, FONT, H, HEIGHT, IM, IMAGE_MASK, LC, LJ, LW, MASK, ML, OC,
    OCPROPERTIES, RI, SA, SM, SMASK, SMASK_IN_DATA, SUBTYPE, TK, TR, TR2, TYPE, W, WIDTH,
};
use hayro_interpret::hayro_syntax::object::{Dict, Name, Object};
use hayro_interpret::hayro_syntax::page::Page;
use hayro_interpret::util::{x_y_advances, RectExt};
use hayro_interpret::{
    draw_single_image_xobject, interpret_page, BlendMode, ClipPath, Context, Device, DrawMode,
    DrawProps, ImageData, ImageDrawProps, InterpreterSettings, Paint, RenderContent, SoftMask,
};
use kurbo::{Affine, BezPath, PathEl, Point, Rect};
use rustc_hash::FxHashMap;
use vello_cpu::peniko::{Fill, ImageQuality};
use vello_cpu::{Mask, PixelMetadata, Pixmap, RenderContext, Resources};

use super::glyph::outline_fill_run_misses_target;
use super::image::{
    decode_raster_for_cache, decode_stencil_for_cache, div_255, expand_luma_row,
    expand_packed_to_luma, expand_rgb_row, plan_image_at, plan_packed_at,
    release_decoded_if_needed, resize_planes_with, visible_image_region_for, ImagePlan,
    ImagePlanes, Planes, RenderImageData, SolidColorImage,
};
use super::image_cache::{DecodedRaster, DecodedStencil, DrawnImage, DrawnKey, DrawnPixels};
use super::resample::{
    resample_luma_hermite_region, resample_packed_bilevel_hermite_region,
    resample_rgb_hermite_region,
};
use super::{convert_blend_mode, GlobalState, RenderCache, RenderSettings, Renderer};
use crate::TileBackground;

pub(crate) enum TileRenderOutput {
    /// Tile pixels produced directly without touching `vello_cpu`.
    Direct(Vec<u8>),
    /// Scene recorded into the acquired `vello_cpu::RenderContext`.
    Vello {
        /// False if the tile holds more than one scene may.
        complete: bool,
        /// In how many bands to paint it.
        bands: u16,
        /// What earlier scenes of this tile already painted.
        painted: Option<Pixmap>,
    },
}

#[derive(Clone)]
pub(crate) struct CoverImage {
    name: Vec<u8>,
    ctm: Affine,
}

enum DirectSource {
    Pixmap(Arc<Pixmap>),
    StencilPixmap(Arc<Pixmap>),
    CachedLuma {
        data: Arc<Vec<u8>>,
        width: u32,
        height: u32,
    },
    CachedRgb {
        data: Arc<Vec<u8>>,
        width: u32,
        height: u32,
    },
    Decoded(Rc<DecodedRaster>),
    DecodedStencil {
        decoded: Rc<DecodedStencil>,
        color: [u8; 3],
    },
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
    OwnedStencilLuma {
        data: Vec<u8>,
        width: u32,
        height: u32,
        color: [u8; 3],
    },
}

impl DirectSource {
    fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Pixmap(p) | Self::StencilPixmap(p) => {
                (u32::from(p.width()), u32::from(p.height()))
            }
            Self::CachedLuma { width, height, .. } | Self::CachedRgb { width, height, .. } => {
                (*width, *height)
            }
            Self::Decoded(d) => match &**d {
                DecodedRaster::PackedGray(p) => (p.width, p.height),
                DecodedRaster::Standard { image, .. } => match image {
                    ImageData::Rgb(r) => (r.width, r.height),
                    ImageData::Luma(l) => (l.width, l.height),
                },
            },
            Self::DecodedStencil { decoded, .. } => (decoded.width(), decoded.height()),
            Self::OwnedLuma { width, height, .. }
            | Self::OwnedRgb { width, height, .. }
            | Self::OwnedStencilLuma { width, height, .. } => (*width, *height),
        }
    }

    fn is_stencil(&self) -> bool {
        matches!(
            self,
            Self::StencilPixmap(_) | Self::DecodedStencil { .. } | Self::OwnedStencilLuma { .. }
        )
    }

    /// Materialize into an `Arc<Pixmap>` (and optional crop translation when a
    /// huge unscaled decoded source exceeds `MAX_WHOLE_PIXMAP_BYTES`) if a
    /// subsequent draw forces `vello_cpu`.
    fn into_pixmap_for_vello(
        self,
        global: &GlobalState,
        target_w: u16,
        target_h: u16,
        transform: Affine,
    ) -> Option<(Arc<Pixmap>, Affine)> {
        let level = global.level;
        match self {
            Self::Pixmap(p) | Self::StencilPixmap(p) => Some((p, transform)),
            Self::CachedLuma {
                data,
                width,
                height,
            } => {
                let rgba = ImagePlanes::Luma(&data).expand(level, width, 0, 0, width, height);
                Some((
                    Arc::new(Pixmap::from_parts(
                        rgba,
                        width as u16,
                        height as u16,
                        PixelMetadata {
                            may_have_transparency: false,
                            ..Default::default()
                        },
                    )),
                    transform,
                ))
            }
            Self::CachedRgb {
                data,
                width,
                height,
            } => {
                let rgba = ImagePlanes::Rgb(&data).expand(level, width, 0, 0, width, height);
                Some((
                    Arc::new(Pixmap::from_parts(
                        rgba,
                        width as u16,
                        height as u16,
                        PixelMetadata {
                            may_have_transparency: false,
                            ..Default::default()
                        },
                    )),
                    transform,
                ))
            }
            Self::Decoded(d) => {
                let (w, h) = match &*d {
                    DecodedRaster::PackedGray(p) => (p.width, p.height),
                    DecodedRaster::Standard { image, .. } => match image {
                        ImageData::Rgb(r) => (r.width, r.height),
                        ImageData::Luma(l) => (l.width, l.height),
                    },
                };
                let full_bytes = (w as usize + 4) * (h as usize + 4) * 4;
                let whole = global.image_cache.borrow().fits(full_bytes);
                let (x0, y0, x1, y1) = if whole {
                    (0, 0, w, h)
                } else {
                    visible_image_region_for(target_w, target_h, transform, w, h)?
                };
                let (pw, ph) = (x1 - x0, y1 - y0);
                let rgba = match &*d {
                    DecodedRaster::PackedGray(p) => p.expand_rgba_region(x0, y0, x1, y1, None),
                    DecodedRaster::Standard { image, .. } => match image {
                        ImageData::Rgb(r) => {
                            ImagePlanes::Rgb(&r.data).expand(level, r.width, x0, y0, x1, y1)
                        }
                        ImageData::Luma(l) => {
                            ImagePlanes::Luma(&l.data).expand(level, l.width, x0, y0, x1, y1)
                        }
                    },
                };
                let final_transform = if whole {
                    transform
                } else {
                    transform * Affine::translate((f64::from(x0), f64::from(y0)))
                };
                Some((
                    Arc::new(Pixmap::from_parts(
                        rgba,
                        pw as u16,
                        ph as u16,
                        PixelMetadata {
                            may_have_transparency: false,
                            ..Default::default()
                        },
                    )),
                    final_transform,
                ))
            }
            Self::DecodedStencil { decoded, color } => {
                let (w, h) = (decoded.width(), decoded.height());
                let full_bytes = (w as usize + 4) * (h as usize + 4) * 4;
                let whole = global.image_cache.borrow().fits(full_bytes);
                let (x0, y0, x1, y1) = if whole {
                    (0, 0, w, h)
                } else {
                    visible_image_region_for(target_w, target_h, transform, w, h)?
                };
                let (pw, ph) = (x1 - x0, y1 - y0);
                let rgba = match &*decoded {
                    DecodedStencil::Packed(p) => p.expand_rgba_region(x0, y0, x1, y1, Some(color)),
                    DecodedStencil::Luma(l) => {
                        ImagePlanes::SolidAlpha(color, &l.data).expand(level, w, x0, y0, x1, y1)
                    }
                };
                let final_transform = if whole {
                    transform
                } else {
                    transform * Affine::translate((f64::from(x0), f64::from(y0)))
                };
                Some((
                    Arc::new(Pixmap::from_parts(
                        rgba,
                        pw as u16,
                        ph as u16,
                        PixelMetadata {
                            may_have_transparency: true,
                            ..Default::default()
                        },
                    )),
                    final_transform,
                ))
            }
            Self::OwnedLuma {
                data,
                width,
                height,
            } => {
                let rgba = ImagePlanes::Luma(&data).expand(level, width, 0, 0, width, height);
                Some((
                    Arc::new(Pixmap::from_parts(
                        rgba,
                        width as u16,
                        height as u16,
                        PixelMetadata {
                            may_have_transparency: false,
                            ..Default::default()
                        },
                    )),
                    transform,
                ))
            }
            Self::OwnedRgb {
                data,
                width,
                height,
            } => {
                let rgba = ImagePlanes::Rgb(&data).expand(level, width, 0, 0, width, height);
                Some((
                    Arc::new(Pixmap::from_parts(
                        rgba,
                        width as u16,
                        height as u16,
                        PixelMetadata {
                            may_have_transparency: false,
                            ..Default::default()
                        },
                    )),
                    transform,
                ))
            }
            Self::OwnedStencilLuma {
                data,
                width,
                height,
                color,
            } => {
                let rgba =
                    ImagePlanes::SolidAlpha(color, &data).expand(level, width, 0, 0, width, height);
                Some((
                    Arc::new(Pixmap::from_parts(
                        rgba,
                        width as u16,
                        height as u16,
                        PixelMetadata {
                            may_have_transparency: true,
                            ..Default::default()
                        },
                    )),
                    transform,
                ))
            }
        }
    }
}

struct CapturedImage {
    source: DirectSource,
    quality: ImageQuality,
    /// Transform mapping full (uncropped) logical image coordinates into device
    /// coordinates, matching `vello_cpu`'s `f32` stepping bit-for-bit even when
    /// `source` holds a cropped ROI.
    transform: Affine,
    /// Full (uncropped) logical image dimensions corresponding to `transform`.
    full_size: (u32, u32),
    /// Origin `(x0, y0)` of `source` inside `full_size` (`(0, 0)` when uncropped).
    crop_offset: (u32, u32),
    /// Full image rect in device coordinates (used for strip boundary matching
    /// and margin bounds).
    full_img_rect: Rect,
    /// Whether `full_img_rect` completely covers the effective clip rect.
    covers_clip: bool,
    /// Whether the transform is a 90°/270° quarter turn (`a == 0 && d == 0`).
    rot90: bool,
    /// Number of deferred no-op transparency groups open when captured.
    group_depth: u32,
    /// Optional cache entry to populate if materialized into `vello_cpu`.
    pending_drawn_cache: Option<(DrawnKey, Affine, Affine)>,
    /// Optional fallback decoded source when `source` was lazily ROI-resampled
    /// for a multi-tile `PackedBilevel` scan while `plan.whole` was true; used
    /// only if a subsequent visible draw forces `materialize_vello()` so
    /// `vello_cpu` receives the exact uncropped transform with zero ULP drift.
    vello_whole_fallback: Option<VelloWholeFallback>,
}

enum VelloWholeFallback {
    PackedRaster(Rc<DecodedRaster>),
    PackedStencil {
        decoded: Rc<DecodedStencil>,
        color: [u8; 3],
    },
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

/// `path` as a rectangle if it is exactly one closed, axis-aligned box.
fn axis_aligned_rect(path: &BezPath) -> Option<Rect> {
    let [PathEl::MoveTo(a), PathEl::LineTo(b), PathEl::LineTo(c), PathEl::LineTo(d), PathEl::ClosePath] =
        path.elements()
    else {
        return None;
    };
    let boxed = (a.y == b.y && b.x == c.x && c.y == d.y && d.x == a.x)
        || (a.x == b.x && b.y == c.y && c.x == d.x && d.y == a.y);
    boxed.then(|| Rect::from_points(*a, *c))
}

fn integral_rect(r: Rect) -> bool {
    [r.x0, r.y0, r.x1, r.y1]
        .iter()
        .all(|v| v.is_finite() && v.fract() == 0.0)
}

enum UserClip {
    Path(ClipPath),
    Rect(Rect),
}

struct ClipLevel {
    clip: UserClip,
    integral_clip: Option<Rect>,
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
    /// Proved whole-pixel clip before any user clips are pushed.
    base_integral_clip: Option<Rect>,
    /// Axis-aligned mapped crop box usable by the direct blitter (on `OpaqueWhite`),
    /// or `None` when no crop clip is active. `direct_allowed` is `false` if the
    /// crop clip cannot be handled directly.
    direct_crop_rect: Option<Rect>,
    direct_allowed: bool,
    /// User clip paths/rects pushed while in `DirectState::Vello`, each keeping
    /// the accumulated proved whole-pixel clip at its stack depth.
    clips: Vec<ClipLevel>,
    /// The tile so far, if it took more than one scene.
    painted: Option<Pixmap>,
    /// Set if the page blends with its backdrop. See [`RenderCache::blends`].
    blends: &'a Cell<bool>,
    /// Stack of transparency groups pushed while in `DirectState::Vello`:
    /// `true` = no-op group `(opacity == 1.0, mask == None, Normal)`, `false` = non-trivial.
    vello_groups: Vec<bool>,
    /// Set if an image XObject failed to decode (used to bail out of the
    /// cover-image fast path so prior page content still renders).
    decode_failed: bool,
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
        blends: &'a Cell<bool>,
    ) -> Self {
        let [a, b, c, d, _, _] = transform.as_coeffs();
        let axis_aligned = (b == 0.0 && c == 0.0) || (a == 0.0 && d == 0.0);
        let (crop_box_clip, direct_crop_rect, direct_allowed) = if clip_crop_box {
            let can_direct_crop = background == TileBackground::OpaqueWhite && axis_aligned;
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

        let target = Rect::new(0.0, 0.0, f64::from(width), f64::from(height));
        let base_integral_clip = match crop_box_clip {
            None => Some(target),
            Some((clip_transform, rect)) => {
                let [ca, cb, cc, cd, _, _] = clip_transform.as_coeffs();
                let mapped = clip_transform.transform_rect_bbox(rect);
                if ((cb == 0.0 && cc == 0.0) || (ca == 0.0 && cd == 0.0)) && integral_rect(mapped) {
                    Some(target.intersect(mapped))
                } else {
                    None
                }
            }
        };

        Self {
            global,
            ctx_slot,
            soft_mask_cache: FxHashMap::default(),
            width,
            height,
            background,
            crop_box_clip,
            base_integral_clip,
            direct_crop_rect,
            direct_allowed,
            clips: Vec::new(),
            painted: None,
            blends,
            vello_groups: Vec::new(),
            decode_failed: false,
            state: DirectState::Clean { noop_groups: 0 },
        }
    }

    #[inline]
    fn target_rect(&self) -> Rect {
        Rect::new(0.0, 0.0, f64::from(self.width), f64::from(self.height))
    }

    #[inline]
    fn misses_target(&self, bbox: Rect) -> bool {
        !bbox.overlaps(self.target_rect())
    }

    /// Ensure `vello_cpu::RenderContext` is initialized and contains any
    /// previously deferred crop clip, captured image, and open no-op groups.
    fn materialize_vello(&mut self) {
        if matches!(self.state, DirectState::Vello) {
            return;
        }
        let prev = std::mem::replace(&mut self.state, DirectState::Vello);
        self.clips.clear();
        self.painted = None;
        self.global.load.painted();
        self.vello_groups.clear();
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
                    self.vello_groups.push(true);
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
                let is_stencil = image.source.is_stencil();
                let materialized = if let Some(fallback) = image.vello_whole_fallback {
                    let (w, h) = image.full_size;
                    match fallback {
                        VelloWholeFallback::PackedRaster(decoded) => {
                            let DecodedRaster::PackedGray(packed) = &*decoded else {
                                unreachable!("only PackedGray uses PackedRaster fallback");
                            };
                            let resized = resample_packed_bilevel_hermite_region(
                                self.global.level,
                                &self.global.hermite_cache,
                                packed,
                                w,
                                h,
                                None,
                                &self.global.bands.budget.stop,
                            )
                            .unwrap_or_else(|| {
                                let full = expand_packed_to_luma(packed);
                                let full_luma = hayro_interpret::LumaData {
                                    data: full,
                                    width: packed.width,
                                    height: packed.height,
                                    interpolate: packed.interpolate,
                                    scale_factors: packed.scale_factors,
                                };
                                let plan = plan_packed_at(
                                    self.global,
                                    image.transform,
                                    false,
                                    packed,
                                    false,
                                );
                                match resize_planes_with(
                                    self.global,
                                    &RenderImageData::Luma(&full_luma),
                                    None,
                                    &ImagePlan {
                                        size: (w, h),
                                        ..plan
                                    },
                                ) {
                                    Planes::Luma(data) => data,
                                    _ => unreachable!(),
                                }
                            });
                            let rgba = ImagePlanes::Luma(&resized).expand(
                                self.global.level,
                                w,
                                0,
                                0,
                                w,
                                h,
                            );
                            Some((
                                Arc::new(Pixmap::from_parts(
                                    rgba,
                                    w as u16,
                                    h as u16,
                                    PixelMetadata {
                                        may_have_transparency: false,
                                        ..Default::default()
                                    },
                                )),
                                image.transform,
                            ))
                        }
                        VelloWholeFallback::PackedStencil { decoded, color } => {
                            let DecodedStencil::Packed(packed) = &*decoded else {
                                unreachable!("only Packed uses PackedStencil fallback");
                            };
                            let resized = resample_packed_bilevel_hermite_region(
                                self.global.level,
                                &self.global.hermite_cache,
                                packed,
                                w,
                                h,
                                None,
                                &self.global.bands.budget.stop,
                            )
                            .unwrap_or_else(|| {
                                let full = expand_packed_to_luma(packed);
                                let full_luma = hayro_interpret::LumaData {
                                    data: full,
                                    width: packed.width,
                                    height: packed.height,
                                    interpolate: packed.interpolate,
                                    scale_factors: packed.scale_factors,
                                };
                                let solid = SolidColorImage {
                                    color,
                                    width: packed.width,
                                    height: packed.height,
                                    interpolate: packed.interpolate,
                                };
                                let plan = plan_packed_at(
                                    self.global,
                                    image.transform,
                                    false,
                                    packed,
                                    true,
                                );
                                match resize_planes_with(
                                    self.global,
                                    &RenderImageData::Solid(solid),
                                    Some(&full_luma),
                                    &ImagePlan {
                                        size: (w, h),
                                        ..plan
                                    },
                                ) {
                                    Planes::SolidAlpha(_, data) => data,
                                    _ => unreachable!(),
                                }
                            });
                            let rgba = ImagePlanes::SolidAlpha(color, &resized).expand(
                                self.global.level,
                                w,
                                0,
                                0,
                                w,
                                h,
                            );
                            Some((
                                Arc::new(Pixmap::from_parts(
                                    rgba,
                                    w as u16,
                                    h as u16,
                                    PixelMetadata {
                                        may_have_transparency: true,
                                        ..Default::default()
                                    },
                                )),
                                image.transform,
                            ))
                        }
                    }
                } else {
                    let vello_transform = if image.crop_offset == (0, 0) {
                        image.transform
                    } else {
                        image.transform
                            * Affine::translate((
                                f64::from(image.crop_offset.0),
                                f64::from(image.crop_offset.1),
                            ))
                    };
                    image.source.into_pixmap_for_vello(
                        self.global,
                        self.width,
                        self.height,
                        vello_transform,
                    )
                };
                if let Some((pixmap, draw_transform)) = materialized {
                    if draw_transform == image.transform {
                        if let Some((key, scale, additional)) = image.pending_drawn_cache {
                            self.global.image_cache.borrow_mut().insert_drawn(
                                key,
                                DrawnImage {
                                    pixels: DrawnPixels::Pixmap(pixmap.clone()),
                                    quality: image.quality,
                                    may_have_transparency: is_stencil,
                                    scale,
                                    additional,
                                },
                            );
                        }
                    }
                    ctx.reset_mask();
                    ctx.set_blend_mode(convert_blend_mode(BlendMode::Normal));
                    ctx.set_paint_transform(Affine::IDENTITY);
                    ctx.set_aliasing_threshold(Some(1));
                    let old_rule = *ctx.fill_rule();
                    if is_stencil {
                        ctx.set_fill_rule(Fill::NonZero);
                    }
                    let mut renderer = Renderer::new(ctx, self.global);
                    renderer.draw_pixmap(pixmap, image.quality, draw_transform);
                    if is_stencil {
                        ctx.set_fill_rule(old_rule);
                    }
                    ctx.set_aliasing_threshold(self.global.aliasing_threshold);
                }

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
                self.vello_groups
                    .extend(std::iter::repeat_n(true, noop_groups as usize));
            }
            DirectState::Vello => unreachable!(),
        }
    }

    // Vello intersects a layer's clip with the current path clip. Applying
    // fractional coverage twice changes pixels; binary rectangles are safe.
    // Maintained per clip-stack level in O(1) instead of walking `self.clips`
    // on every draw.
    #[inline]
    fn known_integral_clip(&self) -> Option<Rect> {
        self.clips
            .last()
            .map_or(self.base_integral_clip, |level| level.integral_clip)
    }

    #[cfg(test)]
    fn recompute_known_integral_clip(&self) -> Option<Rect> {
        let mut result = self.base_integral_clip?;
        for level in &self.clips {
            match &level.clip {
                UserClip::Rect(rect) if integral_rect(*rect) => result = result.intersect(*rect),
                UserClip::Path(clip) => {
                    let rect = axis_aligned_rect(&clip.path).filter(|rect| integral_rect(*rect))?;
                    result = result.intersect(rect);
                }
                UserClip::Rect(_) => return None,
            }
        }
        Some(result)
    }

    #[inline]
    fn with_renderer<R>(&mut self, f: impl FnOnce(&mut Renderer<'_>) -> R) -> R {
        self.materialize_vello();
        let bounded_alpha_clip = self.known_integral_clip();
        let ctx = self.ctx_slot.as_mut().expect("vello context initialized");
        let mut renderer = Renderer::new(ctx, self.global);
        renderer.bounded_alpha_clip = bounded_alpha_clip;
        #[cfg(test)]
        if bounded_alpha_clip.is_none() {
            renderer.alpha_fallback_reason = super::AlphaFallbackReason::FractionalClip;
        }
        std::mem::swap(&mut renderer.soft_mask_cache, &mut self.soft_mask_cache);
        let result = f(&mut renderer);
        std::mem::swap(&mut renderer.soft_mask_cache, &mut self.soft_mask_cache);
        result
    }

    /// A draw that blends with its backdrop only sees that of its own scene. If
    /// one comes after an earlier part was painted, the tile is drawn again in
    /// whole scenes.
    fn note_blend(&self, blend_mode: BlendMode) {
        if blend_mode != BlendMode::Normal && self.vello_groups.is_empty() {
            self.blends.set(true);
            if self.painted.is_some() {
                self.global.load.give_up();
            }
        }
    }

    fn with_drawing(&mut self, blend_mode: BlendMode, draw: impl FnOnce(&mut Renderer<'_>)) {
        if self.global.load.overflowed() {
            return;
        }
        self.note_blend(blend_mode);
        self.with_renderer(draw);
        self.paint_large_scene();
    }

    fn paint_large_scene(&mut self) {
        if self.global.load.wants_painting() && self.vello_groups.is_empty() && !self.blends.get() {
            self.paint_scene();
        }
    }

    /// Paints the scene so far into the tile and opens the next one under the
    /// same clips. The rasterizer continues on the 8-bit pixels it wrote, so
    /// the tile does not change.
    fn paint_scene(&mut self) {
        if let Err(error) = self.global.bands.budget.check() {
            self.global.bands.fail(error);
            self.global.load.give_up();
            return;
        }
        let ctx = self.ctx_slot.as_mut().expect("vello context initialized");
        crate::paint(
            ctx,
            &mut self.painted,
            self.background,
            &mut Resources::default(),
            self.global.load.bands(),
            &self.global.bands.budget.stop,
        );
        let state = ctx.save_current_state();
        ctx.reset();
        ctx.set_aliasing_threshold(self.global.aliasing_threshold);
        if let Some((clip_transform, crop_box)) = self.crop_box_clip {
            ctx.set_transform(clip_transform);
            ctx.push_clip_rect(&crop_box);
        }
        let mut renderer = Renderer::new(ctx, self.global);
        for level in &self.clips {
            match &level.clip {
                UserClip::Path(path) => renderer.push_clip_path(path),
                UserClip::Rect(rect) => renderer.push_clip_rect(rect),
            }
        }
        ctx.restore_state(state);
        self.global.load.painted();
    }

    /// Returns `Some((covers_clip, rot90))` if an image with `(quality, transform, full_img_rect)`
    /// can be rendered directly without `vello_cpu`.
    fn qualify_direct(
        &self,
        quality: ImageQuality,
        transform: Affine,
        full_img_rect: Rect,
        require_full_tile: bool,
        is_stencil: bool,
    ) -> Option<(bool, bool)> {
        if !self.direct_allowed {
            return None;
        }
        let [a, b, c, d, _, _] = transform.as_coeffs();
        let rot90 = if b == 0.0 && c == 0.0 {
            false
        } else if a == 0.0 && d == 0.0 && b != 0.0 && c != 0.0 && !is_stencil {
            true
        } else {
            return None;
        };
        if effective_quality(quality, transform) != ImageQuality::Low {
            return None;
        }
        if !transform.inverse().is_finite() {
            return None;
        }
        if is_stencil {
            if self.background != TileBackground::OpaqueWhite {
                return None;
            }
            if let Some(crop) = self.direct_crop_rect {
                // Keep stencil direct-blit strictly exact by avoiding fractional
                // crop-clip blending on semi-transparent stencil edge pixels.
                if !rect_has_integer_edges(crop) {
                    return None;
                }
            }
        }
        let target = self.target_rect();
        let clip = self.direct_crop_rect.unwrap_or(target);
        // `aliasing_threshold = Some(1)` snaps coverage >= 0.5/255 (~0.002 px)
        // to 255, so a 1e-5 px tolerance handles `f64` matrix round-trip error
        // (e.g. `scale * (1/scale) = 0.9999999999999999`) with 200x margin.
        const EPS: f64 = 1e-5;
        let covers_clip = full_img_rect.x0 <= clip.x0 + EPS
            && full_img_rect.y0 <= clip.y0 + EPS
            && full_img_rect.x1 >= clip.x1 - EPS
            && full_img_rect.y1 >= clip.y1 - EPS;
        if covers_clip {
            return Some((true, rot90));
        }
        if require_full_tile || rot90 {
            return None;
        }
        // Margined image inside the tile: `aliasing_threshold = Some(1)` snaps
        // every pixel with overlap >= 0.5/255 to opaque (255). Requiring
        // `img_edges_safe` (0.0 or [0.05..=0.95]) guarantees even corner pixels
        // have area >= 0.0025 > 0.5/255 so image edges are exact binary bounds.
        if let Some(crop) = self.direct_crop_rect {
            if full_img_rect.x0 < crop.x0.ceil()
                || full_img_rect.y0 < crop.y0.ceil()
                || full_img_rect.x1 > crop.x1.floor()
                || full_img_rect.y1 > crop.y1.floor()
            {
                return None;
            }
        }
        let vis = full_img_rect.intersect(clip);
        if vis.is_zero_area() || !img_edges_safe(vis) {
            return None;
        }
        Some((false, false))
    }

    fn jpeg_prefix(
        &self,
        r: &hayro_interpret::RasterImage<'_>,
        key: super::image_cache::ImageKey,
        transform: Affine,
        group_depth: u32,
        require_full_tile: bool,
    ) -> Option<CapturedImage> {
        use crate::bands::{jpeg, Layout, Samples};
        use zune_jpeg::ScanlineReadStatus;
        let g = self.global;
        let cache = &g.image_cache;
        let height = cache.borrow().view_rows;
        if height == 0 || !cache.borrow().hold {
            return None;
        }
        let layout = Layout::plane(r.stream().dict(), true)?;
        if !layout.is_jpeg() || layout.samples != Samples::Rgb || !r.is_identity_rgb() {
            return None;
        }
        let (w, h) = (r.width(), r.height());
        let interpolate = r.interpolate() || g.force_image_interpolation;
        let plan = super::image::plan_raster(g, transform, false, (w, h), interpolate, false, 3);
        let (dw, dh) = plan.size;
        let transform = transform * plan.additional_transform;
        if plan.whole || dh >= h || dw >= w || transform.as_coeffs()[3] <= 0.0 {
            return None;
        }
        let rect = transform.transform_rect_bbox(Rect::new(0., 0., dw.into(), dh.into()));
        let (covers_clip, rot90) =
            self.qualify_direct(plan.quality, transform, rect, require_full_tile, false)?;
        let visible = |n| visible_image_region_for(self.width, n, transform, dw, dh);
        let end = visible(height)?.3;
        if end * 4 > dh * 3 {
            return None;
        }
        let crop @ (x, y, right, bottom) = visible(self.height)?;
        let weights = &g.hermite_cache;
        let rows = weights
            .borrow_mut()
            .get_or_build(h as usize, dh as usize, false)?
            .rows_through(end as usize);
        let stride = w as usize * 3;
        let stop = &g.bands.budget.stop;
        let mut cache = cache.borrow_mut();
        let src = cache.prefix(key, rows.checked_mul(stride)?, |mut out| {
            let data = r.stream().raw_data();
            if !data.ends_with(&[0xff, 0xd9]) {
                return None;
            }
            let mut decoder = jpeg::decoder(&data, layout, stop).ok()?;
            let mut scan = decoder.scanline_output();
            while !out.is_empty() {
                match scan.read_scanlines(out, stride).ok()? {
                    ScanlineReadStatus::RowsProcessed { rows } if rows > 0 && !stop.wanted() => {
                        out = &mut out[rows * stride..]
                    }
                    _ => return None,
                }
            }
            Some(())
        })?;
        let data = resample_rgb_hermite_region(g.level, weights, src, w, h, dw, dh, crop)?;
        Some(CapturedImage {
            source: DirectSource::OwnedRgb {
                data,
                width: right - x,
                height: bottom - y,
            },
            quality: plan.quality,
            transform,
            full_size: plan.size,
            crop_offset: (x, y),
            full_img_rect: rect,
            covers_clip,
            rot90,
            group_depth,
            pending_drawn_cache: None,
            vello_whole_fallback: None,
        })
    }

    fn handle_raster_direct(
        &mut self,
        r: hayro_interpret::RasterImage<'_>,
        props: ImageDrawProps<'_>,
        noop_groups: u32,
        require_full_tile: bool,
    ) {
        let local = Rect::new(0.0, 0.0, f64::from(r.width()), f64::from(r.height()));
        if self.misses_target(props.transform.transform_rect_bbox(local)) {
            return;
        }
        let [a, b, c, d, _, _] = props.transform.as_coeffs();
        let axis_aligned = (b == 0.0 && c == 0.0) || (a == 0.0 && d == 0.0);
        if !self.direct_allowed
            || props.soft_mask.is_some()
            || props.blend_mode != BlendMode::Normal
            || !axis_aligned
            || self.global.bands.layout(r.stream()).is_some()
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
            let (dw, dh) = (
                u32::from(drawn.pixels.width()),
                u32::from(drawn.pixels.height()),
            );
            let full_img_rect = final_transform.transform_rect_bbox(Rect::new(
                0.0,
                0.0,
                f64::from(dw),
                f64::from(dh),
            ));
            if !drawn.may_have_transparency {
                if let Some((covers_clip, rot90)) = self.qualify_direct(
                    drawn.quality,
                    final_transform,
                    full_img_rect,
                    require_full_tile,
                    false,
                ) {
                    let source = match &drawn.pixels {
                        DrawnPixels::Pixmap(p) => DirectSource::Pixmap(p.clone()),
                        DrawnPixels::Luma {
                            data,
                            width,
                            height,
                        } => DirectSource::CachedLuma {
                            data: data.clone(),
                            width: u32::from(*width),
                            height: u32::from(*height),
                        },
                        DrawnPixels::Rgb {
                            data,
                            width,
                            height,
                        } => DirectSource::CachedRgb {
                            data: data.clone(),
                            width: u32::from(*width),
                            height: u32::from(*height),
                        },
                    };
                    self.state = DirectState::Captured {
                        noop_groups,
                        min_groups_since_capture: noop_groups,
                        image: Box::new(CapturedImage {
                            source,
                            quality: drawn.quality,
                            transform: final_transform,
                            full_size: (dw, dh),
                            crop_offset: (0, 0),
                            full_img_rect,
                            covers_clip,
                            rot90,
                            group_depth: noop_groups,
                            pending_drawn_cache: None,
                            vello_whole_fallback: None,
                        }),
                    };
                    return;
                }
            }
            self.with_renderer(|renderer| {
                renderer.draw_cached_drawn_raster(&props, &drawn);
            });
            return;
        }

        let cached = key.and_then(|key| self.global.image_cache.borrow_mut().decoded(key));
        let decoded = match cached {
            Some(decoded) => decoded,
            None => {
                let prefix = |k| self.jpeg_prefix(&r, k, transform, noop_groups, require_full_tile);
                if let Some(image) = key.and_then(prefix) {
                    self.state = DirectState::Captured {
                        noop_groups,
                        min_groups_since_capture: noop_groups,
                        image: Box::new(image),
                    };
                    return;
                }
                self.global.image_cache.borrow_mut().discard_prefix();
                let Some(decoded) = decode_raster_for_cache(self.global, &r, target) else {
                    if !self.global.bands.budget.stop.happened() {
                        self.decode_failed = true;
                    }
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

        let qualified = (!plan.may_have_transparency && !plan.padded).then(|| {
            self.qualify_direct(
                plan.quality,
                image_transform,
                full_img_rect,
                require_full_tile,
                false,
            )
        });
        let Some(Some((covers_clip, rot90))) = qualified else {
            self.with_renderer(|renderer| {
                renderer.draw_already_decoded_raster(&props, decoded, drawn_key);
            });
            return;
        };

        let capture = |source, crop_offset, pending_drawn_cache, vello_whole_fallback| {
            DirectState::Captured {
                noop_groups,
                min_groups_since_capture: noop_groups,
                image: Box::new(CapturedImage {
                    source,
                    quality: plan.quality,
                    transform: image_transform,
                    full_size: plan.size,
                    crop_offset,
                    full_img_rect,
                    covers_clip,
                    rot90,
                    group_depth: noop_groups,
                    pending_drawn_cache,
                    vello_whole_fallback,
                }),
            }
        };

        // Branch 1: Unscaled (!plan.needs_resize) -> sample directly from decoded
        // planes without allocating an intermediate RGBA8 Pixmap.
        if !plan.needs_resize {
            let pending_drawn_cache = if plan.whole {
                drawn_key.map(|k| (k, scale, plan.additional_transform))
            } else {
                None
            };
            self.state = capture(
                DirectSource::Decoded(decoded),
                (0, 0),
                pending_drawn_cache,
                None,
            );
            return;
        }

        // For large multi-tile packed bilevel scans, resample only the visible
        // tile ROI directly from the compact 1-bit `PackedBilevel` cached in
        // `decoded` rather than eagerly resampling and RGBA-expanding the whole
        // page on the first tile. If a subsequent visible draw forces
        // `materialize_vello()`, `vello_whole_fallback` still produces the exact
        // uncropped pixmap with zero ULP drift.
        let tile_pixels = usize::from(self.width) * usize::from(self.height);
        let dst_pixels = plan.size.0 as usize * plan.size.1 as usize;
        let use_packed_roi = matches!(&*decoded, DecodedRaster::PackedGray(_))
            && dst_pixels > 512 * 512
            && dst_pixels > tile_pixels.saturating_mul(2);

        // Branch 2: Downscaled & whole -> resample, optionally cache drawn Pixmap
        // for fast subsequent pan tiles at this zoom, and capture.
        if plan.whole && !use_packed_roi {
            let (w, h) = plan.size;
            let resized = match &*decoded {
                DecodedRaster::PackedGray(packed) => {
                    let luma = resample_packed_bilevel_hermite_region(
                        self.global.level,
                        &self.global.hermite_cache,
                        packed,
                        w,
                        h,
                        None,
                        &self.global.bands.budget.stop,
                    )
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

            const EPS: f64 = 1e-5;
            let single_tile_covers_image = full_img_rect.x0 >= -EPS
                && full_img_rect.y0 >= -EPS
                && full_img_rect.x1 <= f64::from(self.width) + EPS
                && full_img_rect.y1 <= f64::from(self.height) + EPS;
            let key_pair = drawn_key.map(|k| (k, scale));
            let bpp = plan.compact_bpp;
            let drawn_bytes = w as usize * h as usize * bpp;
            let keep_decoded_only = single_tile_covers_image
                && key_pair.is_some_and(|(k, _)| {
                    !self
                        .global
                        .image_cache
                        .borrow()
                        .can_retain_decoded_with_drawn(k.image(), drawn_bytes)
                });

            let source = if let Some((k, s)) = key_pair.filter(|_| !keep_decoded_only) {
                release_decoded_if_needed(self.global, Some((k, s)), &plan, bpp);
                drop(decoded);
                if bpp < 4 {
                    match resized {
                        Planes::Luma(vec) => {
                            let data = Arc::new(vec);
                            self.global.image_cache.borrow_mut().insert_drawn(
                                k,
                                DrawnImage {
                                    pixels: DrawnPixels::Luma {
                                        data: data.clone(),
                                        width: w as u16,
                                        height: h as u16,
                                    },
                                    quality: plan.quality,
                                    may_have_transparency: false,
                                    scale: s,
                                    additional: plan.additional_transform,
                                },
                            );
                            DirectSource::CachedLuma {
                                data,
                                width: w,
                                height: h,
                            }
                        }
                        Planes::Rgb(vec) => {
                            let data = Arc::new(vec);
                            self.global.image_cache.borrow_mut().insert_drawn(
                                k,
                                DrawnImage {
                                    pixels: DrawnPixels::Rgb {
                                        data: data.clone(),
                                        width: w as u16,
                                        height: h as u16,
                                    },
                                    quality: plan.quality,
                                    may_have_transparency: false,
                                    scale: s,
                                    additional: plan.additional_transform,
                                },
                            );
                            DirectSource::CachedRgb {
                                data,
                                width: w,
                                height: h,
                            }
                        }
                        _ => unreachable!(),
                    }
                } else {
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
                            pixels: DrawnPixels::Pixmap(pixmap.clone()),
                            quality: plan.quality,
                            may_have_transparency: false,
                            scale: s,
                            additional: plan.additional_transform,
                        },
                    );
                    DirectSource::Pixmap(pixmap)
                }
            } else {
                drop(decoded);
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

            self.state = capture(source, (0, 0), None, None);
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

        let source_opt = match &*decoded {
            DecodedRaster::PackedGray(packed) => resample_packed_bilevel_hermite_region(
                self.global.level,
                &self.global.hermite_cache,
                packed,
                plan.size.0,
                plan.size.1,
                Some((x0, y0, x1, y1)),
                &self.global.bands.budget.stop,
            )
            .map(|data| DirectSource::OwnedLuma {
                data,
                width: crop_w,
                height: crop_h,
            }),
            DecodedRaster::Standard { image, .. } => match image {
                ImageData::Luma(luma) => resample_luma_hermite_region(
                    self.global.level,
                    &self.global.hermite_cache,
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
                ImageData::Rgb(rgb) => resample_rgb_hermite_region(
                    self.global.level,
                    &self.global.hermite_cache,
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

        let vello_whole_fallback =
            (use_packed_roi && plan.whole).then_some(VelloWholeFallback::PackedRaster(decoded));
        let pending_drawn_cache = if use_packed_roi && plan.whole {
            drawn_key.map(|k| (k, scale, plan.additional_transform))
        } else {
            None
        };
        self.state = capture(source, (x0, y0), pending_drawn_cache, vello_whole_fallback);
    }

    fn handle_stencil_while_clean<'b>(
        &mut self,
        s: hayro_interpret::StencilImage<'b, '_>,
        props: ImageDrawProps<'b>,
        noop_groups: u32,
    ) {
        let local = Rect::new(0.0, 0.0, f64::from(s.width()), f64::from(s.height()));
        if self.misses_target(props.transform.transform_rect_bbox(local)) {
            return;
        }
        let [_, b, c, _, _, _] = props.transform.as_coeffs();
        let solid_rgb = match s.paint() {
            Paint::Color(col) => {
                let rgba = col.to_rgba().to_rgba8();
                (rgba[3] == 255).then_some([rgba[0], rgba[1], rgba[2]])
            }
            Paint::Pattern(_) => None,
        };
        let Some(rgb) = solid_rgb else {
            self.with_renderer(|renderer| {
                renderer.draw_pdf_image(hayro_interpret::Image::Stencil(s), props);
            });
            return;
        };
        if !self.direct_allowed
            || self.background != TileBackground::OpaqueWhite
            || props.soft_mask.is_some()
            || props.blend_mode != BlendMode::Normal
            || b != 0.0
            || c != 0.0
        {
            self.with_renderer(|renderer| {
                renderer.draw_pdf_image(hayro_interpret::Image::Stencil(s), props);
            });
            return;
        }

        let transform = props.transform;
        let (x, y) = x_y_advances(&transform);
        let target_width = (x.length() * f64::from(s.width())).ceil() as u32;
        let target_height = (y.length() * f64::from(s.height())).ceil() as u32;
        let target = (target_width, target_height);

        let key = self.global.image_cache.borrow_mut().stencil_key(&s, target);
        let drawn_key = key.map(|k| DrawnKey::new_stencil(k, transform, rgb, false));
        let drawn = drawn_key.and_then(|k| self.global.image_cache.borrow_mut().drawn(k));
        if let Some(drawn) = drawn {
            let final_transform = transform * drawn.scale * drawn.additional;
            let (dw, dh) = (
                u32::from(drawn.pixels.width()),
                u32::from(drawn.pixels.height()),
            );
            let full_img_rect = final_transform.transform_rect_bbox(Rect::new(
                0.0,
                0.0,
                f64::from(dw),
                f64::from(dh),
            ));
            if let DrawnPixels::Pixmap(pixmap) = &drawn.pixels {
                if let Some((covers_clip, rot90)) =
                    self.qualify_direct(drawn.quality, final_transform, full_img_rect, false, true)
                {
                    self.state = DirectState::Captured {
                        noop_groups,
                        min_groups_since_capture: noop_groups,
                        image: Box::new(CapturedImage {
                            source: DirectSource::StencilPixmap(pixmap.clone()),
                            quality: drawn.quality,
                            transform: final_transform,
                            full_size: (dw, dh),
                            crop_offset: (0, 0),
                            full_img_rect,
                            covers_clip,
                            rot90,
                            group_depth: noop_groups,
                            pending_drawn_cache: None,
                            vello_whole_fallback: None,
                        }),
                    };
                    return;
                }
            }
            self.with_renderer(|renderer| {
                renderer.draw_cached_drawn_stencil(&props, &drawn);
            });
            return;
        }

        let cached = key.and_then(|k| self.global.image_cache.borrow_mut().decoded_stencil(k));
        let decoded = match cached {
            Some(decoded) => decoded,
            None => {
                let Some(decoded) = decode_stencil_for_cache(self.global, &s, target) else {
                    return;
                };
                match key {
                    Some(k) => self
                        .global
                        .image_cache
                        .borrow_mut()
                        .insert_decoded_stencil(k, decoded),
                    None => Rc::new(decoded),
                }
            }
        };

        let (sx, sy) = decoded.scale_factors();
        let scale = Affine::scale_non_uniform(f64::from(sx), f64::from(sy));
        let cur_transform = transform * scale;

        let plan_opt = match &*decoded {
            DecodedStencil::Packed(packed) => Some(plan_packed_at(
                self.global,
                cur_transform,
                false,
                packed,
                true,
            )),
            DecodedStencil::Luma(luma) => {
                let solid = SolidColorImage {
                    color: rgb,
                    width: luma.width,
                    height: luma.height,
                    interpolate: luma.interpolate,
                };
                plan_image_at(
                    self.global,
                    cur_transform,
                    false,
                    &RenderImageData::Solid(solid),
                    Some(luma),
                )
            }
        };
        let Some(plan) = plan_opt else {
            self.with_renderer(|renderer| {
                renderer.draw_already_decoded_stencil(&props, decoded, rgb, drawn_key);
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
        let qualified = (!plan.padded).then(|| {
            self.qualify_direct(plan.quality, image_transform, full_img_rect, false, true)
        });
        let Some(Some((covers_clip, rot90))) = qualified else {
            self.with_renderer(|renderer| {
                renderer.draw_already_decoded_stencil(&props, decoded, rgb, drawn_key);
            });
            return;
        };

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
                    source: DirectSource::DecodedStencil {
                        decoded,
                        color: rgb,
                    },
                    quality: plan.quality,
                    transform: image_transform,
                    full_size: plan.size,
                    crop_offset: (0, 0),
                    full_img_rect,
                    covers_clip,
                    rot90,
                    group_depth: noop_groups,
                    pending_drawn_cache,
                    vello_whole_fallback: None,
                }),
            };
            return;
        }

        let tile_pixels = usize::from(self.width) * usize::from(self.height);
        let dst_pixels = plan.size.0 as usize * plan.size.1 as usize;
        let use_packed_roi = matches!(&*decoded, DecodedStencil::Packed(_))
            && dst_pixels > 512 * 512
            && dst_pixels > tile_pixels.saturating_mul(2);

        if plan.whole && !use_packed_roi {
            let (w, h) = plan.size;
            let resized_alpha = match &*decoded {
                DecodedStencil::Packed(packed) => resample_packed_bilevel_hermite_region(
                    self.global.level,
                    &self.global.hermite_cache,
                    packed,
                    w,
                    h,
                    None,
                    &self.global.bands.budget.stop,
                )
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
                }),
                DecodedStencil::Luma(luma) => {
                    match resize_planes_with(self.global, &RenderImageData::Luma(luma), None, &plan)
                    {
                        Planes::Luma(data) => data,
                        _ => unreachable!(),
                    }
                }
            };
            let key_pair = drawn_key.map(|k| (k, scale));
            release_decoded_if_needed(self.global, key_pair, &plan, 4);
            drop(decoded);

            let source = if let Some((k, s)) = key_pair {
                let rgba = ImagePlanes::SolidAlpha(rgb, &resized_alpha).expand(
                    self.global.level,
                    w,
                    0,
                    0,
                    w,
                    h,
                );
                let pixmap = Arc::new(Pixmap::from_parts(
                    rgba,
                    w as u16,
                    h as u16,
                    PixelMetadata {
                        may_have_transparency: true,
                        ..Default::default()
                    },
                ));
                self.global.image_cache.borrow_mut().insert_drawn(
                    k,
                    DrawnImage {
                        pixels: DrawnPixels::Pixmap(pixmap.clone()),
                        quality: plan.quality,
                        may_have_transparency: true,
                        scale: s,
                        additional: plan.additional_transform,
                    },
                );
                DirectSource::StencilPixmap(pixmap)
            } else {
                DirectSource::OwnedStencilLuma {
                    data: resized_alpha,
                    width: w,
                    height: h,
                    color: rgb,
                }
            };
            self.state = DirectState::Captured {
                noop_groups,
                min_groups_since_capture: noop_groups,
                image: Box::new(CapturedImage {
                    source,
                    quality: plan.quality,
                    transform: image_transform,
                    full_size: plan.size,
                    crop_offset: (0, 0),
                    full_img_rect,
                    covers_clip,
                    rot90,
                    group_depth: noop_groups,
                    pending_drawn_cache: None,
                    vello_whole_fallback: None,
                }),
            };
            return;
        }

        // Branch 3: Downscaled stencil ROI.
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
        let alpha_opt = match &*decoded {
            DecodedStencil::Packed(packed) => resample_packed_bilevel_hermite_region(
                self.global.level,
                &self.global.hermite_cache,
                packed,
                plan.size.0,
                plan.size.1,
                Some((x0, y0, x1, y1)),
                &self.global.bands.budget.stop,
            ),
            DecodedStencil::Luma(luma) => resample_luma_hermite_region(
                self.global.level,
                &self.global.hermite_cache,
                &luma.data,
                luma.width,
                luma.height,
                plan.size.0,
                plan.size.1,
                (x0, y0, x1, y1),
            ),
        };
        let Some(data) = alpha_opt else {
            self.with_renderer(|renderer| {
                renderer.draw_already_decoded_stencil(&props, decoded, rgb, drawn_key);
            });
            return;
        };
        let vello_whole_fallback =
            (use_packed_roi && plan.whole).then_some(VelloWholeFallback::PackedStencil {
                decoded,
                color: rgb,
            });
        let pending_drawn_cache = if use_packed_roi && plan.whole {
            drawn_key.map(|k| (k, scale, plan.additional_transform))
        } else {
            None
        };
        self.state = DirectState::Captured {
            noop_groups,
            min_groups_since_capture: noop_groups,
            image: Box::new(CapturedImage {
                source: DirectSource::OwnedStencilLuma {
                    data,
                    width: crop_w,
                    height: crop_h,
                    color: rgb,
                },
                quality: plan.quality,
                transform: image_transform,
                full_size: plan.size,
                crop_offset: (x0, y0),
                full_img_rect,
                covers_clip,
                rot90,
                group_depth: noop_groups,
                pending_drawn_cache,
                vello_whole_fallback,
            }),
        };
    }

    fn finish(self) -> TileRenderOutput {
        if self.global.bands.budget.stop.happened() || self.global.bands.budget.stop.wanted() {
            return TileRenderOutput::Direct(Vec::new());
        }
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
                let bytes = if image.rot90 {
                    blit_direct_nn_rot90(
                        &image,
                        self.width,
                        self.height,
                        self.background,
                        self.direct_crop_rect,
                    )
                } else {
                    blit_direct_nn(
                        self.global.level,
                        &image,
                        self.width,
                        self.height,
                        self.background,
                        self.direct_crop_rect,
                    )
                };
                TileRenderOutput::Direct(bytes)
            }
            DirectState::Vello => {
                if self.crop_box_clip.is_some() {
                    let ctx = self.ctx_slot.as_mut().expect("vello context initialized");
                    ctx.pop_clip();
                }
                TileRenderOutput::Vello {
                    complete: !self.global.load.overflowed(),
                    bands: self.global.load.bands(),
                    painted: self.painted,
                }
            }
        }
    }
}

impl<'a> Device<'a> for TileDevice<'_> {
    fn draw_image(&mut self, image: hayro_interpret::Image<'a, '_>, props: ImageDrawProps<'a>) {
        if self.global.bands.budget.stop.wanted() {
            return;
        }
        self.global.bands.note_draw(&image);
        if self.global.bands.budget.stop.wanted() {
            return;
        }
        // Off-tile images have no effect; skip without materializing Vello.
        let local = Rect::new(
            0.0,
            0.0,
            f64::from(image.width()),
            f64::from(image.height()),
        );
        let footprint = props.transform.transform_rect_bbox(local);
        if self.misses_target(footprint) {
            return;
        }
        if super::image::bounded_alpha_enabled()
            && matches!(&image, hayro_interpret::Image::Raster(_))
            && props.soft_mask.is_none()
            && props.blend_mode == BlendMode::Normal
            && super::image::bounded_geometry(footprint)
            && self.known_integral_clip().is_some_and(|clip| {
                clip.width() <= 0.0
                    || clip.height() <= 0.0
                    || !footprint.inflate(2.0, 2.0).overlaps(clip)
            })
        {
            return;
        }

        match self.state {
            DirectState::Clean { noop_groups } => match image {
                hayro_interpret::Image::Raster(r) => {
                    self.handle_raster_direct(r, props, noop_groups, false);
                    return;
                }
                hayro_interpret::Image::Stencil(s) => {
                    self.handle_stencil_while_clean(s, props, noop_groups);
                    return;
                }
            },
            DirectState::Captured { noop_groups, .. } => {
                // An unclipped full-clip opaque raster completely overwrites
                // earlier draws (e.g. a white backdrop rect or hidden OCR layer).
                if self.direct_allowed {
                    if let hayro_interpret::Image::Raster(r) = image {
                        self.handle_raster_direct(r, props, noop_groups, true);
                        return;
                    }
                }
            }
            DirectState::Vello => {
                // If no user clips or non-noop groups are open, an opaque
                // full-clip raster overwrites every pixel inside the crop box
                // (everything outside is clipped to background by crop_box_clip).
                if self.direct_allowed
                    && self.clips.is_empty()
                    && self.vello_groups.iter().all(|&is_noop| is_noop)
                {
                    if let hayro_interpret::Image::Raster(r) = image {
                        let noop_groups = self.vello_groups.len() as u32;
                        self.handle_raster_direct(r, props, noop_groups, true);
                        return;
                    }
                }
            }
        }
        self.with_drawing(props.blend_mode, |renderer| {
            renderer.draw_pdf_image(image, props);
        });
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        self.with_renderer(|renderer| renderer.push_clip_path(clip_path));
        let integral_clip = self.known_integral_clip().and_then(|current| {
            // The box of a form arrives as a path.
            axis_aligned_rect(&clip_path.path)
                .filter(|rect| integral_rect(*rect))
                .map(|rect| current.intersect(rect))
        });
        self.clips.push(ClipLevel {
            clip: UserClip::Path(clip_path.clone()),
            integral_clip,
        });
        #[cfg(test)]
        assert_eq!(
            self.known_integral_clip(),
            self.recompute_known_integral_clip()
        );
    }

    fn push_clip_rect(&mut self, rect: &Rect) {
        self.with_renderer(|renderer| renderer.push_clip_rect(rect));
        let integral_clip = self
            .known_integral_clip()
            .filter(|_| integral_rect(*rect))
            .map(|current| current.intersect(*rect));
        self.clips.push(ClipLevel {
            clip: UserClip::Rect(*rect),
            integral_clip,
        });
        #[cfg(test)]
        assert_eq!(
            self.known_integral_clip(),
            self.recompute_known_integral_clip()
        );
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
        self.note_blend(blend_mode);
        self.with_renderer(|renderer| {
            renderer.push_transparency_group(opacity, mask, blend_mode);
        });
        self.vello_groups.push(is_noop);
    }

    fn pop_clip(&mut self) {
        self.with_renderer(|renderer| renderer.pop_clip());
        self.clips.pop();
        #[cfg(test)]
        assert_eq!(
            self.known_integral_clip(),
            self.recompute_known_integral_clip()
        );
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
        self.vello_groups.pop();
        self.paint_large_scene();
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
        self.with_drawing(props.blend_mode, |renderer| {
            renderer.draw_path(path, props, draw_mode);
        });
    }

    fn draw_rect(&mut self, rect: &Rect, props: DrawProps<'a>, draw_mode: &DrawMode) {
        match draw_mode {
            DrawMode::Invisible => return,
            DrawMode::Fill(_) if self.misses_target(props.transform.transform_rect_bbox(*rect)) => {
                return;
            }
            _ => {}
        }
        self.with_drawing(props.blend_mode, |renderer| {
            renderer.draw_rect(rect, props, draw_mode);
        });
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
        if !matches!(self.state, DirectState::Vello)
            && matches!(draw_mode, DrawMode::Fill(_))
            && outline_fill_run_misses_target(self.global, glyph_run, &props, self.target_rect())
        {
            return;
        }
        self.with_drawing(props.blend_mode, |renderer| {
            renderer.draw_glyph_run(glyph_run, props, draw_mode);
        });
    }

    fn needs_invisible_text(&self) -> bool {
        false
    }
}

/// Conservatively detect when a page's content stream paints an unclipped,
/// normal-blend, fully opaque axis-aligned raster image covering the entire
/// `crop_box` with no visible draws afterwards (common for scanned books and
/// searchable OCR-under-scan PDFs). When present, tile renders can draw that
/// single image directly without re-parsing the content stream or rasterizing
/// occluded under-scan OCR text.
fn detect_cover_image(
    page: &Page<'_>,
    crop_box: Rect,
    cache: &RenderCache<'_>,
) -> Option<CoverImage> {
    if !cache.image_cache.borrow().is_enabled()
        || crop_box.width() <= 0.0
        || crop_box.height() <= 0.0
        || page.raw().contains_key(ANNOTS)
    {
        return None;
    }
    let root_ref = page.xref().root_id();
    if let Some(catalog) = page.xref().get::<Dict<'_>>(root_ref) {
        if catalog.contains_key(OCPROPERTIES) {
            return None;
        }
    }

    #[derive(Clone, Copy)]
    struct Gs {
        ctm: Affine,
        has_clip: bool,
        alpha_ok: bool,
        blend_ok: bool,
        smask_ok: bool,
        render_mode: i64,
    }

    let mut stack = Vec::with_capacity(8);
    let mut cur = Gs {
        ctm: Affine::IDENTITY,
        has_clip: false,
        alpha_ok: true,
        blend_ok: true,
        smask_ok: true,
        render_mode: 0,
    };
    let mut pending_clip = false;
    let mut candidate: Option<CoverImage> = None;
    let resources = page.resources();

    let mut ops = page.typed_operations();
    while let Some(op) = ops.next() {
        if cache.bands.budget.stop.wanted() {
            return None;
        }
        match op {
            TypedInstruction::SaveState(_) => {
                if stack.len() >= 64 {
                    return None;
                }
                stack.push(cur);
            }
            TypedInstruction::RestoreState(_) => {
                if let Some(prev) = stack.pop() {
                    cur = prev;
                }
            }
            TypedInstruction::Transform(t) => {
                let m = Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
                cur.ctm *= m;
            }
            TypedInstruction::ClipNonZero(_) | TypedInstruction::ClipEvenOdd(_) => {
                pending_clip = true;
            }
            TypedInstruction::EndPath(_) => {
                if pending_clip {
                    cur.has_clip = true;
                    pending_clip = false;
                }
            }
            TypedInstruction::FillPathEvenOdd(_)
            | TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::StrokePath(_)
            | TypedInstruction::CloseAndStrokePath(_)
            | TypedInstruction::FillAndStrokeEvenOdd(_)
            | TypedInstruction::FillAndStrokeNonZero(_)
            | TypedInstruction::CloseFillAndStrokeEvenOdd(_)
            | TypedInstruction::CloseFillAndStrokeNonZero(_) => {
                if pending_clip {
                    cur.has_clip = true;
                    pending_clip = false;
                }
                candidate = None;
            }
            TypedInstruction::SetGraphicsState(gs) => {
                let dict = resources.get_ext_g_state(gs.0)?;
                for key in dict.keys() {
                    match key.as_ref() {
                        TYPE | LW | LC | LJ | ML | D | RI | FL | SM | SA | TK | FONT => {}
                        CA | CA_NS => {
                            if dict.get::<f32>(&key).is_none_or(|a| a < 1.0) {
                                cur.alpha_ok = false;
                            }
                        }
                        BM => {
                            let is_normal = match dict.get::<Object<'_>>(&key) {
                                Some(Object::Name(n)) => n.as_ref() == b"Normal",
                                Some(Object::Array(a)) => a
                                    .iter::<Name<'_>>()
                                    .next()
                                    .is_some_and(|n| n.as_ref() == b"Normal"),
                                _ => false,
                            };
                            if !is_normal {
                                cur.blend_ok = false;
                            }
                        }
                        SMASK => {
                            if dict.get::<Name<'_>>(&key).as_deref() != Some(b"None") {
                                cur.smask_ok = false;
                            }
                        }
                        TR | TR2 => {
                            if !matches!(
                                dict.get::<Name<'_>>(&key).as_deref(),
                                Some(b"Identity" | b"Default")
                            ) {
                                return None;
                            }
                        }
                        AIS => {
                            if dict.get::<bool>(&key) == Some(true) {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                }
            }
            TypedInstruction::TextRenderingMode(r) => {
                cur.render_mode = r.0.as_i64();
            }
            TypedInstruction::EndText(_) => {
                if (4..=7).contains(&cur.render_mode) {
                    cur.has_clip = true;
                }
            }
            TypedInstruction::ShowText(_)
            | TypedInstruction::ShowTexts(_)
            | TypedInstruction::NextLineAndShowText(_)
            | TypedInstruction::ShowTextWithParameters(_) => {
                if cur.render_mode != 3 {
                    candidate = None;
                }
            }
            TypedInstruction::Shading(_) | TypedInstruction::InlineImage(_) => {
                candidate = None;
            }
            TypedInstruction::XObject(x) => {
                let mut is_cover = false;
                if !cur.has_clip && cur.alpha_ok && cur.blend_ok && cur.smask_ok {
                    if let Some(stream) = resources.get_x_object(x.0) {
                        let dict = stream.dict();
                        let is_image = dict.get::<Name<'_>>(SUBTYPE).as_deref() == Some(b"Image");
                        let is_stencil = dict
                            .get::<bool>(IM)
                            .or_else(|| dict.get::<bool>(IMAGE_MASK))
                            .unwrap_or(false);
                        let has_mask_or_oc = dict.contains_key(SMASK)
                            || dict.contains_key(MASK)
                            || dict.contains_key(SMASK_IN_DATA)
                            || dict.contains_key(OC);
                        let has_dims = dict
                            .get::<u32>(W)
                            .or_else(|| dict.get::<u32>(WIDTH))
                            .is_some_and(|w| w > 0)
                            && dict
                                .get::<u32>(H)
                                .or_else(|| dict.get::<u32>(HEIGHT))
                                .is_some_and(|h| h > 0);
                        if is_image && !is_stencil && !has_mask_or_oc && has_dims {
                            let [a, b, c, d, _, _] = cur.ctm.as_coeffs();
                            let axis_aligned = (b == 0.0 && c == 0.0) || (a == 0.0 && d == 0.0);
                            if axis_aligned {
                                let img_rect =
                                    cur.ctm.transform_rect_bbox(Rect::new(0.0, 0.0, 1.0, 1.0));
                                const EPS: f64 = 1e-5;
                                if img_rect.x0 <= crop_box.x0 + EPS
                                    && img_rect.y0 <= crop_box.y0 + EPS
                                    && img_rect.x1 >= crop_box.x1 - EPS
                                    && img_rect.y1 >= crop_box.y1 - EPS
                                {
                                    is_cover = true;
                                }
                            }
                        }
                    }
                }
                if is_cover {
                    candidate = Some(CoverImage {
                        name: x.0.as_ref().to_vec(),
                        ctm: cur.ctm,
                    });
                } else {
                    candidate = None;
                }
            }
            _ => {}
        }
    }

    candidate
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
        let (complete, bands) = super::render_into(
            page,
            cache,
            interpreter_settings,
            render_settings,
            ctx,
            transform,
            drawing,
        );
        return TileRenderOutput::Vello {
            complete,
            bands,
            painted: None,
        };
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

    let cover = if interpreter_settings
        .render_content
        .contains(RenderContent::PAGE)
    {
        let mut slot = cache.cover_image.borrow_mut();
        if slot.is_none() {
            let detected = detect_cover_image(page, crop_box, cache);
            // A cancelled search is no verdict.
            if !cache.bands.budget.stop.happened() && !cache.bands.budget.stop.wanted() {
                *slot = Some(detected.clone());
            }
            detected
        } else {
            slot.as_ref().and_then(|c| c.clone())
        }
    } else {
        None
    };

    if let Some(cover) = cover {
        let cover_name = Name::new_unescaped(&cover.name);
        if let Some(stream) = page.resources().get_x_object(&cover_name) {
            let mut device = TileDevice::new(
                &global,
                ctx_slot,
                width,
                height,
                background,
                transform,
                crop_box,
                clip_crop_box,
                &cache.blends,
            );
            let drawn = draw_single_image_xobject(
                &stream,
                page.resources(),
                cover.ctm,
                &mut state,
                &mut device,
            );
            if (drawn && !device.decode_failed)
                || cache.bands.budget.stop.happened()
                || cache.bands.budget.stop.wanted()
            {
                return device.finish();
            }
            // Image failed to instantiate or decode: disable fast path and fall back
            // to full interpretation so any prior page content still renders.
            if !cache.bands.budget.stop.happened() {
                *cache.cover_image.borrow_mut() = Some(None);
            }
            state = Context::new(
                transform,
                target,
                &cache.interpreter_cache,
                page.xref(),
                interpreter_settings.clone(),
            );
        }
    }

    let mut device = TileDevice::new(
        &global,
        ctx_slot,
        width,
        height,
        background,
        transform,
        crop_box,
        clip_crop_box,
        &cache.blends,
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

/// Stricter 5% edge guard for margined image rects (`aliasing_threshold = Some(1)`),
/// guaranteeing even corner pixels satisfy `dx * dy >= 0.0025 > 0.5 / 255`.
fn img_edges_safe(r: Rect) -> bool {
    for edge in [r.x0, r.y0, r.x1, r.y1] {
        let f = edge - edge.floor();
        if f != 0.0 && !(0.05..=0.95).contains(&f) {
            return false;
        }
    }
    true
}

fn rect_has_integer_edges(r: Rect) -> bool {
    [r.x0, r.y0, r.x1, r.y1]
        .iter()
        .all(|&edge| edge == edge.floor())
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

/// Build the horizontal sample table matching `vello_common::strip::render`
/// strip-segment anchoring bit-for-bit.
///
/// `strip::render` ALWAYS emits a 1-tile (`Tile::WIDTH = 4` px) alpha strip at
/// `img_left_tile` (including `[0..4)` via `emit_culled_background` when
/// `img_rect.x0 < 0`), a sparse fill for `[img_left_tile + 4 .. img_right_tile)`,
/// and (when `img_rect.x1 <= width`) a right alpha strip starting at
/// `img_right_tile`. Each segment is then clipped against `crop_rect` if present.
fn build_sx_table(
    inv: Affine,
    x_adv: f32,
    max_x: f32,
    width: usize,
    img_rect: Rect,
    crop_rect: Option<Rect>,
    wide_edge_row: bool,
) -> Vec<u32> {
    let mut sx = vec![0u32; width];
    let img_left_tile = ((img_rect.x0.max(0.0) as f32).floor() as usize / 4) * 4;
    let img_mid_start = (img_left_tile + 4).min(width);
    let img_right_tile = if img_rect.x1 <= width as f64 {
        let rx1 = img_rect.x1.max(0.0) as f32;
        ((rx1 as usize) / 4 * 4).min(width)
    } else {
        width
    };
    let (clip_x0, clip_x1) = match crop_rect {
        Some(r) => {
            let cx0 = ((r.x0.max(0.0) as f32).floor() as usize / 4) * 4;
            let cx1 =
                (((r.x1.min(width as f64) as f32).ceil() as usize).div_ceil(4) * 4).min(width);
            (cx0.min(width), cx1)
        }
        None => (0, width),
    };

    if wide_edge_row {
        let start = img_left_tile.max(clip_x0).min(width);
        fill_sx_span(inv, x_adv, max_x, &mut sx, start, clip_x1);
        return sx;
    }

    let segs = [
        (img_left_tile, img_mid_start),
        (img_mid_start, img_right_tile),
        (img_right_tile, width),
    ];
    for (a, b) in segs {
        let sa = a.max(clip_x0).min(width);
        let sb = b.min(clip_x1).min(width);
        if sa < sb {
            fill_sx_span(inv, x_adv, max_x, &mut sx, sa, sb);
        }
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

#[inline]
fn build_stencil_white_lut(color: [u8; 3]) -> [[u8; 4]; 256] {
    let [r, g, b] = color;
    std::array::from_fn(|a| {
        let au = a as u16;
        let inv_a = 255 - a as u8;
        [
            div_255(u16::from(r) * au) as u8 + inv_a,
            div_255(u16::from(g) * au) as u8 + inv_a,
            div_255(u16::from(b) * au) as u8 + inv_a,
            255,
        ]
    })
}

/// Exact `vello_cpu::PlainNNImagePainter` blit directly from `CapturedImage`
/// into an RGBA8 buffer (`width * height * 4` bytes).
fn blit_direct_nn(
    level: Level,
    captured: &CapturedImage,
    width: u16,
    height: u16,
    background: TileBackground,
    crop_rect: Option<Rect>,
) -> Vec<u8> {
    let w = usize::from(width);
    let h = usize::from(height);
    let (src_w, src_h) = captured.source.dimensions();
    let (full_w, full_h) = captured.full_size;
    let (crop_x, crop_y) = captured.crop_offset;
    let inv = captured.transform.inverse();
    let coeffs = inv.as_coeffs();
    let x_adv = coeffs[0] as f32;
    let y_adv = coeffs[3] as f32;
    let max_x = full_w as f32 - 1.0;
    let max_y = full_h as f32 - 1.0;

    // Re-anchor y every 4 rows (Tile::HEIGHT = 4) matching PlainNNImagePainter.
    let mut sy_table = vec![0u32; h];
    let mut strip_y = 0usize;
    while strip_y < h {
        let base_y = (inv * Point::new(0.5, strip_y as f64 + 0.5)).y as f32;
        let rows_in_strip = (h - strip_y).min(4);
        for r in 0..rows_in_strip {
            let full_sy = (r as f32).mul_add(y_adv, base_y).min(max_y).max(0.0) as u32;
            sy_table[strip_y + r] = full_sy.saturating_sub(crop_y).min(src_h - 1);
        }
        strip_y += 4;
    }

    let mut sx_interior = build_sx_table(
        inv,
        x_adv,
        max_x,
        w,
        captured.full_img_rect,
        crop_rect,
        false,
    );
    let mut sx_edge = crop_rect.map(|_| {
        build_sx_table(
            inv,
            x_adv,
            max_x,
            w,
            captured.full_img_rect,
            crop_rect,
            true,
        )
    });
    if crop_x != 0 {
        for slot in &mut sx_interior {
            *slot = slot.saturating_sub(crop_x).min(src_w - 1);
        }
        if let Some(edge) = sx_edge.as_mut() {
            for slot in edge {
                *slot = slot.saturating_sub(crop_x).min(src_w - 1);
            }
        }
    }

    // Hard-aliased image bounds when the image has margins inside `clip`.
    let (ix0, iy0, ix1, iy1) = if captured.covers_clip {
        (0usize, 0usize, w, h)
    } else {
        let target = Rect::new(0.0, 0.0, f64::from(width), f64::from(height));
        let vis = captured
            .full_img_rect
            .intersect(crop_rect.unwrap_or(target));
        (
            (vis.x0.floor().max(0.0) as usize).min(w),
            (vis.y0.floor().max(0.0) as usize).min(h),
            (vis.x1.ceil().max(0.0) as usize).min(w),
            (vis.y1.ceil().max(0.0) as usize).min(h),
        )
    };
    let has_img_x_margin = ix0 > 0 || ix1 < w;

    // Fast 1:1 full-tile Pixmap memcpy when no scaling, no margins, no crop.
    if crop_rect.is_none()
        && captured.covers_clip
        && captured.crop_offset == (0, 0)
        && is_contiguous_unit_step(&sx_interior)
        && sx_interior.first().copied() == Some(0)
        && w == src_w as usize
        && h == src_h as usize
        && sy_table.iter().enumerate().all(|(i, &v)| v == i as u32)
    {
        if let DirectSource::Pixmap(ref pixmap) = captured.source {
            return pixmap.data_as_u8_slice().to_vec();
        }
    }

    let interior_unit = is_contiguous_unit_step(&sx_interior[ix0..ix1]);
    let interior_x0 = sx_interior.get(ix0).copied().unwrap_or(0) as usize;
    let edge_unit = sx_edge
        .as_deref()
        .is_some_and(|s| is_contiguous_unit_step(&s[ix0..ix1]));

    let stencil_lut = match &captured.source {
        DirectSource::DecodedStencil { decoded, color }
            if matches!(&**decoded, DecodedStencil::Luma(_)) =>
        {
            Some(build_stencil_white_lut(*color))
        }
        DirectSource::OwnedStencilLuma { color, .. } => Some(build_stencil_white_lut(*color)),
        _ => None,
    };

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

    let bg_byte: u8 = match background {
        TileBackground::Transparent => 0,
        TileBackground::OpaqueWhite => 255,
    };

    let row_bytes = w * 4;
    let mut out = vec![0u8; row_bytes * h];
    let mut prev_interior_sy: Option<u32> = None;

    for (y, &sy) in sy_table.iter().enumerate() {
        let dst_start = y * row_bytes;
        if y < iy0 || y >= iy1 {
            if bg_byte != 0 {
                out[dst_start..dst_start + row_bytes].fill(bg_byte);
            }
            prev_interior_sy = None;
            continue;
        }
        let y_cov = if crop_rect.is_some() {
            axis_coverage(y, cy0, cy1)
        } else {
            1.0
        };
        if y_cov == 0.0 {
            if bg_byte != 0 {
                out[dst_start..dst_start + row_bytes].fill(bg_byte);
            }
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
            sx.get(ix0).copied().unwrap_or(0) as usize
        } else {
            interior_x0
        };

        let dst_row = &mut out[dst_start..dst_start + row_bytes];
        if has_img_x_margin {
            if bg_byte != 0 {
                if ix0 > 0 {
                    dst_row[..ix0 * 4].fill(bg_byte);
                }
                if ix1 < w {
                    dst_row[ix1 * 4..].fill(bg_byte);
                }
            }
            sample_row(
                level,
                &captured.source,
                sy as usize,
                &sx[ix0..ix1],
                is_unit,
                x0,
                stencil_lut.as_ref(),
                &mut dst_row[ix0 * 4..ix1 * 4],
            );
        } else {
            sample_row(
                level,
                &captured.source,
                sy as usize,
                sx,
                is_unit,
                x0,
                stencil_lut.as_ref(),
                dst_row,
            );
        }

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

/// Build the column-to-source-Y sample table for 90°/270° rotated scans,
/// matching `vello_cpu::NNImagePainter` (`cur_pos` stepped in `f64` per strip).
fn build_rot90_sy_table(
    inv: Affine,
    y_step_x: f64,
    max_y: f32,
    width: usize,
    img_rect: Rect,
    crop_rect: Option<Rect>,
    wide_edge_row: bool,
) -> Vec<u32> {
    let mut sy = vec![0u32; width];
    let fill_span = |sy: &mut [u32], start: usize, end: usize| {
        if start >= end {
            return;
        }
        let mut cur_y = (inv * Point::new(start as f64 + 0.5, 0.5)).y;
        for slot in &mut sy[start..end] {
            *slot = (cur_y as f32).min(max_y).max(0.0) as u32;
            cur_y += y_step_x;
        }
    };

    let img_left_tile = ((img_rect.x0.max(0.0) as f32).floor() as usize / 4) * 4;
    let img_mid_start = (img_left_tile + 4).min(width);
    let img_right_tile = if img_rect.x1 <= width as f64 {
        let rx1 = img_rect.x1.max(0.0) as f32;
        ((rx1 as usize) / 4 * 4).min(width)
    } else {
        width
    };
    let (clip_x0, clip_x1) = match crop_rect {
        Some(r) => {
            let cx0 = ((r.x0.max(0.0) as f32).floor() as usize / 4) * 4;
            let cx1 =
                (((r.x1.min(width as f64) as f32).ceil() as usize).div_ceil(4) * 4).min(width);
            (cx0.min(width), cx1)
        }
        None => (0, width),
    };

    if wide_edge_row {
        let start = img_left_tile.max(clip_x0).min(width);
        fill_span(&mut sy, start, clip_x1);
        return sy;
    }

    for (a, b) in [
        (img_left_tile, img_mid_start),
        (img_mid_start, img_right_tile),
        (img_right_tile, width),
    ] {
        let sa = a.max(clip_x0).min(width);
        let sb = b.min(clip_x1).min(width);
        if sa < sb {
            fill_span(&mut sy, sa, sb);
        }
    }
    sy
}

/// Exact `vello_cpu::NNImagePainter` blit for 90°/270° rotated opaque scans
/// (`a == 0 && d == 0`), tiled in 16x16 blocks for L1 cache locality.
fn blit_direct_nn_rot90(
    captured: &CapturedImage,
    width: u16,
    height: u16,
    background: TileBackground,
    crop_rect: Option<Rect>,
) -> Vec<u8> {
    let w = usize::from(width);
    let h = usize::from(height);
    let (src_w, src_h) = captured.source.dimensions();
    let (full_w, full_h) = captured.full_size;
    let (crop_x, crop_y) = captured.crop_offset;
    let inv = captured.transform.inverse();
    let coeffs = inv.as_coeffs();
    let y_step_x = coeffs[1]; // inv.b (f64 step of src_y per +1 dst_x)
    let x_step_y = coeffs[2] as f32; // inv.c (f32 step of src_x per +1 dst_y)
    let max_x = full_w as f32 - 1.0;
    let max_y = full_h as f32 - 1.0;

    // Re-anchor x every 4 rows (Tile::HEIGHT = 4) matching NNImagePainter::next.
    let mut sx_by_row = vec![0u32; h];
    let mut strip_y = 0usize;
    while strip_y < h {
        let base_x = (inv * Point::new(0.5, strip_y as f64 + 0.5)).x as f32;
        let rows_in_strip = (h - strip_y).min(4);
        for r in 0..rows_in_strip {
            let full_sx = (r as f32).mul_add(x_step_y, base_x).min(max_x).max(0.0) as u32;
            sx_by_row[strip_y + r] = full_sx.saturating_sub(crop_x).min(src_w - 1);
        }
        strip_y += 4;
    }

    let mut sy_interior = build_rot90_sy_table(
        inv,
        y_step_x,
        max_y,
        w,
        captured.full_img_rect,
        crop_rect,
        false,
    );
    let mut sy_edge = crop_rect.map(|_| {
        build_rot90_sy_table(
            inv,
            y_step_x,
            max_y,
            w,
            captured.full_img_rect,
            crop_rect,
            true,
        )
    });
    if crop_y != 0 {
        for slot in &mut sy_interior {
            *slot = slot.saturating_sub(crop_y).min(src_h - 1);
        }
        if let Some(edge) = sy_edge.as_mut() {
            for slot in edge {
                *slot = slot.saturating_sub(crop_y).min(src_h - 1);
            }
        }
    }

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
    let bg_byte: u8 = match background {
        TileBackground::Transparent => 0,
        TileBackground::OpaqueWhite => 255,
    };

    let row_bytes = w * 4;
    let mut out = vec![0u8; row_bytes * h];
    let sw = src_w as usize;

    // 16x16 blocked transpose keeps transposed source reads warm in L1.
    const BLK: usize = 16;
    let mut by = 0usize;
    while by < h {
        let by_end = (by + BLK).min(h);
        // Handle fully clipped rows and collect active rows in this band.
        let mut bx = 0usize;
        while bx < w {
            let bx_end = (bx + BLK).min(w);
            for y in by..by_end {
                let y_cov = if crop_rect.is_some() {
                    axis_coverage(y, cy0, cy1)
                } else {
                    1.0
                };
                if y_cov == 0.0 {
                    if bx == 0 && bg_byte != 0 {
                        out[y * row_bytes..(y + 1) * row_bytes].fill(bg_byte);
                    }
                    continue;
                }
                let tile_y0 = (y / 4 * 4) as f32;
                let tile_y1 = tile_y0 + 4.0;
                let is_edge = crop_rect.is_some()
                    && ((tile_y0 < cy0 && cy0 < tile_y1) || (tile_y0 < cy1 && cy1 < tile_y1));
                let sy_col = if is_edge {
                    sy_edge.as_deref().unwrap_or(&sy_interior)
                } else {
                    sy_interior.as_slice()
                };
                let sx = sx_by_row[y] as usize;
                let dst_px = out[y * row_bytes + bx * 4..y * row_bytes + bx_end * 4]
                    .as_chunks_mut::<4>()
                    .0;
                sample_transposed_span(&captured.source, sw, sx, &sy_col[bx..bx_end], dst_px);
            }
            bx = bx_end;
        }
        // Apply crop-edge blending once per row after the full row is populated.
        if crop_rect.is_some() {
            for y in by..by_end {
                let y_cov = axis_coverage(y, cy0, cy1);
                if y_cov == 0.0 {
                    continue;
                }
                let dst_px = out[y * row_bytes..(y + 1) * row_bytes]
                    .as_chunks_mut::<4>()
                    .0;
                if y_cov < 1.0 {
                    for (x, px) in dst_px.iter_mut().enumerate() {
                        let x_cov = if has_x_crop {
                            axis_coverage(x, cx0, cx1)
                        } else {
                            1.0
                        };
                        blend_edge_pixel_white(px, (x_cov * y_cov * 255.0 + 0.5) as u8);
                    }
                } else if has_x_crop {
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
            }
        }
        by = by_end;
    }

    out
}

#[inline]
fn sample_transposed_span(
    source: &DirectSource,
    src_w: usize,
    sx: usize,
    sy_span: &[u32],
    dst_px: &mut [[u8; 4]],
) {
    match source {
        DirectSource::Pixmap(pixmap) => {
            let src_px = pixmap.data_as_u8_slice().as_chunks::<4>().0;
            for (dst, &sy) in dst_px.iter_mut().zip(sy_span) {
                *dst = src_px[sy as usize * src_w + sx];
            }
        }
        DirectSource::OwnedLuma { data, .. } => {
            for (dst, &sy) in dst_px.iter_mut().zip(sy_span) {
                let g = data[sy as usize * src_w + sx];
                *dst = [g, g, g, 255];
            }
        }
        DirectSource::CachedLuma { data, .. } => {
            for (dst, &sy) in dst_px.iter_mut().zip(sy_span) {
                let g = data[sy as usize * src_w + sx];
                *dst = [g, g, g, 255];
            }
        }
        DirectSource::OwnedRgb { data, .. } => {
            let src_px = data.as_chunks::<3>().0;
            for (dst, &sy) in dst_px.iter_mut().zip(sy_span) {
                let p = src_px[sy as usize * src_w + sx];
                *dst = [p[0], p[1], p[2], 255];
            }
        }
        DirectSource::CachedRgb { data, .. } => {
            let src_px = data.as_chunks::<3>().0;
            for (dst, &sy) in dst_px.iter_mut().zip(sy_span) {
                let p = src_px[sy as usize * src_w + sx];
                *dst = [p[0], p[1], p[2], 255];
            }
        }
        DirectSource::Decoded(decoded) => match &**decoded {
            DecodedRaster::Standard { image, .. } => match image {
                ImageData::Luma(luma) => {
                    for (dst, &sy) in dst_px.iter_mut().zip(sy_span) {
                        let g = luma.data[sy as usize * src_w + sx];
                        *dst = [g, g, g, 255];
                    }
                }
                ImageData::Rgb(rgb) => {
                    let src_px = rgb.data.as_chunks::<3>().0;
                    for (dst, &sy) in dst_px.iter_mut().zip(sy_span) {
                        let p = src_px[sy as usize * src_w + sx];
                        *dst = [p[0], p[1], p[2], 255];
                    }
                }
            },
            DecodedRaster::PackedGray(packed) => {
                let byte_off = sx >> 3;
                let shift = 7 - (sx & 7);
                let stride = packed.stride;
                for (dst, &sy) in dst_px.iter_mut().zip(sy_span) {
                    let bit = (packed.data[sy as usize * stride + byte_off] >> shift) & 1;
                    let g = if bit != 0 { 255 } else { 0 };
                    *dst = [g, g, g, 255];
                }
            }
        },
        DirectSource::StencilPixmap(_)
        | DirectSource::DecodedStencil { .. }
        | DirectSource::OwnedStencilLuma { .. } => unreachable!("stencils do not use rot90"),
    }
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
#[allow(clippy::too_many_arguments)]
fn sample_row(
    level: Level,
    source: &DirectSource,
    sy: usize,
    sx: &[u32],
    is_unit: bool,
    x0: usize,
    stencil_lut: Option<&[[u8; 4]; 256]>,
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
        DirectSource::StencilPixmap(pixmap) => {
            let src_w = usize::from(pixmap.width());
            let data = pixmap.data_as_u8_slice();
            let src_px = data[sy * src_w * 4..(sy + 1) * src_w * 4]
                .as_chunks::<4>()
                .0;
            if is_unit {
                for (dst, &p) in dst_row
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(&src_px[x0..x0 + w])
                {
                    let inv_a = 255 - p[3];
                    *dst = [p[0] + inv_a, p[1] + inv_a, p[2] + inv_a, 255];
                }
            } else {
                for (dst, &x) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(sx) {
                    let p = src_px[x as usize];
                    let inv_a = 255 - p[3];
                    *dst = [p[0] + inv_a, p[1] + inv_a, p[2] + inv_a, 255];
                }
            }
        }
        DirectSource::OwnedRgb { data, width, .. } => {
            let src_w = *width as usize;
            let src_row = &data[sy * src_w * 3..(sy + 1) * src_w * 3];
            sample_rgb_row(level, src_row, sx, is_unit, x0, dst_row);
        }
        DirectSource::CachedRgb { data, width, .. } => {
            let src_w = *width as usize;
            let src_row = &data[sy * src_w * 3..(sy + 1) * src_w * 3];
            sample_rgb_row(level, src_row, sx, is_unit, x0, dst_row);
        }
        DirectSource::OwnedLuma { data, width, .. } => {
            let src_w = *width as usize;
            let src_row = &data[sy * src_w..(sy + 1) * src_w];
            sample_luma_row(level, src_row, sx, is_unit, x0, dst_row);
        }
        DirectSource::CachedLuma { data, width, .. } => {
            let src_w = *width as usize;
            let src_row = &data[sy * src_w..(sy + 1) * src_w];
            sample_luma_row(level, src_row, sx, is_unit, x0, dst_row);
        }
        DirectSource::OwnedStencilLuma { data, width, .. } => {
            let lut = stencil_lut.expect("stencil LUT initialized");
            let src_w = *width as usize;
            let src_row = &data[sy * src_w..(sy + 1) * src_w];
            let dst_px = dst_row.as_chunks_mut::<4>().0;
            if is_unit {
                for (dst, &a) in dst_px.iter_mut().zip(&src_row[x0..x0 + w]) {
                    *dst = lut[usize::from(a)];
                }
            } else {
                for (dst, &x) in dst_px.iter_mut().zip(sx) {
                    *dst = lut[usize::from(src_row[x as usize])];
                }
            }
        }
        DirectSource::DecodedStencil { decoded, color } => match &**decoded {
            DecodedStencil::Packed(packed) => {
                let zero_px = [255, 255, 255, 255];
                let one_px = [color[0], color[1], color[2], 255];
                let dst_px = dst_row.as_chunks_mut::<4>().0;
                if let Some(solid) = packed.row_uniform(sy) {
                    dst_px.fill(if solid != 0 { one_px } else { zero_px });
                } else {
                    let row = &packed.data[sy * packed.stride..(sy + 1) * packed.stride];
                    for (dst, &x) in dst_px.iter_mut().zip(sx) {
                        let xi = x as usize;
                        let bit = (row[xi >> 3] >> (7 - (xi & 7))) & 1;
                        *dst = if bit != 0 { one_px } else { zero_px };
                    }
                }
            }
            DecodedStencil::Luma(luma) => {
                let lut = stencil_lut.expect("stencil LUT initialized");
                let src_w = luma.width as usize;
                let src_row = &luma.data[sy * src_w..(sy + 1) * src_w];
                let dst_px = dst_row.as_chunks_mut::<4>().0;
                if is_unit {
                    for (dst, &a) in dst_px.iter_mut().zip(&src_row[x0..x0 + w]) {
                        *dst = lut[usize::from(a)];
                    }
                } else {
                    for (dst, &x) in dst_px.iter_mut().zip(sx) {
                        *dst = lut[usize::from(src_row[x as usize])];
                    }
                }
            }
        },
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
                let dst_px = dst_row.as_chunks_mut::<4>().0;
                if let Some(solid) = packed.row_uniform(sy) {
                    let px = [solid, solid, solid, 255];
                    dst_px.fill(px);
                } else {
                    let row = &packed.data[sy * packed.stride..(sy + 1) * packed.stride];
                    for (dst, &x) in dst_px.iter_mut().zip(sx) {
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
