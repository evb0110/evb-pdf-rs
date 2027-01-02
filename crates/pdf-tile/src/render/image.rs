use super::image_cache::{
    plane, DecodedRaster, DecodedStencil, DrawnImage, DrawnKey, DrawnPixels, ImageKey,
};
use super::resample::{
    resample_luma_hermite_region, resample_packed_bilevel_hermite_region,
    resample_rgb_hermite_region, try_decode_ccitt_raster_packed, try_decode_ccitt_stencil_packed,
    try_decode_flate_raster_packed, try_decode_flate_stencil_packed, try_decode_flate_u8_raster,
    try_decode_jbig2_raster_packed, try_decode_jbig2_stencil_packed, Axis, PackedBilevel,
};
use super::{GlobalState, Renderer};
use fearless_simd::{
    mask8x16, mask8x32, u16x16, u8x16, u8x32, Level, Select, Simd, SimdBase, SimdInto,
};
use hayro_interpret::util::x_y_advances;
use hayro_interpret::{FillRule, ImageData, ImageDrawProps, LumaData, Paint, RgbData};
use kurbo::{Affine, Rect};
use pic_scale::{
    ImageSize, ImageStore, ImageStoreMut, PicScaleError, Resampling, ResamplingFunction, Scaler,
};
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;
use vello_cpu::peniko::{Compose, Fill, ImageQuality, ImageSampler, Mix};
use vello_cpu::{peniko, Image, ImageSource, Mask, PixelMetadata, Pixmap};

// Hermite has no negative weights, so resampled premultiplied color never exceeds alpha.
pub(super) const RESAMPLING_FUNCTION: ResamplingFunction = ResamplingFunction::Hermite;

#[derive(Clone, Copy)]
enum ImagePixelFormat {
    Luma,
    Rgb,
    PremultipliedRgba,
}

pub(super) struct SolidColorImage {
    pub(super) color: [u8; 3],
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) interpolate: bool,
}

// EVB: image data is borrowed, so a decoded image cached by the slice is drawn
// without copying it.
pub(super) enum RenderImageData<'d> {
    Rgb(&'d RgbData),
    Luma(&'d LumaData),
    Solid(SolidColorImage),
}

impl<'d> From<&'d ImageData> for RenderImageData<'d> {
    fn from(value: &'d ImageData) -> Self {
        match value {
            ImageData::Rgb(rgb) => Self::Rgb(rgb),
            ImageData::Luma(luma) => Self::Luma(luma),
        }
    }
}

impl RenderImageData<'_> {
    fn width(&self) -> u32 {
        match self {
            Self::Rgb(d) => d.width,
            Self::Luma(d) => d.width,
            Self::Solid(d) => d.width,
        }
    }

    fn height(&self) -> u32 {
        match self {
            Self::Rgb(d) => d.height,
            Self::Luma(d) => d.height,
            Self::Solid(d) => d.height,
        }
    }

    fn interpolate(&self) -> bool {
        match self {
            Self::Rgb(d) => d.interpolate,
            Self::Luma(d) => d.interpolate,
            Self::Solid(d) => d.interpolate,
        }
    }
}

/// EVB: image pixels at their drawn size, before expansion to premultiplied RGBA8.
/// Upstream builds the RGBA8 buffer for the whole image right away; here the
/// expansion waits until the region the target shows is known.
pub(super) enum ImagePlanes<'p> {
    Luma(&'p [u8]),
    Rgb(&'p [u8]),
    /// Straight alpha, premultiplied on expansion.
    LumaAlpha(&'p [u8], &'p [u8]),
    /// Straight alpha, premultiplied on expansion.
    RgbAlpha(&'p [u8], &'p [u8]),
    /// One color under straight alpha, premultiplied on expansion.
    SolidAlpha([u8; 3], &'p [u8]),
    PremultipliedRgba(&'p [u8]),
    /// Compact 1-bit packed opaque grayscale (expanded directly on crop).
    PackedGray(&'p PackedBilevel),
    /// Compact 1-bit packed stencil under a solid fill color.
    PackedSolidAlpha([u8; 3], &'p PackedBilevel),
}

/// EVB: upstream's size and quality decisions for one image draw.
pub(super) struct ImagePlan {
    pub(super) cur_transform: Affine,
    pub(super) additional_transform: Affine,
    pub(super) quality: ImageQuality,
    pub(super) may_have_transparency: bool,
    pub(super) needs_resize: bool,
    pub(super) source_size: (u32, u32),
    pub(super) size: (u32, u32),
    pub(super) extent: (Axis, Axis),
    pub(super) padded: bool,
    pub(super) whole: bool,
    /// Bytes per pixel used when caching `whole` (`4` for `Pixmap`, `1`/`3` when
    /// only a compact `Luma`/`Rgb` plane fits inside the cache budget).
    pub(super) compact_bpp: usize,
}

/// EVB: the owned planes of a resampled image.
pub(super) enum Planes {
    Luma(Vec<u8>),
    Rgb(Vec<u8>),
    SolidAlpha([u8; 3], Vec<u8>),
    PremultipliedRgba(Vec<u8>),
}

impl<'p> From<&'p Planes> for ImagePlanes<'p> {
    fn from(planes: &'p Planes) -> Self {
        match planes {
            Planes::Luma(data) => Self::Luma(data),
            Planes::Rgb(data) => Self::Rgb(data),
            Planes::SolidAlpha(color, alpha) => Self::SolidAlpha(*color, alpha),
            Planes::PremultipliedRgba(data) => Self::PremultipliedRgba(data),
        }
    }
}

impl ImagePlanes<'_> {
    /// Premultiplied RGBA8 for the pixel columns `x0..x1` of rows `y0..y1`.
    /// Each pixel gets exactly the value upstream computes for the whole image.
    pub(super) fn expand(
        &self,
        level: Level,
        width: u32,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> Vec<u8> {
        match self {
            Self::PackedGray(packed) => return packed.expand_rgba_region(x0, y0, x1, y1, None),
            Self::PackedSolidAlpha(color, packed) => {
                return packed.expand_rgba_region(x0, y0, x1, y1, Some(*color));
            }
            _ => {}
        }

        let width = width as usize;
        let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
        let region_w = x1 - x0;
        let region_h = y1 - y0;
        let mut out = vec![0u8; region_w * region_h * 4];
        fn row(
            data: &[u8],
            width: usize,
            x0: usize,
            x1: usize,
            y: usize,
            channels: usize,
        ) -> &[u8] {
            &data[(y * width + x0) * channels..(y * width + x1) * channels]
        }

        match self {
            Self::Luma(luma) => {
                if x0 == 0 && x1 == width {
                    expand_luma_row(level, &luma[y0 * width..y1 * width], &mut out);
                } else {
                    for (dy, y) in (y0..y1).enumerate() {
                        let dst_row = &mut out[dy * region_w * 4..(dy + 1) * region_w * 4];
                        expand_luma_row(level, row(luma, width, x0, x1, y, 1), dst_row);
                    }
                }
            }
            Self::Rgb(rgb) => {
                if x0 == 0 && x1 == width {
                    expand_rgb_row(level, &rgb[y0 * width * 3..y1 * width * 3], &mut out);
                } else {
                    for (dy, y) in (y0..y1).enumerate() {
                        let dst_row = &mut out[dy * region_w * 4..(dy + 1) * region_w * 4];
                        expand_rgb_row(level, row(rgb, width, x0, x1, y, 3), dst_row);
                    }
                }
            }
            Self::LumaAlpha(luma, alpha) => {
                if x0 == 0 && x1 == width {
                    expand_luma_alpha_premul_row(
                        level,
                        &luma[y0 * width..y1 * width],
                        &alpha[y0 * width..y1 * width],
                        &mut out,
                    );
                } else {
                    for (dy, y) in (y0..y1).enumerate() {
                        let dst_row = &mut out[dy * region_w * 4..(dy + 1) * region_w * 4];
                        expand_luma_alpha_premul_row(
                            level,
                            row(luma, width, x0, x1, y, 1),
                            row(alpha, width, x0, x1, y, 1),
                            dst_row,
                        );
                    }
                }
            }
            Self::RgbAlpha(rgb, alpha) => {
                if x0 == 0 && x1 == width {
                    expand_rgb_alpha_premul_row(
                        level,
                        &rgb[y0 * width * 3..y1 * width * 3],
                        &alpha[y0 * width..y1 * width],
                        &mut out,
                    );
                } else {
                    for (dy, y) in (y0..y1).enumerate() {
                        let dst_row = &mut out[dy * region_w * 4..(dy + 1) * region_w * 4];
                        expand_rgb_alpha_premul_row(
                            level,
                            row(rgb, width, x0, x1, y, 3),
                            row(alpha, width, x0, x1, y, 1),
                            dst_row,
                        );
                    }
                }
            }
            Self::SolidAlpha([r, g, b], alpha) => {
                // Single-pass premultiplied [u8; 4] LUT matches `premultiply_rgba` (`div_255`)
                // bit-for-bit without a second pass over the RGBA buffer.
                let lut: [[u8; 4]; 256] = std::array::from_fn(|a| {
                    let au = a as u16;
                    [
                        div_255(u16::from(*r) * au) as u8,
                        div_255(u16::from(*g) * au) as u8,
                        div_255(u16::from(*b) * au) as u8,
                        a as u8,
                    ]
                });
                let out_px = out.as_chunks_mut::<4>().0;
                if x0 == 0 && x1 == width {
                    let src = &alpha[y0 * width..y1 * width];
                    for (dst, &a) in out_px.iter_mut().zip(src) {
                        *dst = lut[usize::from(a)];
                    }
                } else {
                    for (dy, y) in (y0..y1).enumerate() {
                        let dst_row = &mut out_px[dy * region_w..(dy + 1) * region_w];
                        for (dst, &a) in dst_row.iter_mut().zip(row(alpha, width, x0, x1, y, 1)) {
                            *dst = lut[usize::from(a)];
                        }
                    }
                }
            }
            Self::PremultipliedRgba(rgba) => {
                for (dy, y) in (y0..y1).enumerate() {
                    let dst_row = &mut out[dy * region_w * 4..(dy + 1) * region_w * 4];
                    dst_row.copy_from_slice(row(rgba, width, x0, x1, y, 4));
                }
            }
            Self::PackedGray(_) | Self::PackedSolidAlpha(_, _) => unreachable!(),
        }
        out
    }
}

// At these device-coordinate magnitudes the two-pixel margin also
// covers the rasterizer's coordinate quantization.
pub(super) fn bounded_geometry(r: Rect) -> bool {
    [r.x0, r.y0, r.x1, r.y1]
        .iter()
        .all(|v| v.is_finite() && v.abs() <= 1_048_576.0)
}

fn alpha_layer_bounds(image: Rect, mask: Rect, clip: Rect) -> Option<Rect> {
    if !bounded_geometry(image) || !bounded_geometry(mask) {
        return None;
    }
    let bounds = image.union(mask);
    Some(
        Rect::new(
            bounds.x0.floor() - 2.0,
            bounds.y0.floor() - 2.0,
            bounds.x1.ceil() + 2.0,
            bounds.y1.ceil() + 2.0,
        )
        .intersect(clip),
    )
}

#[cfg(test)]
thread_local! {
    static ALPHA_LAYER_COST: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    static UNBOUNDED_ALPHA: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DISABLE_WORK_BOUNDS_ALPHA: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn force_unbounded_alpha(force: bool) -> bool {
    UNBOUNDED_ALPHA.with(|old| old.replace(force))
}

#[cfg(test)]
pub(crate) fn force_disable_work_bounds_alpha(force: bool) -> bool {
    DISABLE_WORK_BOUNDS_ALPHA.with(|old| old.replace(force))
}

pub(super) fn bounded_alpha_enabled() -> bool {
    #[cfg(test)]
    if UNBOUNDED_ALPHA.with(|flag| flag.get()) {
        return false;
    }
    true
}

fn work_bounds_alpha_enabled() -> bool {
    #[cfg(test)]
    if DISABLE_WORK_BOUNDS_ALPHA.with(|flag| flag.get()) {
        return false;
    }
    true
}

#[cfg(test)]
pub(crate) fn take_alpha_layer_cost() -> (u64, u64) {
    ALPHA_LAYER_COST.with(|cost| cost.replace((0, 0)))
}

impl Renderer<'_> {
    fn alpha_work_bounds(&self, a: Rect, b: Rect) -> (Option<Rect>, bool) {
        if !bounded_alpha_enabled()
            || self.in_type3_glyph
            || self.inside_pattern
            || !self.allow_work_bounded_alpha
        {
            return (None, false);
        }
        if let Some(clip) = self.bounded_alpha_clip {
            (alpha_layer_bounds(a, b, clip), false)
        } else if work_bounds_alpha_enabled() {
            let target = Rect::new(
                0.0,
                0.0,
                f64::from(self.ctx.width()),
                f64::from(self.ctx.height()),
            );
            (alpha_layer_bounds(a, b, target), true)
        } else {
            (None, false)
        }
    }

    fn draw_image_with_alpha_mask(
        &mut self,
        image_data: RenderImageData<'_>,
        alpha_data: &LumaData,
    ) {
        let img_width = image_data.width();
        let img_height = image_data.height();
        let image_transform = *self.ctx.transform();
        let mask_transform = image_transform
            * Affine::scale_non_uniform(
                img_width as f64 / alpha_data.width as f64,
                img_height as f64 / alpha_data.height as f64,
            );
        let mask_image = SolidColorImage {
            color: [0; 3],
            width: alpha_data.width,
            height: alpha_data.height,
            interpolate: alpha_data.interpolate,
        };

        // Keep the original two samplers. The outer private layer is
        // transparent outside their union, including after DestIn.
        // Using a work bound instead of a layer clip avoids applying an active
        // fractional or non-rectangular clip's coverage twice.
        let image = image_transform.transform_rect_bbox(Rect::new(
            0.0,
            0.0,
            f64::from(img_width),
            f64::from(img_height),
        ));
        let mask = mask_transform.transform_rect_bbox(Rect::new(
            0.0,
            0.0,
            f64::from(alpha_data.width),
            f64::from(alpha_data.height),
        ));
        let (bounded, used_work_limit_only) = self.alpha_work_bounds(image, mask);
        if bounded.is_some_and(|r| r.width() <= 0.0 || r.height() <= 0.0) {
            return;
        }
        #[cfg(test)]
        super::record_layer_diagnostic(|d| {
            if bounded.is_some() {
                if used_work_limit_only {
                    d.bounded_alpha_work_limit += 1;
                } else {
                    d.bounded_alpha_integral_clip += 1;
                }
            } else if self.in_type3_glyph || self.inside_pattern || !bounded_alpha_enabled() {
                d.unbounded_alpha_other += 1;
            } else {
                match self.alpha_fallback_reason {
                    super::AlphaFallbackReason::FractionalClip => {
                        d.unbounded_alpha_fractional_clip += 1;
                    }
                    super::AlphaFallbackReason::SoftMask => {
                        d.unbounded_alpha_soft_mask += 1;
                    }
                    super::AlphaFallbackReason::BlendMode => {
                        d.unbounded_alpha_blend += 1;
                    }
                    super::AlphaFallbackReason::Other => {
                        d.unbounded_alpha_other += 1;
                    }
                }
            }
        });
        #[cfg(not(test))]
        let _ = used_work_limit_only;
        #[cfg(test)]
        ALPHA_LAYER_COST.with(|cost| {
            let (draws, rows) = cost.get();
            // Vello 0.4 buckets destructive layers into four-pixel rows.
            // Count the row scope actually submitted to the inner layer.
            let layer_rows = bounded.map_or_else(
                || u64::from(self.ctx.height()).div_ceil(4),
                |r| (r.y1 as u64).div_ceil(4) - r.y0 as u64 / 4,
            );
            cost.set((draws + 1, rows + layer_rows));
        });
        if let Some(work_bounds) = bounded {
            self.ctx
                .push_layer_with_work_bounds(work_bounds, None, None, None);
        } else {
            self.ctx.push_layer(None, None, None, None, None);
        }
        self.ctx.set_transform(image_transform);
        self.draw_image(image_data, None);

        let dest_in = Some(peniko::BlendMode::new(Mix::Normal, Compose::DestIn));
        if let Some(work_bounds) = bounded {
            self.ctx
                .push_layer_with_work_bounds(work_bounds, dest_in, None, None);
        } else {
            self.ctx.push_layer(None, dest_in, None, None, None);
        }
        self.ctx.set_transform(mask_transform);
        // No recursion: the solid image's size and interpolation always match `alpha_data`.
        self.draw_image(RenderImageData::Solid(mask_image), Some(alpha_data));
        self.ctx.pop_layer();
        self.ctx.pop_layer();
        self.ctx.set_transform(image_transform);
    }

    // EVB: upstream's `draw_image`, split into planning, plane selection and
    // drawing so a cached decoded image can be reused or released.
    fn draw_image(&mut self, image_data: RenderImageData<'_>, alpha_data: Option<&LumaData>) {
        let Some(plan) = self.plan_image(&image_data, alpha_data) else {
            let alpha = alpha_data.expect("only a mismatched alpha plane skips the plan");
            return self.draw_image_with_alpha_mask(image_data, alpha);
        };
        let owned_planes: Planes;
        let planes = if plan.needs_resize {
            owned_planes = self.resize_planes(&image_data, alpha_data, &plan);
            ImagePlanes::from(&owned_planes)
        } else if let Some(planes) = unscaled_planes(&image_data, alpha_data) {
            planes
        } else {
            let RenderImageData::Solid(solid) = &image_data else {
                unreachable!("only a solid image without alpha has no planes of its own");
            };
            owned_planes = Planes::Rgb(
                solid
                    .color
                    .repeat(solid.width as usize * solid.height as usize),
            );
            ImagePlanes::from(&owned_planes)
        };
        self.draw_planes(&plan, planes, None);
    }

    /// EVB: draw an image the slice decoded. Its whole pixmap is kept for later
    /// tiles at this zoom and replaces the decoded pixels in the cache. When
    /// resampled, the decoded pixels are released before expansion, as upstream
    /// releases them.
    fn draw_decoded(&mut self, decoded: Rc<DecodedRaster>, drawn_key: Option<(DrawnKey, Affine)>) {
        match &*decoded {
            DecodedRaster::PackedGray(packed) => {
                let plan = self.plan_packed(packed, false);
                if !plan.needs_resize {
                    let key = plan.whole.then_some(drawn_key).flatten();
                    self.draw_planes(&plan, ImagePlanes::PackedGray(packed), key);
                    return;
                }
                if plan.whole {
                    let resized = resample_packed_bilevel_hermite_region(
                        self.global.level,
                        &self.global.hermite_cache,
                        packed,
                        plan.extent,
                        None,
                        &self.global.bands.budget.stop,
                    )
                    .unwrap_or_else(|| {
                        let full = expand_packed_to_luma(packed);
                        resize_image_data(
                            &self.global.scaler,
                            &full,
                            packed.width,
                            packed.height,
                            plan.size.0,
                            plan.size.1,
                            ImagePixelFormat::Luma,
                        )
                    });
                    release_decoded_if_needed(self.global, drawn_key, &plan, plan.compact_bpp);
                    drop(decoded);
                    if plan.compact_bpp < 4 {
                        if let Some((key, scale)) = drawn_key.filter(|_| !plan.padded) {
                            let data = Arc::new(resized);
                            let (w, h) = plan.size;
                            self.global.image_cache.borrow_mut().insert_drawn(
                                key,
                                DrawnImage {
                                    pixels: DrawnPixels::Luma {
                                        data: data.clone(),
                                        width: w as u16,
                                        height: h as u16,
                                    },
                                    quality: plan.quality,
                                    may_have_transparency: false,
                                    scale,
                                    additional: plan.additional_transform,
                                },
                            );
                            self.draw_planes(&plan, ImagePlanes::Luma(&data), None);
                            return;
                        }
                    }
                    self.draw_planes(&plan, ImagePlanes::Luma(&resized), drawn_key);
                } else {
                    let image_transform = plan.cur_transform * plan.additional_transform;
                    let Some((x0, y0, x1, y1)) =
                        self.visible_image_region(image_transform, plan.size.0, plan.size.1)
                    else {
                        return;
                    };
                    if let Some(cropped) = resample_packed_bilevel_hermite_region(
                        self.global.level,
                        &self.global.hermite_cache,
                        packed,
                        plan.extent,
                        Some((x0, y0, x1, y1)),
                        &self.global.bands.budget.stop,
                    ) {
                        self.draw_cropped_planes(
                            &plan,
                            ImagePlanes::Luma(&cropped),
                            x0,
                            y0,
                            x1 - x0,
                            y1 - y0,
                        );
                    } else {
                        let full = expand_packed_to_luma(packed);
                        let resized = resize_image_data(
                            &self.global.scaler,
                            &full,
                            packed.width,
                            packed.height,
                            plan.size.0,
                            plan.size.1,
                            ImagePixelFormat::Luma,
                        );
                        self.draw_planes(&plan, ImagePlanes::Luma(&resized), None);
                    }
                }
            }
            DecodedRaster::Standard { image, alpha, .. } => {
                let image_data = RenderImageData::from(image);
                let alpha_data = alpha.as_ref();
                let mut plan = match self.plan_image(&image_data, alpha_data) {
                    Some(plan) => plan,
                    None => return self.draw_image(image_data, alpha_data),
                };
                plan.whole &= decoded.is_whole();
                if !plan.whole {
                    if plan.needs_resize && alpha_data.is_none() {
                        let image_transform = plan.cur_transform * plan.additional_transform;
                        let Some((x0, y0, x1, y1)) =
                            self.visible_image_region(image_transform, plan.size.0, plan.size.1)
                        else {
                            return;
                        };
                        match image {
                            ImageData::Luma(luma) => {
                                if let Some(cropped) = resample_luma_hermite_region(
                                    self.global.level,
                                    self.global.cores(),
                                    &self.global.hermite_cache,
                                    &luma.data,
                                    luma.width,
                                    luma.height,
                                    plan.extent,
                                    (x0, y0, x1, y1),
                                ) {
                                    self.draw_cropped_planes(
                                        &plan,
                                        ImagePlanes::Luma(&cropped),
                                        x0,
                                        y0,
                                        x1 - x0,
                                        y1 - y0,
                                    );
                                    return;
                                }
                            }
                            ImageData::Rgb(rgb) => {
                                if let Some(cropped) = resample_rgb_hermite_region(
                                    self.global.level,
                                    self.global.cores(),
                                    &self.global.hermite_cache,
                                    &rgb.data,
                                    rgb.width,
                                    rgb.height,
                                    plan.extent,
                                    (x0, y0, x1, y1),
                                ) {
                                    self.draw_cropped_planes(
                                        &plan,
                                        ImagePlanes::Rgb(&cropped),
                                        x0,
                                        y0,
                                        x1 - x0,
                                        y1 - y0,
                                    );
                                    return;
                                }
                            }
                        }
                    }
                    return self.draw_image(image_data, alpha_data);
                }
                if !plan.needs_resize {
                    let planes = unscaled_planes(&image_data, alpha_data)
                        .expect("a decoded image has its own planes");
                    return self.draw_planes(&plan, planes, drawn_key);
                }
                let planes = self.resize_planes(&image_data, alpha_data, &plan);
                release_decoded_if_needed(self.global, drawn_key, &plan, plan.compact_bpp);
                drop(decoded);
                if plan.compact_bpp < 4 && !plan.padded {
                    if let Some((key, scale)) = drawn_key {
                        let (w, h) = plan.size;
                        match planes {
                            Planes::Luma(vec) => {
                                let data = Arc::new(vec);
                                self.global.image_cache.borrow_mut().insert_drawn(
                                    key,
                                    DrawnImage {
                                        pixels: DrawnPixels::Luma {
                                            data: data.clone(),
                                            width: w as u16,
                                            height: h as u16,
                                        },
                                        quality: plan.quality,
                                        may_have_transparency: false,
                                        scale,
                                        additional: plan.additional_transform,
                                    },
                                );
                                self.draw_planes(&plan, ImagePlanes::Luma(&data), None);
                                return;
                            }
                            Planes::Rgb(vec) => {
                                let data = Arc::new(vec);
                                self.global.image_cache.borrow_mut().insert_drawn(
                                    key,
                                    DrawnImage {
                                        pixels: DrawnPixels::Rgb {
                                            data: data.clone(),
                                            width: w as u16,
                                            height: h as u16,
                                        },
                                        quality: plan.quality,
                                        may_have_transparency: false,
                                        scale,
                                        additional: plan.additional_transform,
                                    },
                                );
                                self.draw_planes(&plan, ImagePlanes::Rgb(&data), None);
                                return;
                            }
                            other => {
                                self.draw_planes(
                                    &plan,
                                    ImagePlanes::from(&other),
                                    Some((key, scale)),
                                );
                                return;
                            }
                        }
                    }
                }
                self.draw_planes(&plan, ImagePlanes::from(&planes), drawn_key);
            }
        }
    }

    /// EVB: draw a cached or packed stencil mask under solid fill `color`.
    fn draw_decoded_stencil(
        &mut self,
        decoded: Rc<DecodedStencil>,
        color: [u8; 3],
        drawn_key: Option<(DrawnKey, Affine)>,
    ) {
        match &*decoded {
            DecodedStencil::Packed(packed) => {
                let plan = self.plan_packed(packed, true);
                if !plan.needs_resize {
                    let key = plan.whole.then_some(drawn_key).flatten();
                    self.draw_planes(&plan, ImagePlanes::PackedSolidAlpha(color, packed), key);
                    return;
                }
                if plan.whole {
                    let resized = resample_packed_bilevel_hermite_region(
                        self.global.level,
                        &self.global.hermite_cache,
                        packed,
                        plan.extent,
                        None,
                        &self.global.bands.budget.stop,
                    )
                    .unwrap_or_else(|| {
                        let full = expand_packed_to_luma(packed);
                        resize_image_data(
                            &self.global.scaler,
                            &full,
                            packed.width,
                            packed.height,
                            plan.size.0,
                            plan.size.1,
                            ImagePixelFormat::Luma,
                        )
                    });
                    release_decoded_if_needed(self.global, drawn_key, &plan, 4);
                    drop(decoded);
                    self.draw_planes(&plan, ImagePlanes::SolidAlpha(color, &resized), drawn_key);
                } else {
                    let image_transform = plan.cur_transform * plan.additional_transform;
                    let Some((x0, y0, x1, y1)) =
                        self.visible_image_region(image_transform, plan.size.0, plan.size.1)
                    else {
                        return;
                    };
                    if let Some(cropped) = resample_packed_bilevel_hermite_region(
                        self.global.level,
                        &self.global.hermite_cache,
                        packed,
                        plan.extent,
                        Some((x0, y0, x1, y1)),
                        &self.global.bands.budget.stop,
                    ) {
                        self.draw_cropped_planes(
                            &plan,
                            ImagePlanes::SolidAlpha(color, &cropped),
                            x0,
                            y0,
                            x1 - x0,
                            y1 - y0,
                        );
                    } else {
                        let full = expand_packed_to_luma(packed);
                        let resized = resize_image_data(
                            &self.global.scaler,
                            &full,
                            packed.width,
                            packed.height,
                            plan.size.0,
                            plan.size.1,
                            ImagePixelFormat::Luma,
                        );
                        self.draw_planes(&plan, ImagePlanes::SolidAlpha(color, &resized), None);
                    }
                }
            }
            DecodedStencil::Luma(stencil) => {
                let image_data = RenderImageData::Solid(SolidColorImage {
                    color,
                    width: stencil.width,
                    height: stencil.height,
                    interpolate: stencil.interpolate,
                });
                let plan = match self.plan_image(&image_data, Some(stencil)) {
                    Some(plan) if plan.whole => plan,
                    _ => return self.draw_image(image_data, Some(stencil)),
                };
                if !plan.needs_resize {
                    let planes = ImagePlanes::SolidAlpha(color, &stencil.data);
                    return self.draw_planes(&plan, planes, drawn_key);
                }
                let planes = self.resize_planes(&image_data, Some(stencil), &plan);
                release_decoded_if_needed(self.global, drawn_key, &plan, 4);
                drop(decoded);
                self.draw_planes(&plan, ImagePlanes::from(&planes), drawn_key);
            }
        }
    }

    /// EVB: `plan_image` equivalent for a 1-bit `PackedBilevel` raster or stencil.
    fn plan_packed(&self, packed: &PackedBilevel, may_have_transparency: bool) -> ImagePlan {
        plan_packed_at(
            self.global,
            *self.ctx.transform(),
            self.in_type3_glyph,
            packed,
            may_have_transparency,
        )
    }

    /// EVB: upstream's size and quality decisions for one image draw, or `None`
    /// when the alpha plane needs the separate mask path.
    fn plan_image(
        &self,
        image_data: &RenderImageData<'_>,
        alpha_data: Option<&LumaData>,
    ) -> Option<ImagePlan> {
        plan_image_at(
            self.global,
            *self.ctx.transform(),
            self.in_type3_glyph,
            image_data,
            alpha_data,
        )
    }

    /// EVB: expand `planes` (at the plan's drawn size) and draw them; a whole
    /// pixmap is retained under `drawn_key`.
    fn draw_planes(
        &mut self,
        plan: &ImagePlan,
        planes: ImagePlanes<'_>,
        drawn_key: Option<(DrawnKey, Affine)>,
    ) {
        let (img_width, img_height) = plan.size;
        let image_transform = plan.cur_transform * plan.additional_transform;
        let (x0, y0, x1, y1) = if plan.whole {
            (0, 0, img_width, img_height)
        } else {
            match self.visible_image_region(image_transform, img_width, img_height) {
                Some(region) => region,
                None => return,
            }
        };
        let rgba_data = planes.expand(self.global.level, img_width, x0, y0, x1, y1);
        self.draw_rgba(plan, (x0, y0, x1, y1), rgba_data, drawn_key);
    }

    fn draw_rgba(
        &mut self,
        plan: &ImagePlan,
        (x0, y0, x1, y1): (u32, u32, u32, u32),
        mut rgba_data: Vec<u8>,
        drawn_key: Option<(DrawnKey, Affine)>,
    ) {
        let (mut pixmap_width, mut pixmap_height) = (x1 - x0, y1 - y0);

        if plan.padded {
            let mut padded_image = vec![];
            padded_image.extend(vec![0; (4 * pixmap_width as usize + 16) * 2]);

            for row in rgba_data.chunks_exact(pixmap_width as usize * 4) {
                padded_image.extend([0; 8]);
                padded_image.extend(row);
                padded_image.extend([0; 8]);
            }

            padded_image.extend(vec![0; (4 * pixmap_width as usize + 16) * 2]);
            pixmap_width += 4;
            pixmap_height += 4;

            rgba_data = padded_image;
        }

        let pixmap = Arc::new(Pixmap::from_parts(
            rgba_data,
            pixmap_width as u16,
            pixmap_height as u16,
            PixelMetadata {
                may_have_transparency: plan.may_have_transparency,
                ..Default::default()
            },
        ));
        if !plan.whole {
            // EVB: a partial pixmap starts at the crop corner.
            let crop = Affine::translate((f64::from(x0), f64::from(y0)));
            let image_transform = plan.cur_transform * plan.additional_transform;
            self.draw_pixmap(pixmap, plan.quality, image_transform * crop);
            return;
        }
        if let Some((key, scale)) = drawn_key {
            self.global.image_cache.borrow_mut().insert_drawn(
                key,
                DrawnImage {
                    pixels: DrawnPixels::Pixmap(pixmap.clone()),
                    quality: plan.quality,
                    may_have_transparency: plan.may_have_transparency,
                    scale,
                    additional: plan.additional_transform,
                },
            );
        }
        self.draw_pixmap(
            pixmap,
            plan.quality,
            plan.cur_transform * plan.additional_transform,
        );
    }

    /// EVB: draw a cached `DrawnImage` into `vello_cpu`, expanding the whole
    /// buffer without a crop translation when cached as compact `Luma` or `Rgb`
    /// so `vello_cpu`'s inverse transform stays bit-identical to stock hayro.
    fn draw_drawn_image(&mut self, drawn: &DrawnImage, transform: Affine) {
        let image_transform = transform * drawn.scale * drawn.additional;
        match &drawn.pixels {
            DrawnPixels::Pixmap(pixmap) => {
                self.draw_pixmap(pixmap.clone(), drawn.quality, image_transform);
            }
            DrawnPixels::Luma {
                data,
                width,
                height,
            } => {
                let (w, h) = (u32::from(*width), u32::from(*height));
                let rgba = ImagePlanes::Luma(data).expand(self.global.level, w, 0, 0, w, h);
                let pixmap = Arc::new(Pixmap::from_parts(
                    rgba,
                    *width,
                    *height,
                    PixelMetadata {
                        may_have_transparency: false,
                        ..Default::default()
                    },
                ));
                self.draw_pixmap(pixmap, drawn.quality, image_transform);
            }
            DrawnPixels::Rgb {
                data,
                width,
                height,
            } => {
                let (w, h) = (u32::from(*width), u32::from(*height));
                let rgba = ImagePlanes::Rgb(data).expand(self.global.level, w, 0, 0, w, h);
                let pixmap = Arc::new(Pixmap::from_parts(
                    rgba,
                    *width,
                    *height,
                    PixelMetadata {
                        may_have_transparency: false,
                        ..Default::default()
                    },
                ));
                self.draw_pixmap(pixmap, drawn.quality, image_transform);
            }
        }
    }

    /// EVB: draw a pre-cropped plane buffer positioned at `(x0, y0)` with dimensions `crop_w x crop_h`.
    fn draw_cropped_planes(
        &mut self,
        plan: &ImagePlan,
        planes: ImagePlanes<'_>,
        x0: u32,
        y0: u32,
        crop_w: u32,
        crop_h: u32,
    ) {
        let rgba_data = planes.expand(self.global.level, crop_w, 0, 0, crop_w, crop_h);
        let pixmap = Arc::new(Pixmap::from_parts(
            rgba_data,
            crop_w as u16,
            crop_h as u16,
            PixelMetadata {
                may_have_transparency: plan.may_have_transparency,
                ..Default::default()
            },
        ));
        let image_transform = plan.cur_transform * plan.additional_transform;
        let crop = Affine::translate((f64::from(x0), f64::from(y0)));
        self.draw_pixmap(pixmap, plan.quality, image_transform * crop);
    }

    /// EVB: upstream's resampling branches, kept apart so the decoded source
    /// can be released before expansion.
    fn resize_planes(
        &self,
        image_data: &RenderImageData<'_>,
        alpha_data: Option<&LumaData>,
        plan: &ImagePlan,
    ) -> Planes {
        resize_planes_with(self.global, image_data, alpha_data, plan)
    }

    /// EVB: the image pixels `x0..x1, y0..y1` that can reach the target, padded
    /// by two pixels so neither the drawn rectangle's edge nor the sampler's
    /// edge extension falls inside the target. `None` when nothing is visible.
    fn visible_image_region(
        &self,
        image_transform: Affine,
        width: u32,
        height: u32,
    ) -> Option<(u32, u32, u32, u32)> {
        visible_image_region_for(
            self.ctx.width(),
            self.ctx.height(),
            image_transform,
            width,
            height,
        )
    }

    // EVB: also used for sparse drawing runs.
    pub(super) fn draw_pixmap(
        &mut self,
        pixmap: Arc<Pixmap>,
        quality: ImageQuality,
        transform: Affine,
    ) {
        let (width, height) = (pixmap.width(), pixmap.height());
        let image = Image {
            image: ImageSource::Pixmap(pixmap),
            sampler: ImageSampler {
                x_extend: peniko::Extend::Pad,
                y_extend: peniko::Extend::Pad,
                quality,
                alpha: 1.0,
            },
        };

        self.ctx.set_transform(transform);
        self.ctx.set_paint(image);
        self.ctx
            .fill_rect(&Rect::new(0.0, 0.0, width as f64, height as f64));
    }

    pub(super) fn draw_pdf_image<'a>(
        &mut self,
        image: hayro_interpret::Image<'a, '_>,
        props: ImageDrawProps<'a>,
    ) {
        let local = Rect::new(0.0, 0.0, image.width() as f64, image.height() as f64);
        if self.misses_target(props.transform.transform_rect_bbox(local)) {
            return;
        }

        self.allow_work_bounded_alpha =
            props.soft_mask.is_none() && props.blend_mode == hayro_interpret::BlendMode::Normal;
        if !self.allow_work_bounded_alpha {
            self.bounded_alpha_clip = None;
            #[cfg(test)]
            {
                self.alpha_fallback_reason = if props.soft_mask.is_some() {
                    super::AlphaFallbackReason::SoftMask
                } else {
                    super::AlphaFallbackReason::BlendMode
                };
            }
        }
        self.apply_image_props(&props);
        let mut transform = props.transform;
        self.ctx.set_paint_transform(Affine::IDENTITY);
        self.ctx.set_aliasing_threshold(Some(1));

        let (x, y) = x_y_advances(&transform);
        let target_width = (x.length() * image.width() as f64).ceil() as u32;
        let target_height = (y.length() * image.height() as f64).ceil() as u32;

        match image {
            hayro_interpret::Image::Stencil(s) => {
                // EVB: reuse cached drawn pixmaps or packed 1-bit CCITT stencils
                // across tiles instead of re-decoding the full mask per tile.
                let target = (target_width, target_height);
                let key = self.global.image_cache.borrow_mut().stencil_key(&s, target);
                let paint = s.paint();
                match paint {
                    Paint::Color(c) => {
                        let color = c.to_rgba().to_rgba8();
                        let rgb = [color[0], color[1], color[2]];
                        let alpha = color[3];
                        let drawn_key = key.map(|k| {
                            DrawnKey::new(
                                k,
                                transform,
                                self.in_type3_glyph,
                                self.global.image_phase(transform),
                                Some(rgb),
                            )
                        });
                        let drawn =
                            drawn_key.and_then(|k| self.global.image_cache.borrow_mut().drawn(k));

                        let blend_mode = self.ctx.blend_mode();
                        let push_layer = alpha != 255 || blend_mode != peniko::BlendMode::default();

                        if let Some(drawn) = drawn {
                            let image_transform = transform * drawn.scale;
                            self.ctx.set_transform(image_transform);
                            if push_layer {
                                self.ctx.push_layer(
                                    None,
                                    Some(blend_mode),
                                    Some(alpha as f32 / 255.0),
                                    None,
                                    None,
                                );
                            }
                            let old_rule = *self.ctx.fill_rule();
                            self.ctx.set_fill_rule(Fill::NonZero);
                            self.draw_drawn_image(&drawn, transform);
                            if push_layer {
                                self.ctx.pop_layer();
                            }
                            self.ctx.set_fill_rule(old_rule);
                            self.ctx
                                .set_aliasing_threshold(self.global.aliasing_threshold);
                            return;
                        }

                        let cached = key
                            .and_then(|k| self.global.image_cache.borrow_mut().decoded_stencil(k));
                        let decoded = match cached {
                            Some(decoded) => decoded,
                            None => {
                                let Some(decoded) =
                                    decode_stencil_for_cache(self.global, &s, target)
                                else {
                                    self.ctx
                                        .set_aliasing_threshold(self.global.aliasing_threshold);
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
                        let scale = Affine::scale_non_uniform(sx as f64, sy as f64);
                        transform *= scale;
                        self.ctx.set_transform(transform);
                        if push_layer {
                            self.ctx.push_layer(
                                None,
                                Some(blend_mode),
                                Some(alpha as f32 / 255.0),
                                None,
                                None,
                            );
                        }
                        let old_rule = *self.ctx.fill_rule();
                        self.ctx.set_fill_rule(Fill::NonZero);

                        self.draw_decoded_stencil(decoded, rgb, drawn_key.map(|k| (k, scale)));

                        if push_layer {
                            self.ctx.pop_layer();
                        }
                        self.ctx.set_fill_rule(old_rule);
                    }
                    Paint::Pattern(_) => {
                        let cached = key
                            .and_then(|k| self.global.image_cache.borrow_mut().decoded_stencil(k));
                        let decoded = match cached {
                            Some(decoded) => decoded,
                            None => {
                                let Some(decoded) =
                                    decode_stencil_for_cache(self.global, &s, target)
                                else {
                                    self.ctx
                                        .set_aliasing_threshold(self.global.aliasing_threshold);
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
                        transform *= Affine::scale_non_uniform(sx as f64, sy as f64);
                        let stencil_rect =
                            Rect::new(0.0, 0.0, decoded.width() as f64, decoded.height() as f64);
                        let rect = transform.transform_rect_bbox(stencil_rect);
                        let (bounded, _) = self.alpha_work_bounds(rect, rect);

                        if let Some(work_bounds) = bounded {
                            if work_bounds.width() <= 0.0 || work_bounds.height() <= 0.0 {
                                self.ctx
                                    .set_aliasing_threshold(self.global.aliasing_threshold);
                                return;
                            }
                            self.ctx
                                .push_layer_with_work_bounds(work_bounds, None, None, None);
                        } else {
                            let (width, height) = (self.ctx.width(), self.ctx.height());
                            let mask_pix = {
                                let mut ctx = self.child_context(width, height);
                                let mut sub_renderer = Renderer::new(&mut ctx, self.global);
                                let mut sub_pix = Pixmap::new(width, height);
                                sub_renderer.ctx.set_transform(transform);
                                sub_renderer.draw_decoded_stencil(
                                    Rc::clone(&decoded),
                                    [255, 255, 255],
                                    None,
                                );
                                sub_renderer.paint_child(&mut sub_pix);
                                sub_pix
                            };

                            self.ctx.push_layer(
                                None,
                                Some(self.ctx.blend_mode()),
                                None,
                                Some(Mask::new_luminance(&mask_pix)),
                                None,
                            );
                        }
                        self.ctx.set_transform(transform);

                        let clip_path = self.set_paint(paint, || stencil_rect, false);
                        if let Some(clip_path) = clip_path.as_ref() {
                            self.push_clip_path_inner(clip_path, FillRule::NonZero);
                        }
                        self.ctx.fill_rect(&stencil_rect);
                        if clip_path.is_some() {
                            self.ctx.pop_clip();
                        }

                        if let Some(work_bounds) = bounded {
                            let dest_in =
                                Some(peniko::BlendMode::new(Mix::Normal, Compose::DestIn));
                            self.ctx
                                .push_layer_with_work_bounds(work_bounds, dest_in, None, None);
                            self.ctx.set_paint_transform(Affine::IDENTITY);
                            self.ctx.set_transform(transform);
                            let old_rule = *self.ctx.fill_rule();
                            self.ctx.set_fill_rule(Fill::NonZero);
                            self.draw_decoded_stencil(decoded, [255, 255, 255], None);
                            self.ctx.set_fill_rule(old_rule);
                            self.ctx.pop_layer();
                        }

                        self.ctx.pop_layer();
                    }
                }
            }
            hayro_interpret::Image::Raster(r) => {
                // EVB: when the image's pixels cannot depend on the draw site,
                // draw the pixmap an earlier tile built at this zoom, or reuse
                // the decoded image. Otherwise decode as upstream does.
                let target = (target_width, target_height);
                let key = self.global.image_cache.borrow_mut().key(&r, target);
                let drawn_key = key.map(|key| {
                    DrawnKey::new(
                        key,
                        transform,
                        self.in_type3_glyph,
                        self.global.image_phase(transform),
                        None,
                    )
                });
                let drawn =
                    drawn_key.and_then(|key| self.global.image_cache.borrow_mut().drawn(key));
                if let Some(layout) = self.global.bands.layout(r.stream()) {
                    if let Err(error) = self.draw_bands(&r, layout, drawn_key, drawn.as_deref()) {
                        self.global.bands.fail(error);
                    }
                    self.ctx
                        .set_aliasing_threshold(self.global.aliasing_threshold);
                    return;
                }
                if let Some(drawn) = drawn {
                    self.draw_drawn_image(&drawn, transform);
                    self.ctx
                        .set_aliasing_threshold(self.global.aliasing_threshold);
                    return;
                }
                let size = (self.ctx.width(), self.ctx.height());
                let Some(decoded) = decoded_raster(self.global, &r, key, target, transform, size)
                else {
                    self.ctx
                        .set_aliasing_threshold(self.global.aliasing_threshold);
                    return;
                };
                let (sx, sy) = decoded.scale_factors();
                let scale = Affine::scale_non_uniform(sx as f64, sy as f64);
                transform *= scale;
                self.ctx.set_transform(transform);
                self.draw_decoded(decoded, drawn_key.map(|key| (key, scale)));
            }
        }

        self.ctx
            .set_aliasing_threshold(self.global.aliasing_threshold);
    }

    // EVB: the same pixel geometry and two-pixel sampling halo as the
    // ordinary path. A small preview can live in the existing image cache.
    fn draw_bands(
        &mut self,
        image: &hayro_interpret::RasterImage<'_>,
        layout: crate::bands::Layout,
        key: Option<DrawnKey>,
        drawn: Option<&DrawnImage>,
    ) -> Result<(), evb_pdf_wasm_support::NativeError> {
        if self.in_type3_glyph || self.inside_pattern {
            return Err(crate::validate::too_large(
                "Streamed image in a repeated resource",
            ));
        }
        self.global.bands.charge(layout)?;
        if let Some(drawn) = drawn {
            self.draw_drawn_image(drawn, *self.ctx.transform());
            return Ok(());
        }
        let mut plan = plan_raster(
            self.global,
            *self.ctx.transform(),
            false,
            (layout.width, layout.height),
            image.interpolate() || self.global.force_image_interpolation,
            if layout.alpha {
                Alpha::Premultiplied
            } else {
                Alpha::Opaque
            },
            4,
        );
        // A reduction along one axis need not enlarge the other in memory.
        // Leave magnification to the ordinary pixmap sampler.
        let (max_w, max_h) = layout.max_size();
        if plan.size.0 > max_w || plan.size.1 > max_h {
            plan.size = (plan.size.0.min(max_w), plan.size.1.min(max_h));
            plan.extent = (plan.size.0.into(), plan.size.1.into());
            plan.additional_transform = Affine::scale_non_uniform(
                f64::from(layout.width) / f64::from(plan.size.0),
                f64::from(layout.height) / f64::from(plan.size.1),
            );
        }
        let (w, h) = plan.size;
        let region = if plan.whole {
            (0, 0, w, h)
        } else if let Some(region) =
            self.visible_image_region(plan.cur_transform * plan.additional_transform, w, h)
        {
            region
        } else {
            return Ok(());
        };
        let pixels =
            super::resample::bands::render(self.global, image, layout, plan.extent, region)?;
        self.draw_rgba(&plan, region, pixels, key.map(|k| (k, Affine::IDENTITY)));
        Ok(())
    }

    /// EVB: hand off a cached `DrawnImage` to `vello_cpu` after `TileDevice`
    /// already looked it up.
    pub(super) fn draw_cached_drawn_raster(
        &mut self,
        props: &ImageDrawProps<'_>,
        drawn: &DrawnImage,
    ) {
        self.apply_image_props(props);
        self.ctx.set_paint_transform(Affine::IDENTITY);
        self.ctx.set_aliasing_threshold(Some(1));
        self.draw_drawn_image(drawn, props.transform);
        self.ctx
            .set_aliasing_threshold(self.global.aliasing_threshold);
    }

    /// EVB: hand off an already-decoded raster to `vello_cpu` after `TileDevice`
    /// found it ineligible for the direct single-image fast path.
    pub(super) fn draw_already_decoded_raster(
        &mut self,
        props: &ImageDrawProps<'_>,
        decoded: Rc<DecodedRaster>,
        drawn_key: Option<DrawnKey>,
    ) {
        self.allow_work_bounded_alpha =
            props.soft_mask.is_none() && props.blend_mode == hayro_interpret::BlendMode::Normal;
        if !self.allow_work_bounded_alpha {
            self.bounded_alpha_clip = None;
            #[cfg(test)]
            {
                self.alpha_fallback_reason = if props.soft_mask.is_some() {
                    super::AlphaFallbackReason::SoftMask
                } else {
                    super::AlphaFallbackReason::BlendMode
                };
            }
        }
        self.apply_image_props(props);
        self.ctx.set_paint_transform(Affine::IDENTITY);
        self.ctx.set_aliasing_threshold(Some(1));
        let (sx, sy) = decoded.scale_factors();
        let scale = Affine::scale_non_uniform(sx as f64, sy as f64);
        let transform = props.transform * scale;
        self.ctx.set_transform(transform);
        self.draw_decoded(decoded, drawn_key.map(|key| (key, scale)));
        self.ctx
            .set_aliasing_threshold(self.global.aliasing_threshold);
    }

    /// EVB: hand off a cached `DrawnImage` stencil to `vello_cpu` after `TileDevice`
    /// already looked it up.
    pub(super) fn draw_cached_drawn_stencil(
        &mut self,
        props: &ImageDrawProps<'_>,
        drawn: &DrawnImage,
    ) {
        self.apply_image_props(props);
        self.ctx.set_paint_transform(Affine::IDENTITY);
        self.ctx.set_aliasing_threshold(Some(1));
        let old_rule = *self.ctx.fill_rule();
        self.ctx.set_fill_rule(Fill::NonZero);
        self.draw_drawn_image(drawn, props.transform);
        self.ctx.set_fill_rule(old_rule);
        self.ctx
            .set_aliasing_threshold(self.global.aliasing_threshold);
    }

    /// EVB: hand off an already-decoded stencil to `vello_cpu` after `TileDevice`
    /// found it ineligible for the direct fast path.
    pub(super) fn draw_already_decoded_stencil(
        &mut self,
        props: &ImageDrawProps<'_>,
        decoded: Rc<DecodedStencil>,
        rgb: [u8; 3],
        drawn_key: Option<DrawnKey>,
    ) {
        self.apply_image_props(props);
        self.ctx.set_paint_transform(Affine::IDENTITY);
        self.ctx.set_aliasing_threshold(Some(1));
        let (sx, sy) = decoded.scale_factors();
        let scale = Affine::scale_non_uniform(sx as f64, sy as f64);
        let transform = props.transform * scale;
        self.ctx.set_transform(transform);
        let old_rule = *self.ctx.fill_rule();
        self.ctx.set_fill_rule(Fill::NonZero);
        self.draw_decoded_stencil(decoded, rgb, drawn_key.map(|k| (k, scale)));
        self.ctx.set_fill_rule(old_rule);
        self.ctx
            .set_aliasing_threshold(self.global.aliasing_threshold);
    }
}

/// EVB: release the cached decoded source before expanding/caching drawn pixels
/// only when keeping both decoded and drawn would exceed the cache budget.
pub(super) fn release_decoded_if_needed(
    global: &GlobalState,
    drawn_key: Option<(DrawnKey, Affine)>,
    plan: &ImagePlan,
    bytes_per_pixel: usize,
) {
    if let Some((key, _)) = drawn_key {
        let drawn_bytes = plan.size.0 as usize * plan.size.1 as usize * bytes_per_pixel;
        if !global
            .image_cache
            .borrow()
            .can_retain_decoded_with_drawn(key.image(), drawn_bytes)
        {
            global.image_cache.borrow_mut().release_decoded(key);
        }
    }
}

/// EVB: `plan_image` equivalent for a 1-bit `PackedBilevel` raster or stencil.
pub(super) fn plan_packed_at(
    global: &GlobalState,
    cur_transform: Affine,
    in_type3_glyph: bool,
    packed: &PackedBilevel,
    may_have_transparency: bool,
) -> ImagePlan {
    plan_raster(
        global,
        cur_transform,
        in_type3_glyph,
        (packed.width, packed.height),
        packed.interpolate || global.force_image_interpolation,
        if may_have_transparency {
            Alpha::Stencil
        } else {
            Alpha::Opaque
        },
        1,
    )
}

/// EVB: upstream's size and quality decisions for one image draw, or `None`
/// when the alpha plane needs the separate mask path.
pub(super) fn plan_image_at(
    global: &GlobalState,
    cur_transform: Affine,
    in_type3_glyph: bool,
    image_data: &RenderImageData<'_>,
    alpha_data: Option<&LumaData>,
) -> Option<ImagePlan> {
    let img_width = image_data.width();
    let img_height = image_data.height();
    let interpolate = image_data.interpolate() || global.force_image_interpolation;

    if alpha_data.is_some_and(|a| {
        a.width != img_width
            || a.height != img_height
            || (a.interpolate || global.force_image_interpolation) != interpolate
    }) {
        return None;
    }

    let candidate_bpp = match image_data {
        RenderImageData::Luma(_) => 1,
        RenderImageData::Rgb(_) => 3,
        RenderImageData::Solid(_) => 4,
    };
    Some(plan_raster(
        global,
        cur_transform,
        in_type3_glyph,
        (img_width, img_height),
        interpolate,
        match (image_data, alpha_data) {
            (_, None) => Alpha::Opaque,
            (RenderImageData::Solid(_), _) => Alpha::Stencil,
            _ => Alpha::Premultiplied,
        },
        candidate_bpp,
    ))
}

enum Alpha {
    Opaque,
    Stencil,
    Premultiplied,
}

fn plan_raster(
    global: &GlobalState,
    cur_transform: Affine,
    in_type3_glyph: bool,
    (img_width, img_height): (u32, u32),
    interpolate: bool,
    alpha: Alpha,
    candidate_bpp: usize,
) -> ImagePlan {
    let mut additional_transform = Affine::IDENTITY;
    let (x, y) = x_y_advances(&cur_transform);
    let (x_scale, y_scale) = (x.length() as f32, y.length() as f32);
    let mut quality = if interpolate {
        ImageQuality::Medium
    } else {
        ImageQuality::Low
    };
    let needs_resize = x_scale < 1.0 || y_scale < 1.0;
    let mut extent = (Axis::from(img_width), Axis::from(img_height));
    if needs_resize {
        if in_type3_glyph {
            quality = ImageQuality::High;
        }
        let phase = global
            .image_phase(cur_transform)
            .filter(|_| !interpolate && !in_type3_glyph && !matches!(alpha, Alpha::Premultiplied));
        let axis = |source: u32, scale: f64, offset: Option<f64>| {
            let length = f64::from(source) * scale;
            let limit = u16::MAX / 2;
            match offset {
                Some(start) if (1.0..=f64::from(limit)).contains(&length) => Axis { start, length },
                _ => Axis::from(
                    (source as f32 * scale as f32)
                        .ceil()
                        .max(1.0)
                        .min(limit as f32) as u32,
                ),
            }
        };
        extent = (
            axis(img_width, x.length(), phase.map(|p| p.0)),
            axis(img_height, y.length(), phase.map(|p| p.1)),
        );
        additional_transform = Affine::scale_non_uniform(
            img_width as f64 / extent.0.length,
            img_height as f64 / extent.1.length,
        ) * Affine::translate((-extent.0.start, -extent.1.start));
    }
    let (new_width, new_height) = (extent.0.pixels(), extent.1.pixels());
    let padded = in_type3_glyph;
    let may_have_transparency = padded || !matches!(alpha, Alpha::Opaque);
    if padded {
        additional_transform *= Affine::translate((-2.0, -2.0));
    }

    let rgba_bytes = (new_width as usize + 4) * (new_height as usize + 4) * 4;
    let cache = global.image_cache.borrow();
    let (whole, compact_bpp) = if padded || cache.fits(rgba_bytes) {
        (true, 4)
    } else if !may_have_transparency && needs_resize {
        let compact_bytes = (new_width as usize + 4) * (new_height as usize + 4) * candidate_bpp;
        if candidate_bpp < 4 && cache.fits(compact_bytes) {
            (true, candidate_bpp)
        } else {
            (false, 4)
        }
    } else {
        (false, 4)
    };
    drop(cache);

    ImagePlan {
        cur_transform,
        additional_transform,
        quality,
        may_have_transparency,
        needs_resize,
        source_size: (img_width, img_height),
        size: (new_width, new_height),
        extent,
        padded,
        whole,
        compact_bpp,
    }
}

/// EVB: visible image pixel region `x0..x1, y0..y1` padded by 2 pixels.
pub(super) fn visible_image_region_for(
    target_width: u16,
    target_height: u16,
    image_transform: Affine,
    width: u32,
    height: u32,
) -> Option<(u32, u32, u32, u32)> {
    const PAD: f64 = 2.0;
    let target = Rect::new(0.0, 0.0, f64::from(target_width), f64::from(target_height));
    let inverse = image_transform.inverse();
    if !inverse.is_finite() {
        return None;
    }
    let visible = inverse.transform_rect_bbox(target);
    let clamp = |value: f64, max: u32| value.clamp(0.0, f64::from(max)) as u32;
    let x0 = clamp((visible.x0 - PAD).floor(), width);
    let y0 = clamp((visible.y0 - PAD).floor(), height);
    let x1 = clamp((visible.x1 + PAD).ceil(), width);
    let y1 = clamp((visible.y1 + PAD).ceil(), height);
    (x0 < x1 && y0 < y1).then_some((x0, y0, x1, y1))
}

/// EVB: upstream's resampling branches usable without a `Renderer`.
pub(super) fn resize_planes_with(
    global: &GlobalState,
    image_data: &RenderImageData<'_>,
    alpha_data: Option<&LumaData>,
    plan: &ImagePlan,
) -> Planes {
    let (img_width, img_height) = plan.source_size;
    let (new_width, new_height) = plan.size;
    let scaler = &global.scaler;
    let resize = |data: &[u8], format| {
        resize_image_data(
            scaler, data, img_width, img_height, new_width, new_height, format,
        )
    };
    let fractional = plan.extent != (new_width.into(), new_height.into());
    let prefer_streaming_luma =
        fractional || cfg!(target_arch = "wasm32") || new_width.saturating_mul(2) >= img_width;
    match (image_data, alpha_data) {
        (RenderImageData::Solid(solid), Some(alpha)) => {
            let resized = if prefer_streaming_luma {
                resample_luma_hermite_region(
                    global.level,
                    global.cores(),
                    &global.hermite_cache,
                    &alpha.data,
                    img_width,
                    img_height,
                    plan.extent,
                    (0, 0, new_width, new_height),
                )
            } else {
                None
            }
            .unwrap_or_else(|| resize(&alpha.data, ImagePixelFormat::Luma));
            Planes::SolidAlpha(solid.color, resized)
        }
        (RenderImageData::Luma(luma), None) => {
            let resized = if prefer_streaming_luma {
                resample_luma_hermite_region(
                    global.level,
                    global.cores(),
                    &global.hermite_cache,
                    &luma.data,
                    img_width,
                    img_height,
                    plan.extent,
                    (0, 0, new_width, new_height),
                )
            } else {
                None
            }
            .unwrap_or_else(|| resize(&luma.data, ImagePixelFormat::Luma));
            Planes::Luma(resized)
        }
        (RenderImageData::Luma(luma), Some(alpha)) => {
            Planes::PremultipliedRgba(downscale_with_alpha::<1>(
                global.level,
                scaler,
                &luma.data,
                &alpha.data,
                img_width,
                img_height,
                new_width,
                new_height,
            ))
        }
        (RenderImageData::Rgb(rgb), Some(alpha)) => {
            Planes::PremultipliedRgba(downscale_with_alpha::<3>(
                global.level,
                scaler,
                &rgb.data,
                &alpha.data,
                img_width,
                img_height,
                new_width,
                new_height,
            ))
        }
        (RenderImageData::Rgb(rgb), None) if fractional => Planes::Rgb(
            resample_rgb_hermite_region(
                global.level,
                global.cores(),
                &global.hermite_cache,
                &rgb.data,
                img_width,
                img_height,
                plan.extent,
                (0, 0, new_width, new_height),
            )
            .unwrap_or_else(|| resize(&rgb.data, ImagePixelFormat::Rgb)),
        ),
        (RenderImageData::Rgb(rgb), None) => Planes::Rgb(resize(&rgb.data, ImagePixelFormat::Rgb)),
        (RenderImageData::Solid(solid), None) => {
            let rgba = solid
                .color
                .repeat(solid.width as usize * solid.height as usize)
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 255])
                .collect::<Vec<_>>();
            Planes::PremultipliedRgba(resize(&rgba, ImagePixelFormat::PremultipliedRgba))
        }
    }
}

/// EVB: decode a stencil XObject using the packed 1-bit fast paths or hayro.
pub(super) fn decode_stencil_for_cache(
    global: &GlobalState,
    s: &hayro_interpret::StencilImage<'_, '_>,
    target: (u32, u32),
) -> Option<DecodedStencil> {
    let stop = &global.bands.budget.stop;
    if stop.wanted() {
        return None;
    }
    let mut decoded = None;
    if global.image_cache.borrow().is_enabled() {
        let (st, w, h, interp) = (s.stream(), s.width(), s.height(), s.interpolate());
        decoded = try_decode_ccitt_stencil_packed(st, w, h, interp, stop)
            .or_else(|| try_decode_jbig2_stencil_packed(st, w, h, interp, stop))
            .or_else(|| try_decode_flate_stencil_packed(st, w, h, interp, stop))
            .map(DecodedStencil::Packed);
    }
    if decoded.is_none() && !stop.wanted() {
        s.with_stencil(
            |luma, _| decoded = Some(DecodedStencil::Luma(luma)),
            Some(target),
        );
    }
    (!stop.wanted()).then_some(decoded).flatten()
}

/// EVB: decode a raster XObject using the packed bilevel / SIMD Flate fast paths or hayro.
/// The decoded picture with at least the rows that the tile shows. Rows that a
/// tile before this one decoded are kept, so each is decoded once.
pub(super) fn decoded_raster(
    global: &GlobalState,
    r: &hayro_interpret::RasterImage<'_>,
    key: Option<ImageKey>,
    target: (u32, u32),
    transform: Affine,
    (width, height): (u16, u16),
) -> Option<Rc<DecodedRaster>> {
    let all = 0..r.height();
    // A picture small enough to be kept as drawn is drawn whole. One that is
    // kept decoded is decoded once, as each part of it costs nearly as much.
    let drawn = (target.0 as usize + 4) * (target.1 as usize + 4) * 3;
    let whole = {
        let cache = global.image_cache.borrow();
        cache.fits(drawn) || key.is_some_and(|key| cache.keeps_jpx(key, r.width(), all.end))
    };
    let mut rows = visible_image_region_for(width, height, transform, r.width(), all.end)
        .filter(|_| !whole)
        .map_or(all.clone(), |(_, top, _, bottom)| {
            // The crop has two more pixels on each side, and the filter reads on.
            let margin = (4.0 / x_y_advances(&transform).1.length()).ceil() as u32 + 4;
            top.saturating_sub(margin)..bottom.saturating_add(margin).min(all.end)
        });
    let cached = key.and_then(|key| global.image_cache.borrow_mut().decoded(key));
    if let Some(cached) = cached {
        let old = cached.rows(all.end);
        if old.start <= rows.start && rows.end <= old.end {
            return Some(cached);
        }
        if (old.start..=old.end).contains(&rows.start) {
            rows.start = old.end.saturating_sub(1);
        } else if (old.start..=old.end).contains(&rows.end) {
            rows.end = old.start + 1;
        }
    }
    let mut decoded = decode_raster_for_cache(global, r, target, rows)?;
    let mut cache = global.image_cache.borrow_mut();
    let old = key.and_then(|key| cache.take_decoded(key));
    decoded.join(old.map(Rc::unwrap_or_clone));
    Some(match key {
        Some(key) => cache.insert_decoded(key, decoded),
        None => Rc::new(decoded),
    })
}

fn decode_raster_for_cache(
    global: &GlobalState,
    r: &hayro_interpret::RasterImage<'_>,
    target: (u32, u32),
    rows: Range<u32>,
) -> Option<DecodedRaster> {
    let stop = &global.bands.budget.stop;
    if stop.wanted() {
        return None;
    }
    let mut decoded = None;
    if global.image_cache.borrow().is_enabled() {
        let (st, w, h, interp) = (r.stream(), r.width(), r.height(), r.interpolate());
        let (alpha, rows) = (None, 0..h);
        let flate = |image| DecodedRaster::Standard { image, alpha, rows };
        decoded = try_decode_ccitt_raster_packed(st, w, h, interp, stop)
            .or_else(|| try_decode_jbig2_raster_packed(st, w, h, interp, stop))
            .or_else(|| try_decode_flate_raster_packed(st, w, h, interp, stop))
            .map(DecodedRaster::PackedGray)
            .or_else(|| try_decode_flate_u8_raster(st, w, h, interp, stop).map(flate));
    }
    if decoded.is_none() && !stop.wanted() {
        let target = match global.bands.jpx {
            Some((id, w, h)) if r.stream().dict().obj_id() == Some(id) => {
                let (full_w, full_h) = (r.width(), r.height());
                if w < target.0.min(full_w) || h < target.1.min(full_h) {
                    global.bands.budget.note_less_detail();
                }
                (target.0.clamp(1, w), target.1.clamp(1, h))
            }
            _ => target,
        };
        r.want_rows(rows);
        r.with_rgba(
            |mut image, alpha| {
                let (_, height) = plane(&mut image);
                let (rows, whole) = r.decoded_rows().unwrap_or((0..*height, *height));
                *height = whole;
                decoded = Some(DecodedRaster::Standard { image, alpha, rows });
            },
            Some(target),
        );
    }
    (!stop.wanted()).then_some(decoded).flatten()
}

/// EVB: an unresampled image's own planes, borrowed; `None` for a solid
/// color without alpha, which upstream expands from the color alone.
fn unscaled_planes<'p>(
    image_data: &RenderImageData<'p>,
    alpha_data: Option<&'p LumaData>,
) -> Option<ImagePlanes<'p>> {
    Some(match (image_data, alpha_data) {
        (RenderImageData::Solid(solid), Some(alpha)) => {
            ImagePlanes::SolidAlpha(solid.color, &alpha.data)
        }
        (RenderImageData::Luma(luma), None) => ImagePlanes::Luma(&luma.data),
        (RenderImageData::Luma(luma), Some(alpha)) => {
            ImagePlanes::LumaAlpha(&luma.data, &alpha.data)
        }
        (RenderImageData::Rgb(rgb), None) => ImagePlanes::Rgb(&rgb.data),
        (RenderImageData::Rgb(rgb), Some(alpha)) => ImagePlanes::RgbAlpha(&rgb.data, &alpha.data),
        (RenderImageData::Solid(_), None) => return None,
    })
}

/// Expand a whole 1-bit `PackedBilevel` into a dense 8-bit `Luma` slice
/// (fallback only when `resample_packed_bilevel_hermite` declines).
pub(super) fn expand_packed_to_luma(packed: &PackedBilevel) -> Vec<u8> {
    let w = packed.width as usize;
    let h = packed.height as usize;
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let dst = &mut out[y * w..(y + 1) * w];
        if let Some(solid) = packed.row_uniform(y) {
            if solid != 0 {
                dst.fill(solid);
            }
            continue;
        }
        let row = &packed.data[y * packed.stride..(y + 1) * packed.stride];
        for (x, slot) in dst.iter_mut().enumerate() {
            if ((row[x >> 3] >> (7 - (x & 7))) & 1) != 0 {
                *slot = 255;
            }
        }
    }
    out
}

// EVB: the resampling helpers borrow their input.
fn resize_image_data(
    scaler: &Scaler,
    data: &[u8],
    src_width: u32,
    src_height: u32,
    new_width: u32,
    new_height: u32,
    pixel_format: ImagePixelFormat,
) -> Vec<u8> {
    match pixel_format {
        ImagePixelFormat::Luma => resize_image_data_impl::<1>(
            scaler,
            data,
            src_width,
            src_height,
            new_width,
            new_height,
            |scaler, source_size, target_size| {
                scaler.plan_planar_resampling(source_size, target_size)
            },
        ),
        ImagePixelFormat::Rgb => resize_image_data_impl::<3>(
            scaler,
            data,
            src_width,
            src_height,
            new_width,
            new_height,
            |scaler, source_size, target_size| scaler.plan_rgb_resampling(source_size, target_size),
        ),
        ImagePixelFormat::PremultipliedRgba => resize_image_data_impl::<4>(
            scaler,
            data,
            src_width,
            src_height,
            new_width,
            new_height,
            |scaler, source_size, target_size| {
                scaler.plan_rgba_resampling(source_size, target_size, false)
            },
        ),
    }
}

fn resize_image_data_impl<const N: usize>(
    scaler: &Scaler,
    data: &[u8],
    src_width: u32,
    src_height: u32,
    new_width: u32,
    new_height: u32,
    plan: impl FnOnce(&Scaler, ImageSize, ImageSize) -> Result<Arc<Resampling<u8, N>>, PicScaleError>,
) -> Vec<u8> {
    let source_size = ImageSize::new(src_width as usize, src_height as usize);
    let target_size = ImageSize::new(new_width as usize, new_height as usize);
    let src =
        ImageStore::<u8, N>::from_slice(data, src_width as usize, src_height as usize).unwrap();
    let mut out = vec![0; new_width as usize * new_height as usize * N];
    let mut dst =
        ImageStoreMut::<u8, N>::from_slice(&mut out, new_width as usize, new_height as usize)
            .unwrap();
    let plan = plan(scaler, source_size, target_size).unwrap();
    plan.resample(&src, &mut dst).unwrap();
    out
}

fn downscale_with_alpha<const N: usize>(
    level: Level,
    scaler: &Scaler,
    color: &[u8],
    alpha: &[u8],
    src_width: u32,
    src_height: u32,
    new_width: u32,
    new_height: u32,
) -> Vec<u8> {
    let mut color = color.to_vec();
    premultiply_with_alpha::<N>(level, &mut color, alpha);

    let color_format = if N == 1 {
        ImagePixelFormat::Luma
    } else {
        ImagePixelFormat::Rgb
    };
    let color = resize_image_data(
        scaler,
        &color,
        src_width,
        src_height,
        new_width,
        new_height,
        color_format,
    );
    let alpha = resize_image_data(
        scaler,
        alpha,
        src_width,
        src_height,
        new_width,
        new_height,
        ImagePixelFormat::Luma,
    );

    color
        .as_chunks::<N>()
        .0
        .iter()
        .zip(alpha)
        .flat_map(|(pixel, a)| match pixel.as_slice() {
            [g] => [*g, *g, *g, a],
            [r, g, b] => [*r, *g, *b, a],
            _ => unreachable!(),
        })
        .collect()
}

fn premultiply_with_alpha<const N: usize>(level: Level, color: &mut [u8], alpha: &[u8]) {
    let simd_pixels = alpha.len() / 32 * 32;
    let (simd_color, tail_color) = color.split_at_mut(simd_pixels * N);
    let (simd_alpha, tail_alpha) = alpha.split_at(simd_pixels);

    #[inline(always)]
    fn premultiply_luma_simd<S: Simd>(simd: S, luma: &mut [u8], alpha: &[u8]) {
        for (luma, alpha) in luma
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(alpha.as_chunks::<32>().0)
        {
            let premultiplied = normalized_mul(
                simd,
                u8x32::from_slice(simd, luma),
                u8x32::from_slice(simd, alpha),
            );
            premultiplied.store_slice(luma);
        }
    }

    #[inline(always)]
    fn premultiply_rgb_simd<S: Simd>(simd: S, rgb: &mut [u8], alpha: &[u8]) {
        const ALPHA_INDICES: [[u8; 16]; 3] = [
            [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5],
            [5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10],
            [
                10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15,
            ],
        ];

        let [i0, i1, i2] = ALPHA_INDICES;
        let (i0, i1, i2) = (i0.simd_into(simd), i1.simd_into(simd), i2.simd_into(simd));

        for (rgb, alpha) in rgb
            .as_chunks_mut::<96>()
            .0
            .iter_mut()
            .zip(alpha.as_chunks::<32>().0)
        {
            let (low, high) = simd.split_u8x32(u8x32::from_slice(simd, alpha));
            let alphas = [
                simd.combine_u8x16(
                    simd.swizzle_dyn_u8x16(low, i0),
                    simd.swizzle_dyn_u8x16(low, i1),
                ),
                simd.combine_u8x16(
                    simd.swizzle_dyn_u8x16(low, i2),
                    simd.swizzle_dyn_u8x16(high, i0),
                ),
                simd.combine_u8x16(
                    simd.swizzle_dyn_u8x16(high, i1),
                    simd.swizzle_dyn_u8x16(high, i2),
                ),
            ];

            for (rgb, alpha) in rgb.as_chunks_mut::<32>().0.iter_mut().zip(alphas) {
                normalized_mul(simd, u8x32::from_slice(simd, rgb), alpha).store_slice(rgb);
            }
        }
    }

    if N == 1 {
        fearless_simd::dispatch!(level, simd => premultiply_luma_simd(simd, simd_color, simd_alpha));
    } else {
        fearless_simd::dispatch!(level, simd => premultiply_rgb_simd(simd, simd_color, simd_alpha));
    }

    for (pixel, a) in tail_color.as_chunks_mut::<N>().0.iter_mut().zip(tail_alpha) {
        for c in pixel {
            *c = div_255(u16::from(*c) * u16::from(*a)) as u8;
        }
    }
}

/// EVB: SIMD expand `Luma8` row into opaque `[g, g, g, 255]` RGBA8.
pub(super) fn expand_luma_row(level: Level, luma: &[u8], out: &mut [u8]) {
    debug_assert_eq!(luma.len() * 4, out.len());
    let simd_px = luma.len() / 16 * 16;
    let (src_simd, src_tail) = luma.split_at(simd_px);
    let (dst_simd, dst_tail) = out.split_at_mut(simd_px * 4);

    #[inline(always)]
    fn expand_luma_simd<S: Simd>(simd: S, src: &[u8], dst: &mut [u8]) {
        const I0: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
        const I1: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
        const I2: [u8; 16] = [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11];
        const I3: [u8; 16] = [
            12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
        ];
        const ALPHA_OR: [u8; 16] = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];

        let (i0, i1, i2, i3) = (
            I0.simd_into(simd),
            I1.simd_into(simd),
            I2.simd_into(simd),
            I3.simd_into(simd),
        );
        let alpha_or: u8x16<S> = ALPHA_OR.simd_into(simd);

        for (s_chunk, d_chunk) in src
            .as_chunks::<16>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<64>().0)
        {
            let g = u8x16::from_slice(simd, s_chunk);
            (simd.swizzle_dyn_u8x16(g, i0) | alpha_or).store_slice(&mut d_chunk[0..16]);
            (simd.swizzle_dyn_u8x16(g, i1) | alpha_or).store_slice(&mut d_chunk[16..32]);
            (simd.swizzle_dyn_u8x16(g, i2) | alpha_or).store_slice(&mut d_chunk[32..48]);
            (simd.swizzle_dyn_u8x16(g, i3) | alpha_or).store_slice(&mut d_chunk[48..64]);
        }
    }

    if simd_px > 0 {
        fearless_simd::dispatch!(level, simd => expand_luma_simd(simd, src_simd, dst_simd));
    }
    for (dst, &g) in dst_tail.as_chunks_mut::<4>().0.iter_mut().zip(src_tail) {
        *dst = [g, g, g, 255];
    }
}

/// EVB: SIMD expand `Rgb8` row into opaque `[r, g, b, 255]` RGBA8.
pub(super) fn expand_rgb_row(level: Level, rgb: &[u8], out: &mut [u8]) {
    debug_assert_eq!(rgb.len() / 3 * 4, out.len());
    let pixels = rgb.len() / 3;
    let simd_px = pixels / 16 * 16;
    let (src_simd, src_tail) = rgb.split_at(simd_px * 3);
    let (dst_simd, dst_tail) = out.split_at_mut(simd_px * 4);

    #[inline(always)]
    fn expand_rgb_simd<S: Simd>(simd: S, src: &[u8], dst: &mut [u8]) {
        const IDX_LO: [u8; 16] = [0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0];
        const IDX_HI: [u8; 16] = [4, 5, 6, 0, 7, 8, 9, 0, 10, 11, 12, 0, 13, 14, 15, 0];
        const ALPHA_OR: [u8; 16] = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];

        let idx_lo: u8x16<S> = IDX_LO.simd_into(simd);
        let idx_hi: u8x16<S> = IDX_HI.simd_into(simd);
        let alpha_or: u8x16<S> = ALPHA_OR.simd_into(simd);

        for (s_chunk, d_chunk) in src
            .as_chunks::<48>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<64>().0)
        {
            let v0 = u8x16::from_slice(simd, &s_chunk[0..16]);
            let v1 = u8x16::from_slice(simd, &s_chunk[12..28]);
            let v2 = u8x16::from_slice(simd, &s_chunk[24..40]);
            let v3 = u8x16::from_slice(simd, &s_chunk[32..48]);
            (simd.swizzle_dyn_u8x16(v0, idx_lo) | alpha_or).store_slice(&mut d_chunk[0..16]);
            (simd.swizzle_dyn_u8x16(v1, idx_lo) | alpha_or).store_slice(&mut d_chunk[16..32]);
            (simd.swizzle_dyn_u8x16(v2, idx_lo) | alpha_or).store_slice(&mut d_chunk[32..48]);
            (simd.swizzle_dyn_u8x16(v3, idx_hi) | alpha_or).store_slice(&mut d_chunk[48..64]);
        }
    }

    if simd_px > 0 {
        fearless_simd::dispatch!(level, simd => expand_rgb_simd(simd, src_simd, dst_simd));
    }
    for (dst, px) in dst_tail
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src_tail.as_chunks::<3>().0)
    {
        *dst = [px[0], px[1], px[2], 255];
    }
}

/// EVB: single-pass fused SIMD expand + premultiply for `Luma8 + Alpha8`.
fn expand_luma_alpha_premul_row(level: Level, luma: &[u8], alpha: &[u8], out: &mut [u8]) {
    debug_assert_eq!(luma.len(), alpha.len());
    debug_assert_eq!(luma.len() * 4, out.len());
    let simd_px = luma.len() / 32 * 32;
    let (l_simd, l_tail) = luma.split_at(simd_px);
    let (a_simd, a_tail) = alpha.split_at(simd_px);
    let (dst_simd, dst_tail) = out.split_at_mut(simd_px * 4);

    #[inline(always)]
    fn expand_luma_alpha_simd<S: Simd>(simd: S, luma: &[u8], alpha: &[u8], dst: &mut [u8]) {
        const I0: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
        const I1: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
        const I2: [u8; 16] = [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11];
        const I3: [u8; 16] = [
            12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
        ];
        let (i0, i1, i2, i3) = (
            I0.simd_into(simd),
            I1.simd_into(simd),
            I2.simd_into(simd),
            I3.simd_into(simd),
        );
        let alpha_lanes: mask8x16<S> =
            [0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1].simd_into(simd);

        for ((lc, ac), dc) in luma
            .as_chunks::<32>()
            .0
            .iter()
            .zip(alpha.as_chunks::<32>().0)
            .zip(dst.as_chunks_mut::<128>().0)
        {
            let g = u8x32::from_slice(simd, lc);
            let a = u8x32::from_slice(simd, ac);
            let pm = normalized_mul(simd, g, a);
            let (pm_lo, pm_hi) = simd.split_u8x32(pm);
            let (a_lo, a_hi) = simd.split_u8x32(a);

            alpha_lanes
                .select(
                    simd.swizzle_dyn_u8x16(a_lo, i0),
                    simd.swizzle_dyn_u8x16(pm_lo, i0),
                )
                .store_slice(&mut dc[0..16]);
            alpha_lanes
                .select(
                    simd.swizzle_dyn_u8x16(a_lo, i1),
                    simd.swizzle_dyn_u8x16(pm_lo, i1),
                )
                .store_slice(&mut dc[16..32]);
            alpha_lanes
                .select(
                    simd.swizzle_dyn_u8x16(a_lo, i2),
                    simd.swizzle_dyn_u8x16(pm_lo, i2),
                )
                .store_slice(&mut dc[32..48]);
            alpha_lanes
                .select(
                    simd.swizzle_dyn_u8x16(a_lo, i3),
                    simd.swizzle_dyn_u8x16(pm_lo, i3),
                )
                .store_slice(&mut dc[48..64]);
            alpha_lanes
                .select(
                    simd.swizzle_dyn_u8x16(a_hi, i0),
                    simd.swizzle_dyn_u8x16(pm_hi, i0),
                )
                .store_slice(&mut dc[64..80]);
            alpha_lanes
                .select(
                    simd.swizzle_dyn_u8x16(a_hi, i1),
                    simd.swizzle_dyn_u8x16(pm_hi, i1),
                )
                .store_slice(&mut dc[80..96]);
            alpha_lanes
                .select(
                    simd.swizzle_dyn_u8x16(a_hi, i2),
                    simd.swizzle_dyn_u8x16(pm_hi, i2),
                )
                .store_slice(&mut dc[96..112]);
            alpha_lanes
                .select(
                    simd.swizzle_dyn_u8x16(a_hi, i3),
                    simd.swizzle_dyn_u8x16(pm_hi, i3),
                )
                .store_slice(&mut dc[112..128]);
        }
    }

    if simd_px > 0 {
        fearless_simd::dispatch!(level, simd => expand_luma_alpha_simd(simd, l_simd, a_simd, dst_simd));
    }
    for (dst, (&g, &a)) in dst_tail
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(l_tail.iter().zip(a_tail))
    {
        let pm = div_255(u16::from(g) * u16::from(a)) as u8;
        *dst = [pm, pm, pm, a];
    }
}

/// EVB: single-pass fused SIMD expand + premultiply for `Rgb8 + Alpha8`.
fn expand_rgb_alpha_premul_row(level: Level, rgb: &[u8], alpha: &[u8], out: &mut [u8]) {
    debug_assert_eq!(rgb.len() / 3, alpha.len());
    debug_assert_eq!(alpha.len() * 4, out.len());
    let simd_px = alpha.len() / 16 * 16;
    let (r_simd, r_tail) = rgb.split_at(simd_px * 3);
    let (a_simd, a_tail) = alpha.split_at(simd_px);
    let (dst_simd, dst_tail) = out.split_at_mut(simd_px * 4);

    #[inline(always)]
    fn expand_rgb_alpha_simd<S: Simd>(simd: S, rgb: &[u8], alpha: &[u8], dst: &mut [u8]) {
        const IDX_LO: [u8; 16] = [0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0];
        const IDX_HI: [u8; 16] = [4, 5, 6, 0, 7, 8, 9, 0, 10, 11, 12, 0, 13, 14, 15, 0];
        const A0: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
        const A1: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
        const A2: [u8; 16] = [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11];
        const A3: [u8; 16] = [
            12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
        ];
        let idx_lo: u8x16<S> = IDX_LO.simd_into(simd);
        let idx_hi: u8x16<S> = IDX_HI.simd_into(simd);
        let (a0, a1, a2, a3) = (
            A0.simd_into(simd),
            A1.simd_into(simd),
            A2.simd_into(simd),
            A3.simd_into(simd),
        );
        let alpha_lanes: mask8x32<S> = [
            0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0,
            -1, 0, 0, 0, -1,
        ]
        .simd_into(simd);

        for ((rc, ac), dc) in rgb
            .as_chunks::<48>()
            .0
            .iter()
            .zip(alpha.as_chunks::<16>().0)
            .zip(dst.as_chunks_mut::<64>().0)
        {
            let a = u8x16::from_slice(simd, ac);
            let c01 = simd.combine_u8x16(
                simd.swizzle_dyn_u8x16(u8x16::from_slice(simd, &rc[0..16]), idx_lo),
                simd.swizzle_dyn_u8x16(u8x16::from_slice(simd, &rc[12..28]), idx_lo),
            );
            let a01 =
                simd.combine_u8x16(simd.swizzle_dyn_u8x16(a, a0), simd.swizzle_dyn_u8x16(a, a1));
            let pm01 = normalized_mul(simd, c01, a01);
            alpha_lanes.select(a01, pm01).store_slice(&mut dc[0..32]);

            let c23 = simd.combine_u8x16(
                simd.swizzle_dyn_u8x16(u8x16::from_slice(simd, &rc[24..40]), idx_lo),
                simd.swizzle_dyn_u8x16(u8x16::from_slice(simd, &rc[32..48]), idx_hi),
            );
            let a23 =
                simd.combine_u8x16(simd.swizzle_dyn_u8x16(a, a2), simd.swizzle_dyn_u8x16(a, a3));
            let pm23 = normalized_mul(simd, c23, a23);
            alpha_lanes.select(a23, pm23).store_slice(&mut dc[32..64]);
        }
    }

    if simd_px > 0 {
        fearless_simd::dispatch!(level, simd => expand_rgb_alpha_simd(simd, r_simd, a_simd, dst_simd));
    }
    for (dst, (px, &a)) in dst_tail
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(r_tail.as_chunks::<3>().0.iter().zip(a_tail))
    {
        let au = u16::from(a);
        *dst = [
            div_255(u16::from(px[0]) * au) as u8,
            div_255(u16::from(px[1]) * au) as u8,
            div_255(u16::from(px[2]) * au) as u8,
            a,
        ];
    }
}

#[inline(always)]
fn normalized_mul<S: Simd>(simd: S, a: u8x32<S>, b: u8x32<S>) -> u8x32<S> {
    let (a_low, a_high) = simd.widen_u8x32(a);
    let (b_low, b_high) = simd.widen_u8x32(b);
    simd.narrow_u16x16((a_low * b_low).div_255(), (a_high * b_high).div_255())
}

trait Div255Ext {
    fn div_255(self) -> Self;
}

impl<S: Simd> Div255Ext for u16x16<S> {
    #[inline(always)]
    fn div_255(self) -> Self {
        (self + Self::splat(self.simd, 255)) >> 8
    }
}

#[inline(always)]
pub(super) const fn div_255(value: u16) -> u16 {
    (value + 255) >> 8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_expand_rows_match_scalar_across_tail_lengths() {
        let level = Level::new();
        for len in 0..=99usize {
            let luma: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let alpha: Vec<u8> = (0..len).map(|i| ((i * 71 + 5) & 0xFF) as u8).collect();
            let rgb: Vec<u8> = (0..len * 3).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();

            let mut got = vec![0u8; len * 4];
            expand_luma_row(level, &luma, &mut got);
            let exp: Vec<u8> = luma.iter().flat_map(|&g| [g, g, g, 255]).collect();
            assert_eq!(got, exp, "expand_luma_row len={len}");

            got.fill(0);
            expand_rgb_row(level, &rgb, &mut got);
            let exp: Vec<u8> = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect();
            assert_eq!(got, exp, "expand_rgb_row len={len}");

            got.fill(0);
            expand_luma_alpha_premul_row(level, &luma, &alpha, &mut got);
            let exp: Vec<u8> = luma
                .iter()
                .zip(&alpha)
                .flat_map(|(&g, &a)| {
                    let pm = div_255(u16::from(g) * u16::from(a)) as u8;
                    [pm, pm, pm, a]
                })
                .collect();
            assert_eq!(got, exp, "expand_luma_alpha_premul_row len={len}");

            got.fill(0);
            expand_rgb_alpha_premul_row(level, &rgb, &alpha, &mut got);
            let exp: Vec<u8> = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .zip(&alpha)
                .flat_map(|(p, &a)| {
                    let au = u16::from(a);
                    [
                        div_255(u16::from(p[0]) * au) as u8,
                        div_255(u16::from(p[1]) * au) as u8,
                        div_255(u16::from(p[2]) * au) as u8,
                        a,
                    ]
                })
                .collect();
            assert_eq!(got, exp, "expand_rgb_alpha_premul_row len={len}");
        }
    }
}
