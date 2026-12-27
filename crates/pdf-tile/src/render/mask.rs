use super::{convert_blend_mode, derive_settings, GlobalState, Renderer};
use hayro_interpret::{BlendMode, CacheKey, MaskType, SoftMask};
use kurbo::{Affine, Rect};
use vello_cpu::color::palette::css::BLACK;
use vello_cpu::color::{AlphaColor, Srgb};
use vello_cpu::geometry::RectU16;
use vello_cpu::{Mask, Pixmap, PixmapMut, PlacedMask, RenderContext, RenderSettings, Resources};

/// Cap the scratch pixel buffer retained across soft masks in one render pass (1 MiB,
/// e.g. 512x512 RGBA8) so small bounded masks reuse allocations without holding a large
/// full-page RGBA buffer alive across the rest of the page render.
const MAX_RETAINED_SCRATCH_PIX_BYTES: usize = 1024 * 1024;

#[cfg(test)]
thread_local! {
    static FORCE_FULL_SOFT_MASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn force_full_soft_mask(force: bool) -> bool {
    FORCE_FULL_SOFT_MASK.with(|cell| cell.replace(force))
}

/// Reusable scratch buffers for soft mask rasterization within a single render pass.
pub(crate) struct SoftMaskScratch {
    ctx: RenderContext,
    resources: Resources,
    pix_buf: Vec<u8>,
}

impl SoftMaskScratch {
    fn new(width: u16, height: u16, settings: RenderSettings) -> Self {
        Self {
            ctx: RenderContext::new_with(width, height, derive_settings(&settings)),
            resources: Resources::default(),
            pix_buf: Vec::new(),
        }
    }
}

fn soft_mask_background(mask: &SoftMask<'_>) -> (AlphaColor<Srgb>, bool, u8) {
    let bg_rgba = mask.background_color().to_rgba();
    let bg_color = AlphaColor::<Srgb>::new(bg_rgba.components());
    let apply_bg = mask.mask_type() == MaskType::Luminosity
        && bg_rgba.to_rgba8() != BLACK.to_rgba8().to_u8_array();
    let raw_outside = match mask.mask_type() {
        MaskType::Alpha => 0,
        MaskType::Luminosity if !apply_bg => 0,
        MaskType::Luminosity => {
            let pixel = bg_color.premultiply().to_rgba8();
            let r = f32::from(pixel.r) / 255.0;
            let g = f32::from(pixel.g) / 255.0;
            let b = f32::from(pixel.b) / 255.0;
            let luma = r * 0.2126 + g * 0.7152 + b * 0.0722;
            (luma * 255.0 + 0.5) as u8
        }
    };
    let mut outside = [raw_outside];
    if let Some(transfer_function) = mask.transfer_function() {
        transfer_function.apply_to(&mut outside);
    }
    (bg_color, apply_bg, outside[0])
}

fn rect_to_u16_clamped(rect: Rect, width: u16, height: u16) -> Option<RectU16> {
    let rect = rect.abs();
    if ![rect.x0, rect.y0, rect.x1, rect.y1]
        .iter()
        .all(|v| v.is_finite())
    {
        return None;
    }
    // Inflate by 1 px so fractional or rotated edges keep full anti-aliased coverage.
    let inflated = rect.inflate(1.0, 1.0);
    let max_x = f64::from(width);
    let max_y = f64::from(height);
    let x0 = inflated.x0.clamp(0.0, max_x).floor() as u16;
    let y0 = inflated.y0.clamp(0.0, max_y).floor() as u16;
    let x1 = inflated.x1.clamp(0.0, max_x).ceil() as u16;
    let y1 = inflated.y1.clamp(0.0, max_y).ceil() as u16;
    if x0 >= x1 || y0 >= y1 {
        Some(RectU16::ZERO)
    } else {
        Some(RectU16::new(x0, y0, x1, y1))
    }
}

fn align_origin_to_tiles(rect: RectU16) -> RectU16 {
    if rect.is_empty() {
        RectU16::ZERO
    } else {
        RectU16::new(rect.x0 & !3, rect.y0 & !3, rect.x1, rect.y1)
    }
}

fn rect_u16_contains(outer: RectU16, inner: RectU16) -> bool {
    inner.is_empty()
        || (!outer.is_empty()
            && outer.x0 <= inner.x0
            && outer.y0 <= inner.y0
            && outer.x1 >= inner.x1
            && outer.y1 >= inner.y1)
}

impl Renderer<'_> {
    fn resolve_soft_mask(
        &mut self,
        mask: &SoftMask<'_>,
        object_bounds: Option<Rect>,
    ) -> PlacedMask {
        let width = self.ctx.width();
        let height = self.ctx.height();
        let target = RectU16::new(0, 0, width, height);
        let (bg_color, apply_bg, outside_value) = soft_mask_background(mask);

        if width == 0 || height == 0 {
            return PlacedMask::constant(outside_value);
        }

        #[cfg(test)]
        let force_full = FORCE_FULL_SOFT_MASK.with(|cell| cell.get());
        #[cfg(not(test))]
        let force_full = false;

        if !force_full && mask.is_empty() {
            return PlacedMask::constant(outside_value);
        }

        let target_group = if force_full {
            target
        } else {
            rect_to_u16_clamped(mask.group_device_bbox(), width, height)
                .map_or(target, |rect| target.intersect(rect))
        };
        let clip_group = if force_full {
            target
        } else {
            let clip = self.ctx.current_clip_bbox();
            let clip = self
                .cull_bounds
                .map_or(clip, |bounds| clip.intersect(bounds));
            target_group.intersect(clip)
        };
        let needed = if force_full {
            target
        } else {
            let raw = object_bounds
                .and_then(|rect| rect_to_u16_clamped(rect, width, height))
                .map_or(clip_group, |obj| clip_group.intersect(obj));
            align_origin_to_tiles(raw)
        };

        if needed.is_empty() {
            return PlacedMask::constant(outside_value);
        }

        let key = mask.cache_key();
        if let Some(cached) = self.soft_mask_cache.get(&key) {
            if rect_u16_contains(cached.bounds(), needed) {
                return cached.clone();
            }
        }

        // First use renders the tight `needed` box. If the same soft mask key is
        // later reused outside that box, escalate to the active clip/group box
        // (or target/group box across different clips) so repeated objects hit
        // the cache without re-rendering per draw.
        let render_bounds = if let Some(cached) = self.soft_mask_cache.get(&key) {
            let clip_aligned = align_origin_to_tiles(clip_group);
            if rect_u16_contains(clip_aligned, cached.bounds())
                && rect_u16_contains(clip_aligned, needed)
            {
                clip_aligned
            } else {
                align_origin_to_tiles(target_group)
            }
        } else {
            needed
        };

        let settings = *self.ctx.render_settings();
        let global = self.global;
        let mut scratch = self
            .soft_mask_scratch
            .take()
            .filter(|s| s.ctx.width() == width && s.ctx.height() == height)
            .unwrap_or_else(|| SoftMaskScratch::new(width, height, settings));

        let rendered = global.load.child(|| {
            draw_soft_mask_region(
                mask,
                bg_color,
                apply_bg,
                outside_value,
                render_bounds,
                global,
                &mut scratch,
            )
        });
        self.soft_mask_scratch = Some(scratch);
        self.soft_mask_cache.insert(key, rendered.clone());
        rendered
    }

    pub(super) fn apply_soft_mask(
        &mut self,
        mask: Option<&SoftMask<'_>>,
        object_bounds: Option<Rect>,
    ) {
        if let Some(mask) = mask {
            let placed = self.resolve_soft_mask(mask, object_bounds);
            self.ctx.set_placed_mask(placed);
        } else {
            self.ctx.reset_mask();
        }
    }

    pub(super) fn push_transparency_group(
        &mut self,
        opacity: f32,
        mask: Option<SoftMask<'_>>,
        blend_mode: BlendMode,
        object_bounds: Option<Rect>,
    ) {
        #[cfg(test)]
        super::record_layer_diagnostic(|d| d.transparency_groups += 1);
        let placed = mask
            .as_ref()
            .map(|m| self.resolve_soft_mask(m, object_bounds));
        self.ctx.push_layer_with_placed_mask(
            Some(convert_blend_mode(blend_mode)),
            Some(opacity),
            placed,
        );
    }

    pub(super) fn pop_transparency_group(&mut self) {
        self.ctx.pop_layer();
    }
}

fn mask_from_pixmap(pix: &Pixmap, mask: &SoftMask<'_>) -> Mask {
    let mask_type = mask.mask_type();
    let Some(transfer_function) = mask.transfer_function() else {
        return match mask_type {
            MaskType::Luminosity => Mask::new_luminance(pix),
            MaskType::Alpha => Mask::new_alpha(pix),
        };
    };

    let mut data: Vec<u8> = match mask_type {
        MaskType::Alpha => pix.data().iter().map(|px| px.a).collect(),
        MaskType::Luminosity => pix
            .data()
            .iter()
            .map(|px| {
                let r = f32::from(px.r) / 255.0;
                let g = f32::from(px.g) / 255.0;
                let b = f32::from(px.b) / 255.0;
                let luma = r * 0.2126 + g * 0.7152 + b * 0.0722;
                (luma * 255.0 + 0.5) as u8
            })
            .collect(),
    };
    transfer_function.apply_to(&mut data);
    Mask::from_parts(data, pix.width(), pix.height())
}

fn draw_soft_mask_region(
    mask: &SoftMask<'_>,
    bg_color: AlphaColor<Srgb>,
    apply_bg: bool,
    outside_value: u8,
    bounds: RectU16,
    global: &GlobalState,
    scratch: &mut SoftMaskScratch,
) -> PlacedMask {
    let bw = bounds.width();
    let bh = bounds.height();
    if bw == 0 || bh == 0 {
        return PlacedMask::constant(outside_value);
    }

    #[cfg(test)]
    super::record_layer_diagnostic(|d| {
        d.soft_mask_renders += 1;
        d.soft_mask_pixels += u64::from(bw) * u64::from(bh);
    });

    scratch.ctx.reset();
    scratch
        .ctx
        .set_aliasing_threshold(global.aliasing_threshold);

    let full_target = bounds.x0 == 0
        && bounds.y0 == 0
        && bounds.x1 == scratch.ctx.width()
        && bounds.y1 == scratch.ctx.height();
    let roi_rect = bounds.as_rect();

    let mut renderer = Renderer::new(&mut scratch.ctx, global);
    if !full_target {
        renderer.cull_bounds = Some(bounds);
        renderer.ctx.set_transform(Affine::IDENTITY);
        renderer.ctx.push_clip_rect(&roi_rect);
    }

    if apply_bg {
        renderer.ctx.set_transform(Affine::IDENTITY);
        renderer.ctx.set_paint(bg_color);
        renderer.ctx.fill_rect(&roi_rect);
        if full_target {
            renderer.ctx.push_layer(None, None, None, None, None);
        } else {
            renderer
                .ctx
                .push_layer_with_work_bounds(roi_rect, None, None, None);
        }
    }

    mask.interpret(&mut renderer);

    if apply_bg {
        renderer.ctx.pop_layer();
    }
    if !full_target {
        renderer.ctx.pop_clip();
    }

    renderer.ctx.flush();

    if full_target {
        let mut pix = Pixmap::new(bw, bh);
        renderer.ctx.render(&mut pix, &mut scratch.resources);
        let rendered = mask_from_pixmap(&pix, mask);
        return PlacedMask::from_mask(rendered, outside_value);
    }

    let pixel_count = usize::from(bw) * usize::from(bh);
    let byte_len = pixel_count * 4;
    if byte_len > MAX_RETAINED_SCRATCH_PIX_BYTES {
        let mut pix = Pixmap::new(bw, bh);
        renderer
            .ctx
            .render_region((bounds.x0, bounds.y0), &mut pix, &mut scratch.resources);
        let rendered = mask_from_pixmap(&pix, mask);
        return PlacedMask::new(rendered, bounds.x0, bounds.y0, outside_value);
    }

    if scratch.pix_buf.len() < byte_len {
        scratch.pix_buf = vec![0; byte_len];
    }
    let pixmap_mut = PixmapMut::new(bw, bh, &mut scratch.pix_buf[..byte_len])
        .expect("pixmap buffer matches bounds");
    renderer
        .ctx
        .render_region((bounds.x0, bounds.y0), pixmap_mut, &mut scratch.resources);

    let bytes = &scratch.pix_buf[..byte_len];
    let mut data: Vec<u8> = match mask.mask_type() {
        MaskType::Alpha => bytes.chunks_exact(4).map(|px| px[3]).collect(),
        MaskType::Luminosity => bytes
            .chunks_exact(4)
            .map(|px| {
                let r = f32::from(px[0]) / 255.0;
                let g = f32::from(px[1]) / 255.0;
                let b = f32::from(px[2]) / 255.0;
                let luma = r * 0.2126 + g * 0.7152 + b * 0.0722;
                (luma * 255.0 + 0.5) as u8
            })
            .collect(),
    };

    if let Some(transfer_function) = mask.transfer_function() {
        transfer_function.apply_to(&mut data);
    }

    PlacedMask::new(
        Mask::from_parts(data, bw, bh),
        bounds.x0,
        bounds.y0,
        outside_value,
    )
}
