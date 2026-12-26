use super::{convert_fill_rule, GlobalState, Renderer};
use hayro_interpret::font::{Glyph, GlyphRun, OutlineGlyph};
use hayro_interpret::hayro_cmap::WritingMode;
use hayro_interpret::{DrawMode, DrawProps, FillRule, Paint, StrokeProps};
use kurbo::{Affine, BezPath, Rect, Shape};
use std::rc::Rc;
use vello_cpu::color::AlphaColor;

const MIN_HINTING_PPEM: f64 = 4.0;
const MAX_HINTING_PPEM: f64 = 128.0;

pub(crate) struct CachedOutline {
    pub(super) path: BezPath,
    pub(super) cbox: Rect,
}

#[derive(Clone)]
pub(crate) enum OutlineCacheEntry {
    Hinted(Rc<CachedOutline>),
    Unhinted(Rc<CachedOutline>),
}

impl OutlineCacheEntry {
    #[inline(always)]
    fn outline(&self) -> &Rc<CachedOutline> {
        match self {
            Self::Hinted(o) | Self::Unhinted(o) => o,
        }
    }
}

#[inline(always)]
fn rect_misses_target(transform: Affine, cbox: Rect, target: Rect) -> bool {
    let [a, b, c, d, e, f] = transform.as_coeffs();
    if b == 0.0 && c == 0.0 {
        let x0 = a * cbox.x0 + e;
        let x1 = a * cbox.x1 + e;
        let (min_x, max_x) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
        if max_x < target.x0 || min_x > target.x1 {
            return true;
        }
        let y0 = d * cbox.y0 + f;
        let y1 = d * cbox.y1 + f;
        let (min_y, max_y) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
        max_y < target.y0 || min_y > target.y1
    } else {
        !transform.transform_rect_bbox(cbox).overlaps(target)
    }
}

fn unhinted_outline_at(global: &GlobalState, glyph: &OutlineGlyph, id: u128) -> Rc<CachedOutline> {
    let key = (id, 0u32);
    if let Some(entry) = global.outline_cache.borrow().get(&key) {
        return entry.outline().clone();
    }
    let path = glyph.outline();
    let cbox = path.control_box();
    let cached = Rc::new(CachedOutline { path, cbox });
    global
        .outline_cache
        .borrow_mut()
        .insert(key, OutlineCacheEntry::Unhinted(cached.clone()));
    cached
}

fn fill_outline_at(
    global: &GlobalState,
    glyph: &OutlineGlyph,
    id: u128,
    transform: Affine,
    hint: bool,
) -> (Rc<CachedOutline>, Affine, bool) {
    let [a, b, c, d, e, f] = transform.as_coeffs();
    let ppem = d.abs() * 1000.0;

    if hint && b == 0.0 && (MIN_HINTING_PPEM..=MAX_HINTING_PPEM).contains(&ppem) {
        let ppem_f32 = ppem as f32;
        let key = (id, ppem_f32.to_bits());

        if let Some(entry) = global.outline_cache.borrow().get(&key) {
            return match entry {
                OutlineCacheEntry::Hinted(outline) => (
                    outline.clone(),
                    Affine::new([a, b, c, d, e, f.round()]),
                    true,
                ),
                OutlineCacheEntry::Unhinted(outline) => (outline.clone(), transform, false),
            };
        }

        if let Some(path) = glyph.hinted_outline(ppem_f32, &global.hinting_cache) {
            let cbox = path.control_box();
            let cached = Rc::new(CachedOutline { path, cbox });
            global
                .outline_cache
                .borrow_mut()
                .insert(key, OutlineCacheEntry::Hinted(cached.clone()));
            return (cached, Affine::new([a, b, c, d, e, f.round()]), true);
        }

        let cached = unhinted_outline_at(global, glyph, id);
        global
            .outline_cache
            .borrow_mut()
            .insert(key, OutlineCacheEntry::Unhinted(cached.clone()));
        return (cached, transform, false);
    }

    (unhinted_outline_at(global, glyph, id), transform, false)
}

/// EVB: returns `true` when every glyph in a filled outline run is empty or
/// lies completely outside `target`, allowing `TileDevice` to skip materializing
/// `vello_cpu` for off-tile headers, footers, and watermarks.
pub(super) fn outline_fill_run_misses_target(
    global: &GlobalState,
    glyph_run: &GlyphRun<'_, '_>,
    props: &DrawProps<'_>,
    target: Rect,
) -> bool {
    if !matches!(props.paint, Paint::Color(_)) {
        return false;
    }
    let hint = global.hinting && glyph_run.writing_mode() == WritingMode::Horizontal;
    let mut cache_ref = global.outline_cache.borrow();
    for glyph in glyph_run.glyphs() {
        let Glyph::Outline(outline) = &**glyph else {
            return false;
        };
        let id = glyph
            .outline_glyph_key()
            .unwrap_or_else(|| outline.identifier().glyph_key());
        let transform = props.transform * glyph.transform();
        let [a, b, c, d, e, f] = transform.as_coeffs();
        let ppem = d.abs() * 1000.0;
        let use_hint = hint && b == 0.0 && (MIN_HINTING_PPEM..=MAX_HINTING_PPEM).contains(&ppem);
        let key = if use_hint {
            (id, (ppem as f32).to_bits())
        } else {
            (id, 0u32)
        };
        if let Some(entry) = cache_ref.get(&key) {
            let (cached, final_transform) = match entry {
                OutlineCacheEntry::Hinted(o) => (o, Affine::new([a, b, c, d, e, f.round()])),
                OutlineCacheEntry::Unhinted(o) => (o, transform),
            };
            if !cached.path.elements().is_empty()
                && !rect_misses_target(final_transform, cached.cbox, target)
            {
                return false;
            }
            continue;
        }
        drop(cache_ref);
        let (cached, final_transform, _) = fill_outline_at(global, outline, id, transform, hint);
        if !cached.path.elements().is_empty()
            && !rect_misses_target(final_transform, cached.cbox, target)
        {
            return false;
        }
        cache_ref = global.outline_cache.borrow();
    }
    true
}

impl Renderer<'_> {
    fn fill_glyph<'a>(
        &mut self,
        glyph: &Glyph<'a>,
        props: DrawProps<'a>,
        transform: Affine,
        hint: bool,
    ) {
        match glyph {
            Glyph::Outline(glyph) => {
                let id = glyph.identifier().glyph_key();
                let (cached, transform, _) =
                    self.fill_outline(glyph, id, props.transform * transform, hint);
                let target = self.cull_rect();
                if cached.path.elements().is_empty()
                    || rect_misses_target(transform, cached.cbox, target)
                {
                    return;
                }
                let props = DrawProps { transform, ..props };

                self.fill_path(&cached.path, props, FillRule::NonZero);
            }
            Glyph::Type3(glyph) => {
                self.in_type3_glyph = true;
                glyph.interpret(self, props.transform, transform, &props.paint);
                self.in_type3_glyph = false;
            }
        }
    }

    fn stroke_glyph<'a>(
        &mut self,
        glyph: &Glyph<'a>,
        props: DrawProps<'a>,
        transform: Affine,
        stroke_props: &StrokeProps,
    ) {
        match glyph {
            Glyph::Outline(glyph) => {
                let outline = self.cached_outline(glyph, glyph.identifier().glyph_key());
                self.stroke_path(
                    &(transform * outline.path.clone()),
                    props,
                    stroke_props,
                    true,
                );
            }
            Glyph::Type3(glyph) => {
                glyph.interpret(self, props.transform, transform, &props.paint);
            }
        }
    }

    // TODO: Also hint stroked and clipping text, which can be off from hinted fills.
    // TODO: Don't hint text that is filled with a pattern.
    fn hint(&self, glyph_run: &GlyphRun<'_, '_>) -> bool {
        self.global.hinting && glyph_run.writing_mode() == WritingMode::Horizontal
    }

    fn fill_outline(
        &self,
        glyph: &OutlineGlyph,
        id: u128,
        transform: Affine,
        hint: bool,
    ) -> (Rc<CachedOutline>, Affine, bool) {
        fill_outline_at(self.global, glyph, id, transform, hint)
    }

    fn cached_outline(&self, glyph: &OutlineGlyph, id: u128) -> Rc<CachedOutline> {
        unhinted_outline_at(self.global, glyph, id)
    }

    fn transformed_fill_outlines(
        &self,
        glyph_run: &GlyphRun<'_, '_>,
        transform: Affine,
    ) -> Vec<BezPath> {
        let inverse = transform.inverse();

        glyph_run
            .glyphs()
            .iter()
            .filter_map(|glyph| {
                let Glyph::Outline(outline) = &**glyph else {
                    return None;
                };

                let (cached, glyph_transform, _) = self.fill_outline(
                    outline,
                    outline.identifier().glyph_key(),
                    transform * glyph.transform(),
                    self.hint(glyph_run),
                );
                Some(inverse * glyph_transform * cached.path.clone())
            })
            .collect()
    }

    fn transformed_outlines(&self, glyph_run: &GlyphRun<'_, '_>) -> Vec<BezPath> {
        glyph_run
            .glyphs()
            .iter()
            .filter_map(|glyph| {
                let Glyph::Outline(outline) = &**glyph else {
                    return None;
                };

                let outline = self.cached_outline(outline, outline.identifier().glyph_key());
                Some(glyph.transform() * outline.path.clone())
            })
            .collect()
    }

    fn outline_bbox(outlines: &[BezPath]) -> Rect {
        outlines
            .iter()
            .filter(|outline| !outline.elements().is_empty())
            .map(Shape::bounding_box)
            .reduce(|bbox, glyph_bbox| bbox.union(glyph_bbox))
            .unwrap_or(Rect::ZERO)
    }

    fn begin_fill_run(
        &mut self,
        props: &DrawProps<'_>,
        bbox: Rect,
        object_bounds: Option<Rect>,
    ) -> Option<BezPath> {
        self.ctx.set_fill_rule(convert_fill_rule(FillRule::NonZero));
        self.apply_draw_props_bounded(props, object_bounds);

        let clip_path = self.set_paint(&props.paint, || bbox, false);
        if let Some(clip_path) = clip_path.as_ref() {
            self.push_clip_path_inner(clip_path, FillRule::NonZero);
        }

        clip_path
    }

    fn begin_stroke_run(
        &mut self,
        props: &DrawProps<'_>,
        stroke_props: &StrokeProps,
        bbox: Rect,
        object_bounds: Option<Rect>,
    ) -> Option<BezPath> {
        self.apply_draw_props_bounded(props, object_bounds);
        self.set_stroke_properties(stroke_props, true);

        let clip_path = self.set_paint(&props.paint, || bbox, true);
        if let Some(clip_path) = clip_path.as_ref() {
            self.push_clip_path_inner(clip_path, FillRule::NonZero);
        }

        clip_path
    }

    fn finish_run(&mut self, clip_path: Option<BezPath>) {
        if clip_path.is_some() {
            self.ctx.pop_clip();
        }
    }

    fn fill_outline_run(&mut self, glyph_run: &GlyphRun<'_, '_>, props: &DrawProps<'_>) {
        match &props.paint {
            Paint::Color(color) => {
                let color = color.to_rgba().to_rgba8();
                let color = AlphaColor::from_rgba8(color[0], color[1], color[2], color[3]);
                let hint = self.hint(glyph_run);
                let use_cache = self.global.glyph_caching
                    && self.global.aliasing_threshold.is_none()
                    && glyph_run.writing_mode() == WritingMode::Horizontal;
                let target = self.cull_rect();
                let object_bounds = if props.soft_mask.is_some() {
                    let mut run_bbox: Option<Rect> = None;
                    for glyph in glyph_run.glyphs() {
                        let Glyph::Outline(outline) = &**glyph else {
                            continue;
                        };
                        let id = glyph
                            .outline_glyph_key()
                            .unwrap_or_else(|| outline.identifier().glyph_key());
                        let (cached, transform, _) = self.fill_outline(
                            outline,
                            id,
                            props.transform * glyph.transform(),
                            hint,
                        );
                        if cached.path.elements().is_empty()
                            || rect_misses_target(transform, cached.cbox, target)
                        {
                            continue;
                        }
                        let gbox = transform.transform_rect_bbox(cached.cbox);
                        run_bbox = Some(match run_bbox {
                            Some(acc) => acc.union(gbox),
                            None => gbox,
                        });
                    }
                    let Some(run_bbox) = run_bbox else {
                        return;
                    };
                    Some(run_bbox)
                } else {
                    None
                };
                let clip_path = self.begin_fill_run(props, Rect::ZERO, object_bounds);
                if !use_cache {
                    self.ctx.set_paint(color);
                }
                let mut cache_ref = self.global.outline_cache.borrow();
                for glyph in glyph_run.glyphs() {
                    let Glyph::Outline(outline) = &**glyph else {
                        continue;
                    };

                    let id = glyph
                        .outline_glyph_key()
                        .unwrap_or_else(|| outline.identifier().glyph_key());
                    let raw_transform = props.transform * glyph.transform();
                    let [a, b, c, d, e, f] = raw_transform.as_coeffs();
                    let ppem = d.abs() * 1000.0;
                    let use_hint =
                        hint && b == 0.0 && (MIN_HINTING_PPEM..=MAX_HINTING_PPEM).contains(&ppem);
                    let key = if use_hint {
                        (id, (ppem as f32).to_bits())
                    } else {
                        (id, 0u32)
                    };

                    if let Some(entry) = cache_ref.get(&key) {
                        let (cached, transform, hinted) = match entry {
                            OutlineCacheEntry::Hinted(o) => {
                                (o, Affine::new([a, b, c, d, e, f.round()]), true)
                            }
                            OutlineCacheEntry::Unhinted(o) => (o, raw_transform, false),
                        };
                        if cached.path.elements().is_empty()
                            || rect_misses_target(transform, cached.cbox, target)
                            || !self.charge_area(transform.transform_rect_bbox(cached.cbox))
                        {
                            continue;
                        }
                        if !use_cache {
                            self.ctx.set_transform(transform);
                            self.ctx.fill_path(&cached.path);
                        } else {
                            let cached = cached.clone();
                            drop(cache_ref);
                            if !self.fill_cached_glyph(id, hinted, &cached.path, transform, color) {
                                self.ctx.set_paint(color);
                                self.ctx.set_transform(transform);
                                self.ctx.fill_path(&cached.path);
                            }
                            cache_ref = self.global.outline_cache.borrow();
                        }
                        continue;
                    }

                    drop(cache_ref);
                    let (cached, transform, hinted) =
                        self.fill_outline(outline, id, raw_transform, hint);

                    if !cached.path.elements().is_empty()
                        && !rect_misses_target(transform, cached.cbox, target)
                        && self.charge_area(transform.transform_rect_bbox(cached.cbox))
                    {
                        if !use_cache {
                            self.ctx.set_transform(transform);
                            self.ctx.fill_path(&cached.path);
                        } else if !self.fill_cached_glyph(
                            id,
                            hinted,
                            &cached.path,
                            transform,
                            color,
                        ) {
                            self.ctx.set_paint(color);
                            self.ctx.set_transform(transform);
                            self.ctx.fill_path(&cached.path);
                        }
                    }
                    cache_ref = self.global.outline_cache.borrow();
                }
                drop(cache_ref);
                self.finish_run(clip_path);
            }
            Paint::Pattern(_) => {
                let outlines = self.transformed_fill_outlines(glyph_run, props.transform);
                let bbox = Self::outline_bbox(&outlines);
                let object_bounds = props
                    .soft_mask
                    .is_some()
                    .then(|| props.transform.transform_rect_bbox(bbox));
                let clip_path = self.begin_fill_run(props, bbox, object_bounds);
                for outline in &outlines {
                    if self.charge_path(outline, props.transform, None) {
                        self.ctx.fill_path(outline);
                    }
                }
                self.finish_run(clip_path);
            }
        }
    }

    fn stroke_outline_run(
        &mut self,
        glyph_run: &GlyphRun<'_, '_>,
        props: &DrawProps<'_>,
        stroke_props: &StrokeProps,
    ) {
        match &props.paint {
            Paint::Color(_) => {
                let object_bounds = if props.soft_mask.is_some() {
                    self.ctx.set_transform(props.transform);
                    self.set_stroke_properties(stroke_props, true);
                    let stroke = self.ctx.stroke();
                    let extent =
                        stroke.width / 2.0 * stroke.miter_limit.max(std::f64::consts::SQRT_2);
                    let mut run_bbox: Option<Rect> = None;
                    for glyph in glyph_run.glyphs() {
                        let Glyph::Outline(outline) = &**glyph else {
                            continue;
                        };
                        let outline =
                            self.cached_outline(outline, outline.identifier().glyph_key());
                        if outline.path.elements().is_empty() {
                            continue;
                        }
                        let gbox = props.transform.transform_rect_bbox(
                            glyph
                                .transform()
                                .transform_rect_bbox(outline.cbox)
                                .inflate(extent, extent),
                        );
                        run_bbox = Some(match run_bbox {
                            Some(acc) => acc.union(gbox),
                            None => gbox,
                        });
                    }
                    run_bbox
                } else {
                    None
                };
                let clip_path =
                    self.begin_stroke_run(props, stroke_props, Rect::ZERO, object_bounds);
                for glyph in glyph_run.glyphs() {
                    let Glyph::Outline(outline) = &**glyph else {
                        continue;
                    };

                    let outline = self.cached_outline(outline, outline.identifier().glyph_key());
                    let outline = glyph.transform() * outline.path.clone();
                    if self.charge_path(&outline, props.transform, Some(self.ctx.stroke())) {
                        self.ctx.stroke_path(&outline);
                    }
                }
                self.finish_run(clip_path);
            }
            Paint::Pattern(_) => {
                let outlines = self.transformed_outlines(glyph_run);
                let bbox = Self::outline_bbox(&outlines);
                let object_bounds = if props.soft_mask.is_some() {
                    self.ctx.set_transform(props.transform);
                    self.set_stroke_properties(stroke_props, true);
                    let stroke = self.ctx.stroke();
                    let extent =
                        stroke.width / 2.0 * stroke.miter_limit.max(std::f64::consts::SQRT_2);
                    Some(
                        props
                            .transform
                            .transform_rect_bbox(bbox.inflate(extent, extent)),
                    )
                } else {
                    None
                };
                let clip_path = self.begin_stroke_run(props, stroke_props, bbox, object_bounds);
                for outline in &outlines {
                    if self.charge_path(outline, props.transform, Some(self.ctx.stroke())) {
                        self.ctx.stroke_path(outline);
                    }
                }
                self.finish_run(clip_path);
            }
        }
    }

    fn draw_glyphs_individually<'a>(
        &mut self,
        glyph_run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        draw_mode: &DrawMode,
    ) {
        let hint = self.hint(glyph_run);
        for glyph in glyph_run.glyphs() {
            let transform = glyph.transform();
            match draw_mode {
                DrawMode::Fill(_) => {
                    Self::fill_glyph(self, glyph, props.clone(), transform, hint);
                }
                DrawMode::Stroke(stroke) => {
                    Self::stroke_glyph(self, glyph, props.clone(), transform, stroke);
                }
                DrawMode::FillAndStroke(_, stroke) => {
                    Self::fill_glyph(self, glyph, props.clone(), transform, hint);
                    Self::stroke_glyph(self, glyph, props.clone(), transform, stroke);
                }
                DrawMode::Invisible => {}
            }
        }
    }

    pub(super) fn draw_glyph_run<'a>(
        &mut self,
        glyph_run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        draw_mode: &DrawMode,
    ) {
        let outlines_only = glyph_run
            .glyphs()
            .iter()
            .all(|glyph| matches!(&**glyph, Glyph::Outline(_)));

        if !outlines_only {
            self.draw_glyphs_individually(glyph_run, props, draw_mode);

            return;
        }

        match draw_mode {
            DrawMode::Fill(_) => self.fill_outline_run(glyph_run, &props),
            DrawMode::Stroke(stroke) => self.stroke_outline_run(glyph_run, &props, stroke),
            DrawMode::FillAndStroke(_, stroke) => {
                self.fill_outline_run(glyph_run, &props);
                self.stroke_outline_run(glyph_run, &props, stroke);
            }
            DrawMode::Invisible => {}
        }
    }
}
