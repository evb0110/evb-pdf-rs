use crate::cache::{Cache, CacheKey};
use crate::color::{Color, ColorSpace};
use crate::convert::convert_transform;
#[cfg(not(target_family = "wasm"))]
use crate::font::system::{SystemFont, Wanted};
use crate::font::{
    CharCode, Font, FontCache, FontGlyph, GlyphId, OutlineGlyph, PositionedGlyph, StandardFont,
};
#[cfg(not(target_family = "wasm"))]
use crate::interpret::FontResolverFn;
use crate::interpret::stack::StateStack;
use crate::interpret::state::{
    ClipType, CompositingState, PaintData, PaintState, State, TextState, TextStateFont,
};
use crate::ocg::OcgState;
use crate::util::{BezPathExt, Float64Ext};
use crate::{
    ClipPath, Device, DrawProps, FillRule, InterpreterSettings, InterpreterWarning, Paint,
    StrokeProps,
};
use hayro_syntax::content::ops::Transform;
use hayro_syntax::object::Dict;
use hayro_syntax::object::Name;
use hayro_syntax::page::Resources;
use hayro_syntax::xref::XRef;
use kurbo::Vec2;
use kurbo::{Affine, BezPath, PathEl, Point, Rect, Shape};
use rustc_hash::FxHashMap;
use smallvec::smallvec;
use std::sync::{Arc, Mutex};
#[cfg(not(target_family = "wasm"))]
use std::{cell::RefCell, rc::Rc};

pub(crate) const MAX_NESTED_INTERPRETATION_DEPTH: u32 = 50;

/// Cached per-code font metrics and outline handle for one PDF font, shared
/// across tiles of a slice via [`InterpreterCache`].
#[derive(Debug)]
pub(crate) struct FontCodeTable {
    single_byte: Box<[Option<CachedCodeInfo>; 256]>,
    multi_byte: FxHashMap<(u32, u8), CachedCodeInfo>,
    /// The system font that draws the font's text, if the bundled fonts cannot.
    #[cfg(not(target_family = "wasm"))]
    system: Option<SystemFont>,
}

#[derive(Clone, Debug)]
pub(crate) struct CachedCodeInfo {
    pub(crate) advance: Vec2,
    pub(crate) origin_displacement: Vec2,
    pub(crate) glyph_id: GlyphId,
    pub(crate) glyph_stretch: f64,
    /// Pre-resolved outline glyph and its precomputed `glyph_key()`, or `None`
    /// for Type 3 fonts whose glyphs capture dynamic graphics state.
    pub(crate) outline: Option<(OutlineGlyph, u128)>,
}

impl FontCodeTable {
    fn new() -> Self {
        Self {
            single_byte: Box::new(core::array::from_fn(|_| None)),
            multi_byte: FxHashMap::default(),
            #[cfg(not(target_family = "wasm"))]
            system: None,
        }
    }

    #[inline]
    pub(crate) fn get_or_compute(&mut self, font: &Font<'_>, code: CharCode) -> &CachedCodeInfo {
        let glyph = |font: &Font<'_>| {
            let glyph = font.map_code(code);
            #[cfg(not(target_family = "wasm"))]
            // The encoding may use a glyph name that only its Unicode text explains.
            if glyph == GlyphId::NOTDEF
                && let Some(system) = &self.system
                && let FontGlyph::Outline(outline) = font.glyph(glyph, code)
                && let Some(glyph) = outline.as_unicode().and_then(|text| system.glyph(&text))
            {
                return glyph;
            }
            glyph
        };
        if code.len == 1 {
            let slot = &mut self.single_byte[code.value as usize];
            slot.get_or_insert_with(|| Self::compute(font, code, glyph(font)))
        } else {
            self.multi_byte
                .entry((code.value, code.len))
                .or_insert_with(|| Self::compute(font, code, glyph(font)))
        }
    }

    fn compute(font: &Font<'_>, code: CharCode, glyph_id: GlyphId) -> CachedCodeInfo {
        let advance = font.code_advance(code);
        let origin_displacement = font.origin_displacement(code);
        let glyph_stretch = font.glyph_stretch(glyph_id, code);
        let outline = match font.glyph(glyph_id, code) {
            FontGlyph::Outline(outline) => {
                let key = outline.identifier().glyph_key();
                Some((outline, key))
            }
            FontGlyph::Type3(_) => None,
        };
        CachedCodeInfo {
            advance,
            origin_displacement,
            glyph_id,
            glyph_stretch,
            outline,
        }
    }
}

/// A cache shared by interpreter invocations on the same document.
// TODO: Cache keys are only unique within a document (streams, for example, are keyed by
// their object identifier), so a cache shared across documents can mix up their objects.
#[derive(Clone)]
pub struct InterpreterCache<'a> {
    pub(crate) font_cache: FontCache<'a>,
    pub(crate) object_cache: Cache,
    pub(crate) font_code_cache: Arc<Mutex<FxHashMap<u128, Arc<Mutex<FontCodeTable>>>>>,
    pub(crate) fallback_code_table: Arc<Mutex<FontCodeTable>>,
    /// The fonts of `font_cache` that a system font replaces, `None` for the others.
    #[cfg(not(target_family = "wasm"))]
    system_fonts: Rc<RefCell<FxHashMap<u128, Option<Font<'a>>>>>,
}

impl<'a> Default for InterpreterCache<'a> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> InterpreterCache<'a> {
    /// Create a new interpreter cache.
    pub fn new() -> Self {
        Self {
            font_cache: FontCache::new(),
            object_cache: Cache::new(),
            font_code_cache: Arc::new(Mutex::new(FxHashMap::default())),
            fallback_code_table: Arc::new(Mutex::new(FontCodeTable::new())),
            #[cfg(not(target_family = "wasm"))]
            system_fonts: Rc::default(),
        }
    }

    /// `font` of `dict` made anew with a system font, if it needs characters that the bundled
    /// fonts lack and an installed font has them.
    #[cfg(not(target_family = "wasm"))]
    fn system_font(
        &self,
        dict: &Dict<'a>,
        font: &Font<'a>,
        settings: &InterpreterSettings,
    ) -> Option<Font<'a>> {
        let key = dict.cache_key();
        if let Some(font) = self.system_fonts.borrow().get(&key) {
            return font.clone();
        }

        let made = Wanted::new(dict, font).and_then(|wanted| {
            let found = Arc::new(Mutex::new(None));
            let resolver: FontResolverFn = {
                let found = found.clone();
                Arc::new(move |query| {
                    let font = wanted.find(query)?;
                    let data = font.data();
                    *found.lock().ok()? = Some(font);
                    Some(data)
                })
            };
            // A cache of its own: the shared one keeps one program for each query, but fonts
            // of one style can need different system fonts.
            let font = FontCache::new().font(dict, &resolver, &settings.cmap_resolver)?;
            let system = found.lock().ok()?.take()?;
            self.code_table_for(key).lock().ok()?.system = Some(system);
            Some(font)
        });
        self.system_fonts.borrow_mut().insert(key, made.clone());

        made
    }

    pub(crate) fn code_table_for(&self, key: u128) -> Arc<Mutex<FontCodeTable>> {
        self.font_code_cache
            .lock()
            .unwrap()
            .entry(key)
            .or_insert_with(|| Arc::new(Mutex::new(FontCodeTable::new())))
            .clone()
    }
}

/// A per-page interpretation context that borrows shared data from an [`InterpreterCache`].
pub struct Context<'a> {
    stack: StateStack<'a>,
    path: BezPath,
    sub_path_start: Point,
    last_point: Point,
    clip: Option<FillRule>,
    root_transforms: Vec<Affine>,
    bbox: Vec<Rect>,
    pub(crate) settings: InterpreterSettings,
    pub(crate) interpreter_cache: InterpreterCache<'a>,
    pub(crate) xref: &'a XRef,
    pub(crate) ocg_state: OcgState,
    nesting_depth: u32,
    pub(crate) shape_paints: Option<(Paint<'a>, Paint<'a>)>,
    pub(crate) glyph_scratch: Vec<PositionedGlyph<'a>>,
}

impl<'a> Context<'a> {
    /// Create a new context.
    pub fn new(
        initial_transform: Affine,
        bbox: Rect,
        cache: &InterpreterCache<'a>,
        xref: &'a XRef,
        settings: InterpreterSettings,
    ) -> Self {
        let state = State::new(initial_transform);

        Self::new_with(initial_transform, bbox, cache, xref, settings, state, 0)
    }

    pub(crate) fn new_with(
        initial_transform: Affine,
        bbox: Rect,
        cache: &InterpreterCache<'a>,
        xref: &'a XRef,
        settings: InterpreterSettings,
        state: State<'a>,
        nesting_depth: u32,
    ) -> Self {
        let ocg_state = {
            let root_ref = xref.root_id();
            xref.get::<Dict<'_>>(root_ref)
                .map(|catalog| OcgState::from_catalog(&catalog))
                .unwrap_or_default()
        };

        Self {
            stack: StateStack::new(state),
            settings,
            xref,
            root_transforms: vec![initial_transform],
            last_point: Point::default(),
            sub_path_start: Point::default(),
            clip: None,
            bbox: vec![bbox],
            path: BezPath::new(),
            interpreter_cache: cache.clone(),
            ocg_state,
            nesting_depth,
            shape_paints: None,
            glyph_scratch: Vec::new(),
        }
    }

    pub(crate) fn save_state(&mut self) {
        self.stack.save();
    }

    pub(crate) fn bbox(&self) -> Rect {
        self.bbox
            .last()
            .copied()
            .unwrap_or_else(|| Rect::new(0.0, 0.0, 1.0, 1.0))
    }

    fn push_bbox(&mut self, bbox: Rect) {
        let new = self.bbox().intersect(bbox);
        self.bbox.push(new);
    }

    pub(crate) fn push_clip_path(
        &mut self,
        clip_path: BezPath,
        fill: FillRule,
        device: &mut impl Device<'a>,
    ) {
        if let Some(clip_rect) = path_as_rect(&clip_path) {
            let cur_bbox = self.bbox();

            if cur_bbox
                .min_x()
                .is_nearly_greater_or_equal(clip_rect.min_x())
                && cur_bbox
                    .min_y()
                    .is_nearly_greater_or_equal(clip_rect.min_y())
                && cur_bbox.max_x().is_nearly_less_or_equal(clip_rect.max_x())
                && cur_bbox.max_y().is_nearly_less_or_equal(clip_rect.max_y())
            {
                self.stack.push_clip(ClipType::Dummy);
                return;
            }

            device.push_clip_rect(&clip_rect);
            self.push_bbox(clip_rect);
            self.stack.push_clip(ClipType::Real);
            return;
        }

        let bbox = clip_path.bounding_box();
        device.push_clip_path(&ClipPath {
            path: clip_path,
            fill,
        });
        self.push_bbox(bbox);
        self.stack.push_clip(ClipType::Real);
    }

    pub(crate) fn pop_clip(&mut self, device: &mut impl Device<'a>) {
        if let Some(ClipType::Real) = self.stack.pop_clip() {
            device.pop_clip();
            self.pop_bbox();
        }
    }

    fn pop_bbox(&mut self) {
        self.bbox.pop();
    }

    pub(crate) fn push_root_transform(&mut self) {
        self.root_transforms.push(self.ctm());
    }

    pub(crate) fn pop_root_transform(&mut self) {
        self.root_transforms.pop();
    }

    pub(crate) fn root_transform(&self) -> Affine {
        self.root_transforms
            .last()
            .copied()
            .unwrap_or(Affine::IDENTITY)
    }

    pub(crate) fn restore_state(&mut self, device: &mut impl Device<'a>) {
        let Some(target_clips) = self.stack.restore_target_clips() else {
            return;
        };

        while self.stack.num_clips() > target_clips {
            self.pop_clip(device);
        }

        self.stack.restore();
    }

    pub(crate) fn draw_props(&self, is_stroke: bool) -> DrawProps<'a> {
        DrawProps {
            transform: self.ctm(),
            paint: self.get_paint(is_stroke),
            soft_mask: self.compositing().soft_mask.clone(),
            blend_mode: self.compositing().blend_mode,
        }
    }

    pub(crate) fn get_paint(&self, is_stroke: bool) -> Paint<'a> {
        if let Some((fill, stroke)) = &self.shape_paints {
            return if is_stroke { stroke } else { fill }.clone();
        }

        let paint = if is_stroke {
            self.stroke_paint()
        } else {
            self.fill_paint()
        };
        let data = PaintData {
            alpha: paint.alpha,
            color: paint.color.clone(),
            color_space: paint.color_space.clone(),
            pattern: paint.pattern.clone(),
            transfer_function: self.compositing().transfer_function.clone(),
        };

        if data.color_space.is_pattern() || data.pattern.is_some() {
            if let Some(mut pattern) = data.pattern {
                pattern.set_opacity(data.alpha);

                if let Some(tf) = &data.transfer_function {
                    pattern.set_transfer_function(tf.clone());
                }

                pattern.pre_concat_transform(self.root_transform());

                Paint::Pattern(Box::new(pattern))
            } else {
                Paint::Color(Color::new(ColorSpace::device_gray(), smallvec![0.0], 0.0))
            }
        } else {
            let color = Color::new(data.color_space, data.color, data.alpha);

            if let Some(tf) = &data.transfer_function {
                Paint::Color(Color::from_rgba(tf.apply(&color.to_rgba())))
            } else {
                Paint::Color(color)
            }
        }
    }

    pub(crate) fn path(&self) -> &BezPath {
        &self.path
    }

    pub(crate) fn path_mut(&mut self) -> &mut BezPath {
        &mut self.path
    }

    pub(crate) fn sub_path_start(&self) -> &Point {
        &self.sub_path_start
    }

    pub(crate) fn sub_path_start_mut(&mut self) -> &mut Point {
        &mut self.sub_path_start
    }

    pub(crate) fn last_point(&self) -> &Point {
        &self.last_point
    }

    pub(crate) fn last_point_mut(&mut self) -> &mut Point {
        &mut self.last_point
    }

    pub(crate) fn clip_mut(&mut self) -> &mut Option<FillRule> {
        &mut self.clip
    }

    pub(crate) fn ctm(&self) -> Affine {
        *self.stack.ctm()
    }

    pub(crate) fn ctm_mut(&mut self) -> &mut Affine {
        self.stack.ctm_mut()
    }

    pub(crate) fn stroke_paint(&self) -> &PaintState<'a> {
        self.stack.stroke()
    }

    pub(crate) fn stroke_paint_mut(&mut self) -> &mut PaintState<'a> {
        self.stack.stroke_mut()
    }

    pub(crate) fn fill_paint(&self) -> &PaintState<'a> {
        self.stack.fill()
    }

    pub(crate) fn fill_paint_mut(&mut self) -> &mut PaintState<'a> {
        self.stack.fill_mut()
    }

    pub(crate) fn stroke_props(&self) -> &StrokeProps {
        self.stack.stroke_props()
    }

    pub(crate) fn stroke_props_mut(&mut self) -> &mut StrokeProps {
        self.stack.stroke_props_mut()
    }

    pub(crate) fn text_state(&self) -> &TextState<'a> {
        self.stack.text()
    }

    pub(crate) fn text_state_mut(&mut self) -> &mut TextState<'a> {
        self.stack.text_mut()
    }

    pub(crate) fn compositing(&self) -> &CompositingState<'a> {
        self.stack.compositing()
    }

    pub(crate) fn compositing_mut(&mut self) -> &mut CompositingState<'a> {
        self.stack.compositing_mut()
    }

    pub(crate) fn snapshot(&self) -> State<'a> {
        self.stack.snapshot()
    }

    pub(crate) fn pre_concat_transform(&mut self, transform: Transform) {
        self.pre_concat_affine(convert_transform(transform));
    }

    pub(crate) fn pre_concat_affine(&mut self, transform: Affine) {
        *self.ctm_mut() *= transform;
    }

    pub(crate) fn get_color_space(
        &mut self,
        resources: &Resources<'_>,
        name: &Name<'_>,
    ) -> Option<ColorSpace> {
        let cs_object = resources.get_color_space(name)?;
        self.interpreter_cache
            .object_cache
            .get_or_insert_with(cs_object.cache_key(), || {
                ColorSpace::new(cs_object.clone(), &self.interpreter_cache.object_cache)
            })
    }

    pub(crate) fn num_states(&self) -> usize {
        self.stack.len()
    }

    pub(crate) fn nesting_depth(&self) -> u32 {
        self.nesting_depth
    }

    pub(crate) fn begin_nested_interpretation(&mut self) -> bool {
        if self.nesting_depth >= MAX_NESTED_INTERPRETATION_DEPTH {
            return false;
        }

        self.nesting_depth += 1;

        true
    }

    pub(crate) fn end_nested_interpretation(&mut self) {
        self.nesting_depth = self.nesting_depth.saturating_sub(1);
    }

    pub(crate) fn fallback_font(&self) -> Option<TextStateFont<'a>> {
        self.interpreter_cache
            .font_cache
            .standard_font(StandardFont::Helvetica, &self.settings.font_resolver)
            .map(|font| {
                TextStateFont::Fallback(font, self.interpreter_cache.fallback_code_table.clone())
            })
    }

    pub(crate) fn resolve_font(&mut self, font_dict: &Dict<'a>) -> Option<TextStateFont<'a>> {
        let resolved = self.interpreter_cache.font_cache.font(
            font_dict,
            &self.settings.font_resolver,
            &self.settings.cmap_resolver,
        );

        #[cfg(not(target_family = "wasm"))]
        let resolved = resolved.map(|font| {
            self.interpreter_cache
                .system_font(font_dict, &font, &self.settings)
                .unwrap_or(font)
        });

        if let Some(resolved) = resolved {
            let table = self.interpreter_cache.code_table_for(font_dict.cache_key());
            Some(TextStateFont::Font(resolved, table))
        } else {
            (self.settings.warning_sink)(InterpreterWarning::UnsupportedFont);

            self.fallback_font()
        }
    }
}

pub(crate) fn path_as_rect(path: &BezPath) -> Option<Rect> {
    let points = match path.elements() {
        [
            PathEl::MoveTo(first),
            PathEl::LineTo(second),
            PathEl::LineTo(third),
            PathEl::LineTo(fourth),
            PathEl::ClosePath,
        ] => [*first, *second, *third, *fourth, *first],
        [
            PathEl::MoveTo(first),
            PathEl::LineTo(second),
            PathEl::LineTo(third),
            PathEl::LineTo(fourth),
            PathEl::LineTo(last),
        ] if first.x.is_nearly_equal(last.x) && first.y.is_nearly_equal(last.y) => {
            [*first, *second, *third, *fourth, *last]
        }
        _ => return None,
    };

    let mut previous_axis = None;
    for edge in points.windows(2) {
        let same_x = edge[0].x.is_nearly_equal(edge[1].x);
        let same_y = edge[0].y.is_nearly_equal(edge[1].y);
        if same_x == same_y || previous_axis == Some(same_x) {
            return None;
        }
        previous_axis = Some(same_x);
    }

    Some(path.fast_bounding_box())
}
