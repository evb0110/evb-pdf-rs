use crate::cache::{Cache, CacheKey};
use crate::color::{Color, ColorSpace};
use crate::convert::convert_transform;
use crate::font::{
    CharCode, Font, FontCache, GlyphId, OutlineGlyph, PositionedGlyph, StandardFont,
};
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
use hayro_syntax::object::ObjectIdentifier;
use hayro_syntax::page::Resources;
use hayro_syntax::xref::XRef;
use kurbo::Vec2;
use kurbo::{Affine, BezPath, PathEl, Point, Rect, Shape};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::smallvec;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum StreamKey {
    Indirect(ObjectIdentifier),
    Direct(usize),
}

fn stream_key(dict: &Dict<'_>) -> StreamKey {
    dict.obj_id().map_or(
        StreamKey::Direct(dict.data().as_ptr().addr()),
        StreamKey::Indirect,
    )
}

pub(crate) const MAX_NESTED_INTERPRETATION_DEPTH: u32 = 50;
/// Per-render cap on draws made from inside a repeated stream run, stopping
/// acyclic doubling DAGs and cross-context cycles while leaving one-off draws
/// bounded only by the PDF itself. Soft-mask runs cost [`SOFT_MASK_DRAW_COST`]
/// units; forms, tiling patterns, and Type 3 glyphs cost 1.
pub(crate) const MAX_FORM_DRAWS: u32 = 65_536;
pub(crate) const SOFT_MASK_DRAW_COST: u32 = 4;

#[derive(Default)]
struct DrawBudget {
    draws: u32,
    seen: FxHashSet<StreamKey>,
}

/// Shared recursion depth, repeated-run flag, and draw budget handed from a
/// [`Context`] to nested pattern, soft-mask, and Type 3 glyph contexts within
/// one render call.
#[derive(Clone)]
pub(crate) struct Nesting {
    depth: u32,
    budget: Rc<RefCell<DrawBudget>>,
    repeated: bool,
}

impl Nesting {
    fn root() -> Self {
        Self {
            depth: 0,
            budget: Rc::new(RefCell::new(DrawBudget::default())),
            repeated: false,
        }
    }

    fn step(
        &self,
        key: StreamKey,
        cost: u32,
        settings: &InterpreterSettings,
    ) -> Option<(u32, bool)> {
        if self.depth >= MAX_NESTED_INTERPRETATION_DEPTH {
            return None;
        }
        let (allowed, warn, repeated) = {
            let mut budget = self.budget.borrow_mut();
            if self.repeated {
                let next = budget.draws.saturating_add(cost);
                if next > MAX_FORM_DRAWS {
                    let first = budget.draws <= MAX_FORM_DRAWS;
                    if first {
                        budget.draws = MAX_FORM_DRAWS + 1;
                    }
                    (false, first, true)
                } else {
                    budget.draws = next;
                    (true, false, true)
                }
            } else {
                let repeated = !budget.seen.insert(key);
                (true, false, repeated)
            }
        };
        if warn {
            (settings.warning_sink)(InterpreterWarning::FormDrawLimitExceeded);
        }
        allowed.then_some((self.depth + 1, repeated))
    }

    pub(crate) fn enter(&self, dict: &Dict<'_>, settings: &InterpreterSettings) -> Option<Self> {
        let (depth, repeated) = self.step(stream_key(dict), 1, settings)?;
        Some(Self {
            depth,
            budget: self.budget.clone(),
            repeated,
        })
    }
}

/// Cached per-code font metrics and outline handle for one PDF font, shared
/// across tiles of a slice via [`InterpreterCache`].
#[derive(Debug)]
pub(crate) struct FontCodeTable {
    single_byte: Box<[Option<CachedCodeInfo>; 256]>,
    multi_byte: FxHashMap<(u32, u8), CachedCodeInfo>,
    /// For a font that the PDF does not carry.
    #[cfg(not(target_family = "wasm"))]
    system: Option<crate::font::SystemText>,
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
    /// Whether the system was asked for a better outline.
    #[cfg(not(target_family = "wasm"))]
    settled: bool,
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
    pub(crate) fn get_or_compute(
        &mut self,
        font: &Font<'_>,
        code: CharCode,
        #[cfg_attr(target_family = "wasm", expect(unused_variables))] visible: bool,
    ) -> &CachedCodeInfo {
        let info = if code.len == 1 {
            self.single_byte[code.value as usize].get_or_insert_with(|| Self::compute(font, code))
        } else {
            self.multi_byte
                .entry((code.value, code.len))
                .or_insert_with(|| Self::compute(font, code))
        };
        // Hidden text, such as that of a scan, needs no shapes.
        #[cfg(not(target_family = "wasm"))]
        if visible
            && !info.settled
            && let Some(system) = &self.system
        {
            info.settled = true;
            system.settle(font, code, info);
        }
        info
    }

    fn compute(font: &Font<'_>, code: CharCode) -> CachedCodeInfo {
        let advance = font.code_advance(code);
        let origin_displacement = font.origin_displacement(code);
        let glyph_id = font.map_code(code);
        let glyph_stretch = font.glyph_stretch(glyph_id, code);
        let outline = match font.glyph(glyph_id, code) {
            crate::font::FontGlyph::Outline(outline) => {
                let key = outline.identifier().glyph_key();
                Some((OutlineGlyph::new(outline), key))
            }
            crate::font::FontGlyph::Type3(_) => None,
        };
        CachedCodeInfo {
            advance,
            origin_displacement,
            glyph_id,
            glyph_stretch,
            outline,
            #[cfg(not(target_family = "wasm"))]
            settled: false,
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
        }
    }

    pub(crate) fn code_table_for(
        &self,
        font_dict: &Dict<'_>,
        #[cfg_attr(target_family = "wasm", expect(unused_variables))]
        settings: &InterpreterSettings,
    ) -> Arc<Mutex<FontCodeTable>> {
        self.font_code_cache
            .lock()
            .unwrap()
            .entry(font_dict.cache_key())
            .or_insert_with(|| {
                Arc::new(Mutex::new(FontCodeTable {
                    #[cfg(not(target_family = "wasm"))]
                    system: crate::font::SystemText::new(font_dict, settings),
                    ..FontCodeTable::new()
                }))
            })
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
    nesting: Nesting,
    active_forms: Vec<(StreamKey, bool)>,
    outer_resources: Vec<Resources<'a>>,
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

        Self::new_with(
            initial_transform,
            bbox,
            cache,
            xref,
            settings,
            state,
            Nesting::root(),
        )
    }

    pub(crate) fn new_with(
        initial_transform: Affine,
        bbox: Rect,
        cache: &InterpreterCache<'a>,
        xref: &'a XRef,
        settings: InterpreterSettings,
        state: State<'a>,
        nesting: Nesting,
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
            nesting,
            active_forms: Vec::new(),
            outer_resources: Vec::new(),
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

    /// Enter a form with resources of its own inside a stream that uses `resources`.
    pub(crate) fn push_outer_resources(&mut self, resources: &Resources<'a>) {
        self.outer_resources.push(resources.clone());
    }

    pub(crate) fn pop_outer_resources(&mut self) {
        self.outer_resources.pop();
    }

    /// Look a name up in `resources`, then in those of the streams around the
    /// form, nearest first. Some writers list a form's names only on the page.
    pub(crate) fn find_resource<T>(
        &self,
        resources: &Resources<'a>,
        get: impl Fn(&Resources<'a>) -> Option<T>,
    ) -> Option<T> {
        get(resources).or_else(|| self.outer_resources.iter().rev().find_map(get))
    }

    pub(crate) fn get_color_space(
        &mut self,
        resources: &Resources<'a>,
        name: &Name<'_>,
    ) -> Option<ColorSpace> {
        let cs_object = self.find_resource(resources, |r| r.get_color_space(name))?;
        self.interpreter_cache
            .object_cache
            .get_or_insert_with(cs_object.cache_key(), || {
                ColorSpace::new(cs_object.clone(), &self.interpreter_cache.object_cache)
            })
    }

    pub(crate) fn num_states(&self) -> usize {
        self.stack.len()
    }

    pub(crate) fn nesting(&self) -> Nesting {
        self.nesting.clone()
    }

    pub(crate) fn begin_form(&mut self, dict: &Dict<'_>, cost: u32) -> bool {
        let key = stream_key(dict);
        if self.active_forms.iter().any(|(active, _)| *active == key) {
            return false;
        }
        let Some((depth, repeated)) = self.nesting.step(key, cost, &self.settings) else {
            return false;
        };
        self.active_forms.push((key, self.nesting.repeated));
        self.nesting.depth = depth;
        self.nesting.repeated = repeated;
        true
    }

    pub(crate) fn end_form(&mut self) {
        if let Some((_, prev_repeated)) = self.active_forms.pop() {
            self.nesting.repeated = prev_repeated;
            self.nesting.depth = self.nesting.depth.saturating_sub(1);
        }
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

        if let Some(resolved) = resolved {
            let table = self
                .interpreter_cache
                .code_table_for(font_dict, &self.settings);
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
