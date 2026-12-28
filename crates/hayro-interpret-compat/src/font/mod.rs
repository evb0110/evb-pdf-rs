//! Interacting with the different kinds of PDF fonts.

use crate::context::Context;
use crate::context::InterpreterCache;
use crate::device::Device;
use crate::interpret::state::State;
use crate::util::hash128;
use crate::{CacheKey, InterpreterSettings, Paint};
use hayro_cmap::{BfString, WritingMode};
use hayro_syntax::page::Resources;
use hayro_syntax::xref::XRef;
use kurbo::{Affine, BezPath, Rect};
use std::ops::Deref;

#[cfg(not(target_family = "wasm"))]
mod system;
mod type3;

#[cfg(not(target_family = "wasm"))]
pub(crate) use system::SystemText;
#[cfg(not(target_family = "wasm"))]
pub use system::{
    CjkCollection, SystemFont, SystemFontFn, SystemFontMatch, SystemFontQuery, SystemGlyph,
};

pub(crate) use hayro_font::{CharCode, Font, FontCache, FontGlyph, UNITS_PER_EM};
pub use hayro_font::{
    FallbackFontQuery, FontData, FontQuery, FontStretch, GlyphId, HintingCache, StandardFont,
};

/// A glyph defined by an outline, of the PDF font or lent by a system font.
#[derive(Clone, Debug)]
pub struct OutlineGlyph {
    glyph: hayro_font::OutlineGlyph,
    #[cfg(not(target_family = "wasm"))]
    lent: Option<system::SystemShape>,
    #[cfg(not(target_family = "wasm"))]
    provisional: Option<(std::sync::Arc<std::sync::atomic::AtomicU64>, u64)>,
}

impl OutlineGlyph {
    pub(crate) fn new(glyph: hayro_font::OutlineGlyph) -> Self {
        Self {
            glyph,
            #[cfg(not(target_family = "wasm"))]
            lent: None,
            #[cfg(not(target_family = "wasm"))]
            provisional: None,
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn lend(&mut self, shape: system::SystemShape, key: &mut u128) {
        *key = shape.key();
        self.lent = Some(shape);
    }

    /// Return the outline of the glyph, assuming an upem value of 1000.
    pub fn outline(&self) -> BezPath {
        #[cfg(not(target_family = "wasm"))]
        if let Some(shape) = &self.lent {
            return shape.outline();
        }
        self.glyph.outline()
    }

    /// Return the outline of the glyph hinted at `ppem`, or `None` if its font can't be hinted.
    pub fn hinted_outline(&self, ppem: f32, cache: &HintingCache) -> Option<BezPath> {
        #[cfg(not(target_family = "wasm"))]
        if self.lent.is_some() {
            return None;
        }
        self.glyph.hinted_outline(ppem, cache)
    }

    /// Return the identifier of the glyph.
    pub fn identifier(&self) -> GlyphIdentifier {
        GlyphIdentifier {
            glyph: self.glyph.identifier(),
            #[cfg(not(target_family = "wasm"))]
            lent: self.lent.as_ref().map(system::SystemShape::key),
        }
    }

    /// Return the Unicode text of the glyph, if it can be determined.
    pub fn as_unicode(&self) -> Option<BfString> {
        self.glyph.as_unicode()
    }

    /// Return the character code that selected this glyph.
    pub fn char_code(&self) -> u32 {
        self.glyph.char_code()
    }
}

/// An identifier for the outline of a glyph and the font it belongs to.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GlyphIdentifier {
    glyph: hayro_font::GlyphIdentifier,
    #[cfg(not(target_family = "wasm"))]
    lent: Option<u128>,
}

impl GlyphIdentifier {
    /// Return a key that uniquely identifies the outline of the glyph.
    pub fn glyph_key(&self) -> u128 {
        #[cfg(not(target_family = "wasm"))]
        if let Some(key) = self.lent {
            return key;
        }
        self.glyph.glyph_key()
    }
}

/// A glyph that can be drawn.
pub enum Glyph<'a> {
    /// A glyph defined by an outline.
    Outline(OutlineGlyph),
    /// A type3 glyph, defined by PDF drawing instructions.
    Type3(Box<Type3Glyph<'a>>),
}

impl Glyph<'_> {
    /// Return the Unicode text of the glyph, if it can be determined.
    pub fn as_unicode(&self) -> Option<BfString> {
        match self {
            Glyph::Outline(g) => g.as_unicode(),
            Glyph::Type3(g) => g.as_unicode(),
        }
    }

    /// Return the character code (not the CID) that selected this glyph.
    pub fn char_code(&self) -> u32 {
        match self {
            Glyph::Outline(g) => g.char_code(),
            Glyph::Type3(g) => g.char_code(),
        }
    }
}

/// A glyph and its position within a [`GlyphRun`].
pub struct PositionedGlyph<'a> {
    pub(crate) glyph: Glyph<'a>,
    pub(crate) transform: Affine,
    pub(crate) outline_key: Option<u128>,
}

impl PositionedGlyph<'_> {
    /// Return the transform that places this glyph in text space.
    pub fn transform(&self) -> Affine {
        self.transform
    }

    /// Return the precomputed [`GlyphIdentifier::glyph_key`] when this is an outline glyph.
    pub fn outline_glyph_key(&self) -> Option<u128> {
        self.outline_key
    }
}

impl<'a> Deref for PositionedGlyph<'a> {
    type Target = Glyph<'a>;

    fn deref(&self) -> &Self::Target {
        &self.glyph
    }
}

/// A fully materialized run of positioned glyphs.
pub struct GlyphRun<'run, 'a> {
    pub(crate) glyphs: &'run [PositionedGlyph<'a>],
    pub(crate) writing_mode: WritingMode,
}

impl<'run, 'a> GlyphRun<'run, 'a> {
    /// Return the glyphs in the run.
    pub fn glyphs(&self) -> &'run [PositionedGlyph<'a>] {
        self.glyphs
    }

    /// Return the writing mode of the font the run was shown with.
    pub fn writing_mode(&self) -> WritingMode {
        self.writing_mode
    }
}

/// A type3 glyph.
#[derive(Clone)]
pub struct Type3Glyph<'a> {
    pub(crate) glyph: hayro_font::Type3Glyph<'a>,
    pub(crate) state: State<'a>,
    pub(crate) stroke_paint: Paint<'a>,
    pub(crate) bbox: Rect,
    pub(crate) parent_resources: Resources<'a>,
    pub(crate) cache: InterpreterCache<'a>,
    pub(crate) xref: &'a XRef,
    pub(crate) settings: InterpreterSettings,
    pub(crate) nesting_depth: u32,
}

impl<'a> Type3Glyph<'a> {
    /// Draw the type3 glyph to the given device.
    pub fn interpret(
        &self,
        device: &mut impl Device<'a>,
        transform: Affine,
        glyph_transform: Affine,
        paint: &Paint<'a>,
    ) {
        type3::render_glyph(self, transform, glyph_transform, paint, device);
    }

    /// Return the Unicode text of the glyph, if it can be determined.
    pub fn as_unicode(&self) -> Option<BfString> {
        self.glyph.as_unicode()
    }

    /// Get the original character code that selected this glyph.
    pub fn char_code(&self) -> u32 {
        self.glyph.char_code()
    }

    /// Return the advance width of the glyph.
    pub fn advance_width(&self) -> Option<f32> {
        Some(self.glyph.advance_width())
    }
}

impl CacheKey for Type3Glyph<'_> {
    fn cache_key(&self) -> u128 {
        hash128(&(
            self.glyph.cache_key(),
            self.bbox.cache_key(),
            self.stroke_paint.cache_key(),
        ))
    }
}

impl CacheKey for GlyphIdentifier {
    fn cache_key(&self) -> u128 {
        self.glyph_key()
    }
}

pub(crate) fn get_glyph<'a>(
    font: &Font<'a>,
    glyph: GlyphId,
    char_code: CharCode,
    ctx: &mut Context<'a>,
    resources: &Resources<'a>,
) -> Glyph<'a> {
    match font.glyph(glyph, char_code) {
        FontGlyph::Outline(outline) => Glyph::Outline(OutlineGlyph::new(outline)),
        FontGlyph::Type3(glyph) => {
            let nesting_depth = ctx.nesting_depth().saturating_add(1);

            Glyph::Type3(Box::new(Type3Glyph {
                stroke_paint: ctx.get_paint(true),
                glyph,
                state: ctx.snapshot(),
                bbox: ctx.bbox(),
                parent_resources: resources.clone(),
                cache: ctx.interpreter_cache.clone(),
                xref: ctx.xref,
                settings: ctx.settings.clone(),
                nesting_depth,
            }))
        }
    }
}
