//! Shapes for text whose font the PDF does not carry.
//!
//! The PDF keeps the say over where each glyph stands. A system font only lends
//! the shape, and only for a character that is known for certain: a wrong
//! character is worse than an empty place.

use super::{CharCode, Font, GlyphId, UNITS_PER_EM};
use crate::context::CachedCodeInfo;
use crate::{InterpreterSettings, InterpreterWarning, WarningSinkFn};
use hayro_cmap::{BfString, CidFamily};
use hayro_syntax::object::dict::keys::{
    BASE_FONT, CIDSYSTEMINFO, DESCENDANT_FONTS, DIFFERENCES, ENCODING, FLAGS, FONT_DESC, FONT_FILE,
    FONT_FILE2, FONT_FILE3, FONT_WEIGHT, ITALIC_ANGLE, ORDERING, REGISTRY, SUBTYPE, TYPE0, TYPE1,
    TYPE3,
};
use hayro_syntax::object::{Array, Dict, Name, Object, String as PdfString};
use kurbo::BezPath;
use skrifa::raw::TableProvider;
use skrifa::raw::tables::gsub::{SingleSubst, SubstitutionSubtables};
use skrifa::string::{LocalizedStrings, StringId};
use skrifa::{DrawMemory, PathSink, ScalerFont, Tag};
use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const SERIF: u32 = 1 << 1;
const FIXED_PITCH: u32 = 1 << 0;
const ITALIC: u32 = 1 << 6;
const FORCE_BOLD: u32 = 1 << 18;

/// Finds an installed font for a character of a font that the PDF does not carry.
/// It must not panic: it is called while the page's fonts are locked.
pub type SystemFontFn = Arc<dyn Fn(&SystemFontQuery) -> Option<SystemFont> + Send + Sync>;

/// One of Adobe's East Asian character collections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CjkCollection {
    /// Adobe-Japan1.
    Japanese,
    /// Adobe-GB1.
    SimplifiedChinese,
    /// Adobe-CNS1.
    TraditionalChinese,
    /// Adobe-Korea1, or Adobe-KR, whose characters only the PDF itself can tell.
    Korean,
}

/// The character to draw and the font that the PDF asks for.
#[derive(Clone, Debug)]
pub struct SystemFontQuery {
    /// The character.
    pub character: char,
    /// The collection of a CID font, which tells one language's Han from another's.
    pub collection: Option<CjkCollection>,
    /// The font name as the PDF writes it, which may not be UTF-8. It is for a
    /// comparison with known names, never for a path.
    pub name: Vec<u8>,
    /// Whether the font has serifs.
    pub serif: bool,
    /// Whether the font is bold.
    pub bold: bool,
    /// Whether the font is italic.
    pub italic: bool,
    /// Whether all glyphs have one width.
    pub fixed_pitch: bool,
}

/// An installed font, shared by all pages that need it.
#[derive(Clone)]
pub struct SystemFont(Arc<Inner>);

struct Inner {
    id: u64,
    font: skrifa::Font,
}

impl SystemFont {
    /// Open the first font of a font file whose PostScript name starts with
    /// `face`. A variable font is set to `weight`.
    ///
    /// Open an installed font once and return clones of it. Each call makes a
    /// font of its own, whose shapes are not shared with an earlier one.
    pub fn new(data: super::FontData, face: &str, weight: f32) -> Option<Self> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);

        let mut font = (0..)
            .map_while(|index| skrifa::Font::new(data.clone(), index))
            .find(|font| face.is_empty() || postscript_name(font).starts_with(face))?;
        let charmap = font.charmap();
        if !charmap.has_unicode() || charmap.unicode_is_symbol() || charmap.unicode_is_mac_roman() {
            return None;
        }
        if font.axes().get_by_tag(Tag::new(b"wght")).is_some() {
            font = font
                .instance_builder()
                .variations([("wght", weight)])
                .build();
        }
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        Some(Self(Arc::new(Inner { id, font })))
    }

    /// Whether the font has a glyph for a character.
    pub fn has(&self, character: char) -> bool {
        self.0.font.charmap().map_unicode(character).is_some()
    }

    /// The glyph for a character. `vertical` has the language of vertical text.
    fn glyph(&self, text: Text, vertical: Option<Tag>) -> Option<skrifa::GlyphId> {
        let charmap = self.0.font.charmap();
        let glyph = text
            .selector
            .and_then(|selector| charmap.map_unicode_variant(text.character, selector))
            .or_else(|| charmap.map_unicode(text.character))?;
        let Some(language) = vertical else {
            return Some(glyph);
        };
        match self.vertical_glyph(glyph, language) {
            Some(vertical) => Some(vertical),
            None => (!turns_in_vertical_text(text.character)).then_some(glyph),
        }
    }

    fn vertical_glyph(&self, glyph: skrifa::GlyphId, language: Tag) -> Option<skrifa::GlyphId> {
        let gsub = self.0.font.tables().gsub().ok()?;
        let features = gsub.feature_list().ok()?;
        let lookups = gsub.lookup_list().ok()?.lookups();
        let scripts = gsub.script_list().ok()?;
        // A font for several languages has a `vert` feature for each.
        let scripts: Vec<_> = scripts
            .script_records()
            .iter()
            .filter_map(|record| record.script(scripts.offset_data()).ok())
            .collect();
        let of_language = scripts.iter().flat_map(|script| {
            let records = script.lang_sys_records().iter();
            records
                .filter(|record| record.lang_sys_tag() == language)
                .filter_map(|record| record.lang_sys(script.offset_data()).ok())
        });
        let of_default = scripts
            .iter()
            .filter_map(|script| script.default_lang_sys()?.ok());
        let known = of_language
            .chain(of_default)
            .flat_map(|system| system.feature_indices())
            .map(|index| usize::from(index.get()));
        let records = features.feature_records();
        let indices = known
            .chain(0..records.len())
            .filter_map(|index| records.get(index))
            .filter(|record| record.feature_tag() == Tag::new(b"vert"))
            .filter_map(|record| record.feature(features.offset_data()).ok())
            .flat_map(|feature| feature.lookup_list_indices());
        for index in indices {
            let Ok(SubstitutionSubtables::Single(tables)) = lookups
                .get(usize::from(index.get()))
                .and_then(|lookup| lookup.subtables())
            else {
                continue;
            };
            let found = tables.iter().flatten().find_map(|table| match table {
                SingleSubst::Format1(table) => {
                    table.coverage().ok()?.get(glyph)?;
                    let id = glyph.to_u32() as u16;
                    Some(id.wrapping_add_signed(table.delta_glyph_id()).into())
                }
                SingleSubst::Format2(table) => {
                    let index = table.coverage().ok()?.get(glyph)? as usize;
                    Some(table.substitute_glyph_ids().get(index)?.get().into())
                }
                // For fonts of more than 65,535 glyphs, which no system has.
                _ => None,
            });
            if found.is_some() {
                return found;
            }
        }
        None
    }

    fn outline(&self, glyph: skrifa::GlyphId) -> Option<BezPath> {
        let scaler = ScalerFont::unhinted(self.0.font.clone(), Some(UNITS_PER_EM));
        let mut path = OutlinePath(BezPath::new());
        scaler
            .outline(glyph)?
            .draw(DrawMemory::Scratch, &mut path)
            .ok()?;
        (!path.0.elements().is_empty()).then_some(path.0)
    }

    fn advance(&self, glyph: skrifa::GlyphId) -> f64 {
        let font = &self.0.font;
        f64::from(font.glyph_metrics().h_advance(glyph) * UNITS_PER_EM)
            / f64::from(font.units_per_em())
    }
}

fn postscript_name(font: &skrifa::Font) -> String {
    let names = font.tables().name().ok();
    names
        .and_then(|names| {
            LocalizedStrings::from_name_table(names, StringId::POSTSCRIPT_NAME).english_or_first()
        })
        .map(|name| name.chars().collect())
        .unwrap_or_default()
}

/// What is drawn in place of a glyph of the PDF font: a glyph of a system font,
/// or nothing. It does not hold the outline, which the renderer keeps once for
/// all fonts of a page.
#[derive(Clone)]
pub(super) struct SystemShape(Option<(SystemFont, skrifa::GlyphId)>);

impl SystemShape {
    pub(super) fn key(&self) -> u128 {
        // Keys of glyphs that are not lent are 128-bit hashes.
        self.0.as_ref().map_or(u128::MAX, |(font, glyph)| {
            (u128::from(font.0.id) << 32) | u128::from(glyph.to_u32())
        })
    }

    pub(super) fn outline(&self) -> BezPath {
        (self.0.as_ref())
            .and_then(|(font, glyph)| font.outline(*glyph))
            .unwrap_or_default()
    }
}

impl std::fmt::Debug for SystemShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("SystemShape").field(&self.key()).finish()
    }
}

/// The search for shapes of one font that the PDF does not carry.
pub(crate) struct SystemText {
    fonts: SystemFontFn,
    warning_sink: WarningSinkFn,
    query: SystemFontQuery,
    composite: bool,
    /// Whether the built-in font in use is one for pictures.
    pictures: bool,
    /// Whether that font has all glyphs of the PDF font, because it takes its place.
    complete: bool,
    /// Codes that a simple font says it has no glyph for.
    unused: Vec<u32>,
}

impl std::fmt::Debug for SystemText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.query.fmt(f)
    }
}

impl SystemText {
    /// None if the PDF carries the font, or the host lends no fonts.
    pub(crate) fn new(dict: &Dict<'_>, settings: &InterpreterSettings) -> Option<Self> {
        let fonts = settings.system_fonts.clone()?;
        let subtype = dict.get::<Name<'_>>(SUBTYPE)?;
        if subtype.deref() == TYPE3 {
            return None;
        }
        let composite = subtype.deref() == TYPE0;
        let font = if composite {
            dict.get::<Array<'_>>(DESCENDANT_FONTS)?
                .iter::<Dict<'_>>()
                .next()?
        } else {
            dict.clone()
        };
        let descriptor = font.get::<Dict<'_>>(FONT_DESC).unwrap_or_default();
        if [FONT_FILE, FONT_FILE2, FONT_FILE3]
            .into_iter()
            .any(|key| descriptor.contains_key(key))
        {
            return None;
        }

        let name = dict
            .get::<Name<'_>>(BASE_FONT)
            .map(|name| name.deref().to_vec())
            .unwrap_or_default();
        let lower = String::from_utf8_lossy(&name).to_ascii_lowercase();
        let named = |words: &[&str]| words.iter().any(|word| lower.contains(word));
        let flags = descriptor.get::<u32>(FLAGS).unwrap_or(0);
        let pictures = named(&["symbol", "dingbats"]);
        Some(Self {
            fonts,
            warning_sink: settings.warning_sink.clone(),
            query: SystemFontQuery {
                character: ' ',
                collection: collection(&font),
                serif: flags & SERIF != 0,
                bold: flags & FORCE_BOLD != 0
                    || descriptor.get::<u32>(FONT_WEIGHT).is_some_and(|w| w >= 600)
                    || named(&["bold", "demi", "black", "heavy"]),
                italic: flags & ITALIC != 0
                    || descriptor
                        .get::<f32>(ITALIC_ANGLE)
                        .is_some_and(|angle| angle != 0.0)
                    || named(&["italic", "oblique"]),
                fixed_pitch: flags & FIXED_PITCH != 0,
                name,
            },
            unused: if composite {
                Vec::new()
            } else {
                unused_codes(dict)
            },
            composite,
            pictures,
            complete: pictures && subtype.deref() == TYPE1,
        })
    }

    /// Replace the shape that the built-in font gives to a code, unless it is
    /// known to be the right one.
    pub(crate) fn settle(&self, font: &Font<'_>, code: CharCode, info: &mut CachedCodeInfo) {
        let Some((glyph, key)) = &mut info.outline else {
            return;
        };
        // A simple font finds its built-in glyph by name, so any that it finds is right.
        let built_in = !self.composite && info.glyph_id != GlyphId::NOTDEF;
        let text = glyph.as_unicode();
        if !self.composite && (built_in || code.value < 0x20) {
            return;
        }
        // Nothing is lost where there never was a glyph. Symbol and
        // ZapfDingbats have all their glyphs built in.
        if !self.composite && text.is_none() && (self.complete || self.unused.contains(&code.value))
        {
            return;
        }
        let text = text.and_then(single_character);
        if text.is_some_and(|text| is_blank(text.character)) {
            glyph.lend(SystemShape(None), key);
            return;
        }
        // The built-in fonts look better with Latin text than an East Asian font does,
        // but they cannot match the Latin half of one.
        let latin = self.composite
            && !self.pictures
            && text.is_some_and(|text| is_built_in(text.character));
        if latin && self.query.collection.is_none() {
            return;
        }
        let shape = text
            .filter(|text| !needs_shaping(text.character))
            .and_then(|text| self.shape(text, !font.is_horizontal()));
        if let Some((shape, advance)) = shape {
            glyph.lend(shape, key);
            // Glyphs may not run into their neighbours, but a narrow one is not widened.
            let space = info.advance.x;
            info.glyph_stretch = if font.is_horizontal() && space > 0.0 && advance > space {
                space / advance
            } else {
                1.0
            };
        } else if !latin {
            glyph.lend(SystemShape(None), key);
            (self.warning_sink)(InterpreterWarning::TextNotDrawn);
        }
    }

    fn shape(&self, mut text: Text, vertical: bool) -> Option<(SystemShape, f64)> {
        // A soft hyphen that a PDF paints is a hyphen. Printer drivers name it so,
        // because fonts have one glyph for both.
        if text.character == '\u{AD}' {
            text.character = '-';
        }
        let font = (self.fonts)(&SystemFontQuery {
            character: text.character,
            ..self.query.clone()
        })?;
        let language = match self.query.collection {
            Some(CjkCollection::SimplifiedChinese) => b"ZHS ",
            Some(CjkCollection::TraditionalChinese) => b"ZHT ",
            Some(CjkCollection::Korean) => b"KOR ",
            _ => b"JAN ",
        };
        let glyph = font.glyph(text, vertical.then(|| Tag::new(language)))?;
        font.outline(glyph)?;
        let advance = font.advance(glyph);
        Some((SystemShape(Some((font, glyph))), advance))
    }
}

#[derive(Clone, Copy)]
struct Text {
    character: char,
    selector: Option<char>,
}

fn unused_codes(font: &Dict<'_>) -> Vec<u32> {
    let differences = font
        .get::<Dict<'_>>(ENCODING)
        .and_then(|encoding| encoding.get::<Array<'_>>(DIFFERENCES));
    let mut unused = Vec::new();
    let mut code = 0_u32;
    for entry in differences.iter().flat_map(Array::iter::<Object<'_>>) {
        match entry {
            Object::Number(number) => code = u32::try_from(number.as_i64()).unwrap_or(u32::MAX),
            Object::Name(name) => {
                if name.deref() == b".notdef" && code < 256 {
                    unused.push(code);
                }
                code = code.saturating_add(1);
            }
            _ => {}
        }
    }
    unused
}

fn collection(font: &Dict<'_>) -> Option<CjkCollection> {
    let info = font.get::<Dict<'_>>(CIDSYSTEMINFO)?;
    let registry = info.get::<PdfString<'_>>(REGISTRY)?;
    let ordering = info.get::<PdfString<'_>>(ORDERING)?;
    if registry.deref() == b"Adobe" && ordering.deref() == b"KR" {
        return Some(CjkCollection::Korean);
    }
    match CidFamily::from_registry_ordering(registry.deref(), ordering.deref()) {
        CidFamily::AdobeJapan1 => Some(CjkCollection::Japanese),
        CidFamily::AdobeGB1 => Some(CjkCollection::SimplifiedChinese),
        CidFamily::AdobeCNS1 => Some(CjkCollection::TraditionalChinese),
        CidFamily::AdobeKorea1 => Some(CjkCollection::Korean),
        _ => None,
    }
}

/// None if no single character stands for the glyph.
fn single_character(text: BfString) -> Option<Text> {
    let text = match text {
        // Some PDFs write this for a glyph that they do not know.
        BfString::Char('\0') => return None,
        // Adobe's names of these Greek letters stand for the signs that look the same.
        BfString::Char('\u{2126}') => BfString::Char('\u{3A9}'),
        BfString::Char('\u{2206}') => BfString::Char('\u{394}'),
        text => text,
    };
    let text = match text {
        BfString::Char(character) => {
            return Some(Text {
                character,
                selector: None,
            });
        }
        BfString::String(text) => text,
    };
    let ligature = match text.as_str() {
        "ff" => Some('\u{FB00}'),
        "fi" => Some('\u{FB01}'),
        "fl" => Some('\u{FB02}'),
        "ffi" => Some('\u{FB03}'),
        "ffl" => Some('\u{FB04}'),
        _ => None,
    };
    if let Some(character) = ligature {
        return Some(Text {
            character,
            selector: None,
        });
    }
    let mut characters = text.chars();
    let character = characters.next()?;
    let selector = characters.next();
    let known =
        selector.is_none_or(|c| matches!(c, '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}'));
    (known && characters.next().is_none()).then_some(Text {
        character,
        selector,
    })
}

fn is_blank(c: char) -> bool {
    c.is_whitespace()
        || c.is_control()
        || matches!(c, '\u{200B}'..='\u{200F}' | '\u{2028}'..='\u{202E}' | '\u{2060}' | '\u{3164}' | '\u{FEFF}')
}

/// Characters that a composite font finds in each built-in text font. It misses
/// the dollar sign, the middle dot and the small tilde, and draws other glyphs.
fn is_built_in(c: char) -> bool {
    match c {
        '$' | '\u{AD}' | '\u{B7}' => false,
        '!'..='~' | '\u{A1}'..='\u{FF}' => true,
        _ => "ŒœŠšŸŽžƒˆ–—‘’‚“”„†‡•…‰‹›€™".contains(c),
    }
}

/// Scripts whose letters change with their neighbours, and private characters.
/// One character does not tell which form of the letter the PDF font has.
fn needs_shaping(c: char) -> bool {
    matches!(u32::from(c),
        0x0600..=0x0DFF | 0x0E80..=0x109F | 0x1700..=0x18AF | 0x1900..=0x1CFF | 0xA800..=0xABFF
        | 0xE000..=0xF8FF | 0xF0000.. | 0xFFFD)
}

/// Punctuation whose shape or place differs in vertical text.
fn turns_in_vertical_text(c: char) -> bool {
    matches!(c,
        '\u{2010}'..='\u{2016}' | '\u{2018}'..='\u{201F}' | '\u{2025}' | '\u{2026}'
        | '\u{3001}' | '\u{3002}' | '\u{3008}'..='\u{3011}' | '\u{3013}'..='\u{301F}'
        | '\u{3030}' | '\u{30A0}' | '\u{30FC}'
        | '\u{FF08}' | '\u{FF09}' | '\u{FF0C}'..='\u{FF0E}' | '\u{FF1A}'..='\u{FF1E}'
        | '\u{FF3B}'..='\u{FF3D}' | '\u{FF3F}' | '\u{FF5B}'..='\u{FF60}' | '\u{FFE3}')
}

struct OutlinePath(BezPath);

impl PathSink for OutlinePath {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.move_to((x, y));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        if !self.0.elements().is_empty() {
            self.0.line_to((x, y));
        }
    }

    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        if !self.0.elements().is_empty() {
            self.0.quad_to((cx, cy), (x, y));
        }
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        if !self.0.elements().is_empty() {
            self.0.curve_to((cx0, cy0), (cx1, cy1), (x, y));
        }
    }

    fn close(&mut self) {
        if !self.0.elements().is_empty() {
            self.0.close_path();
        }
    }
}
