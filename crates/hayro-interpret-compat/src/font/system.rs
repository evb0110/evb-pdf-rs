//! Shapes for text whose font the PDF does not carry.
//!
//! The PDF keeps the say over where each glyph stands. A system font only lends
//! the shape, and only for a character that is known for certain: a wrong
//! character is worse than an empty place.

use super::{CharCode, Font, GlyphId, UNITS_PER_EM};
use crate::context::CachedCodeInfo;
use crate::{InterpreterSettings, InterpreterWarning, WarningSinkFn};
use hayro_cmap::{BfString, CMap, CMapName, CidFamily};
use hayro_syntax::object::dict::keys::{
    BASE_ENCODING, BASE_FONT, CIDSYSTEMINFO, DESCENDANT_FONTS, DIFFERENCES, ENCODING, FLAGS,
    FONT_DESC, FONT_FILE, FONT_FILE2, FONT_FILE3, FONT_WEIGHT, ITALIC_ANGLE, ORDERING, REGISTRY,
    SUBTYPE, TO_UNICODE, TYPE0, TYPE1, TYPE3,
};
use hayro_syntax::object::{Array, Dict, Name, Object, String as PdfString};
use kurbo::BezPath;
use skrifa::raw::TableProvider;
use skrifa::raw::tables::gsub::{SingleSubst, SubstitutionSubtables};
use skrifa::string::{LocalizedStrings, StringId};
use skrifa::{DrawMemory, PathSink, ScalerFont, Tag};
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const SERIF: u32 = 1 << 1;
const FIXED_PITCH: u32 = 1 << 0;
const ITALIC: u32 = 1 << 6;
const SYMBOLIC: u32 = 1 << 2;
const FORCE_BOLD: u32 = 1 << 18;

/// Codes that `WinAnsiEncoding` leaves free. PDF 32000-1, D.2: they show a bullet.
const FREE_IN_WIN_ANSI: [u32; 6] = [0x7F, 0x81, 0x8D, 0x8F, 0x90, 0x9D];

/// Finds an installed font for a character of a font that the PDF does not carry.
/// It must not panic: it is called while the page's fonts are locked.
pub type SystemFontFn = Arc<dyn Fn(&SystemFontQuery) -> SystemFontMatch + Send + Sync>;

/// A shape or a miss, valid until the indicated font generation changes.
#[derive(Default)]
pub struct SystemFontMatch {
    /// None if no available font has a usable outline.
    pub glyph: Option<SystemGlyph>,
    /// Only present while waiting for a directory or a better face.
    pub provisional: Option<(Arc<AtomicU64>, u64)>,
}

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
    /// Only an explicit mapping for this variation sequence is acceptable.
    pub selector: Option<char>,
    /// Whether vertical punctuation is needed.
    pub vertical: bool,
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

    /// Resolve the requested form before the host commits to this face.
    pub fn resolve(&self, query: &SystemFontQuery) -> Option<SystemGlyph> {
        let charmap = self.0.font.charmap();
        let mut glyph = match query.selector {
            Some(selector) => charmap.map_unicode_variant(query.character, selector)?,
            None => charmap.map_unicode(query.character)?,
        };
        if query.vertical {
            let language = match query.collection {
                Some(CjkCollection::SimplifiedChinese) => b"ZHS ",
                Some(CjkCollection::TraditionalChinese) => b"ZHT ",
                Some(CjkCollection::Korean) => b"KOR ",
                _ => b"JAN ",
            };
            match self.vertical_glyph(glyph, Tag::new(language)) {
                Some(vertical) => glyph = vertical,
                None if turns_in_vertical_text(query.character) => return None,
                None => {}
            }
        }
        if glyph.to_u32() == 0 {
            return None;
        }
        Some(SystemGlyph {
            uncertain: false,
            font: self.clone(),
            glyph,
            found: Arc::new(Mutex::new(Some(self.outline(glyph)?))),
        })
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
            .filter(|record| {
                let tag = record.script_tag();
                tag == Tag::new(b"DFLT")
                    || tag == Tag::new(b"hani")
                    || (language == Tag::new(b"JAN ") && tag == Tag::new(b"kana"))
                    || (language == Tag::new(b"KOR ") && tag == Tag::new(b"hang"))
            })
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
/// or nothing.
#[derive(Clone)]
pub(super) struct SystemShape(Option<SystemGlyph>);

/// A glyph with a verified outline for the requested form.
#[derive(Clone)]
pub struct SystemGlyph {
    /// The installed form belongs to another region.
    pub uncertain: bool,
    font: SystemFont,
    glyph: skrifa::GlyphId,
    /// The outline from the search, for the first who draws it. The renderer keeps
    /// it from then on, once for all fonts of a page.
    found: Arc<Mutex<Option<BezPath>>>,
}

impl super::OutlineGlyph {
    /// The font generation on which this provisional outline or gap depends.
    pub fn provisional_generation(&self) -> Option<u64> {
        self.provisional.as_ref().map(|(_, seen)| *seen)
    }

    pub(crate) fn needs_refresh(&self) -> bool {
        self.provisional
            .as_ref()
            .is_some_and(|(clock, seen)| clock.load(Ordering::Acquire) != *seen)
    }
}

impl SystemShape {
    const NOTHING: Self = Self(None);

    pub(super) fn key(&self) -> u128 {
        // Keys of glyphs that are not lent are 128-bit hashes.
        self.0.as_ref().map_or(u128::MAX, |lent| {
            (u128::from(lent.font.0.id) << 32) | u128::from(lent.glyph.to_u32())
        })
    }

    pub(super) fn outline(&self) -> BezPath {
        let Some(lent) = &self.0 else {
            return BezPath::new();
        };
        let found = lent.found.lock().ok().and_then(|mut found| found.take());
        found
            .or_else(|| lent.font.outline(lent.glyph))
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
    /// Glyph names assigned by Differences.
    named: std::collections::HashMap<u32, Vec<u8>>,
    declared: bool,
    paint: Option<(Arc<CMap>, Arc<CMap>)>,
    ascii: bool,
    /// Whether the free codes of `WinAnsiEncoding` show a bullet.
    free_codes_are_bullets: bool,
    /// The signs of a simple font whose built-in stand-in would draw letters.
    signs: Option<Signs>,
}

impl std::fmt::Debug for SystemText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.query.fmt(f)
    }
}

impl SystemText {
    /// None if the PDF carries the font, or the host lends no fonts.
    pub(crate) fn new(
        dict: &Dict<'_>,
        settings: &InterpreterSettings,
        maps: &mut rustc_hash::FxHashMap<Vec<u8>, Arc<CMap>>,
    ) -> Option<Self> {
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
        let face = name.rsplit(|byte| *byte == b'+').next().unwrap_or(&name);
        let face = face.split(|byte| *byte == b',').next().unwrap_or(face);
        let encoding = (!composite).then(|| Encoding::of(dict));
        let signs = encoding.and_then(|encoding| Signs::of(face, encoding));
        let complete =
            subtype.deref() == TYPE1 && matches!(face, b"Symbol" | b"SymbolMT" | b"ZapfDingbats");
        let declared = dict.contains_key(TO_UNICODE);
        let family = collection(&font);
        let resolve = &settings.cmap_resolver;
        let parse = |data: &[u8]| CMap::parse(data, |n| resolve(n)).map(Arc::new);
        let mut stock = |name: CMapName<'_>| {
            if let Some(known) = maps.get(name.to_bytes()) {
                return Some(known.clone());
            }
            let map = match name {
                CMapName::IdentityH | CMapName::IdentityV => Arc::new(CMap::identity_h()),
                CMapName::Custom(_) => return parse(resolve(name)?),
                _ => parse(resolve(name)?)?,
            };
            maps.insert(name.to_bytes().to_vec(), map.clone());
            Some(map)
        };
        let paint = || {
            let ucs = family.as_ref()?.ucs2_cmap()?;
            let encoding = match dict.get::<Object<'_>>(ENCODING)? {
                Object::Name(name) => stock(CMapName::from_bytes(&name))?,
                Object::Stream(stream) => parse(&stream.decoded_data().ok()?)?,
                _ => return None,
            };
            Some((encoding, stock(ucs)?))
        };
        let paint = (declared && composite).then(paint).flatten();
        Some(Self {
            fonts,
            warning_sink: settings.warning_sink.clone(),
            query: SystemFontQuery {
                character: ' ',
                selector: None,
                vertical: false,
                collection: family.and_then(region),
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
            named: named_codes(dict),
            declared,
            ascii: matches!(encoding, Some(Encoding::WinAnsi | Encoding::MacRoman)),
            paint,
            free_codes_are_bullets: encoding == Some(Encoding::WinAnsi) && flags & SYMBOLIC == 0,
            signs,
            composite,
            pictures,
            complete,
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
        let mut text = glyph.as_unicode();
        let named = self.named.get(&code.value).map(Vec::as_slice);
        // ToUnicode describes copying, not the shape of an explicitly undefined code.
        if named == Some(b".notdef") {
            return;
        }
        if self.declared {
            let paint = self.paint.as_ref().and_then(|(map, ucs)| {
                ucs.lookup_bf_string(map.lookup_cid_code(code.value, code.len)?)
            });
            let conflict =
                match named {
                    Some(name) => evb_pdf_reader::viewer_text::resolve_glyph_name(name)
                        .is_some_and(|known| match &text {
                            Some(BfString::Char(c)) => !known.chars().eq([*c]),
                            Some(BfString::String(s)) => known != *s,
                            None => false,
                        }),
                    None if self.ascii && (32..127).contains(&code.value) => {
                        text != char::from_u32(code.value).map(BfString::Char)
                    }
                    _ => paint.is_some() && paint != text,
                };
            if conflict {
                (self.warning_sink)(InterpreterWarning::TextNotDrawn);
                if !matches!(paint, Some(BfString::Char(c)) if !is_blank(c)) {
                    return;
                }
                text = paint;
            }
        } else {
            text = match named {
                Some(b"Omega") => Some(BfString::Char('Ω')),
                Some(b"Delta") => Some(BfString::Char('Δ')),
                _ => text,
            };
        }
        if !self.composite && (code.value < 0x20 || (built_in && self.signs.is_none())) {
            return;
        }
        if let Some(signs) = &self.signs {
            // Letters of the stand-in say nothing about the sign, and neither does
            // the text that the PDF gives for a search.
            text = if named.is_some() {
                None
            } else {
                signs.sign(code.value).map(BfString::Char)
            };
        } else if self.free_codes_are_bullets
            && named.is_none()
            && FREE_IN_WIN_ANSI.contains(&code.value)
        {
            text = Some(BfString::Char('•'));
        }
        // Nothing is lost where there never was a glyph. Symbol and
        // ZapfDingbats have all their glyphs built in.
        if text.is_none() && self.complete {
            return;
        }
        let text = text.and_then(single_character);
        if text.is_some_and(|text| is_blank(text.character)) {
            glyph.lend(SystemShape::NOTHING, key);
            return;
        }
        // A collection identifies the region of shared characters. It does
        // not make an already readable Latin outline a candidate for replacement.
        if self.composite
            && !self.pictures
            && text.is_some_and(|text| text.selector.is_none() && is_built_in(text.character))
        {
            return;
        }
        use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};
        if text.is_some_and(|t| t.character.general_category_group() == GeneralCategoryGroup::Mark)
        {
            (self.warning_sink)(InterpreterWarning::TextNotDrawn);
            return;
        }
        let result = text
            .filter(|text| !needs_shaping(text.character))
            .map(|text| self.shape(text, !font.is_horizontal()))
            .unwrap_or_default();
        glyph.provisional = result.provisional;
        if let Some(lent) = result.glyph {
            (self.warning_sink)(if lent.uncertain && glyph.provisional.is_none() {
                InterpreterWarning::TextNotDrawn
            } else {
                InterpreterWarning::SystemFontUsed
            });
            let advance = lent.font.advance(lent.glyph);
            glyph.lend(SystemShape(Some(lent)), key);
            // Glyphs may not run into their neighbours, but a narrow one is not widened.
            let space = info.advance.x;
            info.glyph_stretch = if font.is_horizontal() && space > 0.0 && advance > space {
                space / advance
            } else {
                1.0
            };
        } else {
            // A stand-in outline may still carry useful ink, but it cannot
            // confirm the identity of an unresolved character.
            if !self.composite || glyph.outline().is_empty() {
                glyph.lend(SystemShape::NOTHING, key);
            }
            if glyph.provisional.is_none() {
                (self.warning_sink)(InterpreterWarning::TextNotDrawn);
            }
        }
    }

    fn shape(&self, mut text: Text, vertical: bool) -> SystemFontMatch {
        // A soft hyphen that a PDF paints is a hyphen. Printer drivers name it so,
        // because fonts have one glyph for both.
        if text.character == '\u{AD}' {
            text.character = '-';
        }
        (self.fonts)(&SystemFontQuery {
            character: text.character,
            selector: text.selector,
            vertical,
            ..self.query.clone()
        })
    }
}

#[derive(Clone, Copy)]
struct Text {
    character: char,
    selector: Option<char>,
}

fn named_codes(font: &Dict<'_>) -> std::collections::HashMap<u32, Vec<u8>> {
    let differences = font
        .get::<Dict<'_>>(ENCODING)
        .and_then(|encoding| encoding.get::<Array<'_>>(DIFFERENCES));
    let mut named = std::collections::HashMap::new();
    let mut code = 0_u32;
    for entry in differences.iter().flat_map(Array::iter::<Object<'_>>) {
        match entry {
            Object::Number(number) => code = u32::try_from(number.as_i64()).unwrap_or(u32::MAX),
            Object::Name(name) => {
                if code < 256 {
                    named.insert(code, name.to_vec());
                }
                code = code.saturating_add(1);
            }
            _ => {}
        }
    }
    named
}

/// What a simple font says about its codes, apart from those it names itself.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    /// The codes are those of the font.
    Own,
    WinAnsi,
    MacRoman,
    Other,
}

impl Encoding {
    fn of(font: &Dict<'_>) -> Self {
        let name = font.get::<Name<'_>>(ENCODING).or_else(|| {
            let encoding = font.get::<Dict<'_>>(ENCODING)?;
            encoding.get::<Name<'_>>(BASE_ENCODING)
        });
        match name.as_deref() {
            None => Self::Own,
            Some(b"WinAnsiEncoding") => Self::WinAnsi,
            Some(b"MacRomanEncoding") => Self::MacRoman,
            Some(_) => Self::Other,
        }
    }
}

/// The signs of a font that has signs in the places of letters.
struct Signs {
    /// From code 0x21 on. 0: not known for certain.
    table: &'static [u32],
    encoding: Encoding,
}

impl Signs {
    fn of(face: &[u8], encoding: Encoding) -> Option<Self> {
        let table: &[u32] = match face {
            b"Wingdings" | b"Wingdings-Regular" => &WINGDINGS,
            _ if face.starts_with(b"Wingdings") || face.starts_with(b"Webdings") => &[],
            _ => return None,
        };
        Some(Self { table, encoding })
    }

    fn sign(&self, code: u32) -> Option<char> {
        if code == 0x20 {
            return Some(' ');
        }
        // Some PDFs give the codes the names of letters. A name leads back to its
        // code in Windows, which is the code of the sign.
        let known = match self.encoding {
            Encoding::Own => true,
            Encoding::WinAnsi => !FREE_IN_WIN_ANSI.contains(&code) && !matches!(code, 0xA0 | 0xAD),
            // The name leads through the Macintosh table of the font, which has the
            // same sign at each code as the Windows table. 0xCA is a second space.
            Encoding::MacRoman => !matches!(code, 0x7F | 0xCA),
            Encoding::Other => false,
        };
        let index = usize::try_from(code.checked_sub(0x21)?).ok()?;
        let sign = *self.table.get(index)?;
        (known && sign != 0).then(|| char::from_u32(sign))?
    }
}

/// Wingdings by code from 0x21 to 0xFE. The signs came to Unicode 7.0 from this
/// font. 0 stands where published tables differ.
#[rustfmt::skip]
const WINGDINGS: [u32; 222] = [
    0x1F589, 0x2702, 0x2701, 0x1F453, 0x1F56D, 0x1F56E, 0x1F56F, 0x1F57F, 0x2706, 0x1F582, 0x1F583, 0x1F4EA,
    0x1F4EB, 0x1F4EC, 0x1F4ED, 0x1F5C0, 0x1F5C1, 0x1F5CE, 0x1F5CF, 0x1F5D0, 0x1F5C4, 0, 0x1F5AE, 0x1F5B0,
    0x1F5B2, 0x1F5B3, 0x1F5B4, 0x1F5AB, 0x1F5AC, 0x2707, 0x270D, 0x1F58E, 0x270C, 0x1F58F, 0x1F44D, 0x1F44E,
    0x261C, 0x261E, 0x261D, 0, 0x1F590, 0x263A, 0x1F610, 0x2639, 0x1F4A3, 0x1F571, 0x1F3F3, 0x1F3F1,
    0x2708, 0x263C, 0x1F322, 0x2744, 0x1F546, 0x271E, 0x1F548, 0x2720, 0x2721, 0x262A, 0x262F, 0x1F549,
    0x2638, 0x2648, 0x2649, 0x264A, 0x264B, 0x264C, 0x264D, 0x264E, 0x264F, 0x2650, 0x2651, 0x2652,
    0x2653, 0x1F670, 0x1F675, 0x26AB, 0x1F53E, 0x25FC, 0x1F78F, 0x1F790, 0x2751, 0x2752, 0x1F79F, 0x29EB,
    0x25C6, 0x2756, 0, 0x2327, 0x2BB9, 0x2318, 0x1F3F5, 0x1F3F6, 0x1F676, 0x1F677, 0, 0x1F10B,
    0x2780, 0x2781, 0x2782, 0x2783, 0x2784, 0x2785, 0x2786, 0x2787, 0x2788, 0x2789, 0x1F10C, 0x278A,
    0x278B, 0x278C, 0x278D, 0x278E, 0x278F, 0x2790, 0x2791, 0x2792, 0x2793, 0x1F662, 0x1F660, 0x1F661,
    0x1F663, 0x1F65E, 0x1F65C, 0x1F65D, 0x1F65F, 0x2219, 0x2022, 0x2B1D, 0x2B58, 0x1F786, 0x1F788, 0x1F78A,
    0x1F78B, 0x1F53F, 0x25AA, 0x1F78E, 0x1F7C1, 0x1F7C5, 0x2605, 0x1F7CB, 0x1F7CF, 0x1F7D3, 0x1F7D1, 0x2BD0,
    0x2316, 0x2BCE, 0x2BCF, 0x2BD1, 0x272A, 0x2730, 0x1F550, 0x1F551, 0x1F552, 0x1F553, 0x1F554, 0x1F555,
    0x1F556, 0x1F557, 0x1F558, 0x1F559, 0x1F55A, 0x1F55B, 0x2BB0, 0x2BB1, 0x2BB2, 0x2BB3, 0x2BB4, 0x2BB5,
    0x2BB6, 0x2BB7, 0x1F66A, 0x1F66B, 0x1F655, 0x1F654, 0x1F657, 0x1F656, 0x1F650, 0x1F651, 0x1F652, 0x1F653,
    0x232B, 0x2326, 0x2B98, 0x2B9A, 0x2B99, 0x2B9B, 0x2B88, 0x2B8A, 0x2B89, 0x2B8B, 0x1F868, 0x1F86A,
    0x1F869, 0x1F86B, 0x1F86C, 0x1F86D, 0x1F86F, 0x1F86E, 0x1F878, 0x1F87A, 0x1F879, 0x1F87B, 0x1F87C, 0x1F87D,
    0x1F87F, 0x1F87E, 0x21E6, 0x21E8, 0x21E7, 0x21E9, 0x2B04, 0x21F3, 0x2B01, 0x2B00, 0x2B03, 0x2B02,
    0x1F8AC, 0x1F8AD, 0x1F5F6, 0x2713, 0x1F5F7, 0x1F5F9,
];

fn collection(font: &Dict<'_>) -> Option<CidFamily> {
    let info = font.get::<Dict<'_>>(CIDSYSTEMINFO)?;
    let registry = info.get::<PdfString<'_>>(REGISTRY)?;
    let ordering = info.get::<PdfString<'_>>(ORDERING)?;
    if registry.deref() == b"Adobe" && ordering.deref() == b"KR" {
        return Some(CidFamily::AdobeKorea1);
    }
    Some(CidFamily::from_registry_ordering(&registry, &ordering))
}

fn region(family: CidFamily) -> Option<CjkCollection> {
    match family {
        CidFamily::AdobeJapan1 => Some(CjkCollection::Japanese),
        CidFamily::AdobeGB1 => Some(CjkCollection::SimplifiedChinese),
        CidFamily::AdobeCNS1 => Some(CjkCollection::TraditionalChinese),
        CidFamily::AdobeKorea1 => Some(CjkCollection::Korean),
        _ => None,
    }
}

/// None if no single character stands for the glyph.
fn single_character(text: BfString) -> Option<Text> {
    let (character, selector) = match text {
        BfString::Char('\0') => return None,
        BfString::Char(c) => (c, None),
        BfString::String(s) => match s.as_str() {
            "ff" => ('ﬀ', None),
            "fi" => ('ﬁ', None),
            "fl" => ('ﬂ', None),
            "ffi" => ('ﬃ', None),
            "ffl" => ('ﬄ', None),
            _ => {
                let mut chars = s.chars();
                let pair = (chars.next()?, chars.next());
                if chars.next().is_some() {
                    return None;
                }
                pair
            }
        },
    };
    let known =
        selector.is_none_or(|c| matches!(c, '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}'));
    known.then_some(Text {
        character,
        selector,
    })
}

fn is_blank(c: char) -> bool {
    // Only Unicode space separators prove that no ink belongs here.
    matches!(
        u32::from(c),
        0x20 | 0xA0 | 0x1680 | 0x2000..=0x200A | 0x202F | 0x205F | 0x3000
    )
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
    c.is_control()
        || matches!(u32::from(c),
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

#[cfg(all(test, feature = "embed-cmaps"))]
mod tests {
    use super::*;
    use hayro_syntax::{Pdf, object::ObjectIdentifier};

    #[test]
    fn two_font_dictionaries_share_the_registered_maps() {
        let mut data = b"%PDF-1.7\n1 0 obj\n<</Type/Catalog/Pages 2 0 R>>\nendobj\n2 0 obj\n<</Type/Pages/Kids[]/Count 0>>\nendobj\n".to_vec();
        for i in [3, 4] {
            data.extend(format!("{i} 0 obj\n<</Subtype/Type0/BaseFont/Label{i}/Encoding/90ms-RKSJ-H/ToUnicode 5 0 R/DescendantFonts[<</CIDSystemInfo<</Registry(Adobe)/Ordering(Japan1)>>>>]>>\nendobj\n").bytes());
        }
        data.extend(b"trailer\n<</Root 1 0 R>>\n%%EOF\n");
        let pdf = Pdf::new(data).unwrap();
        let settings = InterpreterSettings {
            system_fonts: Some(Arc::new(|_| SystemFontMatch::default())),
            ..InterpreterSettings::default()
        };
        let mut maps = rustc_hash::FxHashMap::default();
        let mut pair = |i| {
            let dict = pdf
                .xref()
                .get::<Dict<'_>>(ObjectIdentifier::new(i, 0))
                .unwrap();
            SystemText::new(&dict, &settings, &mut maps)
                .unwrap()
                .paint
                .unwrap()
        };
        let (encoding, ucs) = pair(3);
        let (second, other) = pair(4);
        assert!(Arc::ptr_eq(&encoding, &second));
        assert!(Arc::ptr_eq(&ucs, &other));
        assert_eq!(
            ucs.lookup_bf_string(encoding.lookup_cid_code(0x93FA, 2).unwrap()),
            Some(BfString::Char('日'))
        );
    }
}
