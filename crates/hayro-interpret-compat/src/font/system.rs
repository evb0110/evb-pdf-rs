//! System fonts for text whose font is neither in the PDF nor among the bundled ones.
//!
//! The bundled fonts draw Western European text only. For a font that is not embedded and names
//! other characters, the font of the same style that the operating system ships draws those characters.

use super::{CharCode, Font, FontData, FontGlyph, FontQuery, GlyphId, StandardFont};
use hayro_cmap::BfString;
use hayro_syntax::object::dict::keys::{
    BASE_FONT, CIDSYSTEMINFO, DESCENDANT_FONTS, FONT_DESC, FONT_FILE, FONT_FILE2, FONT_FILE3,
    ORDERING, SUBTYPE, TYPE0, TYPE3,
};
use hayro_syntax::object::{Array, Dict, Name, String as PdfString};
use rustc_hash::FxHashMap;
use skrifa::{FontRef, MetadataProvider};
use std::collections::BTreeSet;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// The most characters a candidate font is checked for.
const MAX_CHECKED_CHARS: usize = 512;
/// The most directory entries the search for fonts reads.
const MAX_FONT_FILES: usize = 20_000;
/// The largest font file that is read.
const MAX_FONT_BYTES: u64 = 128 * 1024 * 1024;

/// A font file of the system and the index of its font.
#[derive(Clone)]
pub(crate) struct SystemFont {
    data: Arc<Vec<u8>>,
    index: u32,
}

impl SystemFont {
    pub(crate) fn data(&self) -> (FontData, u32) {
        (self.data.clone(), self.index)
    }

    fn glyph(&self, char: char) -> Option<GlyphId> {
        let font = FontRef::from_index(&self.data, self.index).ok()?;
        let glyph = font.charmap().map(char)?.to_u32();

        (glyph != 0).then(|| GlyphId::new(glyph))
    }

    fn count(&self, chars: &[char]) -> usize {
        FontRef::from_index(&self.data, self.index).map_or(0, |font| {
            let charmap = font.charmap();
            chars.iter().filter(|c| charmap.map(**c).is_some()).count()
        })
    }
}

impl std::fmt::Debug for SystemFont {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SystemFont").finish_non_exhaustive()
    }
}

/// A font of a PDF made with a system font, for the characters that the bundled fonts lack.
#[derive(Clone, Debug)]
pub(crate) struct SystemFallback<'a> {
    pub(crate) font: Font<'a>,
    pub(crate) system: SystemFont,
    pub(crate) composite: bool,
}

impl SystemFallback<'_> {
    /// The glyph for `code` if `bundled` cannot draw it and the system font can.
    pub(crate) fn glyph(&self, bundled: &Font<'_>, code: CharCode) -> Option<GlyphId> {
        let char = lacking(bundled, code, self.composite)?;
        let glyph = self.system.glyph(char)?;

        Some(match self.font.map_code(code) {
            // The encoding may use a glyph name that only its Unicode text explains.
            GlyphId::NOTDEF => glyph,
            mapped => mapped,
        })
    }
}

/// The character of `code` if `font`, made with a bundled font, cannot draw it.
fn lacking(font: &Font<'_>, code: CharCode, composite: bool) -> Option<char> {
    let glyph = font.map_code(code);

    // A composite font counts a character as drawn when its number names any glyph.
    if !composite && glyph != GlyphId::NOTDEF {
        return None;
    }

    match font.glyph(glyph, code) {
        FontGlyph::Outline(outline) => match outline.as_unicode()? {
            BfString::Char(char) => (!is_bundled(char)).then_some(char),
            BfString::String(_) => None,
        },
        FontGlyph::Type3(_) => None,
    }
}

/// What a font that is not embedded needs from a system font.
pub(crate) struct Wanted {
    pub(crate) composite: bool,
    /// Characters that the bundled fonts lack.
    chars: Vec<char>,
    script: Script,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Script {
    Alphabetic,
    Japanese,
    SimplifiedChinese,
    TraditionalChinese,
    Korean,
}

impl Wanted {
    /// What `font`, made from `dict` with a bundled font, cannot draw. `None` if it is embedded,
    /// a symbol font, or lacks nothing.
    pub(crate) fn new(dict: &Dict<'_>, font: &Font<'_>) -> Option<Self> {
        let subtype = dict.get::<Name<'_>>(SUBTYPE)?;
        let composite = subtype.deref() == TYPE0;
        let descendant = composite
            .then(|| {
                dict.get::<Array<'_>>(DESCENDANT_FONTS)?
                    .iter::<Dict<'_>>()
                    .next()
            })
            .flatten();
        let descriptor = descendant
            .as_ref()
            .unwrap_or(dict)
            .get::<Dict<'_>>(FONT_DESC)
            .unwrap_or_default();
        let name = dict.get::<Name<'_>>(BASE_FONT);
        let name = name.as_ref().map_or("", |name| name.as_str());

        if subtype.deref() == TYPE3
            || [FONT_FILE, FONT_FILE2, FONT_FILE3]
                .iter()
                .any(|key| descriptor.contains_key(*key))
            || ["Symbol", "Dingbats", "Wingdings", "Webdings"]
                .iter()
                .any(|symbols| name.contains(symbols))
        {
            return None;
        }

        let (last, len) = if composite { (0xFFFF, 2) } else { (0xFF, 1) };
        let chars: BTreeSet<char> = (0..=last)
            .filter_map(|value| lacking(font, CharCode { value, len }, composite))
            .collect();

        if chars.is_empty() {
            return None;
        }

        let ordering = descendant
            .and_then(|font| font.get::<Dict<'_>>(CIDSYSTEMINFO))
            .and_then(|info| info.get::<PdfString<'_>>(ORDERING));
        let script = match ordering.as_ref().map(|ordering| ordering.as_bytes()) {
            Some(b"Japan1") => Script::Japanese,
            Some(b"GB1") => Script::SimplifiedChinese,
            Some(b"CNS1") => Script::TraditionalChinese,
            Some(b"Korea1" | b"KR") => Script::Korean,
            _ => Script::of(&chars),
        };
        let step = chars.len().div_ceil(MAX_CHECKED_CHARS);

        Some(Self {
            composite,
            chars: chars.into_iter().step_by(step).collect(),
            script,
        })
    }

    /// The installed font for `query` that draws what is wanted: the first one that has most of
    /// the characters, or else the one that has the most.
    pub(crate) fn find(&self, query: &FontQuery) -> Option<SystemFont> {
        let style = Style::new(match query {
            FontQuery::Standard(font) => *font,
            FontQuery::Fallback(query) => query.pick_standard_font(),
        });
        let mut best = None;

        for (name, index) in candidates(self.script, style) {
            let Some(font) = open(name, index) else {
                continue;
            };
            let count = font.count(&self.chars);

            if count * 4 >= self.chars.len() * 3 {
                return Some(font);
            }
            if count > best.as_ref().map_or(0, |(count, _)| *count) {
                best = Some((count, font));
            }
        }

        best.map(|(_, font)| font)
    }
}

impl Script {
    fn of(chars: &BTreeSet<char>) -> Self {
        let any = |from: char, to: char| chars.range(from..=to).next().is_some();

        if any('\u{AC00}', '\u{D7A3}') {
            Self::Korean
        } else if any('\u{3041}', '\u{30FF}') {
            Self::Japanese
        } else if any('\u{3400}', '\u{9FFF}') {
            Self::SimplifiedChinese
        } else {
            Self::Alphabetic
        }
    }
}

/// Whether the bundled fonts draw `char`, or it draws nothing.
fn is_bundled(char: char) -> bool {
    char <= '\u{FF}'
        || char.is_whitespace()
        || char.is_control()
        || matches!(char,
            '\u{0131}' | '\u{0141}' | '\u{0142}' | '\u{0152}' | '\u{0153}' | '\u{0160}'
            | '\u{0161}' | '\u{0178}' | '\u{017D}' | '\u{017E}' | '\u{0192}' | '\u{02C6}'
            | '\u{02C7}' | '\u{02D8}'..='\u{02DD}' | '\u{2000}'..='\u{206F}' | '\u{20AC}'
            | '\u{2122}' | '\u{2212}' | '\u{FB01}' | '\u{FB02}' | '\u{FEFF}' | '\u{FFFD}'
            // Characters without a meaning of their own.
            | '\u{E000}'..='\u{F8FF}')
}

#[derive(Clone, Copy)]
struct Style {
    family: Family,
    /// Bold as 1, italic as 2.
    face: usize,
}

#[derive(Clone, Copy)]
enum Family {
    Sans,
    Serif,
    Mono,
}

impl Style {
    fn new(font: StandardFont) -> Self {
        let name = font.postscript_name();
        let family = if name.starts_with("Courier") {
            Family::Mono
        } else if name.starts_with("Times") {
            Family::Serif
        } else {
            Family::Sans
        };
        let bold = usize::from(name.contains("Bold"));
        let italic = usize::from(name.contains("Italic") || name.contains("Oblique"));

        Self {
            family,
            face: bold + 2 * italic,
        }
    }
}

/// File names in lower case, for the regular, bold, italic and bold italic face.
type Faces = [&'static str; 4];

const SANS: [Faces; 6] = [
    ["arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"],
    [
        "arial.ttf",
        "arial bold.ttf",
        "arial italic.ttf",
        "arial bold italic.ttf",
    ],
    [
        "liberationsans-regular.ttf",
        "liberationsans-bold.ttf",
        "liberationsans-italic.ttf",
        "liberationsans-bolditalic.ttf",
    ],
    [
        "notosans-regular.ttf",
        "notosans-bold.ttf",
        "notosans-italic.ttf",
        "notosans-bolditalic.ttf",
    ],
    [
        "dejavusans.ttf",
        "dejavusans-bold.ttf",
        "dejavusans-oblique.ttf",
        "dejavusans-boldoblique.ttf",
    ],
    [
        "freesans.ttf",
        "freesansbold.ttf",
        "freesansoblique.ttf",
        "freesansboldoblique.ttf",
    ],
];
const SERIF: [Faces; 6] = [
    ["times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"],
    [
        "times new roman.ttf",
        "times new roman bold.ttf",
        "times new roman italic.ttf",
        "times new roman bold italic.ttf",
    ],
    [
        "liberationserif-regular.ttf",
        "liberationserif-bold.ttf",
        "liberationserif-italic.ttf",
        "liberationserif-bolditalic.ttf",
    ],
    [
        "notoserif-regular.ttf",
        "notoserif-bold.ttf",
        "notoserif-italic.ttf",
        "notoserif-bolditalic.ttf",
    ],
    [
        "dejavuserif.ttf",
        "dejavuserif-bold.ttf",
        "dejavuserif-italic.ttf",
        "dejavuserif-bolditalic.ttf",
    ],
    [
        "freeserif.ttf",
        "freeserifbold.ttf",
        "freeserifitalic.ttf",
        "freeserifbolditalic.ttf",
    ],
];
const MONO: [Faces; 5] = [
    ["cour.ttf", "courbd.ttf", "couri.ttf", "courbi.ttf"],
    [
        "courier new.ttf",
        "courier new bold.ttf",
        "courier new italic.ttf",
        "courier new bold italic.ttf",
    ],
    [
        "liberationmono-regular.ttf",
        "liberationmono-bold.ttf",
        "liberationmono-italic.ttf",
        "liberationmono-bolditalic.ttf",
    ],
    [
        "dejavusansmono.ttf",
        "dejavusansmono-bold.ttf",
        "dejavusansmono-oblique.ttf",
        "dejavusansmono-boldoblique.ttf",
    ],
    [
        "freemono.ttf",
        "freemonobold.ttf",
        "freemonooblique.ttf",
        "freemonoboldoblique.ttf",
    ],
];

/// Regular and bold files of one script. A Noto collection holds all scripts; its index is
/// `Script::noto_index`.
const JAPANESE: [[&str; 2]; 9] = [
    ["yugothm.ttc", "yugothb.ttc"],
    ["msgothic.ttc", "msgothic.ttc"],
    // The file system of macOS returns names composed or decomposed.
    [
        "\u{30D2}\u{30E9}\u{30AE}\u{30CE}\u{89D2}\u{30B4}\u{30B7}\u{30C3}\u{30AF} w3.ttc",
        "\u{30D2}\u{30E9}\u{30AE}\u{30CE}\u{89D2}\u{30B4}\u{30B7}\u{30C3}\u{30AF} w6.ttc",
    ],
    [
        "\u{30D2}\u{30E9}\u{30AD}\u{3099}\u{30CE}\u{89D2}\u{30B3}\u{3099}\u{30B7}\u{30C3}\u{30AF} w3.ttc",
        "\u{30D2}\u{30E9}\u{30AD}\u{3099}\u{30CE}\u{89D2}\u{30B3}\u{3099}\u{30B7}\u{30C3}\u{30AF} w6.ttc",
    ],
    ["notosanscjk-regular.ttc", "notosanscjk-bold.ttc"],
    ["notosanscjkjp-regular.otf", "notosanscjkjp-bold.otf"],
    ["fonts-japanese-gothic.ttf", "fonts-japanese-gothic.ttf"],
    ["ipag.ttf", "ipag.ttf"],
    ["droidsansfallbackfull.ttf", "droidsansfallbackfull.ttf"],
];
const SIMPLIFIED_CHINESE: [[&str; 2]; 9] = [
    ["msyh.ttc", "msyhbd.ttc"],
    ["simsun.ttc", "simsun.ttc"],
    ["hiragino sans gb.ttc", "hiragino sans gb.ttc"],
    ["stheiti light.ttc", "stheiti medium.ttc"],
    ["notosanscjk-regular.ttc", "notosanscjk-bold.ttc"],
    ["notosanscjksc-regular.otf", "notosanscjksc-bold.otf"],
    ["wqy-microhei.ttc", "wqy-microhei.ttc"],
    ["wqy-zenhei.ttc", "wqy-zenhei.ttc"],
    ["droidsansfallbackfull.ttf", "droidsansfallbackfull.ttf"],
];
const TRADITIONAL_CHINESE: [[&str; 2]; 9] = [
    ["msjh.ttc", "msjhbd.ttc"],
    ["mingliu.ttc", "mingliu.ttc"],
    ["pingfang.ttc", "pingfang.ttc"],
    ["stheiti light.ttc", "stheiti medium.ttc"],
    ["notosanscjk-regular.ttc", "notosanscjk-bold.ttc"],
    ["notosanscjktc-regular.otf", "notosanscjktc-bold.otf"],
    ["wqy-microhei.ttc", "wqy-microhei.ttc"],
    ["wqy-zenhei.ttc", "wqy-zenhei.ttc"],
    ["droidsansfallbackfull.ttf", "droidsansfallbackfull.ttf"],
];
const KOREAN: [[&str; 2]; 7] = [
    ["malgun.ttf", "malgunbd.ttf"],
    ["gulim.ttc", "gulim.ttc"],
    ["applesdgothicneo.ttc", "applesdgothicneo.ttc"],
    ["notosanscjk-regular.ttc", "notosanscjk-bold.ttc"],
    ["notosanscjkkr-regular.otf", "notosanscjkkr-bold.otf"],
    ["nanumgothic.ttf", "nanumgothicbold.ttf"],
    ["droidsansfallbackfull.ttf", "droidsansfallbackfull.ttf"],
];
/// Fonts with the characters of many scripts, for what the others lack.
const WIDE: [&str; 5] = [
    "arial unicode.ttf",
    "segoeui.ttf",
    "seguisym.ttf",
    "dejavusans.ttf",
    "freesans.ttf",
];

impl Script {
    fn noto_index(self) -> u32 {
        match self {
            Self::Alphabetic | Self::Japanese => 0,
            Self::Korean => 1,
            Self::SimplifiedChinese => 2,
            Self::TraditionalChinese => 3,
        }
    }
}

/// The files to try, best first, with the index of the font in each.
fn candidates(script: Script, style: Style) -> impl Iterator<Item = (&'static str, u32)> {
    let faces: &'static [Faces] = match style.family {
        Family::Sans => &SANS,
        Family::Serif => &SERIF,
        Family::Mono => &MONO,
    };
    let ideographic: &'static [[&'static str; 2]] = match script {
        Script::Alphabetic => &[],
        Script::Japanese => &JAPANESE,
        Script::SimplifiedChinese => &SIMPLIFIED_CHINESE,
        Script::TraditionalChinese => &TRADITIONAL_CHINESE,
        Script::Korean => &KOREAN,
    };

    ideographic
        .iter()
        .map(move |faces| faces[style.face & 1])
        .chain(faces.iter().map(move |faces| faces[style.face]))
        .chain(WIDE)
        .map(move |name| {
            let index = if name.starts_with("notosanscjk-") {
                script.noto_index()
            } else {
                0
            };
            (name, index)
        })
}

/// Opens the installed font file `name`, which stays in memory while a document uses it.
fn open(name: &'static str, index: u32) -> Option<SystemFont> {
    static OPEN: Mutex<Option<FxHashMap<&'static str, Weak<Vec<u8>>>>> = Mutex::new(None);

    let path = installed().get(name)?;
    let mut open = OPEN.lock().ok()?;
    let open = open.get_or_insert_default();

    if let Some(data) = open.get(name).and_then(Weak::upgrade) {
        return Some(SystemFont { data, index });
    }

    if std::fs::metadata(path).ok()?.len() > MAX_FONT_BYTES {
        return None;
    }
    let data = Arc::new(std::fs::read(path).ok()?);
    open.insert(name, Arc::downgrade(&data));

    Some(SystemFont { data, index })
}

/// The installed font files by their names in lower case, found once.
fn installed() -> &'static FxHashMap<String, PathBuf> {
    static INSTALLED: OnceLock<FxHashMap<String, PathBuf>> = OnceLock::new();

    INSTALLED.get_or_init(|| {
        let mut files = FxHashMap::default();
        for directory in directories() {
            collect(&directory, 4, &mut files);
        }
        files
    })
}

fn collect(directory: &Path, depth: usize, files: &mut FxHashMap<String, PathBuf>) {
    for entry in std::fs::read_dir(directory).into_iter().flatten().flatten() {
        let path = entry.path();

        if files.len() >= MAX_FONT_FILES {
            return;
        }
        if path.is_dir() {
            if depth > 0 {
                collect(&path, depth - 1, files);
            }
        } else if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
            files.entry(name.to_lowercase()).or_insert(path);
        }
    }
}

/// Where the system keeps its fonts and the person's own.
fn directories() -> Vec<PathBuf> {
    let under = |variable: &str, path: &str| {
        std::env::var_os(variable).map(|root| PathBuf::from(root).join(path))
    };

    if cfg!(windows) {
        [
            under("WINDIR", "Fonts"),
            under("LOCALAPPDATA", "Microsoft/Windows/Fonts"),
        ]
        .into_iter()
        .flatten()
        .collect()
    } else if cfg!(target_os = "macos") {
        ["/System/Library/Fonts", "/Library/Fonts"]
            .into_iter()
            .map(PathBuf::from)
            .chain(under("HOME", "Library/Fonts"))
            .collect()
    } else {
        ["/usr/share/fonts", "/usr/local/share/fonts"]
            .into_iter()
            .map(PathBuf::from)
            .chain(under("HOME", ".local/share/fonts"))
            .chain(under("HOME", ".fonts"))
            .collect()
    }
}
