//! Text whose font the PDF does not carry takes its shapes from the host.
//!
//! `fixtures/boxes.ttf` draws every character as one box: U+65E5 at 100..900 by
//! 0..800, U+3001 at 100..300 by 0..200 and, in vertical text, at 600..800 by
//! 600..800, U+0411 at 100..500 by 0..700, `A` at 200..300 by 0..700, and the hyphen at
//! 100..300 by 300..400, the bullet at 100..300 by 200..400, and U+25AA at 100..300
//! by 100..300. It has U+30FC without a shape for vertical text, and no soft hyphen.

use evb_pdf_tile::{
    set_system_fonts, CjkCollection, SinglePageSlice, SystemFont, SystemFontMatch, SystemFontQuery,
    TileBackground,
};
use std::sync::{Arc, Mutex, Once};

const SIDE: u32 = 200;

static ASKED: Mutex<Vec<SystemFontQuery>> = Mutex::new(Vec::new());

fn lend_boxes() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let data: &'static [u8] = include_bytes!("fixtures/boxes.ttf");
        let boxes = SystemFont::new(Arc::new(data), "TestBoxes", 400.0).unwrap();
        assert!(SystemFont::new(Arc::new(data), "Other", 400.0).is_none());
        let delayed = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let arrivals = Arc::new(std::sync::atomic::AtomicU64::new(0));
        set_system_fonts(Arc::new(move |query| {
            if query.name == b"PendingTest" {
                use std::sync::atomic::Ordering::Relaxed;
                if query.character == '本' {
                    delayed.fetch_add(1, Relaxed);
                } else if delayed.load(Relaxed) == 0 {
                    ASKED.lock().unwrap().push(query.clone());
                    return SystemFontMatch {
                        glyph: None,
                        provisional: Some((delayed.clone(), 0)),
                    };
                }
            }
            if query.name == b"TileTest"
                && tile_clock().load(std::sync::atomic::Ordering::Acquire) == 0
            {
                let mut fallback = query.clone();
                fallback.character = 'Б';
                let mut glyph = boxes.resolve(&fallback).unwrap();
                glyph.uncertain = true;
                return SystemFontMatch {
                    glyph: Some(glyph),
                    provisional: Some((tile_clock(), 0)),
                };
            }
            ASKED.lock().unwrap().push(query.clone());
            if query.name == b"ProvisionalTest" {
                use std::sync::atomic::Ordering::Relaxed;
                if query.character == '本' {
                    arrivals.fetch_add(1, Relaxed);
                } else if arrivals.load(Relaxed) == 0 {
                    let mut fallback = query.clone();
                    fallback.character = 'Б';
                    let mut glyph = boxes.resolve(&fallback).unwrap();
                    glyph.uncertain = true;
                    return SystemFontMatch {
                        glyph: Some(glyph),
                        provisional: Some((arrivals.clone(), 0)),
                    };
                }
            }
            SystemFontMatch {
                glyph: boxes.resolve(query).map(|mut glyph| {
                    glyph.uncertain = query.name == b"OtherRegion";
                    glyph
                }),
                provisional: None,
            }
        }));
    });
}

/// How the font was asked for, by the name that a test gives to its font.
fn asked(name: &str) -> Vec<SystemFontQuery> {
    let asked = ASKED.lock().unwrap();
    let of_test = asked.iter().filter(|query| query.name == name.as_bytes());
    of_test.cloned().collect()
}

/// A page of 200 by 200 points with one font, and further objects from 5 on.
fn page(font: &str, others: &[&str], content: &str) -> Vec<u8> {
    let mut objects = vec![
        "<</Type/Catalog/Pages 2 0 R>>".to_owned(),
        "<</Type/Pages/Kids[3 0 R]/Count 1>>".to_owned(),
        format!(
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 {SIDE} {SIDE}]\
             /Resources<</Font<</F {font}>>>>/Contents 4 0 R>>"
        ),
        format!("<</Length {}>>stream\n{content}\nendstream", content.len()),
    ];
    objects.extend(others.iter().map(|object| (*object).to_owned()));
    let mut out = "%PDF-1.7\n".to_owned();
    let mut offsets = Vec::new();
    for (index, object) in objects.iter().enumerate() {
        offsets.push(out.len());
        out += &format!("{} 0 obj\n{object}\nendobj\n", index + 1);
    }
    let xref = out.len();
    out += &format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for offset in offsets {
        out += &format!("{offset:010} 00000 n \n");
    }
    out += &format!(
        "trailer<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF",
        objects.len() + 1
    );
    out.into_bytes()
}

fn collection_font(name: &str, encoding: &str, more: &str) -> String {
    format!(
        "<</Type/Font/Subtype/Type0/BaseFont/{name}/Encoding/{encoding}/DescendantFonts[\
         <</Type/Font/Subtype/CIDFontType2/BaseFont/{name}{more}/CIDSystemInfo\
         <</Registry(Adobe)/Ordering(Japan1)/Supplement 2>>\
         /FontDescriptor<</Type/FontDescriptor/FontName/{name}/Flags 6>>>>]>>"
    )
}

struct Drawn {
    /// The box around the dark pixels in points from the bottom left corner.
    ink: Option<[u32; 4]>,
    lacks_text: bool,
    substituted: bool,
    pixels: Vec<u8>,
}

fn draw(pdf: Vec<u8>) -> Drawn {
    lend_boxes();
    let mut page = SinglePageSlice::open(pdf).unwrap();
    let matrix = [1.0, 0.0, 0.0, -1.0, 0.0, f64::from(SIDE)];
    let pixels = page
        .render_tile(SIDE, SIDE, TileBackground::OpaqueWhite, matrix)
        .unwrap()
        .shown()
        .0;
    let mut ink: Option<[u32; 4]> = None;
    for (index, pixel) in (0..).zip(pixels.chunks_exact(4)) {
        if pixel[0] < 128 {
            let (x, y) = (index % SIDE, SIDE - 1 - index / SIDE);
            let [x0, y0, x1, y1] = ink.unwrap_or([x, y, x + 1, y + 1]);
            ink = Some([x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1)]);
        }
    }
    Drawn {
        ink,
        lacks_text: page.lacks_text(),
        substituted: page.uses_system_fonts(),
        pixels,
    }
}

#[test]
fn a_provisional_form_refreshes_only_after_a_font_arrives() {
    let font = collection_font("ProvisionalTest", "90ms-RKSJ-H", "");
    // Two narrow fallbacks, then 本 signals arrival. The final two 日 use the wide face.
    let drawn = draw(page(
        &font,
        &[],
        "BT /F 30 Tf 10 60 Td <93FA93FA967B93FA93FA> Tj ET",
    ));
    assert_eq!(drawn.ink.unwrap()[2], 157);
    let requests: String = asked("ProvisionalTest")
        .iter()
        .map(|q| q.character)
        .collect();
    assert_eq!(requests, "日本日");
}

#[test]
fn a_temporary_miss_retries_only_when_a_font_arrives() {
    let font = collection_font("PendingTest", "90ms-RKSJ-H", "");
    let content = format!(
        "BT /F 20 Tf 10 60 Td <{}> Tj 1 0 0 1 10 60 Tm <967B93FA> Tj ET",
        "93FA".repeat(20_000)
    );
    let drawn = draw(page(&font, &[], &content));
    assert_eq!(asked("PendingTest").len(), 3);
    assert_eq!(drawn.ink.unwrap()[2], 48);
}

fn tile_clock() -> Arc<std::sync::atomic::AtomicU64> {
    static CLOCK: std::sync::OnceLock<Arc<std::sync::atomic::AtomicU64>> =
        std::sync::OnceLock::new();
    CLOCK.get_or_init(Default::default).clone()
}

#[test]
fn adjacent_tiles_refresh_only_the_provisional_form() {
    lend_boxes();
    let font = collection_font("TileTest", "90ms-RKSJ-H", "");
    let mut page =
        SinglePageSlice::open(page(&font, &[], "BT /F 30 Tf 10 60 Td <93FA> Tj ET")).unwrap();
    let tile = |page: &mut SinglePageSlice, x: i32| {
        page.render_view_tile(
            100,
            200,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., -f64::from(x), 200.],
            evb_pdf_tile::ViewRect {
                x: -x,
                y: 0,
                width: 200,
                height: 200,
            },
        )
        .unwrap()
        .shown()
        .0
    };
    let first = tile(&mut page, 0);
    assert_eq!(page.provisional_generation(), Some(0));
    let other = tile(&mut page, 100);
    assert_eq!(page.provisional_generation(), None);
    tile_clock().store(1, std::sync::atomic::Ordering::Release);
    assert!(first != tile(&mut page, 0));
    assert!(other == tile(&mut page, 100));
}

#[test]
fn a_collection_font_takes_the_shape_and_keeps_the_place() {
    let font = collection_font("PlaceTest", "90ms-RKSJ-H", "");
    // The first character has no shape. The second stays one em further on.
    let drawn = draw(page(&font, &[], "BT /F 50 Tf 20 60 Td <967B93FA> Tj ET"));
    assert_eq!(drawn.ink, Some([75, 60, 115, 100]));
    assert!(drawn.lacks_text);

    let asked = asked("PlaceTest");
    assert_eq!(
        asked.iter().map(|q| q.character).collect::<Vec<_>>(),
        ['本', '日']
    );
    assert_eq!(asked[1].collection, Some(CjkCollection::Japanese));
    assert!(asked[1].serif && !asked[1].bold);
}

#[test]
fn a_wide_shape_is_squeezed_and_a_narrow_one_is_not_widened() {
    let content = "BT /F 50 Tf 20 60 Td <93FA> Tj ET";
    let half = collection_font("NarrowTest", "90ms-RKSJ-H", "/DW 500");
    assert_eq!(draw(page(&half, &[], content)).ink, Some([22, 60, 43, 100]));
    let double = collection_font("WideTest", "90ms-RKSJ-H", "/DW 2000");
    let drawn = draw(page(&double, &[], content));
    assert_eq!(drawn.ink, Some([25, 60, 65, 100]));
    assert!(drawn.substituted);
    let other = collection_font("OtherRegion", "90ms-RKSJ-H", "/DW 2000");
    let fallback = draw(page(&other, &[], content));
    assert_eq!(fallback.ink, drawn.ink);
    assert!(fallback.lacks_text);
    assert!(!drawn.lacks_text);
}

#[test]
fn vertical_text_takes_vertical_shapes_or_none() {
    let font = collection_font("VerticalTest", "90ms-RKSJ-V", "");
    // The origin is at half the width and 880 units up.
    let drawn = draw(page(&font, &[], "BT /F 50 Tf 100 100 Td <8141> Tj ET"));
    assert_eq!(drawn.ink, Some([105, 86, 115, 96]));
    assert!(!drawn.lacks_text);

    let drawn = draw(page(&font, &[], "BT /F 50 Tf 100 100 Td <815B> Tj ET"));
    assert_eq!(drawn.ink, None);
    assert!(drawn.lacks_text);
}

#[test]
fn a_simple_font_asks_only_for_what_the_built_in_font_lacks() {
    let font = "<</Type/Font/Subtype/TrueType/BaseFont/SimpleTest-Bold\
                /Encoding<</Differences[66/afii10018]>>\
                /FirstChar 65/LastChar 66/Widths[700 600]>>";
    let drawn = draw(page(font, &[], "BT /F 50 Tf 20 60 Td (B) Tj ET"));
    assert_eq!(drawn.ink, Some([25, 60, 45, 95]));
    let drawn = draw(page(font, &[], "BT /F 50 Tf 20 60 Td (A) Tj ET"));
    assert!(drawn.ink.is_some() && !drawn.lacks_text);

    let asked = asked("SimpleTest-Bold");
    assert_eq!(asked.len(), 1);
    assert!(asked[0].character == 'Б' && asked[0].bold);
}

#[test]
fn one_missing_letter_leaves_the_others_to_the_built_in_font() {
    let font = |name: &str, last: &str| {
        format!(
            "<</Type/Font/Subtype/TrueType/BaseFont/{name}\
             /Encoding<</Differences[65/Lslash/A/Scaron/{last}]>>\
             /FirstChar 65/LastChar 68/Widths[600 600 600 600]>>"
        )
    };
    for code in ["A", "B", "C"] {
        let content = format!("BT /F 50 Tf 20 60 Td ({code}) Tj ET");
        let plain = draw(page(&font("PlainTest", "B"), &[], &content));
        let mixed = draw(page(&font("MixedTest", "uni0411"), &[], &content));
        assert!(plain.ink.is_some() && plain.ink == mixed.ink, "{code}");
    }
    assert!(asked("MixedTest").is_empty());
}

#[test]
fn glyph_names_tell_the_character() {
    let font = "<</Type/Font/Subtype/TrueType/BaseFont/NamesTest\
                /Encoding<</Differences[65/Lslash/aogonek/Omega/uni042F/Delta/Scaron]>>\
                /FirstChar 65/LastChar 70/Widths[600 600 600 600 600 600]>>";
    assert!(draw(page(font, &[], "BT /F 20 Tf 20 60 Td (ABCDEF) Tj ET")).lacks_text);
    let asked: String = asked("NamesTest").iter().map(|q| q.character).collect();
    assert_eq!(asked, "ąΩЯΔ");
    assert!(!draw(page(font, &[], "BT /F 20 Tf 20 60 Td (AF) Tj ET")).lacks_text);
}

#[test]
fn a_code_without_a_glyph_is_no_lost_text() {
    let lacks = |font: &str, code: &str| {
        let content = format!("BT /F 20 Tf 20 60 Td <{code}> Tj ET");
        draw(page(font, &[], &content)).lacks_text
    };
    // Producers name the codes that they do not use, often the space too.
    let unused = "<</Type/Font/Subtype/Type1/BaseFont/Helvetica\
                  /Encoding<</Differences[32/.notdef 128/.notdef/uni042F]>>>>";
    assert!(!lacks(unused, "412041") && !lacks(unused, "80"));
    assert!(lacks(unused, "81"));
    let undefined =
        "<</Type/Font/Subtype/Type1/BaseFont/UndefinedTest/Encoding<</Differences[65/.notdef]>>>>";
    let content = "BT /F 50 Tf 20 60 Td (A) Tj ET";
    let plain = draw(page(undefined, &[], content));
    let mapped = undefined.replace("/Encoding", "/ToUnicode 5 0 R/Encoding");
    let map = "begincmap 1 begincodespacerange <00> <FF> endcodespacerange 1 beginbfchar <41> <0411> endbfchar endcmap";
    let map = format!("<</Length {}>>stream\n{map}\nendstream", map.len());
    let drawn = draw(page(&mapped, &[&map], content));
    assert_eq!(plain.ink, drawn.ink);
    assert!(!drawn.lacks_text && asked("UndefinedTest").is_empty());
    assert!(!lacks("<</Type/Font/Subtype/Type1/BaseFont/Symbol>>", "80"));
    // The codes of a TrueType Symbol are not all known.
    let symbol = "<</Type/Font/Subtype/TrueType/BaseFont/Symbol>>";
    assert!(lacks(symbol, "81"));
    // This font has a name like Symbol, but it has letters.
    assert!(lacks(
        "<</Type/Font/Subtype/Type1/BaseFont/ItcSymbol-Book>>",
        "80"
    ));
}

const BULLET: Option<[u32; 4]> = Some([25, 70, 35, 80]);
const SQUARE: Option<[u32; 4]> = Some([25, 65, 35, 75]);

/// Draws one code of a TrueType font with 600 units for each code.
fn code(name: &str, more: &str, code: u32) -> Drawn {
    let widths = "600 ".repeat(256);
    let font = format!(
        "<</Type/Font/Subtype/TrueType/BaseFont/{name}/FirstChar 0/LastChar 255\
         /Widths[{widths}]{more}>>"
    );
    let content = format!("BT /F 50 Tf 20 60 Td <{code:02X}> Tj ET");
    draw(page(&font, &[], &content))
}

#[test]
fn a_free_code_of_windows_text_is_a_bullet() {
    let windows = "/Encoding/WinAnsiEncoding";
    for free in [0x7F, 0x81, 0x8D, 0x8F, 0x90, 0x9D] {
        let drawn = code("Symbol", windows, free);
        assert_eq!(drawn.ink, BULLET, "{free:x}");
        assert!(!drawn.lacks_text);
    }
    let based = "/Encoding<</BaseEncoding/WinAnsiEncoding/Differences[127/.notdef/odd]>>";
    let unused = code("Symbol", based, 0x7F);
    assert!(unused.ink.is_none() && !unused.lacks_text);
    assert_eq!(code("Symbol", based, 0x81).ink, BULLET);
    // Without that encoding, or in a font with its own, nobody knows the sign.
    let symbolic = "/Encoding/WinAnsiEncoding\
                    /FontDescriptor<</Type/FontDescriptor/FontName/Symbol/Flags 4>>";
    for more in ["", "/Encoding/MacRomanEncoding", symbolic] {
        let drawn = code("Symbol", more, 0x7F);
        assert!(drawn.ink.is_none() && drawn.lacks_text, "{more}");
    }
}

#[test]
fn a_font_of_signs_never_shows_the_letters_of_its_codes() {
    let windows = "/Encoding/WinAnsiEncoding";
    for name in ["Wingdings", "Wingdings-Regular", "ABCDEF+Wingdings,Bold"] {
        for more in ["", windows, "/Encoding/MacRomanEncoding"] {
            let drawn = code(name, more, 0xA7);
            assert_eq!(drawn.ink, SQUARE, "{name} {more}");
            assert!(!drawn.lacks_text);
        }
    }
    let blank = code("Wingdings", "", 0x20);
    assert!(blank.ink.is_none() && !blank.lacks_text);
    for (name, more, unknown) in [
        // No installed font has the sign.
        ("Wingdings", "", 0x6C),
        // Published tables differ.
        ("Wingdings", "", 0x77),
        ("Wingdings", "/Encoding/MacRomanEncoding", 0xCA),
        ("Wingdings", "/Encoding<</Differences[167/section]>>", 0xA7),
        ("Wingdings2", "", 0xA7),
        ("Webdings", windows, 0x61),
    ] {
        let drawn = code(name, more, unknown);
        assert!(
            drawn.ink.is_none() && drawn.lacks_text,
            "{name} {unknown:x}"
        );
    }
}

#[test]
fn the_table_of_signs_has_each_sign_at_its_code() {
    for (sign, character) in [
        (0x21, '\u{1F589}'),
        (0x4A, '☺'),
        (0x6C, '⚫'),
        (0x6E, '◼'),
        (0x76, '❖'),
        (0x9F, '•'),
        (0xAB, '★'),
        (0xD8, '\u{2B9A}'),
        (0xE0, '\u{1F86A}'),
        (0xFC, '✓'),
        (0xFE, '\u{1F5F9}'),
    ] {
        let name = format!("TableTest+Wingdings,{sign:x}");
        code(&name, "", sign);
        let asked = asked(&name);
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0].character, character, "{sign:x}");
    }
}

#[test]
fn hidden_text_asks_for_nothing() {
    let font = collection_font("HiddenTest", "90ms-RKSJ-H", "");
    let drawn = draw(page(&font, &[], "BT 3 Tr /F 50 Tf 20 60 Td <967B> Tj ET"));
    assert!(drawn.ink.is_none() && !drawn.lacks_text);
    assert!(asked("HiddenTest").is_empty());
}

fn identity_font(name: &str, to_unicode: &str) -> (String, String) {
    let font = format!(
        "<</Type/Font/Subtype/Type0/BaseFont/{name}/Encoding/Identity-H/ToUnicode 5 0 R\
         /DescendantFonts[<</Type/Font/Subtype/CIDFontType2/BaseFont/{name}/CIDSystemInfo\
         <</Registry(Adobe)/Ordering(Identity)/Supplement 0>>>>]>>"
    );
    let map = format!(
        "begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange \
         1 beginbfchar <0024> <{to_unicode}> endbfchar endcmap"
    );
    let map = format!("<</Length {}>>stream\n{map}\nendstream", map.len());
    (font, map)
}

#[test]
fn a_glyph_number_is_never_taken_for_a_character() {
    let show = |to_unicode, code| {
        let (font, map) = identity_font("NumberTest", to_unicode);
        let content = format!("BT /F 50 Tf 20 60 Td <{code}> Tj ET");
        draw(page(&font, &[&map], &content))
    };
    // Glyph 36 of the built-in font is a letter, but no Б.
    assert_eq!(show("0411", "0024").ink, Some([25, 60, 45, 95]));
    let (font, _) = identity_font("NumberTest", "");
    let original_pixels = draw(page(
        &font.replace("/ToUnicode 5 0 R", ""),
        &[],
        "BT /F 50 Tf 20 60 Td <0024> Tj ET",
    ))
    .pixels;
    // Not a known character, one without a font, two characters, Arabic, private.
    for (to_unicode, code) in [
        ("0041", "0025"),
        ("042F", "0024"),
        ("00410042", "0024"),
        ("0628", "0024"),
        ("E001", "0024"),
        ("0000", "0024"),
        ("0015", "0024"),
        ("FFFD", "0024"),
        ("0411FE00", "0024"),
    ] {
        let drawn = show(to_unicode, code);
        // With no usable replacement, preserve the exact ink bounds measured
        // without a host. The raw glyph number is never a Unicode lookup.
        let original = match code {
            "0025" => [22, 59, 56, 106],
            _ => [22, 59, 68, 97],
        };
        assert_eq!(drawn.ink, Some(original), "{to_unicode}");
        assert!(drawn.lacks_text, "{to_unicode}");
        if code == "0024" {
            assert!(drawn.pixels == original_pixels, "{to_unicode}");
        }
    }
    // The hyphen of a printer driver, which names it a soft hyphen.
    let hyphen = show("00AD", "0024");
    assert_eq!(hyphen.ink, Some([25, 75, 35, 80]));
    assert!(!hyphen.lacks_text);
    for value in ["0020", "00A0", "2003", "3000"] {
        let space = show(value, "0024");
        assert!(space.ink.is_none() && !space.lacks_text, "{value}");
    }
}

#[test]
fn the_built_in_font_has_the_latin_text_it_is_trusted_with() {
    let latin = ('!'..='~')
        .chain('\u{A1}'..='\u{FF}')
        .chain("ŒœŠšŸŽžƒˆ–—‘’‚“”„†‡•…‰‹›€™".chars())
        .filter(|character| !"$\u{AD}\u{B7}".contains(*character));
    let mut lost = Vec::new();
    for character in latin {
        for name in ["LatinTest", "LatinTest-Serif", "LatinTest-Mono"] {
            let (font, map) = identity_font(name, &format!("{:04X}", u32::from(character)));
            // No glyph of the built-in font has this number.
            let map = map.replace("<0024>", "<F000>");
            let drawn = draw(page(&font, &[&map], "BT /F 99 Tf 20 60 Td <F000> Tj ET"));
            if drawn.ink.is_none() || drawn.lacks_text {
                lost.push((name, character));
            }
        }
    }
    assert_eq!(lost, []);
    assert!(asked("LatinTest").is_empty());
}

#[test]
fn an_unmapped_identity_code_keeps_its_existing_outline() {
    let (font, _) = identity_font("UnmappedTest", "");
    let font = font.replace("/ToUnicode 5 0 R", "");
    let drawn = draw(page(&font, &[], "BT /F 50 Tf 20 60 Td <0024> Tj ET"));
    assert_eq!(drawn.ink, Some([22, 59, 68, 97]));
    assert!(drawn.lacks_text);
    let absent = draw(page(&font, &[], "BT /F 50 Tf 20 60 Td <F000> Tj ET"));
    assert!(absent.ink.is_none() && absent.lacks_text);
    assert!(asked("UnmappedTest").is_empty());
}

#[test]
fn a_collection_keeps_its_readable_latin_letters() {
    let font = collection_font("LatinCollection", "90ms-RKSJ-H", "");
    let drawn = draw(page(&font, &[], "BT /F 50 Tf 20 60 Td <41> Tj ET"));
    assert_eq!(drawn.ink, Some([21, 60, 55, 94]));
    assert!(!drawn.lacks_text);
    assert!(asked("LatinCollection").is_empty());
}

#[test]
fn a_combining_mark_keeps_its_placement_without_a_font_lookup() {
    let (font, map) = identity_font("MarkTest", "0301");
    let drawn = draw(page(&font, &[&map], "BT /F 50 Tf 20 60 Td <0024> Tj ET"));
    assert_eq!(drawn.ink, Some([22, 59, 68, 97]));
    assert!(drawn.lacks_text);
    assert!(asked("MarkTest").is_empty());
}

#[test]
fn explicit_math_characters_keep_their_code_points() {
    for value in ["2206", "2126"] {
        let (font, map) = identity_font("MathTest", value);
        draw(page(&font, &[&map], "BT /F 50 Tf 20 60 Td <0024> Tj ET"));
    }
    assert_eq!(
        asked("MathTest")
            .iter()
            .map(|q| q.character)
            .collect::<String>(),
        "∆Ω"
    );
}

#[test]
fn contradictory_unicode_does_not_certify_or_erase_a_painted_character() {
    let font = collection_font("ConflictTest", "90ms-RKSJ-H", "")
        .replace("/Encoding", "/ToUnicode 5 0 R/Encoding");
    for value in ["0020", "0411"] {
        let (_, map) = identity_font("", value);
        let map = map.replace("<0024>", "<93FA>");
        let drawn = draw(page(&font, &[&map], "BT /F 50 Tf 20 60 Td <93FA> Tj ET"));
        assert!(drawn.lacks_text && drawn.ink.is_some(), "{value}");
    }
    assert_eq!(
        asked("ConflictTest")
            .iter()
            .map(|q| q.character)
            .collect::<String>(),
        "日日"
    );
}

#[test]
fn matching_and_unknown_glyph_names_do_not_contradict_unicode() {
    for (font_name, name, value, expected) in [
        ("MappedHan", "uni4E00", "4E00", Some('一')),
        ("MappedAccent", "eacute", "00E9", None),
        ("UnknownName", "notInAdobeList", "0411", Some('Б')),
        ("ConflictName", "uni4E00", "0411", None),
    ] {
        let font = format!("<</Type/Font/Subtype/Type1/BaseFont/{font_name}/ToUnicode 5 0 R/Encoding<</Differences[65/{name}]>>/FirstChar 65/LastChar 65/Widths[700]>>");
        let map = format!("begincmap 1 begincodespacerange <00> <FF> endcodespacerange 1 beginbfchar <41> <{value}> endbfchar endcmap");
        let map = format!("<</Length {}>>stream\n{map}\nendstream", map.len());
        let drawn = draw(page(&font, &[&map], "BT /F 50 Tf 20 60 Td (A) Tj ET"));
        assert_eq!(
            asked(font_name).first().map(|q| q.character),
            expected,
            "{name}"
        );
        assert_eq!(
            drawn.lacks_text,
            matches!(font_name, "ConflictName" | "MappedHan"),
            "{name}"
        );
    }
}
