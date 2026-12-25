//! Text in fonts that are not in the PDF, in scripts the bundled fonts lack.
//! Windows and macOS always have the system fonts; a test skips on a Linux machine without them.

use evb_pdf_tile::{Rendered, SinglePageSlice, TileBackground};
use std::path::Path;

fn page(font: &[String], text: &str) -> Vec<u8> {
    let content = format!("BT /F 40 Tf 10 30 Td {text} Tj ET");
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R /Resources << /Font << /F 5 0 R >> >> >>".to_owned(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    objects.extend_from_slice(font);

    let mut pdf = "%PDF-1.7\n".to_owned();
    let mut offsets = Vec::new();
    for (index, object) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.push_str(&format!("{} 0 obj\n{object}\nendobj\n", index + 1));
    }
    let xref = pdf.len();
    pdf.push_str(&format!(
        "xref\n0 {}\n0000000000 65535 f \n",
        objects.len() + 1
    ));
    for offset in offsets {
        pdf.push_str(&format!("{offset:010} 00000 n \n"));
    }
    pdf.push_str(&format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
    ));
    pdf.into_bytes()
}

/// A simple font whose codes 65 to 68 have the glyph names `names`.
fn simple(base_font: &str, names: &str) -> Vec<String> {
    vec![
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /{base_font} /FirstChar 65 /LastChar 68 \
             /Widths [600 600 600 600] /FontDescriptor 6 0 R \
             /Encoding << /BaseEncoding /WinAnsiEncoding /Differences [65 {names}] >> >>"
        ),
        format!("<< /Type /FontDescriptor /FontName /{base_font} /Flags 32 >>"),
    ]
}

/// The dark pixels in each of the four 24 by 100 columns the letters stand in.
fn letters(pdf: &[u8]) -> Vec<Vec<bool>> {
    let pixels = SinglePageSlice::open(pdf.to_vec())
        .unwrap()
        .render_tile(
            200,
            100,
            TileBackground::OpaqueWhite,
            [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
        )
        .and_then(Rendered::complete)
        .unwrap();
    (0..4)
        .map(|letter| {
            (0..100)
                .flat_map(|y| (0..24).map(move |x| (y * 200 + 10 + letter * 24 + x) * 4))
                .map(|at| pixels[at] < 128)
                .collect()
        })
        .collect()
}

fn assert_drawn(name: &str, pdf: &[u8]) {
    let letters = letters(pdf);
    for (index, letter) in letters.iter().enumerate() {
        let dark = letter.iter().filter(|dark| **dark).count();
        assert!(dark > 20, "{name}: letter {index} has {dark} dark pixels");
    }
    assert_ne!(letters[0], letters[1], "{name}: two letters look the same");
}

/// Whether this machine has a font file whose name in lower case starts with one of `names`.
fn installed(names: &[&str]) -> bool {
    fn any(directory: &Path, names: &[&str]) -> bool {
        std::fs::read_dir(directory)
            .into_iter()
            .flatten()
            .flatten()
            .any(|entry| {
                let name = entry.file_name().to_string_lossy().to_lowercase();
                names.iter().any(|start| name.starts_with(start)) || any(&entry.path(), names)
            })
    }

    let installed = !cfg!(target_os = "linux") || any(Path::new("/usr/share/fonts"), names);
    if !installed {
        eprintln!("skipped: none of the system fonts {names:?} is installed");
    }
    installed
}

#[test]
fn letters_the_bundled_fonts_lack_come_from_a_system_font() {
    if !installed(&["liberation", "dejavu"]) {
        return;
    }
    for (name, base_font, names) in [
        (
            "Cyrillic",
            "Arial",
            "/afii10017/afii10018/afii10019/afii10020",
        ),
        (
            "Cyrillic by number",
            "Verdana",
            "/uni0416/uni0414/uni0428/uni042F",
        ),
        ("Greek", "TimesNewRoman,Bold", "/Omega/Sigma/Delta/Phi"),
        ("Polish", "CourierNew", "/aogonek/eogonek/sacute/Zdotaccent"),
    ] {
        assert_drawn(name, &page(&simple(base_font, names), "(ABCD)"));
    }
}

#[test]
fn chinese_without_an_embedded_font_comes_from_a_system_font() {
    if !installed(&["notosanscjk-", "wqy-", "droidsansfallbackfull"]) {
        return;
    }
    let font = [
        "<< /Type /Font /Subtype /Type0 /BaseFont /SimSun /Encoding /UniGB-UTF16-H /DescendantFonts [6 0 R] >>",
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SimSun /DW 600 /FontDescriptor 7 0 R \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> >>",
        "<< /Type /FontDescriptor /FontName /SimSun /Flags 4 >>",
    ]
    .map(str::to_owned);

    assert_drawn("Chinese", &page(&font, "<4E2D65876D4B8BD5>"));
}

#[test]
fn a_system_font_draws_only_what_the_bundled_font_lacks() {
    if !installed(&["liberation", "dejavu"]) {
        return;
    }
    // The last letter alone decides whether the font needs a system font.
    let bundled = letters(&page(&simple("Arial", "/Lslash/A/Scaron/B"), "(ABCD)"));
    let mixed = letters(&page(
        &simple("Arial", "/Lslash/A/Scaron/afii10017"),
        "(ABCD)",
    ));
    for letter in 0..3 {
        assert!(bundled[letter].contains(&true), "letter {letter}");
        assert!(
            bundled[letter] == mixed[letter],
            "letter {letter} comes from another font"
        );
    }
    assert!(mixed[3].contains(&true), "the Cyrillic letter");
}

#[test]
fn latin_text_keeps_the_bundled_font() {
    let latin = page(&simple("Arial", "/A/B/C/D"), "(ABCD)");
    let standard = page(
        &["<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 65 /LastChar 68 /Widths [600 600 600 600] /Encoding /WinAnsiEncoding >>".to_owned()],
        "(ABCD)",
    );
    let count = |pdf: &[u8]| letters(pdf).concat().iter().filter(|dark| **dark).count();
    assert!(count(&latin).abs_diff(count(&standard)) < 200);
}
