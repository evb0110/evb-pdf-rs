use evb_pdf_tile::{SinglePageSlice, TileBackground};

/// A page of 100 by 100 points that draws the form `/Fm`. The page names a
/// black picture `/Im`, a gray `/Cs`, a pattern `/Pt` and a state `/Gs`.
fn page_with_form(form_resources: &str, form_content: &str) -> Vec<u8> {
    let stream = |dictionary: &str, data: &str| {
        format!(
            "<< {dictionary} /Length {} >>\nstream\n{data}\nendstream",
            data.len()
        )
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Resources 5 0 R >>"
            .to_owned(),
        stream("", "/Fm Do"),
        "<< /XObject << /Fm 6 0 R /Im 7 0 R >> /ColorSpace << /Cs [/Indexed /DeviceGray 0 <00>] >> \
         /Pattern << /Pt 8 0 R >> /ExtGState << /Gs << /ca 0 >> >> >>"
            .to_owned(),
        stream(
            &format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] {form_resources}"),
            form_content,
        ),
        stream(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
             /ColorSpace /DeviceGray /Filter /ASCIIHexDecode",
            "00>",
        ),
        stream(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] \
             /XStep 10 /YStep 10 /Resources << >>",
            "0 g 0 0 10 10 re f",
        ),
    ];
    let mut pdf = String::from("%PDF-1.7\n");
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

fn dark_pixels(pdf: &[u8]) -> usize {
    let pixels = SinglePageSlice::open(pdf.to_vec())
        .unwrap()
        .render_tile(
            100,
            100,
            TileBackground::OpaqueWhite,
            [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
        )
        .unwrap();
    pixels.chunks_exact(4).filter(|pixel| pixel[0] < 64).count()
}

const PICTURE: &str = "q 50 0 0 50 10 10 cm /Im Do Q";

#[test]
fn a_form_draws_what_only_the_page_names() {
    for (resources, content, dark) in [
        ("", PICTURE, 2_500),
        ("/Resources << >>", PICTURE, 2_500),
        (
            "/Resources << /XObject << /Other 7 0 R >> >>",
            PICTURE,
            2_500,
        ),
        ("/Resources << >>", "/Cs cs 0 sc 10 10 50 50 re f", 2_500),
        (
            "/Resources << >>",
            "/Pattern cs /Pt scn 10 10 50 50 re f",
            2_500,
        ),
        ("/Resources << >>", "/Gs gs 10 10 50 50 re f", 0),
    ] {
        assert_eq!(
            dark_pixels(&page_with_form(resources, content)),
            dark,
            "{resources} {content}"
        );
    }
}

#[test]
fn a_form_prefers_its_own_names() {
    let own = "/Resources << /ColorSpace << /Cs [/Indexed /DeviceGray 0 <FF>] >> >>";
    let pdf = page_with_form(own, "/Cs cs 0 sc 10 10 50 50 re f");
    assert_eq!(dark_pixels(&pdf), 0);
}
