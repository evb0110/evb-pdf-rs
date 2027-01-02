use std::path::PathBuf;

use evb_pdf_tile::{
    CodecData, ImageBudget, Rendered, SinglePageSlice, TileBackground, TileOptions, TileSession,
    ViewRect, MAX_PDF_BYTES, OP_CLOSE, OP_OPEN, OP_RENDER, REQUEST_MAGIC, REQUEST_VERSION,
};
use evb_pdf_wasm_support::{NativeError, NativeErrorCode};

fn repo_root() -> PathBuf {
    let mut dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    loop {
        if dir.join("tests/fixtures/pdf-raster/crop.pdf").is_file() {
            return dir;
        }
        if !dir.pop() {
            panic!(
                "unable to locate repository root from {}",
                env!("CARGO_MANIFEST_DIR")
            );
        }
    }
}

fn read_fixture(rel_path: &str) -> Vec<u8> {
    let path = repo_root().join(rel_path);
    std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn encode_open(pdf: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + pdf.len());
    out.extend_from_slice(REQUEST_MAGIC);
    out.extend_from_slice(&REQUEST_VERSION.to_le_bytes());
    out.extend_from_slice(&OP_OPEN.to_le_bytes());
    out.extend_from_slice(pdf);
    out
}

fn encode_render(width: u32, height: u32, bg: u32, matrix: [f64; 6]) -> Vec<u8> {
    let mut out = Vec::with_capacity(72);
    out.extend_from_slice(REQUEST_MAGIC);
    out.extend_from_slice(&REQUEST_VERSION.to_le_bytes());
    out.extend_from_slice(&OP_RENDER.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&bg.to_le_bytes());
    for v in matrix {
        out.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(out.len(), 72);
    out
}

fn encode_close() -> Vec<u8> {
    let mut out = Vec::with_capacity(12);
    out.extend_from_slice(REQUEST_MAGIC);
    out.extend_from_slice(&REQUEST_VERSION.to_le_bytes());
    out.extend_from_slice(&OP_CLOSE.to_le_bytes());
    out
}

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn count_visible(rgba: &[u8]) -> usize {
    rgba.chunks_exact(4).filter(|p| p[3] != 0).count()
}

/// Minimal deterministic PDF builder for synthetic single-page test slices.
struct MiniPdfBuilder {
    objects: Vec<Vec<u8>>,
}

impl MiniPdfBuilder {
    fn new() -> Self {
        Self {
            objects: Vec::new(),
        }
    }

    fn add_obj(&mut self, body: impl AsRef<[u8]>) -> usize {
        self.objects.push(body.as_ref().to_vec());
        self.objects.len()
    }

    fn finish(self, catalog_id: usize) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n");
        let mut offsets = Vec::with_capacity(self.objects.len() + 1);
        offsets.push(0usize);
        for (idx, body) in self.objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n", idx + 1).as_bytes());
            out.extend_from_slice(body);
            if !body.ends_with(b"\n") {
                out.push(b'\n');
            }
            out.extend_from_slice(b"endobj\n");
        }
        let xref_offset = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
        out.extend_from_slice(b"0000000000 65535 f \n");
        for off in &offsets[1..] {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root {catalog_id} 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
                offsets.len()
            )
            .as_bytes(),
        );
        out
    }
}

fn stream_obj(dict_extra: &str, data: &[u8]) -> Vec<u8> {
    let mut obj = format!("<< {dict_extra} /Length {} >>\nstream\n", data.len()).into_bytes();
    obj.extend_from_slice(data);
    obj.extend_from_slice(b"\nendstream");
    obj
}

/// 200x100 PDF with 4 solid quadrants in PDF user space (Y-up):
/// Bottom-left [0..100, 0..50] Red, Bottom-right [100..200, 0..50] Green,
/// Top-left [0..100, 50..100] Blue, Top-right [100..200, 50..100] Yellow.
fn build_four_quadrant_pdf(
    media_box: &str,
    crop_box: Option<&str>,
    rotate: Option<i32>,
) -> Vec<u8> {
    let content = b"1 0 0 rg 0 0 100 50 re f \
                    0 1 0 rg 100 0 100 50 re f \
                    0 0 1 rg 0 50 100 50 re f \
                    1 1 0 rg 100 50 100 50 re f";
    let mut b = MiniPdfBuilder::new();
    let content_id = b.add_obj(stream_obj("", content));
    let mut page_dict = format!(
        "<< /Type /Page /Parent 3 0 R /MediaBox {media_box} /Resources << >> /Contents {content_id} 0 R"
    );
    if let Some(cb) = crop_box {
        page_dict.push_str(&format!(" /CropBox {cb}"));
    }
    if let Some(rot) = rotate {
        page_dict.push_str(&format!(" /Rotate {rot}"));
    }
    page_dict.push_str(" >>");
    let page_id = b.add_obj(page_dict);
    let pages_id = b.add_obj(format!("<< /Type /Pages /Kids [{page_id} 0 R] /Count 1 >>"));
    assert_eq!(pages_id, 3);
    let catalog_id = b.add_obj(format!("<< /Type /Catalog /Pages {pages_id} 0 R >>"));
    b.finish(catalog_id)
}

fn build_semi_transparent_pdf() -> Vec<u8> {
    let content = b"/GS1 gs 1 0 0 rg 20 20 60 60 re f";
    let mut b = MiniPdfBuilder::new();
    let content_id = b.add_obj(stream_obj("", content));
    let page_id = b.add_obj(format!(
        "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] \
         /Resources << /ExtGState << /GS1 << /Type /ExtGState /ca 0.5 /CA 0.5 >> >> >> \
         /Contents {content_id} 0 R >>"
    ));
    let pages_id = b.add_obj(format!("<< /Type /Pages /Kids [{page_id} 0 R] /Count 1 >>"));
    let catalog_id = b.add_obj(format!("<< /Type /Catalog /Pages {pages_id} 0 R >>"));
    b.finish(catalog_id)
}

fn build_page_with_annotation_pdf() -> Vec<u8> {
    let page_content = b"0 0 1 rg 0 0 40 100 re f";
    let ap_content = b"1 0 0 rg 0 0 35 60 re f";
    let mut b = MiniPdfBuilder::new();
    let content_id = b.add_obj(stream_obj("", page_content));
    let ap_id = b.add_obj(stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 35 60]",
        ap_content,
    ));
    let annot_id = b.add_obj(format!(
        "<< /Type /Annot /Subtype /Square /Rect [60 20 95 80] /F 4 /AP << /N {ap_id} 0 R >> >>"
    ));
    let page_id = b.add_obj(format!(
        "<< /Type /Page /Parent 5 0 R /MediaBox [0 0 100 100] \
         /Resources << >> /Contents {content_id} 0 R /Annots [{annot_id} 0 R] >>"
    ));
    let pages_id = b.add_obj(format!("<< /Type /Pages /Kids [{page_id} 0 R] /Count 1 >>"));
    let catalog_id = b.add_obj(format!("<< /Type /Catalog /Pages {pages_id} 0 R >>"));
    b.finish(catalog_id)
}

/// Build a valid raw DEFLATE stream that expands to `target_zeros` zero bytes using fixed Huffman
/// code (zero literal + length-258 distance-1 repeats), tiny in memory!
fn build_deflate_zero_bomb(target_zeros: usize) -> Vec<u8> {
    struct BitWriter {
        bytes: Vec<u8>,
        acc: u32,
        bits: u32,
    }
    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                acc: 0,
                bits: 0,
            }
        }
        fn write_lsb(&mut self, val: u32, count: u32) {
            self.acc |= val << self.bits;
            self.bits += count;
            while self.bits >= 8 {
                self.bytes.push((self.acc & 0xff) as u8);
                self.acc >>= 8;
                self.bits -= 8;
            }
        }
        fn write_msb(&mut self, val: u32, count: u32) {
            for shift in (0..count).rev() {
                self.write_lsb((val >> shift) & 1, 1);
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.bytes.push((self.acc & 0xff) as u8);
            }
            self.bytes
        }
    }

    let mut w = BitWriter::new();
    // Final block (1), fixed Huffman (01 in LSB order = 1).
    w.write_lsb(1, 1);
    w.write_lsb(1, 2);
    // Literal 0 -> fixed Huffman 8-bit code 0b0011_0000 (0x30) MSB-first.
    w.write_msb(0x30, 8);
    let repeats = target_zeros.saturating_sub(1) / 258;
    for _ in 0..repeats {
        // Symbol 285 (length 258) -> fixed Huffman 8-bit code 0b1100_0101 (0xC5) MSB-first.
        w.write_msb(0xC5, 8);
        // Distance code 0 (distance 1) -> 5-bit code 0b00000.
        w.write_msb(0, 5);
    }
    for _ in 0..target_zeros.saturating_sub(1) % 258 {
        w.write_msb(0x30, 8);
    }
    // End of block symbol 256 -> 7-bit code 0b0000000.
    w.write_msb(0, 7);
    w.finish()
}

/// Build an LZW stream (EarlyChange=1) that repeats 'A' (`0x41`) to > `target_bytes` using
/// growing run-length dictionary codes in only a few kilobytes.
fn build_lzw_bomb(target_bytes: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    let mut push = |code: u32, width: u32| {
        acc = (acc << width) | code;
        bits += width;
        while bits >= 8 {
            bits -= 8;
            bytes.push(((acc >> bits) & 0xff) as u8);
        }
    };

    let mut total = 0usize;
    while total < target_bytes {
        push(256, 9); // CLEAR
        let mut next_code: u32 = 258;
        push(b'A' as u32, 9);
        total += 1;
        let mut cur_len = 1usize;
        // Emit KwKwK sequence: each code = next_code doubles/grows output by cur_len+1.
        while next_code < 4095 && total < target_bytes {
            let width = if next_code + 1 < 512 {
                9
            } else if next_code + 1 < 1024 {
                10
            } else if next_code + 1 < 2048 {
                11
            } else {
                12
            };
            push(next_code, width);
            cur_len += 1;
            total += cur_len;
            next_code += 1;
        }
    }
    push(257, 12); // EOD
    if bits > 0 {
        bytes.push(((acc << (8 - bits)) & 0xff) as u8);
    }
    bytes
}

#[test]
fn baseline_jpeg_with_separate_component_scans_preserves_color_through_the_last_row() {
    // A 43x49 image, red through row 30 then blue. cjpeg -quality 90 -sample 2x2
    // -optimize -scans with "0; 1; 2;" writes three sequential scans like DjVu
    // print. jpegtran -optimize interleaves the same coefficients for comparison.
    fn render(jpeg: &[u8]) -> Vec<u8> {
        let mut pdf = MiniPdfBuilder::new();
        pdf.add_obj(stream_obj(
            "/Type /XObject /Subtype /Image /Width 43 /Height 49 /BitsPerComponent 8 \
             /ColorSpace /DeviceRGB /Filter /DCTDecode",
            jpeg,
        ));
        pdf.add_obj(stream_obj("", b"q 43 0 0 49 0 0 cm /Img Do Q"));
        pdf.add_obj(
            "<< /Type /Page /Parent 4 0 R /MediaBox [0 0 43 49] /Contents 2 0 R \
             /Resources << /XObject << /Img 1 0 R >> >> >>",
        );
        pdf.add_obj("<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        let catalog = pdf.add_obj("<< /Type /Catalog /Pages 4 0 R >>");
        let mut session = TileSession::new();
        session
            .handle_request(&encode_open(&pdf.finish(catalog)))
            .unwrap();
        session
            .handle_request(&encode_render(43, 49, 1, [1.0, 0.0, 0.0, -1.0, 0.0, 49.0]))
            .unwrap()
    }

    let reference = render(include_bytes!("fixtures/red-blue-interleaved.jpg"));

    for y in [1, 20, 38, 48] {
        let rgb = pixel_at(&reference, 43, 21, y);
        let [r, g, b, a] = rgb;
        assert!(
            a == 255
                && g < 80
                && if y < 31 {
                    r > 190 && b < 70
                } else {
                    b > 190 && r < 70
                },
            "row {y}: {rgb:?}"
        );
    }
    // -restart 2B inserts restart markers. The mixed case additionally
    // uses "0,1; 2;" to put two components together in the first scan.
    for (layout, jpeg) in [
        (
            "planar",
            include_bytes!("fixtures/red-blue-planar.jpg").as_slice(),
        ),
        (
            "restart",
            include_bytes!("fixtures/red-blue-restart.jpg").as_slice(),
        ),
        (
            "mixed",
            include_bytes!("fixtures/red-blue-mixed.jpg").as_slice(),
        ),
    ] {
        let actual = render(jpeg);
        assert_eq!(actual.len(), reference.len());
        let first_diff = actual.iter().zip(&reference).position(|(a, b)| a != b);
        assert_eq!(first_diff, None, "{layout}: first differing RGBA byte");
    }
}

#[test]
fn transforms_crop_rotation_shear_and_translated_tiling() {
    let mut session = TileSession::new();
    let pdf = build_four_quadrant_pdf("[0 0 200 100]", None, None);
    assert!(session
        .handle_request(&encode_open(&pdf))
        .unwrap()
        .is_empty());

    // 1. Standard 1x Y-flipped render
    let full = session
        .handle_request(&encode_render(
            200,
            100,
            0,
            [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
        ))
        .unwrap();
    assert_eq!(full.len(), 200 * 100 * 4);
    assert_eq!(pixel_at(&full, 200, 50, 25), [0, 0, 255, 255]); // Blue
    assert_eq!(pixel_at(&full, 200, 150, 25), [255, 255, 0, 255]); // Yellow
    assert_eq!(pixel_at(&full, 200, 50, 75), [255, 0, 0, 255]); // Red
    assert_eq!(pixel_at(&full, 200, 150, 75), [0, 255, 0, 255]); // Green

    // 2. Translated tiling: stitch 4 tiles of 100x50 and verify bit-for-bit equality
    for (ty, tile_y) in [(0u32, 0.0), (50u32, 50.0)] {
        for (tx, tile_x) in [(0u32, 0.0), (100u32, 100.0)] {
            let tile = session
                .handle_request(&encode_render(
                    100,
                    50,
                    0,
                    [1.0, 0.0, 0.0, -1.0, -tile_x, 100.0 - tile_y],
                ))
                .unwrap();
            for row in 0..50u32 {
                let full_row = (((ty + row) * 200 + tx) * 4) as usize;
                let tile_row = (row * 100 * 4) as usize;
                assert_eq!(
                    &tile[tile_row..tile_row + 100 * 4],
                    &full[full_row..full_row + 100 * 4],
                    "tile ({tx}, {ty}) row {row} diverged"
                );
            }
        }
    }

    // 3. 90-degree rotation
    let rot90 = session
        .handle_request(&encode_render(100, 200, 0, [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]))
        .unwrap();
    assert_eq!(pixel_at(&rot90, 100, 25, 50), [255, 0, 0, 255]);
    assert_eq!(pixel_at(&rot90, 100, 75, 50), [0, 0, 255, 255]);
    assert_eq!(pixel_at(&rot90, 100, 25, 150), [0, 255, 0, 255]);
    assert_eq!(pixel_at(&rot90, 100, 75, 150), [255, 255, 0, 255]);

    // 4. 45-degree arbitrary rotation
    let angle = std::f64::consts::FRAC_PI_4;
    let (cos, sin) = (angle.cos(), angle.sin());
    let m45 = [
        cos,
        sin,
        sin,
        -cos,
        150.0 - 100.0 * cos - 50.0 * sin,
        150.0 - 100.0 * sin + 50.0 * cos,
    ];
    let rot45 = session
        .handle_request(&encode_render(300, 300, 0, m45))
        .unwrap();
    assert_eq!(pixel_at(&rot45, 300, 5, 5), [0, 0, 0, 0]);
    let bx = (m45[0] * 50.0 + m45[2] * 75.0 + m45[4]).round() as u32;
    let by = (m45[1] * 50.0 + m45[3] * 75.0 + m45[5]).round() as u32;
    assert_eq!(pixel_at(&rot45, 300, bx, by), [0, 0, 255, 255]);

    // 5. Shear transform
    let shear = session
        .handle_request(&encode_render(
            260,
            100,
            0,
            [1.0, 0.0, -0.5, -1.0, 50.0, 100.0],
        ))
        .unwrap();
    assert_eq!(pixel_at(&shear, 260, 10, 90), [0, 0, 0, 0]);
    assert_eq!(pixel_at(&shear, 260, 80, 90), [255, 0, 0, 255]);
    assert_eq!(pixel_at(&shear, 260, 180, 90), [0, 255, 0, 255]);

    // 6. Inverted + rotated CropBox clipping
    let pdf_inv_rot =
        build_four_quadrant_pdf("[-20 -10 220 120]", Some("[160 80 40 20]"), Some(90));
    session.handle_request(&encode_open(&pdf_inv_rot)).unwrap();
    // CropBox normalized is [40..160, 20..80]; Rotate 90 with 10px margin -> 80x140 tile
    let clipped = session
        .handle_request(&encode_render(
            80,
            140,
            0,
            [0.0, 1.0, 1.0, 0.0, -10.0, -30.0],
        ))
        .unwrap();
    assert_eq!(pixel_at(&clipped, 80, 2, 70), [0, 0, 0, 0]);
    assert_eq!(pixel_at(&clipped, 80, 77, 70), [0, 0, 0, 0]);
    assert_eq!(pixel_at(&clipped, 80, 40, 2), [0, 0, 0, 0]);
    assert_eq!(pixel_at(&clipped, 80, 40, 137), [0, 0, 0, 0]);
    assert_eq!(pixel_at(&clipped, 80, 25, 30), [255, 0, 0, 255]);
    assert_eq!(pixel_at(&clipped, 80, 55, 30), [0, 0, 255, 255]);
    assert_eq!(pixel_at(&clipped, 80, 25, 110), [0, 255, 0, 255]);
    assert_eq!(pixel_at(&clipped, 80, 55, 110), [255, 255, 0, 255]);

    // 7. Disjoint CropBox and MediaBox -> blank, no panic
    let pdf_disjoint = build_four_quadrant_pdf("[0 0 100 100]", Some("[150 150 200 200]"), None);
    session.handle_request(&encode_open(&pdf_disjoint)).unwrap();
    let blank = session
        .handle_request(&encode_render(
            100,
            100,
            0,
            [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
        ))
        .unwrap();
    assert_eq!(count_visible(&blank), 0);
}

#[test]
fn straight_alpha_transparent_vs_opaque_white_and_page_content_only() {
    let mut session = TileSession::new();
    let semi = build_semi_transparent_pdf();
    session.handle_request(&encode_open(&semi)).unwrap();

    // Transparent straight RGBA8
    let trans = session
        .handle_request(&encode_render(
            100,
            100,
            0,
            [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
        ))
        .unwrap();
    assert_eq!(pixel_at(&trans, 100, 5, 5), [0, 0, 0, 0]);
    let center = pixel_at(&trans, 100, 50, 50);
    assert!(
        center[0] >= 250 && center[1] <= 5 && center[2] <= 5 && (125..=130).contains(&center[3]),
        "expected straight RGBA8 red at ~50% alpha, got {center:?}"
    );

    // Opaque white
    let white = session
        .handle_request(&encode_render(
            100,
            100,
            1,
            [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
        ))
        .unwrap();
    assert_eq!(pixel_at(&white, 100, 5, 5), [255, 255, 255, 255]);
    let center_w = pixel_at(&white, 100, 50, 50);
    assert_eq!(center_w[0], 255);
    assert!((124..=132).contains(&center_w[1]), "got {center_w:?}");
    assert!((124..=132).contains(&center_w[2]), "got {center_w:?}");
    assert_eq!(center_w[3], 255);
    assert!(white.chunks_exact(4).all(|p| p[3] == 255));

    // Page content ONLY: annotation /AP /N must NEVER be painted
    let annot_pdf = build_page_with_annotation_pdf();
    session.handle_request(&encode_open(&annot_pdf)).unwrap();
    let page_only = session
        .handle_request(&encode_render(
            100,
            100,
            0,
            [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
        ))
        .unwrap();
    assert_eq!(pixel_at(&page_only, 100, 20, 50), [0, 0, 255, 255]); // page rect
    assert_eq!(pixel_at(&page_only, 100, 75, 50), [0, 0, 0, 0]); // annotation suppressed

    // Repo fixture policy.pdf: blue page rect paints, red annotation streams suppressed
    let policy_pdf = read_fixture("tests/fixtures/pdf-raster/policy.pdf");
    session.handle_request(&encode_open(&policy_pdf)).unwrap();
    let policy_rgba = session
        .handle_request(&encode_render(100, 40, 0, [1.0, 0.0, 0.0, -1.0, 0.0, 40.0]))
        .unwrap();
    let red_px = policy_rgba
        .chunks_exact(4)
        .filter(|p| p[0] > 200 && p[1] < 50 && p[2] < 50 && p[3] > 200)
        .count();
    let blue_px = policy_rgba
        .chunks_exact(4)
        .filter(|p| p[2] > 200 && p[0] < 50 && p[3] > 200)
        .count();
    assert_eq!(red_px, 0, "annotation appearances must not paint");
    assert!(
        blue_px > 100,
        "page content must paint (got {blue_px} blue px)"
    );
}

#[test]
fn realesque_sliced_inputs_and_repo_fixtures() {
    let mut session = TileSession::new();

    // Multi-page repo fixture rejected cleanly
    let two_page = read_fixture("tests/fixtures/electron/document-ops-cleanup-two.pdf");
    let err = session.handle_request(&encode_open(&two_page)).unwrap_err();
    assert_eq!(err.code, NativeErrorCode::InvalidRequest);
    assert!(!session.is_open());

    // Realesque compressed + incremental-update single-page slice
    let base = build_four_quadrant_pdf("[0 0 200 100]", None, None);
    let mut sliced = base.clone();
    let tail = std::str::from_utf8(&base[base.len() - 64..]).unwrap();
    let prev_xref: usize = tail
        .split("startxref")
        .nth(1)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let obj_off = sliced.len();
    let updated_stream = b"0 0 1 rg 0 0 200 100 re f";
    let obj_bytes = format!(
        "1 0 obj\n<< /Length {} >>\nstream\n{}\nendstream\nendobj\n",
        updated_stream.len(),
        std::str::from_utf8(updated_stream).unwrap()
    );
    sliced.extend_from_slice(obj_bytes.as_bytes());
    let new_xref = sliced.len();
    sliced.extend_from_slice(
        format!(
            "xref\n1 1\n{obj_off:010} 00000 n \n\
             trailer\n<< /Size 5 /Root 4 0 R /Prev {prev_xref} >>\n\
             startxref\n{new_xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    session.handle_request(&encode_open(&sliced)).unwrap();
    let inc_rgba = session
        .handle_request(&encode_render(
            200,
            100,
            0,
            [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
        ))
        .unwrap();
    assert_eq!(pixel_at(&inc_rgba, 200, 150, 75), [0, 0, 255, 255]);

    // Committed single-page repository fixtures
    let fixtures: &[(&str, [f64; 6], u32, u32, bool)] = &[
        (
            "tests/fixtures/pdf-raster/crop.pdf",
            [1.0, 0.0, 0.0, -1.0, -16.0, 70.0],
            64,
            60,
            true,
        ),
        (
            "tests/fixtures/pdf-raster/signed-crop.pdf",
            [1.0, 0.0, 0.0, -1.0, -16.0, 70.0],
            64,
            60,
            true,
        ),
        (
            "tests/fixtures/pdf-raster/thin.pdf",
            [1.0, 0.0, 0.0, -1.0, 0.0, 8.0],
            512,
            8,
            false,
        ),
        (
            "tests/fixtures/pdf-raster/large.pdf",
            [1.0, 0.0, 0.0, -1.0, 0.0, 7000.0],
            512,
            512,
            false,
        ),
        (
            "tests/fixtures/pdf-raster/clean160.pdf",
            [1.0, 0.0, 0.0, -1.0, 0.0, 10000.0],
            512,
            512,
            false,
        ),
        (
            "tests/fixtures/pdf-raster/ON-ON-ON.pdf",
            [6.4, 0.0, 0.0, -6.4, 0.0, 64.0],
            64,
            64,
            false,
        ),
        (
            "tests/fixtures/pdf-raster/encrypted.pdf",
            [1.0, 0.0, 0.0, -1.0, 0.0, 128.0],
            128,
            128,
            true,
        ),
        (
            "tests/fixtures/pdf-raster/complex49.pdf",
            [1.0, 0.0, 0.0, -1.0, 0.0, 7000.0],
            512,
            512,
            true,
        ),
        (
            "tests/fixtures/optimize-typeset-photo.pdf",
            [1.0, 0.0, 0.0, -1.0, 0.0, 792.0],
            512,
            512,
            true,
        ),
        (
            "tests/fixtures/electron/generated-text.pdf",
            [1.0, 0.0, 0.0, -1.0, 0.0, 792.0],
            512,
            512,
            true,
        ),
        (
            "tests/fixtures/browser/search/mixed-vertical.pdf",
            [1.0, 0.0, 0.0, -1.0, 0.0, 792.0],
            512,
            512,
            true,
        ),
        (
            "tests/fixtures/browser/rtl-ocr/sources/arabic.pdf",
            [1.0, 0.0, 0.0, -1.0, 0.0, 792.0],
            512,
            512,
            true,
        ),
        (
            "tests/fixtures/electron/scans/reckendorf-1895-scan-1-page.pdf",
            [1.0, 0.0, 0.0, -1.0, 0.0, 792.0],
            512,
            512,
            true,
        ),
        (
            "tests/fixtures/electron/pdf-preservation/layers-and-tags.pdf",
            [1.0, 0.0, 0.0, -1.0, 0.0, 256.0],
            256,
            256,
            false,
        ),
        (
            "tests/fixtures/electron/interop/synthetic-annotation-interoperability.pdf",
            [0.5, 0.0, 0.0, -0.5, 0.0, 396.0],
            306,
            396,
            true,
        ),
    ];

    for &(rel_path, matrix, w, h, expect_visible) in fixtures {
        let bytes = read_fixture(rel_path);
        assert!(session
            .handle_request(&encode_open(&bytes))
            .unwrap_or_else(|e| panic!("{rel_path} failed to open: {e}"))
            .is_empty());
        let rgba = session
            .handle_request(&encode_render(w, h, 0, matrix))
            .unwrap_or_else(|e| panic!("{rel_path} failed to render: {e}"));
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        if expect_visible {
            assert!(
                count_visible(&rgba) > 0,
                "{rel_path} unexpectedly rendered 0 visible pixels"
            );
        }
    }

    assert!(session.handle_request(&encode_close()).unwrap().is_empty());
    assert!(!session.is_open());
}

#[test]
fn bounds_malformed_abi_and_clear_old_first() {
    let mut session = TileSession::new();
    let pdf = build_four_quadrant_pdf("[0 0 200 100]", None, None);

    // Binary ABI framing errors
    assert_eq!(
        session.handle_request(&[]).unwrap_err().code,
        NativeErrorCode::InvalidRequest
    );
    assert_eq!(
        session.handle_request(&[0u8; 11]).unwrap_err().code,
        NativeErrorCode::InvalidRequest
    );
    assert_eq!(
        session
            .handle_request(b"EVPX\x01\x00\x00\x00\x03\x00\x00\x00")
            .unwrap_err()
            .code,
        NativeErrorCode::InvalidRequest
    );
    assert_eq!(
        session
            .handle_request(b"EVPT\x02\x00\x00\x00\x03\x00\x00\x00")
            .unwrap_err()
            .code,
        NativeErrorCode::InvalidRequest
    );
    assert_eq!(
        session
            .handle_request(b"EVPT\x01\x00\x00\x00\x09\x00\x00\x00")
            .unwrap_err()
            .code,
        NativeErrorCode::InvalidRequest
    );

    // Op3 trailing byte rejected
    let mut bad_close = encode_close();
    bad_close.push(0);
    assert_eq!(
        session.handle_request(&bad_close).unwrap_err().code,
        NativeErrorCode::InvalidRequest
    );
    // Op3 idempotent when already closed
    assert!(session.handle_request(&encode_close()).unwrap().is_empty());

    // Op2 when closed
    assert_eq!(
        session
            .handle_request(&encode_render(10, 10, 0, [1.0, 0.0, 0.0, -1.0, 0.0, 10.0]))
            .unwrap_err()
            .code,
        NativeErrorCode::InvalidRequest
    );

    // Op1 empty rejected
    assert_eq!(
        session.handle_request(&encode_open(&[])).unwrap_err().code,
        NativeErrorCode::InvalidRequest
    );

    // Op1 > 64 MiB rejected as TooLarge
    let oversized_err = SinglePageSlice::open(vec![0u8; MAX_PDF_BYTES + 1]).unwrap_err();
    assert_eq!(oversized_err.code, NativeErrorCode::TooLarge);

    // Open valid slice, then verify clear-old-first when subsequent Op1 fails!
    session.handle_request(&encode_open(&pdf)).unwrap();
    assert!(session.is_open());
    let bad_open = session
        .handle_request(&encode_open(b"not a pdf"))
        .unwrap_err();
    assert_eq!(bad_open.code, NativeErrorCode::CorruptXref);
    assert!(
        !session.is_open(),
        "failed Op1 must have cleared previous slice first"
    );
    assert_eq!(
        session
            .handle_request(&encode_render(10, 10, 0, [1.0, 0.0, 0.0, -1.0, 0.0, 10.0]))
            .unwrap_err()
            .code,
        NativeErrorCode::InvalidRequest
    );

    // Re-open valid slice to test Op2 bounds & malformed requests
    session.handle_request(&encode_open(&pdf)).unwrap();
    let valid_m = [1.0, 0.0, 0.0, -1.0, 0.0, 100.0];

    // Wrong Op2 length (71 and 73)
    let mut short_render = encode_render(10, 10, 0, valid_m);
    short_render.pop();
    assert_eq!(
        session.handle_request(&short_render).unwrap_err().code,
        NativeErrorCode::InvalidRequest
    );
    let mut long_render = encode_render(10, 10, 0, valid_m);
    long_render.push(0);
    assert_eq!(
        session.handle_request(&long_render).unwrap_err().code,
        NativeErrorCode::InvalidRequest
    );

    // Invalid background flag
    assert_eq!(
        session
            .handle_request(&encode_render(10, 10, 2, valid_m))
            .unwrap_err()
            .code,
        NativeErrorCode::InvalidRequest
    );

    // Paint all the way to each rasterizer boundary, including the valid
    // taller-than-wide range, before checking the first unsupported sizes.
    for (w, h) in [(65_408, 4), (4, 65_532)] {
        let matrix = [
            f64::from(w) / 200.,
            0.,
            0.,
            -f64::from(h) / 100.,
            0.,
            f64::from(h),
        ];
        let pixels = session
            .handle_request(&encode_render(w, h, 0, matrix))
            .unwrap();
        assert_eq!(pixel_at(&pixels, w, w - 1, h - 1), [0, 255, 0, 255]);
    }
    for (w, h) in [
        (0, 64),
        (64, 0),
        (65_409, 4),
        (4, 65_533),
        (65_536, 1),
        (1, 65_536),
    ] {
        assert_eq!(
            session
                .handle_request(&encode_render(w, h, 0, valid_m))
                .unwrap_err()
                .code,
            NativeErrorCode::InvalidRequest
        );
    }

    // Hard 8,500,000 px ceiling
    for (w, h) in [(4000, 2126), (3000, 3000)] {
        assert_eq!(
            session
                .handle_request(&encode_render(w, h, 0, valid_m))
                .unwrap_err()
                .code,
            NativeErrorCode::TooLarge
        );
    }

    // 4,000,000 px tile succeeds, then shrinking to small tile reuses session cleanly
    let exact_4mp = session
        .handle_request(&encode_render(
            2000,
            2000,
            0,
            [10.0, 0.0, 0.0, -20.0, 0.0, 2000.0],
        ))
        .unwrap();
    assert_eq!(exact_4mp.len(), 4_000_000 * 4);
    assert_eq!(pixel_at(&exact_4mp, 2000, 500, 500), [0, 0, 255, 255]);
    let shrunk = session
        .handle_request(&encode_render(
            32,
            32,
            1,
            [0.16, 0.0, 0.0, -0.32, 0.0, 32.0],
        ))
        .unwrap();
    assert_eq!(shrunk.len(), 32 * 32 * 4);
    assert!(shrunk.chunks_exact(4).all(|p| p[3] == 255));

    // Non-finite and singular matrices
    for bad_m in [
        [f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, f64::INFINITY, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, 2.0, 4.0, 5.0, 6.0],
    ] {
        assert_eq!(
            session
                .handle_request(&encode_render(16, 16, 0, bad_m))
                .unwrap_err()
                .code,
            NativeErrorCode::InvalidRequest
        );
    }
}

#[test]
fn decompression_and_resource_work_caps_reject_bombs_before_decode() {
    let mut session = TileSession::new();

    // 1. Oversized 20000x20000 (400MP) Image XObject rejected pre-decode
    {
        let content = b"q 100 0 0 100 0 0 cm /Im1 Do Q";
        let mut b = MiniPdfBuilder::new();
        let c_id = b.add_obj(stream_obj("", content));
        let img_id = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Image /Width 20000 /Height 20000 /ColorSpace /DeviceGray /BitsPerComponent 8",
            &[0u8; 4],
        ));
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent 4 0 R /MediaBox [0 0 100 100] \
             /Resources << /XObject << /Im1 {img_id} 0 R >> >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let pdf = b.finish(cat_id);
        let err = session.handle_request(&encode_open(&pdf)).unwrap_err();
        assert_eq!(err.code, NativeErrorCode::TooLarge);
    }

    // 2. FlateDecode content stream bomb (17 MiB zeros compressed into ~17 KiB!)
    {
        let bomb = build_deflate_zero_bomb(17 * 1024 * 1024);
        assert!(bomb.len() < 128 * 1024);
        let mut b = MiniPdfBuilder::new();
        let c_id = b.add_obj(stream_obj("/Filter /FlateDecode", &bomb));
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] /Resources << >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let pdf = b.finish(cat_id);
        let err = session.handle_request(&encode_open(&pdf)).unwrap_err();
        assert_eq!(err.code, NativeErrorCode::TooLarge);
    }

    // 3. 1x1 Image XObject hiding a 65 MiB FlateDecode bomb
    {
        let bomb = build_deflate_zero_bomb(65 * 1024 * 1024);
        let mut b = MiniPdfBuilder::new();
        let c_id = b.add_obj(stream_obj("", b"q 10 0 0 10 0 0 cm /Im1 Do Q"));
        let img_id = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",
            &bomb,
        ));
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent 4 0 R /MediaBox [0 0 100 100] \
             /Resources << /XObject << /Im1 {img_id} 0 R >> >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let pdf = b.finish(cat_id);
        let err = session.handle_request(&encode_open(&pdf)).unwrap_err();
        assert_eq!(err.code, NativeErrorCode::TooLarge);
    }

    // 4. RunLengthDecode content bomb (>16 MiB)
    {
        // Each [129, 0x20] pair emits 128 space bytes; 140_000 pairs = 17.92 MiB in 280 KiB
        let mut rle = Vec::with_capacity(140_000 * 2 + 1);
        for _ in 0..140_000 {
            rle.push(129);
            rle.push(b' ');
        }
        rle.push(128);
        let mut b = MiniPdfBuilder::new();
        let c_id = b.add_obj(stream_obj("/Filter /RunLengthDecode", &rle));
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] /Resources << >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let pdf = b.finish(cat_id);
        let err = session.handle_request(&encode_open(&pdf)).unwrap_err();
        assert_eq!(err.code, NativeErrorCode::TooLarge);
    }

    // 5. LzwDecode content bomb (>16 MiB)
    {
        let lzw = build_lzw_bomb(17 * 1024 * 1024);
        assert!(lzw.len() < 128 * 1024);
        let mut b = MiniPdfBuilder::new();
        let c_id = b.add_obj(stream_obj("/Filter /LZWDecode", &lzw));
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] /Resources << >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let pdf = b.finish(cat_id);
        let err = session.handle_request(&encode_open(&pdf)).unwrap_err();
        assert_eq!(err.code, NativeErrorCode::TooLarge);
    }

    // 6. Chained expanding filters: a bomb behind plain Flate, and one behind
    // a filter whose output is not read here
    let bomb = build_deflate_zero_bomb(17 * 1024 * 1024);
    let packed_bomb = compressed_rows(bomb.len(), bomb.len(), |_, row| row.copy_from_slice(&bomb));
    for (filters, data) in [
        ("[/FlateDecode /FlateDecode]", packed_bomb.as_slice()),
        ("[/LZWDecode /FlateDecode]", b"abc"),
        ("[/RunLengthDecode /FlateDecode]", b"abc"),
    ] {
        let mut b = MiniPdfBuilder::new();
        let c_id = b.add_obj(stream_obj(&format!("/Filter {filters}"), data));
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] /Resources << >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let pdf = b.finish(cat_id);
        let err = session.handle_request(&encode_open(&pdf)).unwrap_err();
        assert_eq!(err.code, NativeErrorCode::TooLarge);
    }

    // 7. External stream /F rejected
    {
        let mut b = MiniPdfBuilder::new();
        let c_id = b.add_obj(stream_obj("/F (file:///etc/passwd)", b""));
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] /Resources << >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let pdf = b.finish(cat_id);
        let err = session.handle_request(&encode_open(&pdf)).unwrap_err();
        assert_eq!(err.code, NativeErrorCode::InvalidRequest);
    }

    // 8. Excessive Form XObject nesting depth (>MAX_RESOURCE_DEPTH) rejected
    {
        let mut b = MiniPdfBuilder::new();
        let mut prev_id = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources << >>",
            b"",
        ));
        for _ in 0..evb_pdf_tile::MAX_RESOURCE_DEPTH as usize + 1 {
            let dict = format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources << /XObject << /F {prev_id} 0 R >> >>"
            );
            prev_id = b.add_obj(stream_obj(&dict, b"/F Do"));
        }
        let c_id = b.add_obj(stream_obj("", b"/F Do"));
        let pages_id_expected = prev_id + 3;
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent {pages_id_expected} 0 R /MediaBox [0 0 100 100] \
             /Resources << /XObject << /F {prev_id} 0 R >> >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        assert_eq!(ps_id, pages_id_expected);
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let pdf = b.finish(cat_id);
        let err = session.handle_request(&encode_open(&pdf)).unwrap_err();
        assert_eq!(err.code, NativeErrorCode::TooLarge);
    }

    // 9. Direct SinglePageSlice API works cleanly too
    let pdf = build_four_quadrant_pdf("[0 0 200 100]", None, None);
    let mut slice = SinglePageSlice::open(pdf).unwrap();
    let rgba = slice
        .render_tile(
            20,
            10,
            TileBackground::OpaqueWhite,
            [0.1, 0.0, 0.0, -0.1, 0.0, 10.0],
        )
        .and_then(Rendered::complete)
        .unwrap();
    assert_eq!(rgba.len(), 20 * 10 * 4);
    assert!(rgba.chunks_exact(4).all(|p| p[3] == 255));
}

#[test]
fn high_resolution_fax_scans_require_a_single_mask_free_grayscale_draw() {
    const FAX: &str = "/Width 8000 /Height 10000 /ColorSpace /DeviceGray \
        /BitsPerComponent 1 /Filter /CCITTFaxDecode \
        /DecodeParms << /K -1 /BlackIs1 true /Columns 8000 /EndOfBlock false >>";
    let open = |image: &str, content: &str, resources: &str| {
        let mut pdf = MiniPdfBuilder::new();
        // Group 4 vertical-0 per row repeats the white reference line. BlackIs1
        // gives black samples, distinguishable from the white tile backdrop.
        pdf.add_obj(stream_obj(
            &format!("/Type /XObject /Subtype /Image {image}"),
            &[255; 1250],
        ));
        pdf.add_obj(stream_obj("", content.as_bytes()));
        pdf.add_obj(format!(
            "<< /Type /Page /Parent 4 0 R /MediaBox [0 0 80 100] /Contents 2 0 R \
            /Resources << /XObject << /Scan 1 0 R >> {resources} >> >>"
        ));
        pdf.add_obj("<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        let catalog = pdf.add_obj("<< /Type /Catalog /Pages 4 0 R >>");
        SinglePageSlice::open(pdf.finish(catalog))
    };
    let draw = "q 80 0 0 100 0 0 cm /Scan Do Q";
    let mut slice = open(FAX, draw, "").unwrap();
    let rgba = slice
        .render_tile(
            80,
            100,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., 0., 100.],
        )
        .and_then(Rendered::complete)
        .unwrap();
    assert_eq!(pixel_at(&rgba, 80, 40, 50), [0, 0, 0, 255]);
    // Only the dictionary paired with the fax filter sets its Columns. A
    // null entry there selects the default 1728, even after another filter.
    let array = "/Width 8 /Height 60000 /Filter [/ASCIIHexDecode /CCITTFaxDecode] \
        /DecodeParms [<< /Columns 90000 >> << /Columns 8 >>]";
    open(array, draw, "").unwrap();
    for image in [
        array
            .replace("90000", "8")
            .replace("<< /Columns 8 >>]", "null]"),
        FAX.replace("/Height 10000", "/Height 10001"),
        FAX.replace("DeviceGray", "DeviceRGB"),
        FAX.replace("Component 1", "Component 8"),
        FAX.replace("CCITTFaxDecode", "FlateDecode"),
        FAX.replace("CCITTFaxDecode", "JBIG2Decode"),
        FAX.replace("/Columns 8000", "/Columns 8100"),
        format!("{FAX} /Mask [0 0]"),
        format!("{FAX} /ImageMask true"),
        format!("{FAX} /Decode [0.2 0.8]"),
        "/Width 1 /Height 60000 /Filter /CCITTFaxDecode /DecodeParms << /Columns 5000 >>".into(),
        "/Width 1 /Height 60000 /Filter /CCITTFaxDecode".into(),
    ] {
        assert_eq!(
            open(&image, draw, "").unwrap_err().code,
            NativeErrorCode::TooLarge,
            "{image}"
        );
    }
    for (body, resources) in [
        ("/Scan Do /Scan Do", ""),
        ("BI /W 1 /H 1 /CS /G /BPC 8 ID x EI /Scan Do", ""),
        (
            draw,
            "/ExtGState << /GS << /TR [/Identity /Identity /Identity /Identity] >> >>",
        ),
        (draw, "/Font << /F << /Subtype /Type3 >> >>"),
    ] {
        assert_eq!(
            open(FAX, body, resources).unwrap_err().code,
            NativeErrorCode::TooLarge
        );
    }
}

#[test]
fn jbig2_checks_bitmap_size_from_the_codec_and_charges_shared_globals() {
    let open = |width: u32, height: u32, stripe: Option<u32>, globals: &[u8]| {
        // A PageInformation segment followed, for an unknown height, by EndOfStripe.
        let mut data = vec![0, 0, 0, 1, 48, 0, 1, 0, 0, 0, 19];
        data.extend(width.to_be_bytes());
        data.extend(height.to_be_bytes());
        data.extend([0; 8]);
        data.extend([5, 0, 0]); // lossless, black default pixel
        if let Some(last_row) = stripe {
            data.extend([0, 0, 0, 2, 50, 0, 1, 0, 0, 0, 4]);
            data.extend(last_row.to_be_bytes());
        }
        let mut pdf = MiniPdfBuilder::new();
        pdf.add_obj(stream_obj("/Filter /FlateDecode", globals));
        pdf.add_obj(stream_obj(
            "/Type /XObject /Subtype /Image /Width 100 /Height 100 /ColorSpace /DeviceGray \
             /BitsPerComponent 1 /Filter [/JBIG2Decode] /DecodeParms [<< /JBIG2Globals 1 0 R >>]",
            &data,
        ));
        pdf.add_obj(stream_obj("", b"q 100 0 0 100 0 0 cm /Scan Do Q"));
        pdf.add_obj(
            "<< /Type /Page /Parent 5 0 R /MediaBox [0 0 100 100] /Contents 3 0 R \
            /Resources << /XObject << /Scan 2 0 R >> >> >>",
        );
        pdf.add_obj("<< /Type /Pages /Kids [4 0 R] /Count 1 >>");
        let catalog = pdf.add_obj("<< /Type /Catalog /Pages 5 0 R >>");
        SinglePageSlice::open(pdf.finish(catalog))
    };
    let empty = miniz_oxide::deflate::compress_to_vec_zlib(&[], 1);
    let mut page = open(100, 100, None, &empty).unwrap();
    let tile = page
        .render_tile(
            100,
            100,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., 0., 100.],
        )
        .and_then(Rendered::complete)
        .unwrap();
    assert_eq!(pixel_at(&tile, 100, 50, 50), [0, 0, 0, 255]);
    for result in [
        open(20_000, 20_000, None, &empty),
        open(20_000, u32::MAX, Some(19_999), &empty),
        open(100, 100, None, &build_deflate_zero_bomb(17 * 1024 * 1024)),
    ] {
        assert_eq!(result.unwrap_err().code, NativeErrorCode::TooLarge);
    }
}

fn scan_page(
    objects: &[&[u8]],
    streams: &[&str],
    resources: &str,
) -> Result<SinglePageSlice, NativeError> {
    SinglePageSlice::open(scan_pdf(objects, streams, resources))
}

fn scan_pdf(objects: &[&[u8]], streams: &[impl AsRef<[u8]>], resources: &str) -> Vec<u8> {
    let mut pdf = MiniPdfBuilder::new();
    for object in objects {
        pdf.add_obj(object);
    }
    let refs: Vec<_> = streams
        .iter()
        .map(|body| {
            let id = pdf.add_obj(stream_obj("", body.as_ref()));
            format!("{id} 0 R")
        })
        .collect();
    let contents = if refs.len() == 1 {
        refs[0].clone()
    } else {
        format!("[{}]", refs.join(" "))
    };
    let parent = pdf.objects.len() + 2;
    let page = pdf.add_obj(format!(
        "<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 100 100] /Contents {contents} /Resources << {resources} >> >>"
    ));
    let pages = pdf.add_obj(format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"));
    let catalog = pdf.add_obj(format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    pdf.finish(catalog)
}

fn scan_image(dictionary: &str, data: &[u8]) -> Vec<u8> {
    stream_obj(
        &format!("/Type /XObject /Subtype /Image {dictionary}"),
        data,
    )
}

// Generate these compressible images one row at a time, including malformed
// files with partial rows. No complete decoded image is needed in the test.
fn flate_rows(len: usize, fill: impl FnMut(usize, &mut [u8])) -> Vec<u8> {
    compressed_rows(len, 6000 * 3, fill)
}

fn compressed_rows(len: usize, stride: usize, mut fill: impl FnMut(usize, &mut [u8])) -> Vec<u8> {
    use zlib_rs::{Deflate, DeflateFlush, Status};

    let mut encoder = Deflate::new(1, true, 15);
    let mut row = vec![0; stride];
    let mut data = vec![0; 1 << 20];
    for (y, offset) in (0..len).step_by(row.len()).enumerate() {
        let n = row.len().min(len - offset);
        fill(y, &mut row[..n]);
        let start = encoder.total_out() as usize;
        if data.len() - start < (128 << 10) {
            data.resize(data.len() + (1 << 20), 0);
        }
        encoder
            .compress(&row[..n], &mut data[start..], DeflateFlush::NoFlush)
            .unwrap();
        assert_eq!(encoder.total_in() as usize, offset + n);
    }
    let start = encoder.total_out() as usize;
    assert_eq!(
        encoder
            .compress(&[], &mut data[start..], DeflateFlush::Finish)
            .unwrap(),
        Status::StreamEnd
    );
    data.truncate(encoder.total_out() as usize);
    data
}

fn flate_plane(len: usize, value: u8) -> Vec<u8> {
    flate_rows(len, |_, row| row.fill(value))
}

fn placed_photo(plane: &[u8], mask: Option<&[u8]>) -> Vec<u8> {
    photo_page(plane, mask, "q 1 0 0 1 5 20 cm /Appearance Do Q")
}

fn photo_page(plane: &[u8], mask: Option<&[u8]>, draw: &str) -> Vec<u8> {
    let smask = if mask.is_some() { " /SMask 3 0 R" } else { "" };
    let image = scan_image(
        &format!("/Width 6000 /Height 4000 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode{smask}"),
        plane,
    );
    let form = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 90 60] /Resources << /XObject << /Photo 1 0 R >> >>",
        b"q 90 0 0 60 0 0 cm /Photo Do Q",
    );
    let mut objects = vec![image.as_slice(), form.as_slice()];
    let opacity;
    if let Some(mask) = mask {
        opacity = scan_image(
            "/Width 6000 /Height 4000 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",
            mask,
        );
        objects.push(&opacity);
    }
    scan_pdf(&objects, &[draw], "/XObject << /Appearance 2 0 R >>")
}

#[test]
fn desktop_reopens_a_24mp_photo_in_an_appearance_form() {
    let plane = flate_plane(6000 * 4000 * 3, 0);
    let pdf = placed_photo(&plane, None);
    assert_eq!(
        SinglePageSlice::open(pdf.clone()).unwrap_err().code,
        NativeErrorCode::TooLarge
    );
    let mut slice = SinglePageSlice::open_with_image_budget(
        pdf,
        evb_pdf_tile::ImageBudget::new(96_000_000, || false),
    )
    .unwrap();
    let rgba = slice
        .render_tile(
            100,
            100,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., 0., 100.],
        )
        .and_then(Rendered::complete)
        .unwrap();
    assert_eq!(pixel_at(&rgba, 100, 50, 50), [0, 0, 0, 255]);
    assert_eq!(pixel_at(&rgba, 100, 50, 10), [255; 4]);
}

#[test]
fn desktop_photo_mask_and_cancellation_survive_tile_reuse() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let plane = flate_plane(72_000_000, 0);
    let mask = flate_plane(24_000_000, 128);
    let pdf = placed_photo(&plane, Some(&mask));
    let cancelled = std::sync::Arc::new(AtomicBool::new(false));
    let flag = cancelled.clone();
    let mut slice = SinglePageSlice::open_with_image_budget(
        pdf,
        evb_pdf_tile::ImageBudget::new(96_000_000, move || flag.load(Ordering::Relaxed)),
    )
    .unwrap();
    let render = |slice: &mut SinglePageSlice, x: f64| {
        slice
            .render_tile(
                32,
                32,
                TileBackground::Transparent,
                [60., 0., 0., -60., -x, 3000.],
            )
            .and_then(Rendered::complete)
    };
    let left = render(&mut slice, 2968.).unwrap();
    assert_eq!(pixel_at(&left, 32, 31, 16), [0, 0, 0, 128]);
    cancelled.store(true, Ordering::Relaxed);
    assert_eq!(
        render(&mut slice, 3000.).unwrap_err().code,
        NativeErrorCode::Timeout
    );
    // The old request remains cancelled. A new one at the same budget can use the page.
    assert!(!slice.reuse_with_image_budget(&evb_pdf_tile::ImageBudget::default()));
    assert!(slice.reuse_with_image_budget(&evb_pdf_tile::ImageBudget::new(96_000_000, || false)));
    assert_eq!(render(&mut slice, 3000.).unwrap(), left);
}

#[test]
fn desktop_photo_uses_full_image_filter_phase_across_tiles_and_zooms() {
    let plane = flate_rows(72_000_000, |y, row| {
        let (left, right) = row.split_at_mut(9000);
        let (l, r) = if y < 2000 { (0, 80) } else { (160, 240) };
        left.fill(l);
        right.fill(r);
    });
    let mut slice = SinglePageSlice::open_with_image_budget(
        placed_photo(&plane, None),
        evb_pdf_tile::ImageBudget::new(72_000_000, || false),
    )
    .unwrap();
    // First cache a reduction, then request two crops at a larger, non-integral scale.
    let mut tile = |zoom: f64, dx: f64, width| {
        slice
            .render_tile(
                width,
                32,
                TileBackground::OpaqueWhite,
                [zoom, 0., 0., -zoom, dx - zoom * 50., zoom * 50. + 16.],
            )
            .and_then(Rendered::complete)
            .unwrap()
    };
    let preview = tile(1., 32., 64);
    assert_eq!(pixel_at(&preview, 64, 12, 8), [0, 0, 0, 255]);
    assert_eq!(pixel_at(&preview, 64, 48, 24), [240, 240, 240, 255]);
    for zoom in [52.137, 80.] {
        let both = tile(zoom, 32., 64);
        let left = tile(zoom, 32., 32);
        let right = tile(zoom, 0., 32);
        for y in 0..32 {
            for x in 0..32 {
                assert_eq!(pixel_at(&both, 64, x, y), pixel_at(&left, 32, x, y));
                assert_eq!(pixel_at(&both, 64, x + 32, y), pixel_at(&right, 32, x, y));
            }
        }
        assert_eq!(pixel_at(&both, 64, 16, 8), [0, 0, 0, 255]);
        assert_eq!(pixel_at(&both, 64, 48, 8), [80, 80, 80, 255]);
        assert_eq!(pixel_at(&both, 64, 16, 24), [160, 160, 160, 255]);
        assert_eq!(pixel_at(&both, 64, 48, 24), [240, 240, 240, 255]);
    }
}

#[test]
fn desktop_repeated_draw_of_a_cached_picture_counts_against_the_tile_budget() {
    let plane = flate_plane(72_000_000, 0);
    let pdf = photo_page(&plane, None, "/Appearance Do /Appearance Do");
    let mut slice = SinglePageSlice::open_with_image_budget(
        pdf,
        evb_pdf_tile::ImageBudget::new(72_000_000, || false),
    )
    .unwrap();
    let error = slice
        .render_tile(
            100,
            100,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., 0., 100.],
        )
        .and_then(Rendered::complete)
        .unwrap_err();
    assert_eq!(error.code, NativeErrorCode::TooLarge);
}

#[test]
fn desktop_rejects_excess_aggregate_work_and_cancelled_validation() {
    let open = |plane: &[u8], mask: Option<&[u8]>| {
        let pdf = placed_photo(plane, mask);
        SinglePageSlice::open_with_image_budget(
            pdf,
            evb_pdf_tile::ImageBudget::new(95_999_999, || false),
        )
        .unwrap_err()
        .code
    };
    let exact = flate_plane(72_000_000, 0);
    let alpha = flate_plane(24_000_000, 128);
    assert_eq!(open(&exact, Some(&alpha)), NativeErrorCode::TooLarge);
    let checks = std::sync::atomic::AtomicUsize::new(0);
    assert_eq!(
        SinglePageSlice::open_with_image_budget(
            placed_photo(&exact, None),
            evb_pdf_tile::ImageBudget::new(72_000_000, move || {
                checks.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 3
            }),
        )
        .unwrap_err()
        .code,
        NativeErrorCode::Timeout
    );
}

fn partly(tile: Rendered) -> Vec<u8> {
    let (pixels, partial) = tile.shown();
    assert!(partial);
    pixels
}

/// The damage that scanners and broken transfers leave in a Flate picture of
/// `rows` rows, with the number of rows that are still good.
fn damaged_planes(row: usize, rows: usize, value: u8) -> Vec<(&'static str, Vec<u8>, usize)> {
    let good = flate_plane(row * rows, value);
    let mut checksum = good.clone();
    *checksum.last_mut().unwrap() ^= 0x55;
    // Nine good tenths of the rows, then a reserved block type.
    let kept = rows / 10 * 9;
    let mut broken = {
        use zlib_rs::{Deflate, DeflateFlush};
        let mut encoder = Deflate::new(1, true, 15);
        let mut out = vec![0; 4 << 20];
        let line = vec![value; row];
        for _ in 0..kept {
            let at = encoder.total_out() as usize;
            encoder
                .compress(&line, &mut out[at..], DeflateFlush::NoFlush)
                .unwrap();
        }
        let at = encoder.total_out() as usize;
        encoder
            .compress(&[], &mut out[at..], DeflateFlush::SyncFlush)
            .unwrap();
        out.truncate(encoder.total_out() as usize);
        out
    };
    let cut = broken.clone();
    broken.extend_from_slice(&[0xff; 64]);
    vec![
        (
            "one row and a byte short",
            flate_plane(row * (rows - 1) - 1, value),
            rows - 2,
        ),
        (
            "half the rows",
            flate_plane(row * (rows / 2), value),
            rows / 2,
        ),
        ("a surplus row", flate_plane(row * (rows + 1), value), rows),
        ("trailing bytes", [&good[..], b"\r\n\0"].concat(), rows),
        ("no checksum", good[..good.len() - 4].to_vec(), rows),
        ("a wrong checksum", checksum, rows),
        ("cut off", cut, kept),
        ("invalid data", broken, kept),
    ]
}

#[test]
fn damaged_flate_scans_draw_their_good_rows_in_every_path() {
    use evb_pdf_tile::ImageBudget;
    let desktop = || ImageBudget::new(128 << 20, || false).with_scan_bytes(320 << 20);
    // Streamed on the desktop, and decoded whole by jobs and other builds.
    for (w, h, budgets) in [
        (5000, 6500, vec![desktop()]),
        (
            5000,
            5000,
            vec![ImageBudget::for_job(320 << 20), ImageBudget::default()],
        ),
    ] {
        let dict = format!("/Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode");
        for (name, data, good) in damaged_planes(w * 3, h, 53) {
            for budget in &budgets {
                let pdf = direct_scan(&dict, &data, SCAN_DRAW);
                let mut page = SinglePageSlice::open_with_image_budget(pdf, budget.clone())
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let tile = page
                    .render_tile(
                        100,
                        100,
                        TileBackground::OpaqueWhite,
                        [1., 0., 0., -1., 0., 100.],
                    )
                    .unwrap();
                // Nothing that writes a file may take a cut picture for a whole one.
                let refusal = tile.clone().complete().err().map(|error| error.code);
                let expected = (good != h).then_some(NativeErrorCode::DamagedImage);
                assert_eq!(refusal, expected, "{name}");
                let (rgba, partial) = tile.shown();
                assert_eq!(partial, good < h, "{name}");
                // Good rows stay in their place, and what is lost stays blank.
                let edge = (good * 100 / h) as u32;
                for y in (0..edge.saturating_sub(1)).chain(edge + 1..100) {
                    let want = if y < edge {
                        [53, 53, 53, 255]
                    } else {
                        [255; 4]
                    };
                    assert_eq!(pixel_at(&rgba, 100, 50, y), want, "{name}: row {y}");
                }
            }
        }
        let garbage = direct_scan(&dict, &[0x55; 4096], SCAN_DRAW);
        if w * h * 3 > 96_000_000 {
            let error = SinglePageSlice::open_with_image_budget(garbage, desktop()).unwrap_err();
            assert_eq!(error.code, NativeErrorCode::DamagedImage);
        }
    }
}

#[test]
fn only_a_page_that_draws_a_partial_picture_is_partial() {
    use evb_pdf_tile::{ImageBudget, ViewRect};
    let image = |rows: usize| {
        scan_image(
            "/Width 100 /Height 100 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",
            &flate_plane(100 * rows, 53),
        )
    };
    let form = b"<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /XObject << /Cut 2 0 R >> >> /Length 26 >>\nstream\n100 0 0 100 0 0 cm /Cut Do\nendstream".to_vec();
    let (whole, cut) = (image(100), image(90));
    for (draw, partial) in [
        ("q 100 0 0 100 0 0 cm /Whole Do Q", false),
        ("q 100 0 0 100 0 0 cm /Cut Do Q", true),
        ("/Form Do", true),
        ("", false),
    ] {
        let mut page = SinglePageSlice::open_with_image_budget(
            scan_pdf(
                &[&whole, &cut, &form],
                &[draw],
                "/XObject << /Whole 1 0 R /Cut 2 0 R /Form 3 0 R >>",
            ),
            ImageBudget::for_job(320 << 20),
        )
        .unwrap();
        let matrix = [2., 0., 0., -2., 0., 200.];
        let white = TileBackground::OpaqueWhite;
        // The second round reads the kept pictures.
        for _ in 0..2 {
            let tile = page.render_tile(200, 200, white, matrix).unwrap();
            assert_eq!(tile.shown().1, partial, "{draw}");
            let mut rows = 0;
            let result = page.render_rows(200, 200, white, matrix, |part| {
                rows += part.len() / 800;
                Ok::<_, evb_pdf_wasm_support::NativeError>(())
            });
            assert_eq!(result.is_err(), partial, "{draw}");
            assert_eq!(rows, if partial { 0 } else { 200 }, "{draw}");
            // Even the part of a view that has all its rows.
            for y in [0, 100] {
                let mut matrix = matrix;
                matrix[5] -= f64::from(y);
                let view = ViewRect {
                    x: 0,
                    y: -y,
                    width: 200,
                    height: 200,
                };
                let tile = page
                    .render_view_tile(200, 100, white, matrix, view)
                    .unwrap();
                assert_eq!(tile.shown().1, partial, "{draw}: {y}");
            }
        }
    }
}

#[test]
fn a_session_says_when_its_last_tile_lacks_rows() {
    let page = |rows: usize| {
        scan_pdf(
            &[&scan_image(
                "/Width 100 /Height 100 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",
                &flate_plane(100 * rows, 53),
            )],
            &["q 100 0 0 100 0 0 cm /Scan Do Q"],
            "/XObject << /Scan 1 0 R >>",
        )
    };
    let render = encode_render(100, 100, 1, [1., 0., 0., -1., 0., 100.]);
    let mut session = TileSession::new();
    for (rows, partial) in [(90, true), (100, false), (90, true)] {
        session.handle_request(&encode_open(&page(rows))).unwrap();
        assert!(!session.drew_partial(), "{rows} rows, opened");
        // The second tile reads the kept picture.
        for _ in 0..2 {
            let pixels = session.handle_request(&render).unwrap();
            assert_eq!(pixels.len(), 100 * 100 * 4);
            assert_eq!(session.drew_partial(), partial, "{rows} rows");
        }
    }
    session.handle_request(&encode_close()).unwrap();
    assert!(!session.drew_partial());
}

#[test]
fn a_damaged_opacity_plane_keeps_the_rows_that_both_planes_have() {
    let mask = flate_plane(6000 * 2000, 255);
    let mut page = SinglePageSlice::open_with_image_budget(
        placed_photo(&flate_plane(72_000_000, 0), Some(&mask)),
        evb_pdf_tile::ImageBudget::new(96_000_000, || false),
    )
    .unwrap();
    let rgba = page
        .render_tile(
            100,
            100,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., 0., 100.],
        )
        .map(partly)
        .unwrap();
    // The picture covers rows 20 to 80 of the page.
    assert_eq!(pixel_at(&rgba, 100, 50, 30), [0, 0, 0, 255]);
    assert_eq!(pixel_at(&rgba, 100, 50, 60), [255; 4]);
}

#[test]
fn large_flate_rgb_scans_require_a_known_shape_and_single_direct_draw() {
    use NativeErrorCode::TooLarge;
    use TileBackground::{OpaqueWhite, Transparent};
    const IMG: &str = "/Width 5000 /Height 5000 /ColorSpace /DeviceRGB /BitsPerComponent 8";
    const DRAW: &str = "q 100 0 0 100 0 0 cm /Scan Do Q";
    const DP: &str = "<< /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns 5000 >>";
    let base = format!("{IMG} /Filter /FlateDecode");
    let png = format!("{base} /DecodeParms {DP}");
    let tiff = format!("{IMG} /Decode [0 1 0 1 0 1] /Filter [/FlateDecode] /DecodeParms [<< /Predictor 2 /Colors 3 /Columns 5000 >>]");
    let open = |d: &str, b: &[u8], body: &str, res: &str| {
        let x = format!("/XObject << /Scan 1 0 R >> {res}");
        scan_page(&[&scan_image(d, b)], &[body], &x)
    };
    let bad = |d: &str, b: &[u8]| assert_eq!(open(d, b, DRAW, "").unwrap_err().code, TooLarge);
    let z = build_deflate_zero_bomb;
    let (plain, png_data) = (z(75_000_000), z(75_005_000));
    let (cap_32m, under_64m) = (z(8000 * 4000 * 3), z(60_000_000));
    // Positive: plain, TIFF2 array, PNG15, inverted /Decode, and 32 MP cap all render.
    let inv = format!("{png} /Decode [1 0 1 0 1 0]");
    let cap = "/Width 8000 /Height 4000 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter [/FlateDecode] /DecodeParms [null]";
    for (tag, d, b, bg, want) in [
        ("plain", base.as_str(), &plain, OpaqueWhite, [0, 0, 0, 255]),
        ("tiff2", &tiff, &plain, OpaqueWhite, [0, 0, 0, 255]),
        ("png15", &png, &png_data, OpaqueWhite, [0, 0, 0, 255]),
        ("inv", &inv, &png_data, Transparent, [255, 255, 255, 255]),
        ("32MP", cap, &cap_32m, OpaqueWhite, [0, 0, 0, 255]),
    ] {
        let mut s = open(d, b, DRAW, "").unwrap_or_else(|e| panic!("{tag}: {e}"));
        let rgba = s
            .render_tile(100, 100, bg, [1., 0., 0., -1., 0., 100.])
            .and_then(Rendered::complete);
        assert_eq!(pixel_at(&rgba.unwrap(), 100, 50, 50), want, "{tag}");
    }
    // Ordinary <=64 MiB keeps existing behavior (repeated draw, undersized, DefaultRGB).
    let def_rgb = "/ColorSpace << /DefaultRGB [/CalRGB << /WhitePoint [1 1 1] >>] >>";
    let mid = base.replace("5000 /Color", "4000 /Color");
    open(&mid, &under_64m, "/Scan Do /Scan Do", def_rgb).unwrap();
    open(&base, &z(1024), "/Scan Do /Scan Do", "").unwrap();
    // Over-32 MP cap, and >u16::MAX image axis.
    let over_cap = base.replace("5000 /Height 5000", "8000 /Height 4001");
    let wide = base.replace("5000 /Height 5000", "65536 /Height 400");
    for (d, n) in [
        (&over_cap, 8000 * 4001 * 3),
        (&wide, 65_536 * 400 * 3),
        // Surplus data must not unpack without end.
        (&base, 100_000_000),
    ] {
        bad(d, &z(n));
    }
    // Masks, colorspaces, BPC, aliases, filter chains, Decode, and malformed predictors.
    for extra in [
        "/Mask [0 0 0 0 0 0]",
        "/ImageMask true",
        "/SMaskInData 0",
        "/F /FlateDecode",
        "/DP << /Predictor 1 >>",
        "/W 5000",
        "/Decode [0.1 0.9 0 1 0 1]",
        "/Decode [0 1 1 0 0 1]",
        "/DecodeParms << /Predictor 1 /Colors 4 >>",
    ] {
        bad(&format!("{base} {extra}"), &plain);
    }
    for (from, to) in [
        ("DeviceRGB", "RGB"),
        ("/DeviceRGB", "[/DeviceRGB]"),
        ("/DeviceRGB", "[/CalRGB << /WhitePoint [1 1 1] >>]"),
        ("DeviceRGB", "DeviceCMYK"),
        ("Component 8", "Component 16"),
        ("FlateDecode", "Fl"),
        ("/FlateDecode", "[/Fl]"),
        ("/FlateDecode", "[/Crypt /FlateDecode]"),
        ("/FlateDecode", "[/Bogus /FlateDecode]"),
    ] {
        bad(&base.replace(from, to), &plain);
    }
    bad(&tiff.replace(">>]", ">> null]"), &plain);
    bad(&tiff.replace("/Colors 3 ", ""), &plain);
    let hex = plain.iter().map(|b| format!("{b:02X}")).collect::<String>();
    let asc = base.replace("/FlateDecode", "[/ASCIIHexDecode /FlateDecode]");
    bad(&asc, hex.as_bytes());
    bad(&format!("{base} /DecodeParms [{DP}]"), &png_data);
    for (from, to) in [
        ("/Filter /FlateDecode", "/Filter [/FlateDecode]"),
        ("/Colors 3", "/Colors 1"),
        ("8 /Columns", "16 /Columns"),
        ("8 /Columns", "/Bad /Columns"),
        ("/Columns 5000", "/Columns 4999"),
        ("/Predictor 15", "/Predictor 9"),
    ] {
        bad(&png.replace(from, to), &png_data);
    }
    // Ordinary opacity is fine. A transfer function may require separate
    // channel buffers, and a pattern or Type 3 glyph could paint the scan again.
    open(&base, &plain, DRAW, "/ExtGState << /GS << /ca 0.5 >> >>").unwrap();
    for (body, res) in [
        ("/Scan Do /Scan Do", ""),
        ("", ""),
        ("BI /W 1 /H 1 /CS /G /BPC 8 ID x EI /Scan Do", ""),
        (DRAW, def_rgb),
        (
            DRAW,
            "/ExtGState << /GS << /TR [/Identity /Identity /Identity /Identity] >> >>",
        ),
        (DRAW, "/Pattern << /P << >> >>"),
        (DRAW, "/Font << /F << /Subtype /Type3 >> >>"),
    ] {
        assert_eq!(open(&base, &plain, body, res).unwrap_err().code, TooLarge);
    }
    // A tiny sibling is allowed. A nested scan, a mask or >128 MiB in total is not.
    let (large, mid_img) = (scan_image(&base, &plain), scan_image(&mid, &under_64m));
    let g1 = "/Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8";
    let form_d = "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /XObject << /Scan 1 0 R >> >>";
    let (tiny, form) = (scan_image(g1, &[255]), stream_obj(form_d, DRAW.as_bytes()));
    let smask = scan_image(&format!("{base} /SMask 1 0 R"), &plain);
    scan_page(
        &[&large, &tiny],
        &[DRAW],
        "/XObject << /Scan 1 0 R /Extra 2 0 R >>",
    )
    .unwrap();
    for (objs, body, xobj) in [
        ([&large[..], &form], "/F Do", "/F 2 0 R"),
        ([&tiny[..], &smask], DRAW, "/Scan 2 0 R"),
        ([&large[..], &mid_img], DRAW, "/Scan 1 0 R /Extra 2 0 R"),
    ] {
        let r = scan_page(&objs, &[body], &format!("/XObject << {xobj} >>"));
        assert_eq!(r.unwrap_err().code, TooLarge, "{xobj}");
    }
}

#[test]
fn large_flate_scans_preserve_icc_color_and_charge_overlays_per_draw() {
    const DRAW: &str = "q 100 0 0 100 0 0 cm /Scan Do Q";
    const SINGLE: &str = "/XObject << /Scan 1 0 R >>";
    const PROFILED: &str = "/XObject << /Scan 2 0 R >>";
    const CMYK: &str = "/Width 6000 /Height 4000 /ColorSpace /DeviceCMYK /BitsPerComponent 8 /Filter /FlateDecode /Decode [1 0 1 0 1 0 1 0]";
    const PREDICTOR: &str = "/DecodeParms << /Predictor 15 /Colors 4 /Columns 6000 >>";
    let zeros = build_deflate_zero_bomb;
    let render = |objects: &[&[u8]], streams: &[&str], resources: &str| {
        scan_page(objects, streams, resources)
            .unwrap()
            .render_tile(
                100,
                100,
                TileBackground::OpaqueWhite,
                [1., 0., 0., -1., 0., 100.],
            )
            .unwrap()
    };
    let pixels = |objects: &[&[u8]], streams: &[&str], resources: &str| {
        render(objects, streams, resources).complete().unwrap()
    };
    let reject = |objects: &[&[u8]], body: &str, resources: &str| {
        assert_eq!(
            scan_page(objects, &[body], resources).unwrap_err().code,
            NativeErrorCode::TooLarge,
            "{body} {resources}"
        );
    };
    // The same inverted samples must produce the same pixels at 4x4 and at the 96M sample limit.
    let small = scan_image(
        &CMYK.replace("6000 /Height 4000", "4 /Height 4"),
        &zeros(64),
    );
    let expected = pixels(&[&small], &[DRAW], SINGLE);
    assert_ne!(pixel_at(&expected, 100, 50, 50), [255, 255, 255, 255]);
    let large = scan_image(CMYK, &zeros(96_000_000));
    assert_eq!(pixels(&[&large], &[DRAW], SINGLE), expected);

    let profile = stream_obj("/N 4 /Alternate /DeviceCMYK", &[]);
    let png = format!("{CMYK} {PREDICTOR}").replace("/DeviceCMYK", "[/ICCBased 1 0 R]");
    let png_data = zeros(96_004_000);
    let profiled = scan_image(&png, &png_data);
    assert_eq!(pixels(&[&profile, &profiled], &[DRAW], PROFILED), expected);
    for descriptor in [
        "/N 3 /Alternate /DeviceRGB",
        "/N 4 /Alternate /DeviceRGB",
        "/N 4 /Range [0 1 0 1 0 1 1 0]",
    ] {
        reject(&[&stream_obj(descriptor, &[]), &profiled], DRAW, PROFILED);
    }
    // A lost last row and a surplus byte leave the rest of the scan as it is.
    for size in [96_003_999, 96_004_001] {
        let scan = scan_image(&png, &zeros(size));
        let (drawn, partial) = render(&[&profile, &scan], &[DRAW], PROFILED).shown();
        assert_eq!(partial, size < 96_004_000);
        assert_eq!(drawn[..99 * 400], expected[..99 * 400]);
    }
    let too_tall = scan_image(&CMYK.replace("4000", "4001"), &zeros(6000 * 4001 * 4));
    reject(&[&too_tall], DRAW, SINGLE);
    reject(
        &[&large],
        DRAW,
        &format!("{SINGLE} /ColorSpace << /DefaultCMYK /DeviceCMYK >>"),
    );
    reject(
        &[&large],
        "/Scan Do /Alias Do",
        "/XObject << /Scan 1 0 R /Alias 1 0 R >>",
    );

    let rgb = scan_image(
        "/Width 8000 /Height 4000 /ColorSpace /Profile /BitsPerComponent 8 /Filter /FlateDecode",
        &zeros(96_000_000),
    );
    let rgb_profile = stream_obj("/N 3 /Alternate /DeviceRGB", &[]);
    let named = format!("{PROFILED} /ColorSpace << /Profile [/ICCBased 1 0 R] >>");
    assert_eq!(
        pixel_at(&pixels(&[&rgb_profile, &rgb], &[DRAW], &named), 100, 50, 50),
        [0, 0, 0, 255]
    );

    // Each draw costs 1 MP for the stamp and another 1 MP for its soft mask.
    let mask = scan_image(
        "/Width 1000 /Height 1000 /ColorSpace /DeviceGray /BitsPerComponent 8",
        &vec![180; 1_000_000],
    );
    let stamp = scan_image(
        "/Width 1000 /Height 1000 /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask 2 0 R",
        &vec![200; 3_000_000],
    );
    let resources =
        "/XObject << /Scan 1 0 R /Stamp 3 0 R >> /ExtGState << /Half << /ca 0.5 /SMask /None >> >>";
    let overlay = "q 20 0 0 20 0 0 cm /Stamp Do Q q /Half gs 1 0 0 rg 50 50 30 30 re f Q";
    let mixed = |scan: &[u8]| pixels(&[scan, &mask, &stamp], &[DRAW, overlay, overlay], resources);
    let actual = mixed(&large);
    assert_eq!(actual, mixed(&small));
    assert_ne!(
        pixel_at(&actual, 100, 10, 90),
        pixel_at(&expected, 100, 10, 90)
    );
    assert_ne!(
        pixel_at(&actual, 100, 60, 40),
        pixel_at(&expected, 100, 60, 40)
    );
    reject(
        &[&large, &mask, &stamp],
        "/Scan Do /Stamp Do /Stamp Do /Stamp Do",
        resources,
    );
}

fn drawing_page(streams: &[&[u8]]) -> Vec<u8> {
    let mut b = MiniPdfBuilder::new();
    let mut ids = Vec::new();
    for content in streams {
        let data = miniz_oxide::deflate::compress_to_vec_zlib(content, 1);
        let id = b.add_obj(stream_obj("/Filter /FlateDecode", &data));
        ids.push(format!("{id} 0 R"));
    }
    if ids.len() == 1 {
        finish_drawing(b, &ids[0], "")
    } else {
        finish_drawing(b, &format!("[{}]", ids.join(" ")), "")
    }
}

fn finish_drawing(mut b: MiniPdfBuilder, contents: &str, resources: &str) -> Vec<u8> {
    let parent = b.objects.len() + 2;
    let page = b.add_obj(format!(
        "<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 100 100] /Resources << {resources} >> /Contents {contents} >>"
    ));
    let pages = b.add_obj(format!("<< /Type /Pages /Count 1 /Kids [{page} 0 R] >>"));
    let root = b.add_obj(format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    b.finish(root)
}

#[test]
fn oversized_line_drawing_preserves_paint_order_clip_dashes_and_zoom() {
    let mut program = b"q 5 5 90 90 re W n 1 0 0 RG 2 w 1 J\r".to_vec();
    for _ in 0..385_000 {
        program.extend_from_slice(b"[10 10] 0 d\r0.000 220.000 m\r1.000 220.000 l\rS\r");
    }
    program.extend_from_slice(b"0 20 m 100 20 l S\r");
    program.extend_from_slice(b"[] 0 d\n0 0 1 RG 0 50 m 100 50 l S Q\n0 1 0 rg 45 45 10 10 re f\n");
    assert!(program.len() > evb_pdf_tile::MAX_CONTENT_STREAM_BYTES);
    let split = program.len() / 2
        + program[program.len() / 2..]
            .iter()
            .position(|&b| b == b' ')
            .unwrap();
    for pdf in [
        drawing_page(&[&program]),
        drawing_page(&[&program[..split], &program[split..]]),
    ] {
        let mut page = SinglePageSlice::open(pdf).expect("valid large vector drawing");
        let pixels = page
            .render_tile(
                100,
                100,
                TileBackground::OpaqueWhite,
                [1., 0., 0., -1., 0., 100.],
            )
            .and_then(Rendered::complete)
            .unwrap();
        assert_eq!(pixel_at(&pixels, 100, 1, 80), [255, 255, 255, 255]);
        assert_eq!(pixel_at(&pixels, 100, 7, 80), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&pixels, 100, 15, 80), [255, 255, 255, 255]);
        assert_eq!(pixel_at(&pixels, 100, 35, 50), [0, 0, 255, 255]);
        assert_eq!(pixel_at(&pixels, 100, 50, 50), [0, 255, 0, 255]);
        let detail = page
            .render_tile(
                50,
                50,
                TileBackground::Transparent,
                [3., 0., 0., -3., -60., 80.],
            )
            .and_then(Rendered::complete)
            .unwrap();
        assert_eq!(pixel_at(&detail, 50, 10, 20), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&detail, 50, 45, 20), [0, 0, 0, 0]);
    }
}

#[test]
fn repeated_content_references_are_charged_for_each_occurrence() {
    let mut b = MiniPdfBuilder::new();
    let data = miniz_oxide::deflate::compress_to_vec_zlib(&vec![b' '; 8 * 1024 * 1024 + 1], 1);
    b.add_obj(stream_obj("/Filter /FlateDecode", &data));
    let pdf = finish_drawing(b, "[1 0 R 1 0 R]", "");
    assert_eq!(
        SinglePageSlice::open(pdf).unwrap_err().code,
        NativeErrorCode::TooLarge
    );
}

// Assemble an oversized page without putting a large fixture in the repository.
fn drawing_prefix() -> (MiniPdfBuilder, String) {
    let mut b = MiniPdfBuilder::new();
    let data = b"0.0000 200.0000 m 10.0000 210.0000 l S\n".repeat(3500);
    let bytes = miniz_oxide::deflate::compress_to_vec_zlib(&data, 1);
    b.add_obj(stream_obj("/Filter /FlateDecode", &bytes));
    let count = evb_pdf_tile::MAX_CONTENT_STREAM_BYTES / data.len() + 1;
    (b, "1 0 R ".repeat(count))
}

#[test]
fn oversized_drawing_replays_flattened_appearances_and_restores_graphics_state() {
    let (mut b, mut ids) = drawing_prefix();
    // This is how the reader appends a printable annotation to a page, using
    // a clipped Form of its own. Its marked content must stay local to it.
    let appearance = b.add_obj(stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources << >>",
        b"/EVBRun BMC 1 0 1 rg 0 0 10 10 re f EMC",
    ));
    let resources = format!("/XObject << /Note {appearance} 0 R >> /ExtGState << /Half << /Type /ExtGState /ca 0.5 /CA 0.5 >> >>");
    let content = b.add_obj(stream_obj("", b"1 0 0 RG 4 w 1 J 0 50 m 100 50 l S q /Half gs 0 0 1 RG 0 20 m 100 20 l S Q q 40 40 20 20 re W n 2 0 0 2 40 40 cm /Note Do Q 0 80 m 100 80 l S"));
    ids.push_str(&format!("{content} 0 R"));
    let mut page =
        SinglePageSlice::open(finish_drawing(b, &format!("[{ids}]"), &resources)).unwrap();
    let px = page
        .render_tile(
            100,
            100,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., 0., 100.],
        )
        .and_then(Rendered::complete)
        .unwrap();
    assert_eq!(pixel_at(&px, 100, 50, 50), [255, 0, 255, 255]);
    assert_eq!(pixel_at(&px, 100, 30, 50), [255, 0, 0, 255]);
    assert_eq!(pixel_at(&px, 100, 30, 20), [255, 0, 0, 255]);
    let [r, g, blue, alpha] = pixel_at(&px, 100, 30, 80);
    assert!((126..=129).contains(&r) && g == r && blue == 255 && alpha == 255);
}

#[test]
fn oversized_drawing_rejects_invalid_tails_and_excessive_dash_work() {
    for tail in [
        stream_obj("", b"0 0 m 10 10 l"),
        stream_obj("", b"BI /W 1 /H 1 ID x EI"),
        stream_obj("", b"Q"),
        stream_obj("", b"BT (unclosed Tj ET"),
        stream_obj("", b"[1 1] 0 d 0 0 m 9000000 10 l S"),
        stream_obj("", b"1.0.0 0 m 10 10 l S"),
        stream_obj("", b"-1 w 0 0 m 10 10 l S"),
        stream_obj("/Filter /FlateDecode", &[0x78, 0x9c, 0x03]),
    ] {
        let (mut b, mut ids) = drawing_prefix();
        let id = b.add_obj(tail);
        ids.push_str(&format!("{id} 0 R"));
        let pdf = finish_drawing(b, &format!("[{ids}]"), "");
        assert_eq!(
            SinglePageSlice::open(pdf).unwrap_err().code,
            NativeErrorCode::TooLarge
        );
    }
}

#[test]
fn oversized_drawing_preserves_dash_dots_rotation_stretch_and_tile_seams() {
    let (mut b, mut ids) = drawing_prefix();
    let id = b.add_obj(stream_obj("", b"1 0 0 RG 4 w 1 J [6 4 0 4] 0 d 0 20 m 100 20 l S [0 10] 2 d 0 30 m 100 30 l S [] 0 d 0 0 1 RG 10 50 m 90 50 l S 0 1 0 RG 20 65 m 80 95 l S"));
    ids.push_str(&format!("{id} 0 R"));
    let mut page = SinglePageSlice::open(finish_drawing(b, &format!("[{ids}]"), "")).unwrap();
    let mut render = |w, h, transform| {
        page.render_tile(w, h, TileBackground::Transparent, transform)
            .and_then(Rendered::complete)
            .unwrap()
    };
    let normal = render(100, 100, [1., 0., 0., -1., 0., 100.]);
    let rotated = render(100, 100, [0., 1., 1., 0., 0., 0.]);
    for (x, y, expected) in [
        (2, 20, [255, 0, 0, 255]),
        (10, 20, [255, 0, 0, 255]),
        (8, 30, [255, 0, 0, 255]),
        (13, 30, [0, 0, 0, 0]),
        (18, 30, [255, 0, 0, 255]),
        (30, 50, [0, 0, 255, 255]),
    ] {
        assert_eq!(pixel_at(&normal, 100, x, 99 - y), expected);
        assert_eq!(pixel_at(&rotated, 100, y, x), expected);
    }
    let crop = render(50, 100, [1., 0., 0., -1., -50., 100.]);
    for row in 0..100 {
        assert_eq!(
            &normal[(row * 100 + 50) * 4..(row + 1) * 100 * 4],
            &crop[row * 50 * 4..(row + 1) * 50 * 4]
        );
    }
    let stretched = render(300, 100, [3., 0., 0., -1., 0., 100.]);
    // X is magnified threefold. The horizontal stroke keeps its vertical
    // width and its round cap becomes an ellipse.
    assert_eq!(pixel_at(&stretched, 300, 26, 50), [0, 0, 255, 255]);
    assert_eq!(pixel_at(&stretched, 300, 90, 54), [0, 0, 0, 0]);
    let sheared = render(200, 100, [1., 0., 1., -1., 0., 100.]);
    assert_eq!(pixel_at(&sheared, 200, 80, 50), [0, 0, 255, 255]);
    assert_eq!(pixel_at(&sheared, 200, 80, 53), [0, 0, 0, 0]);
}

fn page_tile(pdf: &[u8], matrix: [f64; 6], height: u32) -> Vec<u8> {
    let mut page = SinglePageSlice::open(pdf.to_vec()).unwrap();
    page.render_tile(256, height, TileBackground::OpaqueWhite, matrix)
        .and_then(Rendered::complete)
        .unwrap()
}

/// Draws the tiles of a view with and without the shared picture.
fn assert_views_match_single_tiles(pdf: Vec<u8>, limit: u8) {
    let mut page = SinglePageSlice::open(pdf.clone()).unwrap();
    let (left, top, width, height) = (20, 10, 700, 500);
    for background in [TileBackground::OpaqueWhite, TileBackground::Transparent] {
        for y in (0..height).step_by(128) {
            for x in (0..width).step_by(128) {
                let (w, h) = ((width - x).min(128), (height - y).min(128));
                let matrix = [
                    7.3,
                    0.,
                    0.,
                    -7.3,
                    -f64::from(left + x),
                    730. - f64::from(top + y),
                ];
                let view = ViewRect {
                    x: -(x as i32),
                    y: -(y as i32),
                    width,
                    height,
                };
                let shared = page
                    .render_view_tile(w, h, background, matrix, view)
                    .and_then(Rendered::complete)
                    .unwrap();
                let single = page
                    .render_tile(w, h, background, matrix)
                    .and_then(Rendered::complete)
                    .unwrap();
                let worst = shared
                    .iter()
                    .zip(&single)
                    .map(|(a, b)| a.abs_diff(*b))
                    .max();
                // A tile's own offset rounds an edge differently at most.
                assert!(worst <= Some(limit), "{x} {y}: {worst:?}");
            }
        }
        // A thumbnail in between leaves the view's picture in place.
        let matrix = [1., 0., 0., -1., 0., 100.];
        let alone = ViewRect {
            x: 0,
            y: 0,
            width: 100,
            height: 100,
        };
        let shared = page
            .render_view_tile(100, 100, background, matrix, alone)
            .and_then(Rendered::complete)
            .unwrap();
        let single = page
            .render_tile(100, 100, background, matrix)
            .and_then(Rendered::complete)
            .unwrap();
        assert!(shared
            .iter()
            .zip(&single)
            .all(|(a, b)| a.abs_diff(*b) <= limit));
        let kept = page.retained_bytes();
        page.release_view();
        assert_eq!(kept - page.retained_bytes(), (width * height * 4) as usize);
    }
    // Whole rows for a job.
    let matrix = [31., 0., 0., -31., 0., 3100.];
    let mut rows = 0;
    page.render_rows(3100, 3100, TileBackground::OpaqueWhite, matrix, |part| {
        let count = part.len() / (3100 * 4);
        let mut matrix = matrix;
        (matrix[4], matrix[5]) = (-1500., matrix[5] - f64::from(rows));
        let single = page_tile(&pdf, matrix, count as u32);
        for (whole, single) in part
            .chunks_exact(3100 * 4)
            .zip(single.chunks_exact(256 * 4))
        {
            let whole = &whole[1500 * 4..1756 * 4];
            assert!(whole
                .iter()
                .zip(single)
                .all(|(a, b)| a.abs_diff(*b) <= limit));
        }
        rows += count as u32;
        Ok::<_, evb_pdf_wasm_support::NativeError>(())
    })
    .unwrap();
    assert_eq!(rows, 3100);
    // A tile outside the kept view, a view too large to keep, and a release.
    let matrix = [7.3, 0., 0., -7.3, 0., 730.];
    let huge = ViewRect {
        x: 0,
        y: 0,
        width: 60_000,
        height: 60_000,
    };
    let tile = page
        .render_view_tile(64, 64, TileBackground::OpaqueWhite, matrix, huge)
        .and_then(Rendered::complete);
    assert_eq!(
        tile.unwrap(),
        page.render_tile(64, 64, TileBackground::OpaqueWhite, matrix)
            .and_then(Rendered::complete)
            .unwrap()
    );
    assert!(page.reuse_with_image_budget(&ImageBudget::new(0, || true)));
    let view = ViewRect {
        x: 0,
        y: 0,
        width: 700,
        height: 500,
    };
    let cancelled = page
        .render_view_tile(64, 64, TileBackground::OpaqueWhite, matrix, view)
        .and_then(Rendered::complete);
    assert_eq!(cancelled.unwrap_err().code, NativeErrorCode::Timeout);
}

#[test]
fn a_view_of_a_drawing_draws_the_same_tiles_as_single_requests() {
    let (mut b, mut ids) = drawing_prefix();
    let form = b.add_obj(stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources << >>",
        b"1 0 1 rg 0 0 10 10 re f",
    ));
    let mut marks = String::from("1 0 0 RG 1 w 1 J [6 4] 0 d ");
    for n in 0..60 {
        marks.push_str(&format!(
            "{n} 0 m {} 100 l S 0 {n} m 100 {} l S ",
            100 - n,
            99 - n
        ));
    }
    marks.push_str("0 0 1 rg 10 30 80 7.5 re f q 5 5 60 60 re W n 3 0 0 3 40 40 cm /Note Do Q [] 0 d 0 0.4 0 RG 3 w 3 91 m 97 12 l S");
    let content = b.add_obj(stream_obj("", marks.as_bytes()));
    ids.push_str(&format!("{content} 0 R"));
    let pdf = finish_drawing(
        b,
        &format!("[{ids}]"),
        &format!("/XObject << /Note {form} 0 R >>"),
    );
    assert_views_match_single_tiles(pdf, 1);
}

#[test]
fn exact_placement_follows_fractional_positions_without_changing_the_default_view() {
    let mut b = MiniPdfBuilder::new();
    let text = b.add_obj(stream_obj("", b"BT /F 12 Tf 5 60 Td (Reading) Tj ET"));
    let pdf = finish_drawing(
        b,
        &format!("{text} 0 R"),
        "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>",
    );
    let mut page = SinglePageSlice::open(pdf).unwrap();
    let white = TileBackground::OpaqueWhite;
    let view = ViewRect {
        x: 0,
        y: 0,
        width: 200,
        height: 200,
    };
    let matrix = [2., 0., 0., -2., 0., 200.];
    let original = page.render_tile(160, 120, white, matrix).unwrap();
    let mut draw = |exact_placement: bool, exact_text: bool, dy: f64| {
        let mut at = matrix;
        at[5] += dy;
        page.render_view_tile(
            160,
            120,
            TileOptions {
                background: white,
                exact_placement,
                fitted_text: !exact_text,
            },
            at,
            view,
        )
        .unwrap()
    };
    assert!(draw(false, false, 0.) == original);
    let exact = draw(true, true, 0.);
    assert!(draw(true, true, 0.4) != exact);
    assert!(
        draw(true, false, 0.) == original,
        "fitted text beside exact scans"
    );
    assert!(draw(false, false, 0.) == original);
}

#[test]
fn a_view_of_an_ordinary_page_draws_the_same_tiles_as_single_requests() {
    let photo = |b: &mut MiniPdfBuilder| {
        let samples: Vec<u8> = (0..40 * 40 * 3).map(|n| (n * 7 % 251) as u8).collect();
        b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Image /Width 40 /Height 40 /ColorSpace /DeviceRGB /BitsPerComponent 8",
            &samples,
        ))
    };
    let shapes = "0.2 0.5 0.9 rg 10 10 m 40 90 60 -20 95 95 c 5 60 l f* /Fade gs 1 0 0 rg 20 20 60 60 re f q 5 40 70 40 re W n 0 g BT /Text 9 Tf 6 52 Td (Views and tiles) Tj ET Q ";
    let resources = "/Font << /Text << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> /ExtGState << /Fade << /ca 0.4 /BM /Multiply >> >>";
    for contents in [
        shapes.to_string(),
        format!("{shapes} q 30 0 0 30 60 5 cm /Photo Do Q"),
        "100 0 0 100 0 0 cm /Photo Do".to_string(),
        format!("q 1 0 0 1 3 4 cm /Note Do Q {shapes}"),
    ] {
        let mut b = MiniPdfBuilder::new();
        let photo = photo(&mut b);
        let note = b.add_obj(stream_obj(
            &format!("/Type /XObject /Subtype /Form /BBox [0 0 90 90] /Group << /S /Transparency >> /Resources << {resources} >>"),
            shapes.as_bytes(),
        ));
        let content = b.add_obj(stream_obj("", contents.as_bytes()));
        let pdf = finish_drawing(
            b,
            &format!("{content} 0 R"),
            &format!("{resources} /XObject << /Photo {photo} 0 R /Note {note} 0 R >>"),
        );
        // Removing the alpha again can double the rounding.
        assert_views_match_single_tiles(pdf, 2);
    }
}

#[test]
fn a_host_with_memory_opens_pages_of_many_instructions_and_objects() {
    let host = || ImageBudget::new(256 << 20, || false).with_content_bytes(64 << 20);
    let draw = |pdf: Vec<u8>| {
        let error = SinglePageSlice::open(pdf.clone()).unwrap_err();
        assert_eq!(error.code, NativeErrorCode::TooLarge);
        SinglePageSlice::open_with_image_budget(pdf, host())
            .unwrap()
            .render_tile(
                100,
                100,
                TileBackground::OpaqueWhite,
                [1., 0., 0., -1., 0., 100.],
            )
            .and_then(Rendered::complete)
            .unwrap()
    };
    // Curved fills are not a drawing the reader can compile.
    let mut fills = b"0 0 1 rg 10 10 m 20 90 80 90 90 10 c f ".to_vec();
    let curve = b"200 200 m 210 220 230 240 250 260 c f ";
    fills.extend(curve.iter().cycle().take(curve.len() * 460_000));
    assert!(fills.len() > evb_pdf_tile::MAX_CONTENT_STREAM_BYTES);
    let tile = draw(drawing_page(&[&fills]));
    assert_eq!(pixel_at(&tile, 100, 50, 60), [0, 0, 255, 255]);

    let mut b = MiniPdfBuilder::new();
    let (mut names, mut contents) = (String::new(), String::new());
    for n in 0..5_000 {
        let form = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 1 1]",
            b"1 0 0 rg 0 0 1 1 re f",
        ));
        names.push_str(&format!("/F{n} {form} 0 R "));
        contents.push_str(&format!("q 1 0 0 1 {} {} cm /F{n} Do Q ", n % 100, n / 100));
    }
    let content = b.add_obj(stream_obj("", contents.as_bytes()));
    let tile = draw(finish_drawing(
        b,
        &format!("{content} 0 R"),
        &format!("/XObject << {names} >>"),
    ));
    assert_eq!(pixel_at(&tile, 100, 99, 51), [255, 0, 0, 255]);
    assert_eq!(pixel_at(&tile, 100, 99, 40), [255, 255, 255, 255]);
}

/// A drawing too large for the default reader that covers the page with
/// `layers` colors, each a run of its own.
fn layered_drawing(layers: usize) -> Vec<u8> {
    let (mut b, mut ids) = drawing_prefix();
    let mut marks = String::from("120 w ");
    for n in 0..layers {
        marks.push_str(&format!("0.{} 0 1 RG 0 50 m 100 50 l S ", n % 10));
    }
    marks.push_str("0 0.5 0 RG 3 w 3 91 m 97 12 l S");
    let content = b.add_obj(stream_obj("", marks.as_bytes()));
    ids.push_str(&format!("{content} 0 R"));
    finish_drawing(b, &format!("[{ids}]"), "")
}

#[test]
fn a_drawing_with_too_many_layers_for_one_tile_is_drawn_in_halves() {
    let mut page = SinglePageSlice::open(layered_drawing(30)).unwrap();
    let matrix = [20., 0., 0., -20., 0., 2000.];
    let whole = page
        .render_tile(2000, 2000, TileBackground::OpaqueWhite, matrix)
        .and_then(Rendered::complete)
        .unwrap();
    for (left, top) in [(0, 0), (900, 900), (1744, 1744)] {
        let mut matrix = matrix;
        matrix[4] -= f64::from(left);
        matrix[5] -= f64::from(top);
        let part = page
            .render_tile(256, 256, TileBackground::OpaqueWhite, matrix)
            .and_then(Rendered::complete)
            .unwrap();
        for (y, row) in part.chunks_exact(256 * 4).enumerate() {
            let start = ((top as usize + y) * 2000 + left as usize) * 4;
            assert_eq!(row, &whole[start..start + row.len()]);
        }
    }
    // The limit still holds for a tile that is small already.
    let error = SinglePageSlice::open(layered_drawing(2000))
        .unwrap()
        .render_tile(2000, 2000, TileBackground::OpaqueWhite, matrix)
        .and_then(Rendered::complete)
        .unwrap_err();
    assert_eq!(error.code, NativeErrorCode::TooLarge);
}

#[test]
fn jobs_open_one_page_beyond_the_default_limits_at_a_time() {
    use std::{sync::mpsc, thread, time::Duration};
    let open = |pdf: Vec<u8>| {
        SinglePageSlice::open_with_image_budget(pdf, ImageBudget::for_job(320 << 20))
    };
    let mut b = MiniPdfBuilder::new();
    let content = b.add_obj(stream_obj("", b"0 0 10 10 re f"));
    let plane = flate_plane(48_000_000, 200);
    let mut pictures = String::from("/XObject <<");
    for n in 0..3 {
        let picture = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Image /Width 4000 /Height 4000 \
             /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode",
            &plane,
        ));
        pictures.push_str(&format!(" /P{n} {picture} 0 R"));
    }
    pictures.push_str(" >>");
    let pictures = finish_drawing(b, &format!("{content} 0 R"), &pictures);
    for pdf in [layered_drawing(1), pictures] {
        let first = open(pdf.clone()).unwrap();
        // An ordinary page does not wait.
        open(drawing_page(&[b"0 0 10 10 re f"])).unwrap();
        let (opened, wait) = mpsc::channel();
        let second = thread::spawn(move || {
            open(pdf).unwrap();
            opened.send(()).unwrap();
        });
        assert!(wait.recv_timeout(Duration::from_millis(500)).is_err());
        drop(first);
        wait.recv_timeout(Duration::from_secs(60)).unwrap();
        second.join().unwrap();
    }
}

#[test]
fn oversized_drawings_count_streams_after_the_size_limit() {
    let (mut b, mut ids) = drawing_prefix();
    let empty = b.add_obj(stream_obj("", b""));
    ids.push_str(&format!("{empty} 0 R ").repeat(200));
    // The first streams already require the drawing compiler. The trailing
    // references still share the ordinary page resource budget.
    let mut states = String::from("/ExtGState <<");
    for n in 0..(evb_pdf_tile::MAX_RESOURCE_OBJECTS - 250) {
        states.push_str(&format!(" /GS{n} << /ca 1 >>"));
    }
    states.push_str(" >>");
    let err = SinglePageSlice::open(finish_drawing(b, &format!("[{ids}]"), &states)).unwrap_err();
    assert_eq!(err.code, NativeErrorCode::TooLarge);
    assert!(err.message.contains("resource graph"));
}

#[test]
fn direct_font_descriptors_have_their_own_resource_identity() {
    let mut b = MiniPdfBuilder::new();
    let content = b.add_obj(stream_obj("", b"BT /F1 12 Tf (X) Tj ET"));
    let data = build_deflate_zero_bomb(evb_pdf_tile::MAX_CONTENT_STREAM_BYTES + 1);
    let font = b.add_obj(stream_obj("/Filter /FlateDecode", &data));
    let res = format!("/Font << /F1 << /Type /Font /Subtype /TrueType /FontDescriptor << /FontFile2 {font} 0 R >> >> >>");
    let err =
        SinglePageSlice::open(finish_drawing(b, &format!("{content} 0 R"), &res)).unwrap_err();
    assert_eq!(err.code, NativeErrorCode::TooLarge);
}

const SCAN_DRAW: &str = "q 100 0 0 100 0 0 cm /Scan Do Q";
fn direct_scan(dict: &str, data: &[u8], draw: &str) -> Vec<u8> {
    scan_pdf(
        &[&scan_image(dict, data)],
        &[draw],
        "/XObject << /Scan 1 0 R >>",
    )
}

#[test]
fn a_reduced_scan_keeps_its_position_against_the_page() {
    let mut data = vec![255; 400 * 400];
    for row in data.chunks_exact_mut(400) {
        row[270..290].fill(0);
    }
    let pdf = direct_scan(
        "/Width 400 /Height 400 /ColorSpace /DeviceGray /BitsPerComponent 8",
        &data,
        "q 100 0 0 100 0 0 cm /Scan Do Q",
    );
    let mut page = SinglePageSlice::open(pdf).unwrap();
    let mut draw = |width: f64, x: f64, exact_placement| {
        let scale = width / 100.;
        let options = TileOptions {
            background: TileBackground::OpaqueWhite,
            exact_placement,
            fitted_text: true,
        };
        page.render_tile(
            width.ceil() as u32,
            1,
            options,
            [scale, 0., 0., -scale, x, width],
        )
        .unwrap()
        .complete()
        .unwrap()
    };
    for width in [400., 200., 100.] {
        assert_eq!(draw(width, 0., false), draw(width, 0., true));
    }
    let width = 151.2;
    let original = draw(width, 0., false);
    for x in [0., 0.37, 0.79] {
        let row = draw(width, x, true);
        let mut mass = 0.;
        let mut moment = 0.;
        for (x, pixel) in row.chunks_exact(4).enumerate() {
            let ink = f64::from(255 - pixel[0]);
            mass += ink;
            moment += ink * (x as f64 + 0.5);
        }
        let center = moment / mass;
        assert!((center - x - width * 0.7).abs() < 0.1, "{x} {center}");
    }
    assert_eq!(original, draw(width, 0., false));
}

#[test]
fn a_jpeg_with_deferred_height_must_fit_its_image_dictionary_before_decoding() {
    let frame = b"\xff\xd8\xff\xc0\x00\x0b\x08\x00\x00\xff\x01\x01\x01\x11\x00\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00\x00\xff\xd9";
    let dict =
        "/Width 128 /Height 128 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode";
    for budget in [
        ImageBudget::new(128 << 20, || false),
        ImageBudget::for_job(320 << 20),
    ] {
        let error =
            SinglePageSlice::open_with_image_budget(direct_scan(dict, frame, SCAN_DRAW), budget)
                .unwrap_err();
        assert_eq!(error.code, NativeErrorCode::InvalidRequest);
        assert!(error.message.contains("JPEG"));
    }
}

#[test]
fn a_jpeg_with_deferred_height_draws_every_row_of_a_real_picture() {
    let original = include_bytes!("fixtures/red-blue-interleaved.jpg");
    let frame = original
        .windows(2)
        .position(|pair| pair == [0xff, 0xc0])
        .unwrap();
    let mut deferred = original.to_vec();
    deferred[frame + 5..frame + 7].fill(0);
    let dict = "/Width 43 /Height 49 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode";
    let render = |bytes: &[u8], budget| {
        let mut page =
            SinglePageSlice::open_with_image_budget(direct_scan(dict, bytes, SCAN_DRAW), budget)
                .unwrap();
        page.render_tile(
            100,
            100,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., 0., 100.],
        )
        .and_then(Rendered::complete)
        .unwrap()
    };
    let reference = render(original, ImageBudget::for_job(320 << 20));
    assert!(pixel_at(&reference, 100, 50, 5)[0] > 200);
    assert!(pixel_at(&reference, 100, 50, 98)[2] > 200);
    for dnl in [true, false] {
        let mut data = deferred.clone();
        if dnl {
            data.splice(data.len() - 2..data.len() - 2, [0xff, 0xdc, 0, 4, 0, 49]);
        }
        for budget in [
            ImageBudget::new(128 << 20, || false),
            ImageBudget::for_job(320 << 20),
        ] {
            let actual = render(&data, budget);
            assert!(actual == reference, "DNL present: {dnl}");
        }
    }
    let mut inconsistent = deferred;
    let end = inconsistent.len() - 2;
    inconsistent.splice(end..end, [0xff, 0xdc, 0, 4, 0, 50]);
    let error = SinglePageSlice::open(direct_scan(dict, &inconsistent, SCAN_DRAW)).unwrap_err();
    assert_eq!(error.code, NativeErrorCode::InvalidRequest);
}

#[test]
fn rgb16_scan_keeps_low_bits_and_carries_across_tiff_differences() {
    let dict = "/Width 5000 /Height 5000 /ColorSpace /DeviceRGB /BitsPerComponent 16 /Filter /FlateDecode /DecodeParms << /Predictor 2 /Columns 5000 /Colors 3 /BitsPerComponent 16 >>";
    let data = compressed_rows(150_000_000, 30_000, |_, row| {
        row.fill(0);
        row[..12].copy_from_slice(&[0, 255, 128, 0, 255, 255, 0, 131, 0, 0, 0, 1]);
    });
    let mut page = SinglePageSlice::open_with_image_budget(
        direct_scan(dict, &data, SCAN_DRAW),
        ImageBudget::new(128 << 20, || false).with_scan_bytes(320 << 20),
    )
    .unwrap();
    let pixels = page
        .render_tile(
            2,
            1,
            TileBackground::OpaqueWhite,
            [50., 0., 0., -50., 0., 5000.],
        )
        .and_then(Rendered::complete)
        .unwrap();
    assert_eq!(pixels, [1, 128, 255, 255, 2, 128, 0, 255]);
}

#[test]
fn desktop_direct_scans_decode_oversized_pages_in_rows() {
    use evb_pdf_tile::ImageBudget;
    for (w, h, cs, bits, value, expected) in [
        (4961, 7016, "/DeviceRGB", 8, 91, [91, 91, 91]),
        (7016, 9920, "/DeviceGray", 8, 103, [103, 103, 103]),
        (7016, 9920, "/DeviceRGB", 8, 145, [145, 145, 145]),
        (4960, 7016, "/DeviceGray", 16, 81, [81, 81, 81]),
        (4960, 7016, "/DeviceCMYK", 8, 0, [255, 255, 255]),
        (
            7016,
            9920,
            "[/Indexed /DeviceRGB 1 <0000002155ac>]",
            8,
            1,
            [33, 85, 172],
        ),
        (9921, 14031, "/DeviceGray", 1, 0x55, [0, 0, 0]),
        (9921, 14031, "/DeviceGray", 8, 77, [77, 77, 77]),
        (8000, 12000, "/DeviceRGB", 8, 119, [119, 119, 119]),
    ] {
        let channels = match cs {
            "/DeviceRGB" => 3,
            "/DeviceCMYK" => 4,
            _ => 1,
        };
        let row = (w * channels * bits as usize).div_ceil(8);
        let dict = format!(
            "/Width {w} /Height {h} /ColorSpace {cs} /BitsPerComponent {bits} /Filter /FlateDecode"
        );
        let pdf = direct_scan(&dict, &flate_plane(row * h, value), SCAN_DRAW);
        assert_eq!(
            SinglePageSlice::open(pdf.clone()).unwrap_err().code,
            NativeErrorCode::TooLarge
        );
        let mut slice = SinglePageSlice::open_with_image_budget(
            pdf,
            ImageBudget::new(128 << 20, || false).with_scan_bytes(320 << 20),
        )
        .unwrap_or_else(|e| panic!("{dict}: {e}"));
        let matrix = [w as f64 / 100., 0., 0., -(h as f64) / 100., -256., 32.];
        let rgba = slice
            .render_tile(128, 32, TileBackground::OpaqueWhite, matrix)
            .and_then(Rendered::complete)
            .unwrap();
        assert_eq!(&rgba[..3], &expected, "{dict}");
        if bits == 1 {
            assert_eq!(&rgba[4..7], &[255; 3]);
        }
    }
}

const MARK_WRAPPER: &str =
    "q 1 0 0 1 0 0 cm 0 0 100 100 re W n\nq 40 40 20 20 re W n 1 0 0 1 0 0 cm /Mark Do Q\nQ\n";

#[test]
fn a_highlight_over_a_streamed_scan_keeps_the_scan_and_the_mark_in_each_tile() {
    let scan = scan_image(
        "/Width 8100 /Height 8000 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /FlateDecode",
        &compressed_rows(1013 * 8000, 1013, |_, row| row[350..].fill(255)),
    );
    let open = |paint: &[u8], resources: &str, draw: &str, budget| {
        let form = stream_obj(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << {resources} >>"
            ),
            paint,
        );
        let pdf = scan_pdf(
            &[&scan, &form],
            &[SCAN_DRAW, draw],
            "/XObject << /Scan 1 0 R /Mark 2 0 R >>",
        );
        SinglePageSlice::open_with_image_budget(pdf, budget)
    };
    let paint = b"/GS gs 1 1 0 rg 40 40 20 20 re f";
    let gs = "/ExtGState << /GS << /BM /Multiply /ca 1 >> >>";
    let draw = MARK_WRAPPER;
    let desktop = || ImageBudget::new(128 << 20, || false).with_scan_bytes(320 << 20);
    for budget in [desktop(), ImageBudget::for_job(320 << 20)] {
        let mut page = open(paint, gs, draw, budget).unwrap();
        let mut joined = Vec::new();
        for y in [100., 50.] {
            let pixels = page
                .render_tile(
                    100,
                    50,
                    TileBackground::OpaqueWhite,
                    [1., 0., 0., -1., 0., y],
                )
                .and_then(Rendered::complete)
                .unwrap();
            let row = if y == 100. { 45 } else { 5 };
            assert_eq!(pixel_at(&pixels, 100, 50, row), [255, 255, 0, 255]);
            assert_eq!(pixel_at(&pixels, 100, 25, row), [0, 0, 0, 255]);
            joined.extend_from_slice(&pixels);
        }
        let mut rows = Vec::new();
        page.render_rows(
            100,
            100,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., 0., 100.],
            |part| {
                rows.extend(part);
                Ok::<_, NativeError>(())
            },
        )
        .unwrap();
        assert_eq!(rows, joined);
    }
    let mut padded = paint.to_vec();
    padded.resize(64 * 1024, b' ');
    let replay = format!(
        "q 1 0 0 1 0 0 cm 0 0 100 100 re W n\n{}Q\n",
        "q 40 40 20 20 re W n 1 0 0 1 0 0 cm /Mark Do Q\n".repeat(257)
    );
    for (ops, res, body) in [
        (b"/Scan Do".as_slice(), "", draw),
        (b"/Scan Do", "/XObject << /Scan 1 0 R >>", draw),
        (b"/Mark Do", "", draw),
        (b"BI /W 1 /H 1 /CS /G /BPC 8 ID x EI", "", draw),
        (paint, gs, "q /Mark Do Q /Scan Do"),
        (
            paint,
            "/ExtGState << /GS << /SMask << /G 2 0 R >> >> >>",
            draw,
        ),
        (&padded, gs, &replay),
    ] {
        assert_eq!(
            open(ops, res, body, desktop()).unwrap_err().code,
            NativeErrorCode::TooLarge
        );
    }
}

#[test]
fn a_markup_appearance_over_a_streamed_scan_admits_underlines_and_nested_forms() {
    let scan = scan_image(
        "/Width 8100 /Height 8000 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /FlateDecode",
        &compressed_rows(1013 * 8000, 1013, |_, row| row[350..].fill(255)),
    );
    let desktop = || ImageBudget::new(128 << 20, || false).with_scan_bytes(320 << 20);
    let gs = "/ExtGState << /GS << /Type /ExtGState /BM /Multiply /CA 1 /ca 1 >> >>";

    // EVB Viewer Underline / StrikeOut / Squiggly appearance uses bounded w/J/j/S.
    let underline_form = stream_obj(
        &format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << {gs} >>"),
        b"q /GS gs 1 0 0 RG 1 J 1 j 4 w 40 50 m 60 50 l S Q",
    );
    let underline_pdf = scan_pdf(
        &[&scan, &underline_form],
        &[SCAN_DRAW, MARK_WRAPPER],
        "/XObject << /Scan 1 0 R /Mark 2 0 R >>",
    );
    for budget in [desktop(), ImageBudget::for_job(320 << 20)] {
        let mut page = SinglePageSlice::open_with_image_budget(underline_pdf.clone(), budget)
            .expect("bounded underline over scan should open");
        let pixels = page
            .render_tile(
                100,
                100,
                TileBackground::OpaqueWhite,
                [1., 0., 0., -1., 0., 100.],
            )
            .and_then(Rendered::complete)
            .unwrap();
        assert_eq!(pixel_at(&pixels, 100, 50, 50), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&pixels, 100, 25, 50), [0, 0, 0, 255]);
    }

    // Isolated wrappers with NoRotate counter-rotation matrices at 90/180/270 deg.
    let highlight_form = stream_obj(
        &format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << {gs} >>"),
        b"q /GS gs 1 1 0 rg 40 40 20 20 re f Q",
    );
    for (angle, rot) in [
        (0, ""),
        (90, "0 1 -1 0 100 20 cm "),
        (180, "-1 0 0 -1 80 120 cm "),
        (270, "0 -1 1 0 -20 100 cm "),
    ] {
        let wrapper = format!(
            "q 1 0 0 1 0 0 cm 0 0 100 100 re W n\nq {rot}40 40 20 20 re W n 1 0 0 1 0 0 cm /Mark Do Q\nQ\n"
        );
        let pdf = scan_pdf(
            &[&scan, &highlight_form],
            &[SCAN_DRAW, wrapper.as_str()],
            "/XObject << /Scan 1 0 R /Mark 2 0 R >>",
        );
        SinglePageSlice::open_with_image_budget(pdf, desktop())
            .unwrap_or_else(|e| panic!("rotation {angle} wrapper should open: {e}"));
    }

    // One-level nested Form highlight (as emitted by some PDF editors).
    let inner = stream_obj(
        &format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << {gs} >>"),
        b"q /GS gs 1 1 0 rg 40 40 20 20 re f Q",
    );
    let outer = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /XObject << /Fm0 3 0 R >> >>",
        b"q /Fm0 Do Q",
    );
    let nested_pdf = scan_pdf(
        &[&scan, &outer, &inner],
        &[SCAN_DRAW, MARK_WRAPPER],
        "/XObject << /Scan 1 0 R /Mark 2 0 R >>",
    );
    let mut nested = SinglePageSlice::open_with_image_budget(nested_pdf, desktop())
        .expect("1-level nested highlight form should open");
    let pixels = nested
        .render_tile(
            100,
            100,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., 0., 100.],
        )
        .and_then(Rendered::complete)
        .unwrap();
    assert_eq!(pixel_at(&pixels, 100, 50, 50), [255, 255, 0, 255]);

    // Unmarked page without a highlight renders identically across budgets.
    let unmarked_pdf = scan_pdf(&[&scan], &[SCAN_DRAW], "/XObject << /Scan 1 0 R >>");
    let render_unmarked = |budget| {
        let mut page = SinglePageSlice::open_with_image_budget(unmarked_pdf.clone(), budget)
            .expect("unmarked scan should open");
        page.render_tile(
            100,
            100,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., 0., 100.],
        )
        .and_then(Rendered::complete)
        .unwrap()
    };
    let desktop_px = render_unmarked(desktop());
    let job_px = render_unmarked(ImageBudget::for_job(320 << 20));
    assert_eq!(desktop_px, job_px);
    assert_eq!(pixel_at(&desktop_px, 100, 50, 50), [255, 255, 255, 255]);
    assert_eq!(pixel_at(&desktop_px, 100, 25, 50), [0, 0, 0, 255]);
}

#[test]
fn a_hostile_appearance_beside_a_streamed_scan_is_refused() {
    let scan = scan_image(
        "/Width 8100 /Height 8000 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /FlateDecode",
        &compressed_rows(1013 * 8000, 1013, |_, row| row[350..].fill(255)),
    );
    let desktop = || ImageBudget::new(128 << 20, || false).with_scan_bytes(320 << 20);
    let gs = "/ExtGState << /GS << /BM /Multiply /ca 1 >> >>";
    let open = |extra_dict: &str, paint: &[u8], resources: &str, draw: &str| {
        let form = stream_obj(
            &format!("/Type /XObject /Subtype /Form {extra_dict} /Resources << {resources} >>"),
            paint,
        );
        let pdf = scan_pdf(
            &[&scan, &form],
            &[SCAN_DRAW, draw],
            "/XObject << /Scan 1 0 R /Mark 2 0 R >>",
        );
        SinglePageSlice::open_with_image_budget(pdf, desktop())
    };
    let bbox = "/BBox [0 0 100 100]";
    let deep_q = format!(
        "{} 1 1 0 rg 40 40 20 20 re f {}",
        "q ".repeat(16),
        "Q ".repeat(16)
    );
    let many_zero_draws = format!(
        "q 1 0 0 1 0 0 cm 0 0 100 100 re W n\n{}Q\n",
        "q 40 40 20 20 re W n 1 0 0 1 0 0 cm /Mark Do Q\n".repeat(513)
    );
    let many_segments = "40 40 20 20 re f ".repeat(2100);
    let cases: [(&str, &str, &[u8], &str, &str); 15] = [
        (
            "many saved states",
            bbox,
            deep_q.as_bytes(),
            gs,
            MARK_WRAPPER,
        ),
        (
            "unclosed saved state",
            bbox,
            b"q 1 1 0 rg 40 40 20 20 re f",
            gs,
            MARK_WRAPPER,
        ),
        (
            "long dash array",
            bbox,
            b"[1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1] 0 d 40 40 m 60 60 l S",
            gs,
            MARK_WRAPPER,
        ),
        (
            "extgstate dash array",
            bbox,
            b"/GS gs 40 40 m 60 60 l S",
            "/ExtGState << /GS << /D [[1 1 1 1 1 1 1 1] 0] >> >>",
            MARK_WRAPPER,
        ),
        (
            "extgstate stroke setting",
            bbox,
            b"/GS gs 40 40 m 60 60 l S",
            "/ExtGState << /GS << /LW 2 >> >>",
            MARK_WRAPPER,
        ),
        (
            "miter limit",
            bbox,
            b"10 M 40 40 m 60 60 l S",
            gs,
            MARK_WRAPPER,
        ),
        (
            "nonzero clip",
            bbox,
            b"40 40 20 20 re W n 1 1 0 rg 40 40 20 20 re f",
            gs,
            MARK_WRAPPER,
        ),
        (
            "evenodd clip",
            bbox,
            b"40 40 20 20 re W* n 1 1 0 rg 40 40 20 20 re f",
            gs,
            MARK_WRAPPER,
        ),
        (
            "zero-byte form repeated",
            bbox,
            b"",
            "",
            many_zero_draws.as_str(),
        ),
        (
            "huge bbox",
            "/BBox [0 0 1000000 100]",
            b"1 1 0 rg 40 40 20 20 re f",
            gs,
            MARK_WRAPPER,
        ),
        (
            "non-finite bbox",
            "/BBox [0 0 9999999999999999999999999999999999999999.0 100]",
            b"1 1 0 rg 40 40 20 20 re f",
            gs,
            MARK_WRAPPER,
        ),
        (
            "huge matrix",
            "/BBox [0 0 100 100] /Matrix [100000 0 0 100000 0 0]",
            b"1 1 0 rg 40 40 20 20 re f",
            gs,
            MARK_WRAPPER,
        ),
        (
            "non-finite matrix",
            "/BBox [0 0 100 100] /Matrix [9999999999999999999999999999999999999999.0 0 0 1 0 0]",
            b"1 1 0 rg 40 40 20 20 re f",
            gs,
            MARK_WRAPPER,
        ),
        (
            "chained cm overflow",
            bbox,
            b"100 0 0 100 0 0 cm 100 0 0 100 0 0 cm 1 1 0 rg 0 0 1 1 re f",
            gs,
            MARK_WRAPPER,
        ),
        (
            "excessive path segments",
            bbox,
            many_segments.as_bytes(),
            gs,
            MARK_WRAPPER,
        ),
    ];
    let mut accepted = Vec::new();
    for (label, extra_dict, paint, res, draw) in cases {
        match open(extra_dict, paint, res, draw) {
            Ok(_) => accepted.push(label),
            Err(err) => assert_eq!(err.code, NativeErrorCode::TooLarge, "{label}"),
        }
    }
    assert!(
        accepted.is_empty(),
        "hostile appearances unexpectedly accepted: {accepted:?}"
    );

    // Deeper nested Forms (> 2 levels) are also refused.
    let level3 = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100]",
        b"1 1 0 rg 40 40 20 20 re f",
    );
    let level2 = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /XObject << /L3 4 0 R >> >>",
        b"/L3 Do",
    );
    let level1 = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /XObject << /L2 3 0 R >> >>",
        b"/L2 Do",
    );
    let deep_nested = scan_pdf(
        &[&scan, &level1, &level2, &level3],
        &[SCAN_DRAW, MARK_WRAPPER],
        "/XObject << /Scan 1 0 R /Mark 2 0 R >>",
    );
    assert_eq!(
        SinglePageSlice::open_with_image_budget(deep_nested, desktop())
            .unwrap_err()
            .code,
        NativeErrorCode::TooLarge
    );
}

#[test]
fn a_foreign_form_or_unbounded_caller_state_beside_a_scan_is_refused() {
    let scan = scan_image(
        "/Width 8100 /Height 8000 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /FlateDecode",
        &compressed_rows(1013 * 8000, 1013, |_, row| row[350..].fill(255)),
    );
    let desktop = || ImageBudget::new(128 << 20, || false).with_scan_bytes(320 << 20);
    let simple_form = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>",
        b"1 0 0 RG 40 50 m 60 50 l S",
    );
    let scaled_form = stream_obj(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Matrix [100 0 0 100 0 0] /Resources << >>",
        b"1 1 0 rg 0 0 1 1 re f",
    );
    let cases: [(&str, &[u8], &str, &str, &str); 11] = [
        (
            "bare foreign form",
            &simple_form,
            SCAN_DRAW,
            "q /Mark Do Q",
            "",
        ),
        (
            "foreign form under huge caller matrix",
            &simple_form,
            SCAN_DRAW,
            "q 100000 0 0 100000 0 0 cm /Mark Do Q",
            "",
        ),
        (
            "foreign form under huge caller line width",
            &simple_form,
            SCAN_DRAW,
            "q 5000 w /Mark Do Q",
            "",
        ),
        (
            "root-level line width before wrapper",
            &simple_form,
            SCAN_DRAW,
            "5000 w q 1 0 0 1 0 0 cm 0 0 100 100 re W n q 40 40 20 20 re W n 1 0 0 1 0 0 cm /Mark Do Q Q",
            "",
        ),
        (
            "line width inside wrapper frame",
            &simple_form,
            SCAN_DRAW,
            "q 1 0 0 1 0 0 cm 0 0 100 100 re W n q 5000 w 40 40 20 20 re W n 1 0 0 1 0 0 cm /Mark Do Q Q",
            "",
        ),
        (
            "foreign form inside scan block",
            &simple_form,
            "q 100 0 0 100 0 0 cm /Scan Do /Mark Do Q",
            "",
            "",
        ),
        (
            "huge placement matrix in wrapper",
            &simple_form,
            SCAN_DRAW,
            "q 1 0 0 1 0 0 cm 0 0 100 100 re W n q 40 40 20 20 re W n 100000 0 0 100000 0 0 cm /Mark Do Q Q",
            "",
        ),
        (
            "composed placement plus form matrix overflow",
            &scaled_form,
            SCAN_DRAW,
            "q 1 0 0 1 0 0 cm 0 0 100 100 re W n q 40 40 20 20 re W n 100 0 0 100 0 0 cm /Mark Do Q Q",
            "",
        ),
        (
            "wrapper extgstate line width",
            &simple_form,
            SCAN_DRAW,
            "q 1 0 0 1 0 0 cm 0 0 100 100 re W n q /Bad gs 40 40 20 20 re W n 1 0 0 1 0 0 cm /Mark Do Q Q",
            "/ExtGState << /Bad << /LW 5000 >> >>",
        ),
        (
            "stack underflow before wrapper",
            &simple_form,
            "q 100 0 0 100 0 0 cm /Scan Do Q Q",
            MARK_WRAPPER,
            "",
        ),
        (
            "unused foreign form on unmarked scan",
            &simple_form,
            SCAN_DRAW,
            "",
            "",
        ),
    ];
    let mut accepted = Vec::new();
    for (label, form, s1, s2, extra_res) in cases {
        let res = format!("/XObject << /Scan 1 0 R /Mark 2 0 R >> {extra_res}");
        let pdf = scan_pdf(&[&scan, form], &[s1, s2], &res);
        match SinglePageSlice::open_with_image_budget(pdf, desktop()) {
            Ok(_) => accepted.push(label),
            Err(err) => assert_eq!(err.code, NativeErrorCode::TooLarge, "{label}"),
        }
    }
    assert!(
        accepted.is_empty(),
        "foreign/caller-state cases unexpectedly accepted: {accepted:?}"
    );
}

#[test]
fn a_large_flate_picture_inside_a_form_takes_the_memory_a_job_gives() {
    let plane = flate_plane(6000 * 4000 * 3, 0);
    let pdf = placed_photo(&plane, None);
    let error =
        SinglePageSlice::open_with_image_budget(pdf.clone(), ImageBudget::for_job(256 << 20))
            .unwrap_err();
    assert_eq!(error.code, NativeErrorCode::TooLarge);
    for budget in [
        ImageBudget::for_job(320 << 20),
        // A caller with an explicit byte budget for pictures reads it in rows.
        ImageBudget::new(96_000_000, || false),
    ] {
        SinglePageSlice::open_with_image_budget(pdf.clone(), budget).expect("placed photo");
    }
}

#[test]
fn desktop_direct_scans_check_dimensions_and_each_draw() {
    use evb_pdf_tile::ImageBudget;
    const DICT: &str =
        "/Width 5000 /Height 6500 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode";
    const LEN: usize = 5000 * 6500 * 3;
    let open = |dict: &str, data: &[u8], draw: &str, limit| {
        SinglePageSlice::open_with_image_budget(
            direct_scan(dict, data, draw),
            ImageBudget::new(128 << 20, || false).with_scan_bytes(limit),
        )
    };
    let bad = |dict: &str, data: &[u8], draw: &str, limit| {
        assert_eq!(
            open(dict, data, draw, limit).unwrap_err().code,
            NativeErrorCode::TooLarge
        );
    };
    let good = flate_plane(LEN, 0);
    open(DICT, &good, SCAN_DRAW, LEN).unwrap();
    bad(DICT, &good, SCAN_DRAW, LEN - 1);
    bad(DICT, &good, "/Scan Do /Scan Do", 2 * LEN);
    bad(DICT, &good, "", LEN);
    for extra in [
        "/Mask [0 0 0 0 0 0]",
        "/ImageMask true",
        "/W 10",
        "/DecodeParms << /Predictor 15 /Columns 5000 /Colors 2 >>",
    ] {
        bad(&format!("{DICT} {extra}"), &good, SCAN_DRAW, LEN);
    }
}

#[test]
fn desktop_direct_scans_preserve_png_history_and_stop_at_a_bad_predictor() {
    use evb_pdf_tile::ImageBudget;
    const ROW: usize = 4000 * 3 + 1;
    const LEN: usize = ROW * 8050;
    let dict = "/Width 4000 /Height 8050 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter [/FlateDecode] /DecodeParms [<< /Predictor 15 /Colors 3 /Columns 4000 >>]";
    let png = |last| {
        compressed_rows(LEN, ROW, |y, row| {
            row[0] = if y == 0 {
                0
            } else if y == 8049 {
                last
            } else {
                2
            };
            row[1..].fill(if y == 0 { 96 } else { 1 });
        })
    };
    let mut slice = SinglePageSlice::open_with_image_budget(
        direct_scan(dict, &png(2), SCAN_DRAW),
        ImageBudget::new(128 << 20, || false).with_scan_bytes(LEN),
    )
    .unwrap();
    // Render the last rows first. The Up predictor depends on every earlier row.
    let rgba = slice
        .render_tile(
            32,
            32,
            TileBackground::OpaqueWhite,
            [40., 0., 0., -80.5, -128., 32.],
        )
        .and_then(Rendered::complete)
        .unwrap();
    for y in 0..32 {
        let expected = (96 + 8050 - 32 + y) as u8;
        assert_eq!(
            pixel_at(&rgba, 32, 4, y),
            [expected, expected, expected, 255]
        );
    }
    let mut damaged = SinglePageSlice::open_with_image_budget(
        direct_scan(dict, &png(5), SCAN_DRAW),
        ImageBudget::new(128 << 20, || false).with_scan_bytes(LEN),
    )
    .unwrap();
    let last_rows = damaged
        .render_tile(
            32,
            32,
            TileBackground::OpaqueWhite,
            [40., 0., 0., -80.5, -128., 32.],
        )
        .map(partly)
        .unwrap();
    assert_eq!(last_rows[..31 * 32 * 4], rgba[..31 * 32 * 4]);
    assert_eq!(pixel_at(&last_rows, 32, 4, 31), [255; 4]);
}

#[test]
fn desktop_scan_reads_only_the_bound_range_and_reuses_it_across_tiles() {
    use evb_pdf_tile::ImageBudget;
    use std::{cell::Cell, rc::Rc};

    const DICT: &str =
        "/Width 5000 /Height 6500 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode";
    let data = Rc::new(flate_plane(5000 * 6500 * 3, 53));
    let reads = Rc::new(Cell::new(0));
    let limit = || ImageBudget::new(128 << 20, || false).with_scan_bytes(128 << 20);
    let source = |object, len| {
        let data = data.clone();
        let reads = reads.clone();
        limit().with_file_scan(object, len, move |offset, buf| {
            assert!(!buf.is_empty() && buf.len() <= 64 * 1024);
            let pos = offset as usize;
            buf.copy_from_slice(&data[pos..pos + buf.len()]);
            reads.set(reads.get() + 1);
            Ok(())
        })
    };
    let pdf = direct_scan(DICT, &[], SCAN_DRAW);
    let open = |budget| SinglePageSlice::open_with_image_budget(pdf.clone(), budget);
    let mut page = open(source(1, data.len())).unwrap();
    assert!(!page.reuse_with_image_budget(&ImageBudget::new(128 << 20, || false)));
    assert!(reads.get() > 1);
    for x in [0., -512.] {
        assert!(page.reuse_with_image_budget(&limit()));
        let rgba = page
            .render_tile(
                32,
                32,
                TileBackground::OpaqueWhite,
                [50., 0., 0., -65., x, 32.],
            )
            .and_then(Rendered::complete)
            .unwrap();
        assert!(rgba.chunks_exact(4).all(|p| p == [53, 53, 53, 255]));
    }
    assert_eq!(reads.get(), data.len().div_ceil(64 * 1024) * 3);
    assert_eq!(
        open(source(2, data.len())).unwrap_err().code,
        NativeErrorCode::DamagedImage
    );
    open(source(1, data.len() - 1)).unwrap();
    let fail = limit().with_file_scan(1, data.len(), |_, _| {
        Err(std::io::ErrorKind::UnexpectedEof.into())
    });
    assert_eq!(open(fail).unwrap_err().code, NativeErrorCode::Io);
    let cancelled = ImageBudget::new(128 << 20, || true).with_scan_bytes(128 << 20);
    assert!(page.reuse_with_image_budget(&cancelled));
    assert_eq!(
        page.render_tile(
            32,
            32,
            TileBackground::OpaqueWhite,
            [50., 0., 0., -65., 0., 32.]
        )
        .and_then(Rendered::complete)
        .unwrap_err()
        .code,
        NativeErrorCode::Timeout
    );
    let replacement = source(1, data.len());
    assert!(!page.reuse_with_image_budget(&replacement));
}

#[test]
fn desktop_direct_scans_bound_hostile_file_ranges_before_reading() {
    use evb_pdf_tile::ImageBudget;
    for (w, h, len) in [
        (u32::MAX, 2, 1024),
        (65_535, 65_535, 1024),
        (5000, 6500, (320 << 20) + 1),
        // Refused for its pixels, then for its unpacked bytes.
        (12_700, 12_700, 1024),
        (9921, 14031, 1024),
    ] {
        let dict = format!("/Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode");
        let budget = ImageBudget::new(128 << 20, || false)
            .with_scan_bytes(320 << 20)
            .with_file_scan(1, len, |_, _| panic!("read a refused range"));
        let error =
            SinglePageSlice::open_with_image_budget(direct_scan(&dict, &[], SCAN_DRAW), budget)
                .unwrap_err();
        assert_eq!(error.code, NativeErrorCode::TooLarge);
    }
}

#[test]
fn desktop_scan_predictors_use_the_same_samples_for_every_filter() {
    use evb_pdf_tile::ImageBudget;
    // Exercise the actual streaming decoder using small synthetic file
    // ranges. The first pixel and first row have no left or upper neighbor.
    let w = 93;
    let h = 89;
    let stride = w * 3;
    let samples: Vec<u8> = (0..stride * h)
        .map(|i| ((i * 73) ^ (i / 5)) as u8)
        .collect();
    let mut reference = None;
    for predictor in [1, 2, 15] {
        let png = predictor == 15;
        let row = stride + usize::from(png);
        let data = compressed_rows(row * h, row, |y, line| {
            let tag = if png { y % 5 } else { predictor - 1 };
            if png {
                line[0] = tag as u8;
            }
            for x in 0..stride {
                let i = y * stride + x;
                let a = if x < 3 { 0 } else { samples[i - 3] };
                let b = if y == 0 { 0 } else { samples[i - stride] };
                let c = if x < 3 || y == 0 {
                    0
                } else {
                    samples[i - stride - 3]
                };
                let predicted = match tag {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                    4 => {
                        let target = i32::from(a) + i32::from(b) - i32::from(c);
                        [a, b, c]
                            .into_iter()
                            .min_by_key(|&v| target.abs_diff(i32::from(v)))
                            .unwrap()
                    }
                    _ => unreachable!(),
                };
                line[x + usize::from(png)] = samples[i].wrapping_sub(predicted);
            }
        });
        let dict = format!("/Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /DecodeParms << /Predictor {predictor} /Columns {w} /Colors 3 >>");
        let budget = ImageBudget::new(128 << 20, || false)
            .with_scan_bytes(320 << 20)
            .with_file_scan(1, data.len(), move |pos, dst| {
                let start = pos as usize;
                dst.copy_from_slice(&data[start..start + dst.len()]);
                Ok(())
            });
        let mut scan =
            SinglePageSlice::open_with_image_budget(direct_scan(&dict, &[], SCAN_DRAW), budget)
                .unwrap();
        let pixels = scan
            .render_tile(
                41,
                37,
                TileBackground::OpaqueWhite,
                [0.7, 0., 0., -0.72, -9., 47.],
            )
            .and_then(Rendered::complete)
            .unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&pixels, expected);
        } else {
            let mut ordinary = SinglePageSlice::open(direct_scan(
                &dict,
                &compressed_rows(samples.len(), stride, |y, out| {
                    out.copy_from_slice(&samples[y * stride..(y + 1) * stride])
                }),
                SCAN_DRAW,
            ))
            .unwrap();
            let control = ordinary
                .render_tile(
                    41,
                    37,
                    TileBackground::OpaqueWhite,
                    [0.7, 0., 0., -0.72, -9., 47.],
                )
                .and_then(Rendered::complete)
                .unwrap();
            assert_eq!(pixels, control);
            reference = Some(pixels);
        }
    }
}

/// Synthetic pictures: file name, side in pixels, dictionary, and the length
/// of an end marker that a writer may leave out.
const CODECS: &[(&str, u32, &str, usize)] = &[
    (
        "g4.fax",
        256,
        "/ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 256 >>",
        0,
    ),
    (
        "g3-1d.fax",
        256,
        "/ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K 0 /Columns 256 >>",
        0,
    ),
    (
        "g3-2d.fax",
        256,
        "/ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K 4 /Columns 256 >>",
        0,
    ),
    (
        "generic.jb2",
        256,
        "/ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /JBIG2Decode",
        0,
    ),
    (
        "symbols.jb2",
        256,
        "/ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /JBIG2Decode /DecodeParms << /JBIG2Globals 1 0 R >>",
        0,
    ),
    (
        "base.jpg",
        128,
        "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
        2,
    ),
    (
        "prog.jpg",
        128,
        "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
        // Without it nobody can tell that all scans are there.
        0,
    ),
    ("one.jp2", 128, "/Filter /JPXDecode", 2),
    ("tiles.j2k", 128, "/Filter /JPXDecode", 2),
];

fn codec_data(name: &str) -> Vec<u8> {
    read_fixture(&format!("crates/pdf-tile/tests/fixtures/codecs/{name}"))
}

/// Whether a job may write the page. Every way to draw it must agree.
fn job_accepts(pdf: Vec<u8>) -> bool {
    let mut page =
        SinglePageSlice::open_with_image_budget(pdf, evb_pdf_tile::ImageBudget::for_job(320 << 20))
            .unwrap();
    let matrix = [1., 0., 0., -1., 0., 100.];
    let white = TileBackground::OpaqueWhite;
    let mut whole = || match page
        .render_tile(100, 100, white, matrix)
        .unwrap()
        .complete()
    {
        Ok(_) => true,
        Err(error) => {
            assert_eq!(error.code, NativeErrorCode::DamagedImage);
            false
        }
    };
    let first = whole();
    // The second time the page has its pictures and its verdict already.
    assert_eq!(whole(), first);
    let rows = page.render_rows(100, 100, white, matrix, |_| Ok::<_, NativeError>(()));
    assert_eq!(rows.is_ok(), first);
    first
}

fn codec_page(side: u32, dict: &str, data: &[u8], globals: &[u8]) -> Vec<u8> {
    let image = scan_image(&format!("/Width {side} /Height {side} {dict}"), data);
    scan_pdf(
        &[&stream_obj("", globals), &image],
        &[SCAN_DRAW],
        "/XObject << /Scan 2 0 R >>",
    )
}

#[test]
fn a_job_refuses_a_picture_whose_codec_ran_out_of_data() {
    let globals = codec_data("symbols.globals");
    for (name, side, dict, marker) in CODECS {
        let data = codec_data(name);
        let accepts = |data: &[u8]| job_accepts(codec_page(*side, dict, data, &globals));
        assert!(accepts(&data), "{name}");
        assert!(
            accepts(&data[..data.len() - marker]),
            "{name}: no end marker"
        );
        assert!(accepts(&[&data, b"\r\n".as_slice()].concat()), "{name}");
        for percent in [10, 30, 50, 70, 90, 98] {
            let cut = &data[..data.len() * percent / 100];
            assert!(!accepts(cut), "{name}: {percent} %");
        }
        // The page does not show it, so the page lacks nothing.
        let cut = scan_image(
            &format!("/Width {side} /Height {side} {dict}"),
            &data[..data.len() / 2],
        );
        let hidden = scan_pdf(
            &[&stream_obj("", &globals), &cut],
            &[""],
            "/XObject << /Scan 2 0 R >>",
        );
        assert!(job_accepts(hidden), "{name}: not drawn");
    }
    let (_, side, dict, _) = CODECS[4];
    let cut = codec_page(
        side,
        dict,
        &codec_data("symbols.jb2"),
        &globals[..globals.len() / 2],
    );
    assert!(!job_accepts(cut), "shared symbols");
}

#[test]
fn a_job_with_its_own_decoder_gets_the_same_verdict() {
    let (width, height) = (128, 128);
    let judge = |name: &str, data: &[u8]| match name {
        "g4.fax" => CodecData::Group4 {
            data,
            columns: 256,
            rows: 256,
        }
        .is_cut(),
        "base.jpg" | "prog.jpg" => CodecData::Jpeg {
            data,
            width,
            height,
        }
        .is_cut(),
        _ => CodecData::Jpx(data).is_cut(),
    };
    for name in ["g4.fax", "base.jpg", "prog.jpg", "one.jp2", "tiles.j2k"] {
        let data = codec_data(name);
        assert!(!judge(name, &data), "{name}");
        for percent in [50, 90] {
            assert!(judge(name, &data[..data.len() * percent / 100]), "{name}");
        }
    }
}

/// The verdict on a JPEG in a job. `Err` tells that rows are missing, `Ok(true)`
/// that detail may be.
fn jpeg_verdict(jpeg: &[u8], (width, height): (u32, u32)) -> Result<bool, ()> {
    let image = scan_image(
        &format!("/Width {width} /Height {height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode"),
        jpeg,
    );
    let page = scan_pdf(&[&image], &[SCAN_DRAW], "/XObject << /Scan 1 0 R >>");
    let accepted = job_accepts(page.clone());
    let mut page = SinglePageSlice::open_with_image_budget(
        page,
        evb_pdf_tile::ImageBudget::for_job(320 << 20),
    )
    .unwrap();
    assert!(!page.may_lack_detail());
    let (white, matrix) = (TileBackground::OpaqueWhite, [1., 0., 0., -1., 0., 100.]);
    let _ = page.render_tile(100, 100, white, matrix).unwrap();
    let data = CodecData::Jpeg {
        data: jpeg,
        width,
        height,
    };
    assert_eq!(!data.is_cut(), accepted);
    assert_eq!(data.may_lack_detail(), page.may_lack_detail());
    if accepted {
        Ok(page.may_lack_detail())
    } else {
        assert!(!page.may_lack_detail());
        Err(())
    }
}

fn jpeg_is_whole(jpeg: &[u8], size: (u32, u32)) -> bool {
    jpeg_verdict(jpeg, size) == Ok(false)
}

/// A name, the JPEG, its size, where a cut loses rows, and where it may cost no
/// more than detail.
type CutCase<'a> = (&'a str, &'a [u8], (u32, u32), &'a [usize], &'a [usize]);

#[test]
fn an_end_marker_does_not_make_a_cut_jpeg_whole() {
    let (base, progressive) = (codec_data("base.jpg"), codec_data("prog.jpg"));
    let (spectral, gray) = (codec_data("spectral.jpg"), codec_data("prog-gray.jpg"));
    let small = (43, 49);
    // A cut between two scans of a progressive picture is also what a whole
    // file looks like whose encoder left out the detail. A scan that only adds
    // bits (from 2744 in the first progressive one) is not followed. A cut in a
    // table (3934 in the gray one) hides the end marker.
    let cases: [CutCase; 8] = [
        (
            "base",
            &base,
            (128, 128),
            &[900, 2000, 3700, 6000, 7180],
            &[],
        ),
        (
            "progressive",
            &progressive,
            (128, 128),
            &[300, 456, 900, 1322, 1356, 1389, 2000, 2707],
            &[458, 487, 1346, 1379, 1426, 2744, 3400, 4069, 4153, 4233],
        ),
        // This one sends the color at once and then all detail of a component.
        (
            "progressive without later bits",
            &spectral,
            (128, 128),
            &[314, 485, 3628, 6686],
            &[487, 536, 6710, 6743],
        ),
        (
            "gray progressive",
            &gray,
            (128, 128),
            &[257, 815, 1911, 3934],
            &[374, 1247, 2565, 3232, 3968],
        ),
        (
            "interleaved",
            include_bytes!("fixtures/red-blue-interleaved.jpg"),
            small,
            &[320, 347, 370],
            &[],
        ),
        (
            "planar",
            include_bytes!("fixtures/red-blue-planar.jpg"),
            small,
            &[262, 285, 360, 372, 447],
            &[],
        ),
        (
            "mixed, with restarts",
            include_bytes!("fixtures/red-blue-mixed.jpg"),
            small,
            &[350, 397, 480],
            &[],
        ),
        (
            "restarts",
            include_bytes!("fixtures/red-blue-restart.jpg"),
            small,
            &[300, 357, 440, 461, 545],
            &[],
        ),
    ];
    for (name, jpeg, size, cuts, doubtful) in cases {
        assert!(jpeg_is_whole(jpeg, size), "{name}");
        // Bytes that do not belong there cost nothing.
        let header = 4 + usize::from(jpeg[5]);
        let odd = [&jpeg[..header], &[0x11; 8], &jpeg[header..]].concat();
        assert!(jpeg_is_whole(&odd, size), "{name}: odd header");
        let closed = |cut| [&jpeg[..cut], &[0xff, 0xd9]].concat();
        for &cut in cuts {
            assert_eq!(jpeg_verdict(&closed(cut), size), Err(()), "{name}: {cut}");
        }
        for &cut in doubtful {
            assert_eq!(jpeg_verdict(&closed(cut), size), Ok(true), "{name}: {cut}");
        }
    }
}

#[test]
fn a_jpeg_that_lost_whole_scans_is_cut() {
    // The first scan holds one or two of the three components. The decoder is
    // content when the data ends behind it, and draws false colors.
    let whole = |jpeg: &[u8]| jpeg_is_whole(jpeg, (43, 49));
    for jpeg in [
        include_bytes!("fixtures/red-blue-planar.jpg").as_slice(),
        include_bytes!("fixtures/red-blue-mixed.jpg").as_slice(),
    ] {
        assert!(whole(jpeg));
        let scans: Vec<_> = (0..jpeg.len() - 1)
            .filter(|&at| jpeg[at..].starts_with(&[0xff, 0xda]))
            .collect();
        assert!(scans.len() > 1);
        for next in &scans[1..] {
            // A table segment may stand between two scans.
            for cut in next - 40..=*next {
                assert!(!whole(&jpeg[..cut]), "{cut}");
            }
        }
    }
    // One scan with all components may lack its end marker.
    let single = include_bytes!("fixtures/red-blue-interleaved.jpg").as_slice();
    assert!(whole(&single[..single.len() - 2]));
}

#[test]
fn a_fax_that_its_encoder_closed_early_is_whole() {
    let closed = |end: &[u8]| [&codec_data("g4.fax"), end].concat();
    let dict = "/ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 256 >>";
    let accepts = |height: u32, data: &[u8]| {
        let image = scan_image(&format!("/Width 256 /Height {height} {dict}"), data);
        job_accepts(scan_pdf(
            &[&image],
            &[SCAN_DRAW],
            "/XObject << /Scan 1 0 R >>",
        ))
    };
    let end = [0x00, 0x10, 0x01];
    assert!(accepts(256, &closed(&end)));
    // The dictionary states too many rows.
    assert!(accepts(300, &closed(&end)));
    assert!(!accepts(300, &closed(&[])));
}

#[test]
fn a_codec_is_judged_behind_other_filters_and_in_an_opacity_plane() {
    let jpeg = codec_data("base.jpg");
    let fax = codec_data("g4.fax");
    let hex = |data: &[u8]| {
        data.iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    for (part, whole) in [(1, true), (2, false)] {
        let jpeg = &jpeg[..jpeg.len() / part];
        let dict = "/ColorSpace /DeviceRGB /BitsPerComponent 8";
        let flate = compressed_rows(jpeg.len(), jpeg.len(), |_, row| row.copy_from_slice(jpeg));
        let packed = format!("{dict} /Filter [/FlateDecode /DCTDecode]");
        assert_eq!(job_accepts(codec_page(128, &packed, &flate, b"")), whole);
        let text = format!("{dict} /Filter [/ASCIIHexDecode /DCTDecode]");
        let page = codec_page(128, &text, hex(jpeg).as_bytes(), b"");
        assert_eq!(job_accepts(page), whole);

        let mask = scan_image(
            "/Width 256 /Height 256 /ImageMask true /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 256 >>",
            &fax[..fax.len() / part],
        );
        let image = scan_image(
            "/Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 /Mask 1 0 R",
            &[0],
        );
        let page = scan_pdf(&[&mask, &image], &[SCAN_DRAW], "/XObject << /Scan 2 0 R >>");
        assert_eq!(job_accepts(page), whole);
    }
}

#[test]
fn a_job_refuses_a_cut_inline_picture() {
    let gray = vec![53; 64 * 64];
    let flate = compressed_rows(gray.len(), 64, |_, row| row.fill(53));
    let run_length = [193u8, 53].repeat(64);
    let fax = codec_data("g4.fax");
    let jpeg = codec_data("base.jpg");
    let hex = |data: &[u8]| {
        let mut text: String = data.iter().map(|byte| format!("{byte:02x}")).collect();
        text.push('>');
        text.into_bytes()
    };
    let small = "/W 64 /H 64 /BPC 8";
    for (dict, data) in [
        (format!("{small} /CS /G"), gray.clone()),
        (format!("{small} /CS /G /F /Fl"), flate.clone()),
        (format!("{small} /CS /Page /F /Fl"), flate),
        (format!("{small} /CS /G /F /RL"), run_length),
        (format!("{small} /CS /G /F /AHx"), hex(&gray)),
        (
            "/W 256 /H 256 /IM true /F /CCF /DP << /K -1 /Columns 256 >>".into(),
            fax,
        ),
        ("/W 128 /H 128 /BPC 8 /CS /RGB /F /DCT".into(), jpeg),
    ] {
        let page = |data: &[u8]| {
            let head = format!("q 100 0 0 100 0 0 cm BI {dict} ID ");
            let content = [head.as_bytes(), data, b"\nEI Q"].concat();
            scan_pdf(
                &[],
                &[content],
                "/ColorSpace << /Page [/Separation /Ink /DeviceGray << /FunctionType 2 /Domain [0 1] /N 1 /C0 [0] /C1 [1] >>] >>",
            )
        };
        assert!(job_accepts(page(&data)), "{dict}");
        assert!(!job_accepts(page(&data[..data.len() / 2])), "{dict}: cut");
    }
}

#[test]
fn a_job_refuses_a_page_without_its_unreadable_picture() {
    for filter in ["DCTDecode", "JPXDecode", "JBIG2Decode"] {
        let dict = format!("/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /{filter}");
        assert!(
            !job_accepts(codec_page(64, &dict, &[0x55; 500], b"")),
            "{filter}"
        );
    }
}

fn job_tile(pdf: Vec<u8>, size: u32) -> Rendered {
    let mut page =
        SinglePageSlice::open_with_image_budget(pdf, evb_pdf_tile::ImageBudget::for_job(320 << 20))
            .unwrap();
    page.render_tile(
        size,
        size,
        TileBackground::OpaqueWhite,
        [1., 0., 0., -1., 0., f64::from(size)],
    )
    .unwrap()
}

#[test]
fn a_page_of_instructions_in_two_expanding_filters_is_drawn() {
    // Run-length data: ten literal bytes at a time.
    let mut packed = Vec::new();
    for part in b"1 0 0 rg 0 0 100 100 re f ".chunks(10) {
        packed.push(part.len() as u8 - 1);
        packed.extend_from_slice(part);
    }
    packed.push(128);
    let flate = |data: &[u8]| {
        let data = data.to_vec();
        compressed_rows(data.len(), data.len(), move |_, row| {
            row.copy_from_slice(&data)
        })
    };
    let once = flate(&packed);
    for (filters, data) in [
        ("[/FlateDecode /RunLengthDecode]", once.clone()),
        ("[/FlateDecode /FlateDecode /RunLengthDecode]", flate(&once)),
    ] {
        let mut b = MiniPdfBuilder::new();
        let content = b.add_obj(stream_obj(&format!("/Filter {filters}"), &data));
        let pdf = finish_drawing(b, &format!("{content} 0 R"), "");
        let rgba = job_tile(pdf, 100).complete().unwrap();
        assert_eq!(pixel_at(&rgba, 100, 50, 50), [255, 0, 0, 255], "{filters}");
    }
}

#[test]
fn a_page_whose_instructions_break_off_is_partial() {
    let mut text = b"1 0 0 rg 0 0 100 100 re f\n".to_vec();
    for step in 0..4000 {
        text.extend_from_slice(format!("0 0 1 rg {} 0 .1 .1 re f\n", step % 97).as_bytes());
    }
    let whole = compressed_rows(text.len(), text.len(), |_, row| row.copy_from_slice(&text));
    // A writer that flushed its compressor and never closed it.
    let start = &text[..26];
    let mut flushed = vec![0x78, 0x9c, 0, 26, 0, 229, 255];
    flushed.extend_from_slice(start);
    flushed.extend_from_slice(&[0, 0, 0, 0xff, 0xff]);
    let half = whole[..whole.len() / 2].to_vec();
    for (name, data, partial) in [
        ("whole", whole, false),
        ("without a last block", flushed, false),
        ("empty", Vec::new(), false),
        ("cut off", half, true),
    ] {
        let mut b = MiniPdfBuilder::new();
        let empty = data.is_empty();
        let content = b.add_obj(stream_obj("/Filter /FlateDecode", &data));
        let tile = job_tile(finish_drawing(b, &format!("{content} 0 R"), ""), 100);
        assert_eq!(tile.clone().complete().is_err(), partial, "{name}");
        let (rgba, says) = tile.shown();
        assert_eq!(says, partial, "{name}");
        // What could be read is there.
        let want = if empty { [255; 4] } else { [255, 0, 0, 255] };
        assert_eq!(pixel_at(&rgba, 100, 50, 50), want, "{name}");
    }
}

#[test]
fn a_page_that_the_reader_marked_is_partial() {
    let mut b = MiniPdfBuilder::new();
    b.add_obj(stream_obj("", b"1 0 0 rg 0 0 100 100 re f"));
    b.add_obj(
        "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] /Contents 1 0 R /EVBPartial true >>",
    );
    b.add_obj("<< /Type /Pages /Kids [2 0 R] /Count 1 >>");
    let catalog = b.add_obj("<< /Type /Catalog /Pages 3 0 R >>");
    let (rgba, partial) = job_tile(b.finish(catalog), 100).shown();
    assert!(partial);
    assert_eq!(pixel_at(&rgba, 100, 50, 50), [255, 0, 0, 255]);
}

#[test]
fn a_job_draws_a_flate_scan_larger_than_one_decoded_picture() {
    let (w, h) = (9000, 9000);
    let dict = format!(
        "/Width {w} /Height {h} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"
    );
    let scan = |rows: usize| direct_scan(&dict, &flate_plane(w * rows, 53), SCAN_DRAW);
    let rgba = job_tile(scan(h), 100).complete().unwrap();
    assert_eq!(pixel_at(&rgba, 100, 50, 99), [53, 53, 53, 255]);
    // One that lacks rows must not get into a file.
    assert!(job_tile(scan(h / 2), 100).complete().is_err());
}

#[test]
fn multiply_in_a_plain_group_sees_the_page_below() {
    for (group, want) in [
        ("/S /Transparency", [0, 0, 0, 255]),
        ("/S /Transparency /I false /K false", [0, 0, 0, 255]),
        // An isolated group starts from nothing, so its yellow covers the blue.
        ("/S /Transparency /I true", [255, 255, 0, 255]),
    ] {
        let mut b = MiniPdfBuilder::new();
        let form = b.add_obj(stream_obj(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << {group} >> \
                 /Resources << /ExtGState << /M << /BM /Multiply >> >> >>"
            ),
            b"/M gs 1 1 0 rg 0 0 100 100 re f",
        ));
        let content = b.add_obj(stream_obj("", b"0 0 1 rg 0 0 100 100 re f /G Do"));
        let resources = format!("/XObject << /G {form} 0 R >>");
        let pdf = finish_drawing(b, &format!("{content} 0 R"), &resources);
        let rgba = job_tile(pdf, 100).complete().unwrap();
        assert_eq!(pixel_at(&rgba, 100, 50, 50), want, "{group}");
    }
}

/// A JPEG 2000 picture of 8192 x 8192 pixels, dark on the left and light on the
/// right. This job has the memory for a quarter of that on each side.
#[test]
fn a_job_reads_a_jpeg_2000_beyond_its_memory_smaller_only_when_asked() {
    let pdf = direct_scan(
        "/Width 8192 /Height 8192 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /JPXDecode",
        include_bytes!("fixtures/large-gray.jp2"),
        SCAN_DRAW,
    );
    let job = || ImageBudget::for_job(320 << 20);
    let refused = SinglePageSlice::open_with_image_budget(pdf.clone(), job()).unwrap_err();
    assert_eq!(refused.code, NativeErrorCode::TooLarge);

    let mut page = SinglePageSlice::open_with_image_budget(pdf, job().with_smaller_jpx()).unwrap();
    let mut tile = |scale: f64| {
        let matrix = [scale, 0., 0., -scale, 0., 100. * scale];
        let pixels = page
            .render_tile(100, 100, TileBackground::OpaqueWhite, matrix)
            .and_then(evb_pdf_tile::Rendered::complete)
            .unwrap();
        (pixels, page.may_lack_detail())
    };
    let (whole, lacks) = tile(1.);
    assert_eq!((whole[20 * 4], whole[80 * 4]), (40, 200));
    assert!(!lacks);
    assert!(tile(50.).1);
}

#[test]
fn fitted_text_rows_match_whole_page_across_strip_origins() {
    let mut b = MiniPdfBuilder::new();
    let mut stream = String::from("BT /F 12 Tf\n");
    // Regular neutral body text plus lines whose baselines sit at exact half-pixel
    // strip boundaries (511.5, 136.5, 648.5) at 100% and 150%, with descenders crossing them.
    let mut ys: Vec<f64> = (0..54).map(|i| 760.0 - f64::from(i) * 13.5).collect();
    ys.extend([
        792.0 - 136.5,
        792.0 - 511.5,
        792.0 - 648.5,
        (792.0 * 1.5 - 136.5) / 1.5,
        (792.0 * 1.5 - 511.5) / 1.5,
        (792.0 * 1.5 - 648.5) / 1.5,
    ]);
    for y in ys {
        stream.push_str(&format!(
            "1 0 0 1 36 {y:.12} Tm (The quick brown fox jumps over the lazy dog gpqyj 0123456789) Tj\n"
        ));
    }
    stream.push_str("ET\n");
    let content = b.add_obj(stream_obj("", stream.as_bytes()));
    let parent = b.objects.len() + 2;
    let page = b.add_obj(format!(
        "<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> \
         /Contents {content} 0 R >>"
    ));
    let pages = b.add_obj(format!("<< /Type /Pages /Count 1 /Kids [{page} 0 R] >>"));
    let root = b.add_obj(format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    let pdf = b.finish(root);

    let mut slice = SinglePageSlice::open(pdf).unwrap();
    let options = TileOptions {
        background: TileBackground::OpaqueWhite,
        exact_placement: false,
        fitted_text: true,
    };

    for scale in [1.0_f64, 1.5_f64] {
        let width = (612.0 * scale).round() as u32;
        let height = (792.0 * scale).round() as u32;
        let whole = slice
            .render_tile(
                width,
                height,
                options,
                [scale, 0.0, 0.0, -scale, 0.0, 792.0 * scale],
            )
            .and_then(Rendered::complete)
            .unwrap();

        for (label, start_offset) in [("grid_512", 0u32), ("offset_137", 137u32)] {
            let mut starts = vec![0u32];
            let mut y = if start_offset == 0 { 512 } else { start_offset };
            while y < height {
                starts.push(y);
                y += 512;
            }
            let mut stitched = vec![0u8; whole.len()];
            for (index, &y0) in starts.iter().enumerate() {
                let y1 = starts.get(index + 1).copied().unwrap_or(height);
                let strip_h = y1 - y0;
                let strip = slice
                    .render_tile(
                        width,
                        strip_h,
                        options,
                        [scale, 0.0, 0.0, -scale, 0.0, 792.0 * scale - f64::from(y0)],
                    )
                    .and_then(Rendered::complete)
                    .unwrap();
                let row_bytes = width as usize * 4;
                stitched[y0 as usize * row_bytes..y1 as usize * row_bytes].copy_from_slice(&strip);
            }
            let worst = whole
                .iter()
                .zip(&stitched)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            assert!(
                worst <= 2,
                "scale={scale} {label}: pixel diff {worst} exceeds 2"
            );
        }
    }
}

#[test]
fn nested_form_xobjects_render_and_cycles_are_refused() {
    let render = |pdf: Vec<u8>| {
        let mut slice = SinglePageSlice::open(pdf).unwrap();
        slice
            .render_tile(
                100,
                100,
                TileBackground::OpaqueWhite,
                [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
            )
            .and_then(Rendered::complete)
            .unwrap()
    };

    // 1. Nested Form XObjects at 8, 9, 12, and 30 levels all open and draw the leaf shape.
    for depth in [8usize, 9, 12, 30] {
        let mut b = MiniPdfBuilder::new();
        let mut prev = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>",
            b"1 0 0 rg 10 10 80 80 re f",
        ));
        for _ in 1..depth {
            let dict = format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /XObject << /F {prev} 0 R >> >>"
            );
            prev = b.add_obj(stream_obj(&dict, b"/F Do"));
        }
        let c_id = b.add_obj(stream_obj("", b"/F Do"));
        let pages_id = prev + 3;
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 100 100] \
             /Resources << /XObject << /F {prev} 0 R >> >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        assert_eq!(ps_id, pages_id);
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let tile = render(b.finish(cat_id));
        assert_eq!(
            pixel_at(&tile, 100, 50, 50),
            [255, 0, 0, 255],
            "nested form depth={depth} failed to paint leaf"
        );
    }

    // 2. Direct self-referential Form (/F Do inside F) draws once (alpha 0.5 stays pink, not opaque red).
    {
        let mut b = MiniPdfBuilder::new();
        let form_id = 1;
        let actual = b.add_obj(stream_obj(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Resources << /ExtGState << /G << /ca 0.5 >> >> /XObject << /F {form_id} 0 R >> >>"
            ),
            b"/G gs 1 0 0 rg 10 10 80 80 re f /F Do",
        ));
        assert_eq!(actual, form_id);
        let c_id = b.add_obj(stream_obj("", b"/F Do"));
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent 4 0 R /MediaBox [0 0 100 100] \
             /Resources << /XObject << /F {form_id} 0 R >> >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let tile = render(b.finish(cat_id));
        let px = pixel_at(&tile, 100, 50, 50);
        assert!(
            px[0] == 255 && (120..=135).contains(&px[1]) && (120..=135).contains(&px[2]),
            "self-cycle should draw once at 50% alpha, got {px:?}"
        );
    }

    // 3. Branching self-cycle (/F Do /F Do) and inherited-resources branching cycle do not hang.
    for own_resources in [true, false] {
        let mut b = MiniPdfBuilder::new();
        let form_id = 1;
        let dict = if own_resources {
            format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Resources << /XObject << /F {form_id} 0 R >> >>"
            )
        } else {
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100]".to_string()
        };
        let actual = b.add_obj(stream_obj(&dict, b"0 0 1 rg 10 10 80 80 re f /F Do /F Do"));
        assert_eq!(actual, form_id);
        let c_id = b.add_obj(stream_obj("", b"/F Do"));
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent 4 0 R /MediaBox [0 0 100 100] \
             /Resources << /XObject << /F {form_id} 0 R >> >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let tile = render(b.finish(cat_id));
        assert_eq!(pixel_at(&tile, 100, 50, 50), [0, 0, 255, 255]);
    }

    // 4. Valid DAG reusing a shared child Form across two siblings renders both branches.
    {
        let mut b = MiniPdfBuilder::new();
        let leaf = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 20 20] /Resources << >>",
            b"0 1 0 rg 0 0 20 20 re f",
        ));
        let left = b.add_obj(stream_obj(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Resources << /XObject << /L {leaf} 0 R >> >>"
            ),
            b"q 1 0 0 1 10 40 cm /L Do Q",
        ));
        let right = b.add_obj(stream_obj(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Resources << /XObject << /L {leaf} 0 R >> >>"
            ),
            b"q 1 0 0 1 70 40 cm /L Do Q",
        ));
        let c_id = b.add_obj(stream_obj("", b"/A Do /B Do"));
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent 6 0 R /MediaBox [0 0 100 100] \
             /Resources << /XObject << /A {left} 0 R /B {right} 0 R >> >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let tile = render(b.finish(cat_id));
        assert_eq!(pixel_at(&tile, 100, 20, 50), [0, 255, 0, 255]);
        assert_eq!(pixel_at(&tile, 100, 80, 50), [0, 255, 0, 255]);
    }

    // 5. Acyclic doubling DAG (50 levels, each calling /F Do /F Do) stops at the per-render
    // form draw cap, keeps what was already drawn, and marks the page partial.
    {
        let mut b = MiniPdfBuilder::new();
        let mut prev = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>",
            b"1 0 0 rg 10 10 80 80 re f",
        ));
        for _ in 1..50 {
            let dict = format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Resources << /XObject << /F {prev} 0 R >> >>"
            );
            prev = b.add_obj(stream_obj(&dict, b"/F Do /F Do"));
        }
        let c_id = b.add_obj(stream_obj("", b"/F Do"));
        let pages_id = prev + 3;
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 100 100] \
             /Resources << /XObject << /F {prev} 0 R >> >> /Contents {c_id} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        assert_eq!(ps_id, pages_id);
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        let mut slice = SinglePageSlice::open(b.finish(cat_id)).unwrap();
        let rendered = slice
            .render_tile(
                100,
                100,
                TileBackground::OpaqueWhite,
                [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
            )
            .unwrap();
        let Rendered::Partial(tile) = rendered else {
            panic!("expected Rendered::Partial for 50-level doubling form DAG");
        };
        assert_eq!(pixel_at(&tile, 100, 50, 50), [255, 0, 0, 255]);
    }
}

#[test]
fn nested_sub_context_doubling_dags_stop_partial_and_many_top_level_type3_stay_complete() {
    let finish_page = |mut b: MiniPdfBuilder, content: usize, resources: &str, w: u32, h: u32| {
        let pages_id = content + 2;
        let p_id = b.add_obj(format!(
            "<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {w} {h}] \
             /Resources << {resources} >> /Contents {content} 0 R >>"
        ));
        let ps_id = b.add_obj(format!("<< /Type /Pages /Kids [{p_id} 0 R] /Count 1 >>"));
        assert_eq!(ps_id, pages_id);
        let cat_id = b.add_obj(format!("<< /Type /Catalog /Pages {ps_id} 0 R >>"));
        b.finish(cat_id)
    };

    let render_partial = |pdf: Vec<u8>, label: &str| {
        let mut slice = SinglePageSlice::open(pdf).unwrap();
        let rendered = slice
            .render_tile(
                100,
                100,
                TileBackground::OpaqueWhite,
                [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
            )
            .unwrap();
        let Rendered::Partial(tile) = rendered else {
            panic!("expected Rendered::Partial for {label}");
        };
        assert_eq!(
            pixel_at(&tile, 100, 50, 50),
            [255, 0, 0, 255],
            "{label} should retain draws painted before hitting the limit"
        );
    };

    // 1. 20-level doubling tree through soft masks (two distinct mask dicts per level).
    {
        let mut b = MiniPdfBuilder::new();
        let mut prev_g = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Group << /Type /Group /S /Transparency /CS /DeviceGray >> /Resources << >>",
            b"1 g 0 0 100 100 re f",
        ));
        for _ in 1..20 {
            let sm_a = b.add_obj(format!("<< /Type /Mask /S /Luminosity /G {prev_g} 0 R >>"));
            let sm_b = b.add_obj(format!(
                "<< /Type /Mask /S /Luminosity /G {prev_g} 0 R /BC [0.001] >>"
            ));
            let dict = format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Group << /Type /Group /S /Transparency /CS /DeviceGray >> \
                 /Resources << /ExtGState << /GA << /Type /ExtGState /SMask {sm_a} 0 R >> \
                 /GB << /Type /ExtGState /SMask {sm_b} 0 R >> >> >>"
            );
            prev_g = b.add_obj(stream_obj(
                &dict,
                b"q /GA gs 1 g 0 0 100 100 re f Q q /GB gs 1 g 0 0 100 100 re f Q",
            ));
        }
        let sm_a = b.add_obj(format!("<< /Type /Mask /S /Luminosity /G {prev_g} 0 R >>"));
        let sm_b = b.add_obj(format!(
            "<< /Type /Mask /S /Luminosity /G {prev_g} 0 R /BC [0.001] >>"
        ));
        let c_id = b.add_obj(stream_obj(
            "",
            b"q /GA gs 1 0 0 rg 10 10 80 80 re f Q q /GB gs 1 0 0 rg 10 10 80 80 re f Q",
        ));
        let res = format!(
            "/ExtGState << /GA << /Type /ExtGState /SMask {sm_a} 0 R >> \
             /GB << /Type /ExtGState /SMask {sm_b} 0 R >> >>"
        );
        render_partial(finish_page(b, c_id, &res, 100, 100), "20-level mask DAG");
    }

    // 2. 20-level doubling tree through tiling patterns.
    {
        let mut b = MiniPdfBuilder::new();
        let mut prev_p = b.add_obj(stream_obj(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
             /BBox [0 0 100 100] /XStep 100 /YStep 100 /Resources << >>",
            b"1 0 0 rg 0 0 100 100 re f",
        ));
        for _ in 1..20 {
            let dict = format!(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                 /BBox [0 0 100 100] /XStep 100 /YStep 100 \
                 /Resources << /Pattern << /P {prev_p} 0 R >> >>"
            );
            prev_p = b.add_obj(stream_obj(
                &dict,
                b"/Pattern cs /P scn 0 0 100 100 re f 0 0 100 100 re f",
            ));
        }
        let c_id = b.add_obj(stream_obj(
            "",
            b"/Pattern cs /P scn 10 10 80 80 re f 10 10 80 80 re f",
        ));
        let res = format!("/Pattern << /P {prev_p} 0 R >>");
        render_partial(finish_page(b, c_id, &res, 100, 100), "20-level pattern DAG");
    }

    // 3. 20-level doubling tree through Type 3 glyphs.
    {
        let mut b = MiniPdfBuilder::new();
        let leaf_proc = b.add_obj(stream_obj("", b"0 0 d0 1 0 0 rg 10 10 80 80 re f"));
        let mut prev_f = b.add_obj(format!(
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
             /FontMatrix [1 0 0 1 0 0] /CharProcs << /a {leaf_proc} 0 R >> \
             /Encoding << /Type /Encoding /Differences [97 /a] >> \
             /FirstChar 97 /LastChar 97 /Widths [0] /Resources << >> >>"
        ));
        for _ in 1..20 {
            let proc = b.add_obj(stream_obj("", b"0 0 d0 BT /F 1 Tf (aa) Tj ET"));
            prev_f = b.add_obj(format!(
                "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
                 /FontMatrix [1 0 0 1 0 0] /CharProcs << /a {proc} 0 R >> \
                 /Encoding << /Type /Encoding /Differences [97 /a] >> \
                 /FirstChar 97 /LastChar 97 /Widths [0] \
                 /Resources << /Font << /F {prev_f} 0 R >> >> >>"
            ));
        }
        let c_id = b.add_obj(stream_obj("", b"BT /F 1 Tf (aa) Tj ET"));
        let res = format!("/Font << /F {prev_f} 0 R >>");
        render_partial(finish_page(b, c_id, &res, 100, 100), "20-level Type 3 DAG");
    }

    // 4. 20-level doubling tree mixing forms, masks, Type 3 glyphs, and patterns.
    {
        let mut b = MiniPdfBuilder::new();
        let mut prev_kind = "form";
        let mut prev_id = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>",
            b"1 0 0 rg 10 10 80 80 re f",
        ));
        for step in 1..20 {
            let kind = ["form", "mask", "type3", "pattern"][step % 4];
            let (call_res, call_ops): (String, &[u8]) = match prev_kind {
                "form" => (format!("/XObject << /F {prev_id} 0 R >>"), b"/F Do /F Do"),
                "pattern" => (
                    format!("/Pattern << /P {prev_id} 0 R >>"),
                    b"/Pattern cs /P scn 0 0 100 100 re f 0 0 100 100 re f",
                ),
                "type3" => (
                    format!("/Font << /F {prev_id} 0 R >>"),
                    b"BT /F 1 Tf (aa) Tj ET",
                ),
                "mask" => {
                    let sm_a = b.add_obj(format!("<< /Type /Mask /S /Alpha /G {prev_id} 0 R >>"));
                    let sm_b = b.add_obj(format!(
                        "<< /Type /Mask /S /Alpha /G {prev_id} 0 R /BC [0.001] >>"
                    ));
                    (
                        format!(
                            "/ExtGState << /GA << /Type /ExtGState /SMask {sm_a} 0 R >> \
                             /GB << /Type /ExtGState /SMask {sm_b} 0 R >> >>"
                        ),
                        b"q /GA gs 1 0 0 rg 0 0 100 100 re f Q q /GB gs 1 0 0 rg 0 0 100 100 re f Q",
                    )
                }
                _ => unreachable!(),
            };
            prev_id = match kind {
                "form" => b.add_obj(stream_obj(
                    &format!(
                        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                         /Resources << {call_res} >>"
                    ),
                    call_ops,
                )),
                "mask" => b.add_obj(stream_obj(
                    &format!(
                        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                         /Group << /Type /Group /S /Transparency /CS /DeviceRGB >> \
                         /Resources << {call_res} >>"
                    ),
                    call_ops,
                )),
                "type3" => {
                    let mut body = b"0 0 d0 ".to_vec();
                    body.extend_from_slice(call_ops);
                    let proc = b.add_obj(stream_obj("", &body));
                    b.add_obj(format!(
                        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
                         /FontMatrix [1 0 0 1 0 0] /CharProcs << /a {proc} 0 R >> \
                         /Encoding << /Type /Encoding /Differences [97 /a] >> \
                         /FirstChar 97 /LastChar 97 /Widths [0.01] \
                         /Resources << {call_res} >> >>"
                    ))
                }
                "pattern" => b.add_obj(stream_obj(
                    &format!(
                        "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                         /BBox [0 0 100 100] /XStep 100 /YStep 100 /Resources << {call_res} >>"
                    ),
                    call_ops,
                )),
                _ => unreachable!(),
            };
            prev_kind = kind;
        }
        let c_id = b.add_obj(stream_obj(
            "",
            b"/Pattern cs /P scn 10 10 80 80 re f 10 10 80 80 re f",
        ));
        let res = format!("/Pattern << /P {prev_id} 0 R >>");
        render_partial(finish_page(b, c_id, &res, 100, 100), "20-level mixed DAG");
    }

    // 5. > 65,536 top-level Type 3 glyphs (70,000) stay complete and draw through the last glyph.
    {
        let mut b = MiniPdfBuilder::new();
        let proc_a = b.add_obj(stream_obj("", b"1 0 d0 0 0 1 rg 0 0 1 1 re f"));
        let proc_b = b.add_obj(stream_obj("", b"1 0 d0 1 0 0 rg 0 0 1 1 re f"));
        let f_id = b.add_obj(format!(
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] \
             /FontMatrix [1 0 0 1 0 0] /CharProcs << /a {proc_a} 0 R /b {proc_b} 0 R >> \
             /Encoding << /Type /Encoding /Differences [97 /a 98 /b] >> \
             /FirstChar 97 /LastChar 98 /Widths [1 1] /Resources << >> >>"
        ));
        let row_a = "a".repeat(250);
        let row_last = format!("{}b", "a".repeat(249));
        let mut ops = String::from("BT /F 1 Tf ");
        for r in 0..280 {
            let row = if r == 279 { &row_last } else { &row_a };
            ops.push_str(&format!("1 0 0 1 0 {r} Tm ({row}) Tj "));
        }
        ops.push_str("ET");
        let c_id = b.add_obj(stream_obj("", ops.as_bytes()));
        let res = format!("/Font << /F {f_id} 0 R >>");
        let mut slice = SinglePageSlice::open(finish_page(b, c_id, &res, 250, 280)).unwrap();
        let tile = slice
            .render_tile(
                250,
                280,
                TileBackground::OpaqueWhite,
                [1.0, 0.0, 0.0, -1.0, 0.0, 280.0],
            )
            .and_then(Rendered::complete)
            .expect("70,000 top-level Type 3 glyphs must stay complete");
        assert_eq!(pixel_at(&tile, 250, 249, 0), [255, 0, 0, 255]);
    }

    // 6 & 7. 70,000 draws of one small form (inside one outer form and straight from page) stay complete.
    for wrap_outer in [true, false] {
        let mut b = MiniPdfBuilder::new();
        let dot = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << >>",
            b"1 0 0 rg 0 0 1 1 re f",
        ));
        let mut ops = String::with_capacity(70_000 * 28);
        for i in 0..70_000u32 {
            let x = i % 350;
            let y = i / 350;
            ops.push_str(&format!("q 1 0 0 1 {x} {y} cm /D Do Q\n"));
        }
        let (c_id, res) = if wrap_outer {
            let outer = b.add_obj(stream_obj(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 350 200] \
                     /Resources << /XObject << /D {dot} 0 R >> >>"
                ),
                ops.as_bytes(),
            ));
            let c_id = b.add_obj(stream_obj("", b"/O Do"));
            (c_id, format!("/XObject << /O {outer} 0 R >>"))
        } else {
            let c_id = b.add_obj(stream_obj("", ops.as_bytes()));
            (c_id, format!("/XObject << /D {dot} 0 R >>"))
        };
        let mut slice = SinglePageSlice::open(finish_page(b, c_id, &res, 350, 200)).unwrap();
        let tile = slice
            .render_tile(
                350,
                200,
                TileBackground::OpaqueWhite,
                [1.0, 0.0, 0.0, -1.0, 0.0, 200.0],
            )
            .and_then(Rendered::complete)
            .unwrap_or_else(|_| {
                panic!("70,000 scatter form draws (outer={wrap_outer}) must stay complete")
            });
        assert_eq!(pixel_at(&tile, 350, 349, 0), [255, 0, 0, 255]);
    }

    // 8. Sheet of 24 equal labels (1,200 Type 3 glyphs in one repeated form = 27,600 repeated draws) stays complete.
    {
        let mut b = MiniPdfBuilder::new();
        let proc_a = b.add_obj(stream_obj("", b"1 0 0 0 1 1 d1 0 0 1 1 re f"));
        let f_id = b.add_obj(format!(
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] \
             /FontMatrix [1 0 0 1 0 0] /CharProcs << /a {proc_a} 0 R >> \
             /Encoding << /Type /Encoding /Differences [97 /a] >> \
             /FirstChar 97 /LastChar 97 /Widths [1] /Resources << >> >>"
        ));
        let row_40 = "a".repeat(40);
        let mut label_ops = String::from("0 0 1 rg BT /F 1 Tf ");
        for r in 0..30 {
            label_ops.push_str(&format!("1 0 0 1 0 {r} Tm ({row_40}) Tj "));
        }
        label_ops.push_str("ET");
        let label_form = b.add_obj(stream_obj(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 40 30] \
                 /Resources << /Font << /F {f_id} 0 R >> >>"
            ),
            label_ops.as_bytes(),
        ));
        let mut page_ops = String::new();
        for i in 0..24u32 {
            let x = (i % 6) * 40;
            let y = (i / 6) * 30;
            page_ops.push_str(&format!("q 1 0 0 1 {x} {y} cm /L Do Q\n"));
        }
        let c_id = b.add_obj(stream_obj("", page_ops.as_bytes()));
        let res = format!("/XObject << /L {label_form} 0 R >>");
        let mut slice = SinglePageSlice::open(finish_page(b, c_id, &res, 240, 120)).unwrap();
        let tile = slice
            .render_tile(
                240,
                120,
                TileBackground::OpaqueWhite,
                [1.0, 0.0, 0.0, -1.0, 0.0, 120.0],
            )
            .and_then(Rendered::complete)
            .expect("24 repeated labels with 1,200 Type 3 glyphs each must stay complete");
        assert_eq!(pixel_at(&tile, 240, 200, 29), [0, 0, 255, 255]);
        assert_eq!(pixel_at(&tile, 240, 239, 0), [0, 0, 255, 255]);
    }

    // 9. 50-level non-doubling chains through masks, patterns, and Type 3 glyphs finish complete on a 2 MiB stack.
    let render_chain_2mib = |pdf: Vec<u8>, label: &'static str| {
        std::thread::Builder::new()
            .name(label.to_string())
            .stack_size(2 * 1024 * 1024)
            .spawn(move || {
                let mut slice = SinglePageSlice::open(pdf).unwrap();
                let tile = slice
                    .render_tile(
                        100,
                        100,
                        TileBackground::OpaqueWhite,
                        [1.0, 0.0, 0.0, -1.0, 0.0, 100.0],
                    )
                    .and_then(Rendered::complete)
                    .unwrap_or_else(|_| panic!("{label} must stay complete"));
                assert_eq!(pixel_at(&tile, 100, 50, 50), [255, 0, 0, 255]);
            })
            .unwrap()
            .join()
            .unwrap();
    };

    {
        let mut b = MiniPdfBuilder::new();
        let mut prev_g = b.add_obj(stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Group << /Type /Group /S /Transparency /CS /DeviceGray >> /Resources << >>",
            b"1 g 0 0 100 100 re f",
        ));
        for _ in 1..50 {
            let sm = b.add_obj(format!("<< /Type /Mask /S /Luminosity /G {prev_g} 0 R >>"));
            let dict = format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Group << /Type /Group /S /Transparency /CS /DeviceGray >> \
                 /Resources << /ExtGState << /G << /Type /ExtGState /SMask {sm} 0 R >> >> >>"
            );
            prev_g = b.add_obj(stream_obj(&dict, b"q /G gs 1 g 0 0 100 100 re f Q"));
        }
        let sm = b.add_obj(format!("<< /Type /Mask /S /Luminosity /G {prev_g} 0 R >>"));
        let c_id = b.add_obj(stream_obj("", b"q /G gs 1 0 0 rg 10 10 80 80 re f Q"));
        let res = format!("/ExtGState << /G << /Type /ExtGState /SMask {sm} 0 R >> >>");
        render_chain_2mib(finish_page(b, c_id, &res, 100, 100), "50-level mask chain");
    }

    {
        let mut b = MiniPdfBuilder::new();
        let mut prev_p = b.add_obj(stream_obj(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
             /BBox [0 0 100 100] /XStep 100 /YStep 100 /Resources << >>",
            b"1 0 0 rg 0 0 100 100 re f",
        ));
        for _ in 1..50 {
            let dict = format!(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                 /BBox [0 0 100 100] /XStep 100 /YStep 100 \
                 /Resources << /Pattern << /P {prev_p} 0 R >> >>"
            );
            prev_p = b.add_obj(stream_obj(&dict, b"/Pattern cs /P scn 0 0 100 100 re f"));
        }
        let c_id = b.add_obj(stream_obj("", b"/Pattern cs /P scn 10 10 80 80 re f"));
        let res = format!("/Pattern << /P {prev_p} 0 R >>");
        render_chain_2mib(
            finish_page(b, c_id, &res, 100, 100),
            "50-level pattern chain",
        );
    }

    {
        let mut b = MiniPdfBuilder::new();
        let leaf_proc = b.add_obj(stream_obj("", b"0 0 d0 1 0 0 rg 10 10 80 80 re f"));
        let mut prev_f = b.add_obj(format!(
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
             /FontMatrix [1 0 0 1 0 0] /CharProcs << /a {leaf_proc} 0 R >> \
             /Encoding << /Type /Encoding /Differences [97 /a] >> \
             /FirstChar 97 /LastChar 97 /Widths [0] /Resources << >> >>"
        ));
        for _ in 1..50 {
            let proc = b.add_obj(stream_obj("", b"0 0 d0 BT /F 1 Tf (a) Tj ET"));
            prev_f = b.add_obj(format!(
                "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
                 /FontMatrix [1 0 0 1 0 0] /CharProcs << /a {proc} 0 R >> \
                 /Encoding << /Type /Encoding /Differences [97 /a] >> \
                 /FirstChar 97 /LastChar 97 /Widths [0] \
                 /Resources << /Font << /F {prev_f} 0 R >> >> >>"
            ));
        }
        let c_id = b.add_obj(stream_obj("", b"BT /F 1 Tf (a) Tj ET"));
        let res = format!("/Font << /F {prev_f} 0 R >>");
        render_chain_2mib(
            finish_page(b, c_id, &res, 100, 100),
            "50-level Type 3 chain",
        );
    }
}
