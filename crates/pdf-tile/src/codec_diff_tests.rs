use hayro_interpret::hayro_syntax::object::dict::keys::{F, FILTER, HEIGHT, SUBTYPE, WIDTH};
use hayro_interpret::hayro_syntax::object::stream::{
    FilterResult, ImageColorSpace, ImageData, ImageDecodeParams,
};
use hayro_interpret::hayro_syntax::object::{Name, ObjectIdentifier, Stream};
use hayro_interpret::hayro_syntax::Pdf;
use hayro_interpret::{decode_image_stream as decode, Stop};
use std::sync::Arc;
use zlib_rs::{compress_bound, compress_slice, DeflateConfig, ReturnCode};

/// Deterministic xorshift64* PRNG for reproducible fixed-seed fuzzing.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }
}

fn zlib_compress(input: &[u8]) -> Vec<u8> {
    let mut buf = vec![0_u8; compress_bound(input.len()).max(64)];
    let (out, rc) = compress_slice(&mut buf, input, DeflateConfig::new(4));
    assert_eq!(rc, ReturnCode::Ok, "zlib compress failed");
    out.to_vec()
}

fn make_stream_obj(dict_entries: &str, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(dict_entries.len() + body.len() + 64);
    out.extend_from_slice(
        format!("<< {dict_entries} /Length {} >>\nstream\n", body.len()).as_bytes(),
    );
    out.extend_from_slice(body);
    out.extend_from_slice(b"\nendstream");
    out
}

/// Build a minimal valid PDF containing `objects` (1-indexed: object 1 is `objects[0]`, etc.)
/// so `hayro-syntax` resolves real indirect references (including in `/DecodeParms`).
fn build_pdf(objects: &[Vec<u8>]) -> Pdf {
    let mut pdf = Vec::with_capacity(512);
    pdf.extend_from_slice(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n");
    // Reserve object 1 for a minimal Catalog so Pdf::new succeeds cleanly.
    // Caller objects start at object 2 (`objects[0]` -> obj 2, `objects[1]` -> obj 3, ...).
    let mut offsets = Vec::with_capacity(objects.len() + 2);
    offsets.push(0_usize); // obj 0
    offsets.push(pdf.len());
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    offsets.push(pdf.len());
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    for (idx, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", idx + 3).as_bytes());
        pdf.extend_from_slice(obj);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref_offset = pdf.len();
    let count = offsets.len();
    pdf.extend_from_slice(format!("xref\n0 {count}\n0000000000 65535 f \n").as_bytes());
    for &off in &offsets[1..] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n")
            .as_bytes(),
    );
    Pdf::new(Arc::new(pdf)).expect("synthetic PDF must parse")
}

fn stream_from_objects(objects: &[Vec<u8>], obj_index: usize) -> (Pdf, ObjectIdentifier) {
    let pdf = build_pdf(objects);
    (pdf, ObjectIdentifier::new((obj_index + 3) as u32, 0))
}

fn cs_tag(cs: Option<ImageColorSpace>) -> (u8, u8) {
    match cs {
        None => (0, 0),
        Some(ImageColorSpace::Gray) => (1, 1),
        Some(ImageColorSpace::Rgb) => (2, 3),
        Some(ImageColorSpace::Cmyk) => (3, 4),
        Some(ImageColorSpace::Unknown(n)) => (4, n),
    }
}

fn meta_summary(meta: Option<&ImageData>) -> String {
    match meta {
        None => "None".to_owned(),
        Some(m) => format!(
            "Some({}x{}, bpc={}, cs={:?}, alpha={})",
            m.width,
            m.height,
            m.bits_per_component,
            cs_tag(m.color_space),
            m.alpha.as_ref().map_or(0, Vec::len),
        ),
    }
}

fn compare_results(
    label: &str,
    old: Option<FilterResult<'_>>,
    new: Option<FilterResult<'_>>,
) -> bool {
    match (old, new) {
        (None, None) => false,
        (Some(o), None) => panic!(
            "{label}: DIFF old=Some(len={}, meta={}) vs new=None",
            o.data.len(),
            meta_summary(o.image_data.as_ref())
        ),
        (None, Some(n)) => panic!(
            "{label}: DIFF old=None vs new=Some(len={}, meta={})",
            n.data.len(),
            meta_summary(n.image_data.as_ref())
        ),
        (Some(o), Some(n)) => {
            assert_eq!(
                o.data.len(),
                n.data.len(),
                "{label}: DIFF data len old={} vs new={}",
                o.data.len(),
                n.data.len()
            );
            if o.data.as_ref() != n.data.as_ref() {
                let pos = o
                    .data
                    .iter()
                    .zip(n.data.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                panic!(
                    "{label}: DIFF data byte at {pos}: old={:#04x} vs new={:#04x} (len={})",
                    o.data[pos],
                    n.data[pos],
                    o.data.len()
                );
            }
            match (&o.image_data, &n.image_data) {
                (None, None) => {}
                (Some(oi), Some(ni)) => {
                    assert_eq!(oi.width, ni.width, "{label}: DIFF width");
                    assert_eq!(oi.height, ni.height, "{label}: DIFF height");
                    assert_eq!(
                        oi.bits_per_component, ni.bits_per_component,
                        "{label}: DIFF bits_per_component"
                    );
                    assert_eq!(
                        cs_tag(oi.color_space),
                        cs_tag(ni.color_space),
                        "{label}: DIFF color_space"
                    );
                    assert_eq!(oi.alpha, ni.alpha, "{label}: DIFF alpha");
                }
                (oi, ni) => panic!(
                    "{label}: DIFF image_data presence old={} vs new={}",
                    meta_summary(oi.as_ref()),
                    meta_summary(ni.as_ref())
                ),
            }
            true
        }
    }
}

/// Returns `true` if both paths returned `Some`, `false` if both returned `None`.
fn assert_stream_parity(label: &str, stream: &Stream<'_>, params: &ImageDecodeParams) -> bool {
    let old = stream.decoded_image(params).ok();
    let new = decode(stream, params, &Stop::default(), 1);
    compare_results(label, old, new)
}

fn check_single_stream(
    label: &str,
    dict_entries: &str,
    body: &[u8],
    extra_objs: &[Vec<u8>],
    params: &ImageDecodeParams,
) -> bool {
    let mut objs = Vec::with_capacity(extra_objs.len() + 1);
    objs.push(make_stream_obj(dict_entries, body));
    objs.extend_from_slice(extra_objs);
    let (pdf, id) = stream_from_objects(&objs, 0);
    let stream = pdf
        .xref()
        .get::<Stream<'_>>(id)
        .expect("stream object must resolve");
    assert_stream_parity(label, &stream, params)
}

fn pattern_bytes(len: usize, salt: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i.wrapping_mul(37).wrapping_add(salt.wrapping_mul(17))) ^ (i >> 3)) as u8)
        .collect()
}

fn png_mixed_payload(row_len: usize, rows: usize, first_filter: u8) -> Vec<u8> {
    let filters = [first_filter, 1, 2, 3, 4, 0, 4, 3, 2, 1, 7, 99];
    let mut out = Vec::with_capacity(rows * (row_len + 1));
    for r in 0..rows {
        out.push(filters[r % filters.len()]);
        out.extend_from_slice(&pattern_bytes(row_len, r + usize::from(first_filter) * 13));
    }
    out
}

fn build_palette_jp2(checkerboard_jp2: &[u8]) -> Vec<u8> {
    // checkerboard-mask.jp2 has jP (12 B) + ftyp (20 B) + jp2h (45 B) + jp2c (offset 77..).
    let jp2c = &checkerboard_jp2[77..];
    assert_eq!(&jp2c[4..8], b"jp2c", "expected jp2c box at offset 77");

    let box_wrap = |tag: &[u8; 4], payload: &[u8]| -> Vec<u8> {
        let mut b = Vec::with_capacity(8 + payload.len());
        b.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
        b.extend_from_slice(tag);
        b.extend_from_slice(payload);
        b
    };

    // ihdr: 128x128, 1 component, 8-bit unsigned (bpc=7), compression=7, unkC=0, ipr=0.
    let ihdr = box_wrap(b"ihdr", &[0, 0, 0, 128, 0, 0, 0, 128, 0, 1, 7, 7, 0, 0]);
    // colr: Enumerated sRGB (16).
    let colr = box_wrap(b"colr", &[1, 0, 0, 0, 0, 0, 16]);
    // pclr: 256 entries, 3 components, 8-bit unsigned each.
    let mut pclr_body = Vec::with_capacity(6 + 256 * 3);
    pclr_body.extend_from_slice(&256_u16.to_be_bytes());
    pclr_body.push(3);
    pclr_body.extend_from_slice(&[7, 7, 7]);
    for i in 0..256_u16 {
        let v = i as u8;
        pclr_body.push(v);
        pclr_body.push(v.wrapping_mul(3).wrapping_add(17));
        pclr_body.push(255 - v);
    }
    let pclr = box_wrap(b"pclr", &pclr_body);
    // cmap: map component 0 through palette columns 0, 1, 2.
    let cmap = box_wrap(b"cmap", &[0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 2]);

    let mut jp2h_body = Vec::new();
    jp2h_body.extend_from_slice(&ihdr);
    jp2h_body.extend_from_slice(&colr);
    jp2h_body.extend_from_slice(&pclr);
    jp2h_body.extend_from_slice(&cmap);
    let jp2h = box_wrap(b"jp2h", &jp2h_body);

    let mut out = Vec::with_capacity(32 + jp2h.len() + jp2c.len());
    out.extend_from_slice(&checkerboard_jp2[..32]);
    out.extend_from_slice(&jp2h);
    out.extend_from_slice(jp2c);
    out
}

fn extract_jpx_from_pdf(pdf_bytes: &[u8]) -> (Vec<u8>, u32, u32) {
    let pdf = Pdf::new(Arc::new(pdf_bytes.to_vec())).expect("fixture PDF must parse");
    for obj_num in 1..=64_u32 {
        let id = ObjectIdentifier::new(obj_num, 0);
        if let Some(stream) = pdf.xref().get::<Stream<'_>>(id) {
            let d = stream.dict();
            let is_img = d
                .get::<Name<'_>>(SUBTYPE)
                .is_some_and(|n| n.as_ref() == b"Image");
            let has_jpx = d
                .get::<Name<'_>>(FILTER)
                .or_else(|| d.get::<Name<'_>>(F))
                .is_some_and(|n| n.as_ref() == b"JPXDecode");
            if is_img && has_jpx {
                let w = d.get::<u32>(WIDTH).unwrap_or(0);
                let h = d.get::<u32>(HEIGHT).unwrap_or(0);
                return (stream.raw_data().into_owned(), w, h);
            }
        }
    }
    panic!("no JPXDecode image stream found in fixture PDF");
}

#[test]
fn diff_flate_all_bits_colors_predictors_mixed_png_and_short_rows() {
    let params = ImageDecodeParams::default();
    let mut checked = 0_usize;

    // 1. All combinations of bpc x colors x predictor x columns (aligned, odd, tiny).
    for &bpc in &[1_usize, 2, 4, 8, 16] {
        for &colors in &[1_usize, 2, 3, 4] {
            let row_bits = colors * bpc;
            for &columns in &[1_usize, 5, 7, 13] {
                let row_len = (columns * row_bits).div_ceil(8);
                let raw_plain = pattern_bytes(row_len * 6, bpc * 31 + colors * 7 + columns);
                let compressed_plain = zlib_compress(&raw_plain);

                for &predictor in &[1_u32, 2, 10, 11, 12, 13, 14, 15] {
                    let dp = format!(
                        "/Filter /FlateDecode /DecodeParms << /Predictor {predictor} /Colors {colors} /BitsPerComponent {bpc} /Columns {columns} >>"
                    );
                    if predictor >= 10 {
                        // Mixed PNG row filters, including every filter on row 0 (previous empty).
                        for &first_filter in &[0_u8, 1, 2, 3, 4, 7] {
                            let payload = png_mixed_payload(row_len, 8, first_filter);
                            let comp = zlib_compress(&payload);
                            let ok = check_single_stream(
                                &format!(
                                    "flate-png-p{predictor}-b{bpc}-c{colors}-col{columns}-f{first_filter}"
                                ),
                                &dp,
                                &comp,
                                &[],
                                &params,
                            );
                            assert!(ok, "valid PNG predictor stream must decode");
                            checked += 1;
                        }
                    } else {
                        let ok = check_single_stream(
                            &format!("flate-p{predictor}-b{bpc}-c{colors}-col{columns}"),
                            &dp,
                            &compressed_plain,
                            &[],
                            &params,
                        );
                        assert!(ok, "valid Flate/TIFF predictor stream must decode");
                        checked += 1;
                    }
                }
            }
        }
    }

    // 2. Short last rows across all bpc, colors, TIFF (2) and PNG (15) predictors.
    for &bpc in &[1_usize, 2, 4, 8, 16] {
        for &colors in &[1_usize, 2, 3, 4] {
            let columns = 9_usize;
            let row_len = (columns * colors * bpc).div_ceil(8);
            for &predictor in &[2_u32, 15] {
                let full = if predictor == 15 {
                    png_mixed_payload(row_len, 4, 4)
                } else {
                    pattern_bytes(row_len * 4, bpc + colors * 11)
                };
                let dp = format!(
                    "/Filter /FlateDecode /DecodeParms << /Predictor {predictor} /Colors {colors} /BitsPerComponent {bpc} /Columns {columns} >>"
                );
                let cuts = [
                    0_usize,
                    1,
                    2.min(full.len()),
                    (row_len / 2).min(full.len()),
                    row_len.min(full.len()),
                    (row_len + 1).min(full.len()),
                    (row_len + 2).min(full.len()),
                    (2 * row_len + 1).min(full.len()),
                    (2 * row_len + 3).min(full.len()),
                    full.len().saturating_sub(1),
                ];
                for &cut in &cuts {
                    let comp = zlib_compress(&full[..cut]);
                    check_single_stream(
                        &format!("short-row-p{predictor}-b{bpc}-c{colors}-cut{cut}"),
                        &dp,
                        &comp,
                        &[],
                        &params,
                    );
                    checked += 1;
                }
            }
        }
    }

    // 3. Invalid predictor, invalid bpc, zero columns, zero colors.
    let small = zlib_compress(&pattern_bytes(64, 3));
    for (tag, dp) in [
        ("pred-0", "<< /Predictor 0 /Columns 8 >>"),
        ("pred-3", "<< /Predictor 3 /Columns 8 >>"),
        ("pred-9", "<< /Predictor 9 /Columns 8 >>"),
        ("pred-16", "<< /Predictor 16 /Columns 8 >>"),
        ("bpc-0", "<< /Predictor 2 /BitsPerComponent 0 /Columns 8 >>"),
        ("bpc-3", "<< /Predictor 2 /BitsPerComponent 3 /Columns 8 >>"),
        (
            "bpc-5",
            "<< /Predictor 12 /BitsPerComponent 5 /Columns 8 >>",
        ),
        (
            "bpc-12",
            "<< /Predictor 12 /BitsPerComponent 12 /Columns 8 >>",
        ),
        (
            "bpc-32",
            "<< /Predictor 2 /BitsPerComponent 32 /Columns 8 >>",
        ),
        ("col-0", "<< /Predictor 2 /Columns 0 >>"),
        ("colors-0", "<< /Predictor 12 /Colors 0 /Columns 8 >>"),
    ] {
        let ok = check_single_stream(
            tag,
            &format!("/Filter /FlateDecode /DecodeParms {dp}"),
            &small,
            &[],
            &params,
        );
        assert!(!ok, "{tag}: invalid predictor params must fail");
        checked += 1;
    }

    assert!(
        checked >= 1500,
        "expected >= 1500 Flate structured cases, ran {checked}"
    );
}

#[test]
fn diff_flate_headers_checksums_truncation_and_decode_parms() {
    let params = ImageDecodeParams::default();
    let payload = png_mixed_payload(24, 10, 3);
    let valid_zlib = zlib_compress(&payload);

    // 1. Empty, 1-byte, 2-byte, raw deflate, wrong Adler-32 checksum, bad headers, trailing garbage.
    let mut bad_adler = valid_zlib.clone();
    let last = bad_adler.len() - 1;
    bad_adler[last] ^= 0x55;

    let mut bad_cmf = valid_zlib.clone();
    bad_cmf[0] = 0x79; // wrong compression method (not 8)

    let mut bad_flg = valid_zlib.clone();
    bad_flg[1] ^= 0x01; // breaks (cmf<<8 | flg) % 31 == 0

    let mut fdict_set = valid_zlib.clone();
    let cmf = fdict_set[0];
    let flg_base = (fdict_set[1] | 0x20) & !0x1F;
    let rem = ((u16::from(cmf) << 8) | u16::from(flg_base)) % 31;
    fdict_set[1] = flg_base + if rem == 0 { 0 } else { (31 - rem) as u8 };

    let raw_deflate = valid_zlib[2..valid_zlib.len() - 4].to_vec();
    let mut trailing_garbage = valid_zlib.clone();
    trailing_garbage.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0xFF]);

    // Deflate block that references distance before start (triggers zero-window retry).
    // Fixed Huffman block containing a length=3, dist=1 match at byte 0 followed by EOB.
    let backref_before_start: &[u8] = &[0x78, 0x9C, 0x03, 0x02, 0x00, 0x00, 0x00];

    let dp = "/Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns 8 >>";
    for (label, bytes) in [
        ("empty", &[][..]),
        ("one-byte", &[0x78][..]),
        ("two-bytes", &[0x78, 0x9C][..]),
        ("bad-adler", &bad_adler[..]),
        ("bad-cmf", &bad_cmf[..]),
        ("bad-flg", &bad_flg[..]),
        ("fdict-set", &fdict_set[..]),
        ("raw-deflate", &raw_deflate[..]),
        ("trailing-garbage", &trailing_garbage[..]),
        ("backref-before-start", backref_before_start),
        ("garbage-only", &[0xFF, 0xFE, 0xAA, 0x55, 0x01, 0x02][..]),
    ] {
        check_single_stream(
            &format!("hdr-plain-{label}"),
            "/Filter /FlateDecode",
            bytes,
            &[],
            &params,
        );
        check_single_stream(&format!("hdr-png-{label}"), dp, bytes, &[], &params);
    }

    // 2. Every truncation offset of valid_zlib and raw_deflate.
    for cut in 0..=valid_zlib.len() {
        check_single_stream(
            &format!("trunc-zlib-{cut}"),
            "/Filter /FlateDecode",
            &valid_zlib[..cut],
            &[],
            &params,
        );
        check_single_stream(
            &format!("trunc-zlib-png-{cut}"),
            dp,
            &valid_zlib[..cut],
            &[],
            &params,
        );
    }
    for cut in 0..=raw_deflate.len() {
        check_single_stream(
            &format!("trunc-raw-{cut}"),
            "/Filter /FlateDecode",
            &raw_deflate[..cut],
            &[],
            &params,
        );
    }

    // 3. Missing, contradicting, abbreviated, and indirect-reference DecodeParms & Filter.
    // Extra objects: obj 4 = predictor dict, obj 5 = array [4 0 R], obj 6 = other predictor dict.
    let extra_objs = vec![
        b"<< /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns 8 >>".to_vec(),
        b"[ 4 0 R ]".to_vec(),
        b"<< /Predictor 12 /Colors 1 /BitsPerComponent 8 /Columns 24 >>".to_vec(),
    ];
    let dict_cases = [
        ("missing-dp", "/Filter /FlateDecode"),
        ("null-dp", "/Filter /FlateDecode /DecodeParms null"),
        ("empty-dp", "/Filter /FlateDecode /DecodeParms << >>"),
        ("indirect-dp", "/Filter /FlateDecode /DecodeParms 4 0 R"),
        ("dangling-dp", "/Filter /FlateDecode /DecodeParms 99 0 R"),
        (
            "array-dp-on-name",
            "/Filter /FlateDecode /DecodeParms [4 0 R]",
        ),
        ("abbrev-f-dp-indirect", "/F /Fl /DP 4 0 R"),
        (
            "dp-beats-decodeparms",
            "/Filter /FlateDecode /DP 6 0 R /DecodeParms 4 0 R",
        ),
        (
            "arr-filter-bare-dict-dp",
            "/Filter [/FlateDecode] /DecodeParms << /Predictor 15 /Colors 3 /Columns 8 >>",
        ),
        (
            "arr-filter-indirect-dict-in-arr",
            "/Filter [/FlateDecode] /DecodeParms [4 0 R]",
        ),
        (
            "arr-filter-indirect-arr-dp",
            "/Filter [/FlateDecode] /DecodeParms 5 0 R",
        ),
        (
            "arr-filter-null-dp",
            "/Filter [/FlateDecode] /DecodeParms [null]",
        ),
        (
            "arr-filter-empty-dp",
            "/Filter [/FlateDecode] /DecodeParms []",
        ),
        (
            "arr-filter-dangling-entry",
            "/Filter [/FlateDecode] /DecodeParms [99 0 R]",
        ),
        (
            "arr-filter-with-unknown",
            "/Filter [/BogusFilter /FlateDecode] /DecodeParms [null 4 0 R]",
        ),
        (
            "bogus-f-name-with-filter-arr",
            "/F /BogusFilter /Filter [/FlateDecode] /DecodeParms [4 0 R]",
        ),
        ("ext-f-string", "/F (external.bin) /Filter /FlateDecode"),
        (
            "ext-f-dict",
            "/F << /F (external.bin) >> /Filter /FlateDecode",
        ),
        (
            "multi-asciihex-flate",
            "/Filter [/ASCIIHexDecode /FlateDecode]",
        ),
        ("runlength-only", "/Filter /RunLengthDecode"),
    ];
    for (tag, dict_str) in dict_cases {
        check_single_stream(tag, dict_str, &valid_zlib, &extra_objs, &params);
    }
}

#[test]
fn diff_wrapped_flate_dct_decode() {
    let base_jpg = include_bytes!("../tests/fixtures/codecs/base.jpg");
    let prog_jpg = include_bytes!("../tests/fixtures/codecs/prog.jpg");
    let prog_gray = include_bytes!("../tests/fixtures/codecs/prog-gray.jpg");
    let spectral = include_bytes!("../tests/fixtures/codecs/spectral.jpg");

    let extra_objs = vec![
        b"<< /Predictor 12 /Colors 1 /BitsPerComponent 8 /Columns 16 >>".to_vec(),
        b"<< /ColorTransform 0 >>".to_vec(),
        b"<< /ColorTransform 1 >>".to_vec(),
    ];

    for (name, jpg, default_comps) in [
        ("base", base_jpg.as_slice(), Some(3_u8)),
        ("prog", prog_jpg.as_slice(), Some(3_u8)),
        ("prog-gray", prog_gray.as_slice(), Some(1_u8)),
        ("spectral", spectral.as_slice(), Some(3_u8)),
    ] {
        let flate_jpg = zlib_compress(jpg);
        let params = ImageDecodeParams {
            width: 256,
            height: 256,
            num_components: default_comps,
            ..ImageDecodeParams::default()
        };

        // Direct /DCTDecode and wrapped [/FlateDecode /DCTDecode] with varied DecodeParms + indirect refs.
        for (tag, dict_str, body) in [
            ("direct", "/Filter /DCTDecode", jpg),
            (
                "direct-ct0",
                "/Filter /DCTDecode /DecodeParms << /ColorTransform 0 >>",
                jpg,
            ),
            (
                "direct-ct1-ref",
                "/Filter /DCTDecode /DecodeParms 6 0 R",
                jpg,
            ),
            (
                "wrapped-plain",
                "/Filter [/FlateDecode /DCTDecode]",
                flate_jpg.as_slice(),
            ),
            (
                "wrapped-nulls",
                "/Filter [/FlateDecode /DCTDecode] /DecodeParms [null null]",
                flate_jpg.as_slice(),
            ),
            (
                "wrapped-ct0-ref",
                "/Filter [/FlateDecode /DCTDecode] /DecodeParms [null 5 0 R]",
                flate_jpg.as_slice(),
            ),
            (
                "wrapped-ct1-ref",
                "/Filter [/FlateDecode /DCTDecode] /DecodeParms [null 6 0 R]",
                flate_jpg.as_slice(),
            ),
            (
                "wrapped-bare-dp",
                "/Filter [/FlateDecode /DCTDecode] /DecodeParms << /ColorTransform 0 >>",
                flate_jpg.as_slice(),
            ),
            (
                "wrapped-abbrev",
                "/F [/Fl /DCT] /DP [null 5 0 R]",
                flate_jpg.as_slice(),
            ),
            (
                "wrapped-damaged-flate",
                "/Filter [/FlateDecode /DCTDecode]",
                &flate_jpg[..flate_jpg.len() / 2],
            ),
        ] {
            let ok = check_single_stream(
                &format!("dct-{name}-{tag}"),
                dict_str,
                body,
                &extra_objs,
                &params,
            );
            if tag == "direct" || tag == "wrapped-plain" {
                assert!(ok, "dct-{name}-{tag} must decode validly");
            }
        }

        // Wrapped JPEG with an outer Flate PNG predictor (Up filter = 2 per 16-byte row).
        let mut up_rows = Vec::new();
        let mut prev = [0_u8; 16];
        for chunk in jpg.chunks(16) {
            up_rows.push(2_u8);
            for (i, &b) in chunk.iter().enumerate() {
                up_rows.push(b.wrapping_sub(prev[i]));
                prev[i] = b;
            }
        }
        let comp_pred = zlib_compress(&up_rows);
        let ok = check_single_stream(
            &format!("dct-{name}-wrapped-pred"),
            "/Filter [/FlateDecode /DCTDecode] /DecodeParms [4 0 R 6 0 R]",
            &comp_pred,
            &extra_objs,
            &params,
        );
        assert!(ok, "dct-{name}-wrapped-pred must decode validly");

        // Oversized dimensions trigger maybe_patch_jpeg_dimensions; width > u16::MAX must fail identically.
        let small_params = ImageDecodeParams {
            width: 8,
            height: 8,
            num_components: default_comps,
            ..ImageDecodeParams::default()
        };
        check_single_stream(
            &format!("dct-{name}-patch-dims"),
            "/Filter [/FlateDecode /DCTDecode]",
            &flate_jpg,
            &[],
            &small_params,
        );
        let huge_params = ImageDecodeParams {
            width: 70_000,
            height: 70_000,
            num_components: default_comps,
            ..ImageDecodeParams::default()
        };
        assert!(!check_single_stream(
            &format!("dct-{name}-oversized"),
            "/Filter [/FlateDecode /DCTDecode]",
            &flate_jpg,
            &[],
            &huge_params,
        ));
    }
}

#[test]
fn diff_jbig2_with_and_without_globals() {
    let generic = include_bytes!("../tests/fixtures/codecs/generic.jb2");
    let symbols = include_bytes!("../tests/fixtures/codecs/symbols.jb2");
    let globals = include_bytes!("../tests/fixtures/codecs/symbols.globals");
    let globals_flate = zlib_compress(globals);

    // Extra objects:
    // obj 4: uncompressed globals stream
    // obj 5: Flate-compressed globals stream
    // obj 6: indirect DecodeParms dict pointing to obj 4
    // obj 7: empty globals stream
    // obj 8: damaged globals stream
    let extra_objs = vec![
        make_stream_obj("", globals),
        make_stream_obj("/Filter /FlateDecode", &globals_flate),
        b"<< /JBIG2Globals 4 0 R >>".to_vec(),
        make_stream_obj("", b""),
        make_stream_obj("", &[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03]),
    ];

    for &is_indexed in &[false, true] {
        let params = ImageDecodeParams {
            is_indexed,
            width: 256,
            height: 256,
            ..ImageDecodeParams::default()
        };
        let ok_generic = check_single_stream(
            &format!("jbig2-generic-idx{is_indexed}"),
            "/Filter /JBIG2Decode",
            generic,
            &extra_objs,
            &params,
        );
        assert!(ok_generic, "generic.jb2 must decode validly");

        for (tag, dict_str, body, must_succeed) in [
            (
                "symbols-inline-globals",
                "/Filter /JBIG2Decode /DecodeParms << /JBIG2Globals 4 0 R >>",
                symbols.as_slice(),
                true,
            ),
            (
                "symbols-flate-globals",
                "/Filter /JBIG2Decode /DecodeParms << /JBIG2Globals 5 0 R >>",
                symbols.as_slice(),
                true,
            ),
            (
                "symbols-indirect-dp",
                "/Filter /JBIG2Decode /DecodeParms 6 0 R",
                symbols.as_slice(),
                true,
            ),
            (
                "symbols-arr-indirect-dp",
                "/Filter [/JBIG2Decode] /DecodeParms [6 0 R]",
                symbols.as_slice(),
                true,
            ),
            (
                "symbols-no-globals",
                "/Filter /JBIG2Decode",
                symbols.as_slice(),
                false,
            ),
            (
                "symbols-empty-globals",
                "/Filter /JBIG2Decode /DecodeParms << /JBIG2Globals 7 0 R >>",
                symbols.as_slice(),
                false,
            ),
            (
                "symbols-damaged-globals",
                "/Filter /JBIG2Decode /DecodeParms << /JBIG2Globals 8 0 R >>",
                symbols.as_slice(),
                false,
            ),
            (
                "symbols-dangling-globals",
                "/Filter /JBIG2Decode /DecodeParms << /JBIG2Globals 99 0 R >>",
                symbols.as_slice(),
                false,
            ),
            ("generic-empty", "/Filter /JBIG2Decode", &[][..], false),
            (
                "generic-trunc-half",
                "/Filter /JBIG2Decode",
                &generic[..generic.len() / 2],
                false,
            ),
        ] {
            let ok = check_single_stream(
                &format!("jbig2-{tag}-idx{is_indexed}"),
                dict_str,
                body,
                &extra_objs,
                &params,
            );
            if must_succeed {
                assert!(ok, "jbig2-{tag}-idx{is_indexed} must succeed");
            }
        }
    }
}

#[test]
fn diff_ccitt_all_modes_and_flags() {
    let g4 = include_bytes!("../tests/fixtures/codecs/g4.fax");
    let g3_1d = include_bytes!("../tests/fixtures/codecs/g3-1d.fax");
    let g3_2d = include_bytes!("../tests/fixtures/codecs/g3-2d.fax");

    // 1. Full sweep over K (<0, 0, >0), BlackIs1, EncodedByteAlign, EndOfLine, EndOfBlock, is_indexed.
    for (name, k, bytes) in [
        ("g4", -1_i32, g4.as_slice()),
        ("g3-1d", 0_i32, g3_1d.as_slice()),
        ("g3-2d", 4_i32, g3_2d.as_slice()),
    ] {
        for &black_is_1 in &[false, true] {
            for &byte_align in &[false, true] {
                for &eol in &[false, true] {
                    for &eob in &[false, true] {
                        for &is_indexed in &[false, true] {
                            let dict = format!(
                                "/Filter /CCITTFaxDecode /DecodeParms << /K {k} /Columns 256 /Rows 256 /BlackIs1 {black_is_1} /EncodedByteAlign {byte_align} /EndOfLine {eol} /EndOfBlock {eob} >>"
                            );
                            let params = ImageDecodeParams {
                                is_indexed,
                                width: 256,
                                height: 256,
                                ..ImageDecodeParams::default()
                            };
                            let ok = check_single_stream(
                                &format!(
                                    "ccitt-{name}-b{black_is_1}-a{byte_align}-eol{eol}-eob{eob}-idx{is_indexed}"
                                ),
                                &dict,
                                bytes,
                                &[],
                                &params,
                            );
                            if !byte_align && !eol && eob {
                                assert!(ok, "valid {name} must succeed");
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Wrong Rows (0, smaller, larger), missing Columns, non-byte-aligned Columns, indirect DP, damaged lines.
    let extra_objs = vec![b"<< /K -1 /Columns 256 /Rows 256 /BlackIs1 true >>".to_vec()];
    for &is_indexed in &[false, true] {
        for &(tag, k, cols, dict_rows, param_h, bytes) in &[
            (
                "rows0-h0",
                -1_i32,
                Some(256_u32),
                Some(0_u32),
                0_u32,
                g4.as_slice(),
            ),
            ("rows0-h256", -1, Some(256), Some(0), 256, g4.as_slice()),
            ("rows-small", -1, Some(256), Some(10), 10, g4.as_slice()),
            ("rows-large-h0", -1, Some(256), Some(512), 0, g4.as_slice()),
            (
                "rows-large-h512",
                -1,
                Some(256),
                Some(512),
                512,
                g4.as_slice(),
            ),
            ("missing-cols", 0, None, Some(16), 16, g3_1d.as_slice()),
            ("odd-cols-7", 0, Some(7), Some(16), 16, g3_1d.as_slice()),
            ("odd-cols-255", -1, Some(255), Some(32), 32, g4.as_slice()),
            ("k-pos-2", 2, Some(256), Some(256), 256, g3_2d.as_slice()),
            (
                "trunc-partial-rows",
                -1,
                Some(256),
                Some(256),
                256,
                &g4[..g4.len() / 2],
            ),
            (
                "trunc-g3-partial",
                0,
                Some(256),
                Some(256),
                256,
                &g3_1d[..g3_1d.len() / 2],
            ),
            ("empty", -1, Some(256), Some(256), 256, &[][..]),
        ] {
            let mut dp = format!("/K {k}");
            if let Some(c) = cols {
                dp.push_str(&format!(" /Columns {c}"));
            }
            if let Some(r) = dict_rows {
                dp.push_str(&format!(" /Rows {r}"));
            }
            let params = ImageDecodeParams {
                is_indexed,
                width: cols.unwrap_or(1728),
                height: param_h,
                ..ImageDecodeParams::default()
            };
            check_single_stream(
                &format!("ccitt-edge-{tag}-idx{is_indexed}"),
                &format!("/Filter /CCITTFaxDecode /DecodeParms << {dp} >>"),
                bytes,
                &[],
                &params,
            );
        }

        // Damaged line inside otherwise valid G4/G3 streams.
        for (name, k, orig) in [
            ("g4", -1, g4.as_slice()),
            ("g3-1d", 0, g3_1d.as_slice()),
            ("g3-2d", 4, g3_2d.as_slice()),
        ] {
            let mut dmg = orig.to_vec();
            let mid = dmg.len() / 2;
            dmg[mid] ^= 0xFF;
            dmg[mid + 1] ^= 0xAA;
            let params = ImageDecodeParams {
                is_indexed,
                width: 256,
                height: 256,
                ..ImageDecodeParams::default()
            };
            check_single_stream(
                &format!("ccitt-damaged-line-{name}-idx{is_indexed}"),
                &format!(
                    "/Filter /CCITTFaxDecode /DecodeParms << /K {k} /Columns 256 /Rows 256 >>"
                ),
                &dmg,
                &[],
                &params,
            );
        }

        let params = ImageDecodeParams {
            is_indexed,
            width: 256,
            height: 256,
            ..ImageDecodeParams::default()
        };
        assert!(check_single_stream(
            &format!("ccitt-indirect-dp-idx{is_indexed}"),
            "/F /CCF /DP 4 0 R",
            g4,
            &extra_objs,
            &params,
        ));
        assert!(check_single_stream(
            &format!("ccitt-arr-indirect-dp-idx{is_indexed}"),
            "/Filter [/CCITTFaxDecode] /DecodeParms [4 0 R]",
            g4,
            &extra_objs,
            &params,
        ));
    }
}

#[test]
fn diff_jpx_palette_alpha_16bit_and_reduced_size() {
    let one_jp2 = include_bytes!("../tests/fixtures/codecs/one.jp2");
    let tiles_j2k = include_bytes!("../tests/fixtures/codecs/tiles.j2k");
    let checker_jp2 = include_bytes!("../tests/fixtures/checkerboard-mask.jp2");
    let palette_jp2 = build_palette_jp2(checker_jp2);
    let (alpha_jp2, alpha_w, alpha_h) = extract_jpx_from_pdf(include_bytes!(
        "../../../tests/fixtures/scan-raster-jpx/rgb-alpha.pdf"
    ));
    let (gray16_jp2, g16_w, g16_h) = extract_jpx_from_pdf(include_bytes!(
        "../../../tests/fixtures/scan-raster-jpx/gray16.pdf"
    ));

    // Confirm our synthesized palette JP2, alpha JP2, and 16-bit JP2 genuinely decode with expected metadata.
    {
        let objs = vec![make_stream_obj("/Filter /JPXDecode", &palette_jp2)];
        let (pdf, id) = stream_from_objects(&objs, 0);
        let st = pdf.xref().get::<Stream<'_>>(id).unwrap();
        let res = st
            .decoded_image(&ImageDecodeParams {
                width: 128,
                height: 128,
                ..ImageDecodeParams::default()
            })
            .expect("palette JP2 must decode validly");
        // Because both hayro-syntax and codec.rs set `resolve_palette_indices: false`,
        // a valid JP2 with `colr=sRGB` + `pclr` + `cmap` decodes as 1-channel palette indices
        // (`ImageColorSpace::Gray`); if `pclr`/`cmap` were not parsed, `colr=sRGB` with 1
        // codestream component would fail to open.
        assert!(matches!(
            res.image_data.as_ref().unwrap().color_space,
            Some(ImageColorSpace::Gray)
        ));
        assert_eq!(res.data.len(), 128 * 128);
    }
    {
        let objs = vec![make_stream_obj("/Filter /JPXDecode", &alpha_jp2)];
        let (pdf, id) = stream_from_objects(&objs, 0);
        let st = pdf.xref().get::<Stream<'_>>(id).unwrap();
        let res = st
            .decoded_image(&ImageDecodeParams {
                width: alpha_w,
                height: alpha_h,
                ..ImageDecodeParams::default()
            })
            .expect("rgb-alpha JP2 must decode validly");
        assert!(
            res.image_data.as_ref().unwrap().alpha.is_some(),
            "rgb-alpha JP2 must carry alpha"
        );
    }
    {
        let objs = vec![make_stream_obj("/Filter /JPXDecode", &gray16_jp2)];
        let (pdf, id) = stream_from_objects(&objs, 0);
        let st = pdf.xref().get::<Stream<'_>>(id).unwrap();
        let res = st
            .decoded_image(&ImageDecodeParams {
                is_indexed: true,
                width: g16_w,
                height: g16_h,
                ..ImageDecodeParams::default()
            })
            .expect("gray16 JP2 must decode validly");
        assert_eq!(res.image_data.as_ref().unwrap().bits_per_component, 16);
    }

    let fixtures: [(&str, &[u8], u32, u32); 6] = [
        ("one-jp2", one_jp2, 128, 128),
        ("tiles-j2k", tiles_j2k, 128, 128),
        ("checker-jp2", checker_jp2, 128, 128),
        ("palette-jp2", &palette_jp2, 128, 128),
        ("rgb-alpha-jp2", &alpha_jp2, alpha_w, alpha_h),
        ("gray16-jp2", &gray16_jp2, g16_w, g16_h),
    ];

    for (name, bytes, w, h) in fixtures {
        for &target in &[
            None,
            Some((64_u32, 64_u32)),
            Some((32, 32)),
            Some((16, 16)),
            Some((1, 1)),
        ] {
            for &is_indexed in &[false, true] {
                for &num_components in &[None, Some(1_u8), Some(3_u8), Some(4_u8)] {
                    let params = ImageDecodeParams {
                        is_indexed,
                        num_components,
                        target_dimension: target,
                        width: w,
                        height: h,
                        ..ImageDecodeParams::default()
                    };
                    check_single_stream(
                        &format!("jpx-{name}-t{target:?}-idx{is_indexed}-nc{num_components:?}"),
                        "/Filter /JPXDecode",
                        bytes,
                        &[],
                        &params,
                    );
                }
            }
        }
        // Truncated & empty JPX must match on failure too.
        check_single_stream(
            &format!("jpx-{name}-trunc"),
            "/Filter /JPXDecode",
            &bytes[..bytes.len() / 3],
            &[],
            &ImageDecodeParams {
                width: w,
                height: h,
                ..ImageDecodeParams::default()
            },
        );
    }
    assert!(!check_single_stream(
        "jpx-empty",
        "/Filter /JPXDecode",
        b"",
        &[],
        &ImageDecodeParams::default(),
    ));
}

fn mutate_bytes(rng: &mut Rng, src: &[u8]) -> Vec<u8> {
    let mut out = src.to_vec();
    let ops = 1 + rng.next_usize(3);
    for _ in 0..ops {
        match rng.next_usize(8) {
            0 => {
                // Truncate
                if !out.is_empty() {
                    let cut = rng.next_usize(out.len());
                    out.truncate(cut);
                }
            }
            1 => {
                // Single or multi bit flip
                if !out.is_empty() {
                    let flips = 1 + rng.next_usize(4);
                    for _ in 0..flips {
                        let i = rng.next_usize(out.len());
                        out[i] ^= 1_u8 << (rng.next_u8() & 7);
                    }
                }
            }
            2 => {
                // Random byte overwrite
                if !out.is_empty() {
                    let i = rng.next_usize(out.len());
                    out[i] = rng.next_u8();
                }
            }
            3 => {
                // Zero or 0xFF run overwrite
                if !out.is_empty() {
                    let start = rng.next_usize(out.len());
                    let len = 1 + rng.next_usize(16.min(out.len() - start));
                    let fill = if rng.next_bool() { 0x00 } else { 0xFF };
                    out[start..start + len].fill(fill);
                }
            }
            4 => {
                // Delete slice
                if out.len() > 2 {
                    let start = rng.next_usize(out.len() - 1);
                    let len = 1 + rng.next_usize(8.min(out.len() - start));
                    out.drain(start..start + len);
                }
            }
            5 => {
                // Insert random bytes (prefix, middle, or suffix)
                let pos = if out.is_empty() {
                    0
                } else {
                    rng.next_usize(out.len() + 1)
                };
                let count = 1 + rng.next_usize(6);
                let extra: Vec<u8> = (0..count).map(|_| rng.next_u8()).collect();
                out.splice(pos..pos, extra);
            }
            6 => {
                // Header corruption (first 16 bytes)
                let lim = out.len().min(16);
                if lim > 0 {
                    let i = rng.next_usize(lim);
                    out[i] ^= 1_u8 << (rng.next_u8() & 7);
                }
            }
            _ => {
                // Trailer corruption (last 8 bytes)
                let lim = out.len().min(8);
                if lim > 0 {
                    let i = out.len() - 1 - rng.next_usize(lim);
                    out[i] = rng.next_u8();
                }
            }
        }
    }
    out
}

/// Several cores give the picture that one core gives, also a damaged one.
#[test]
fn diff_jpeg_on_several_cores() {
    let mut rng = Rng(0x5EED_C0DE_2026_1231);
    macro_rules! picture {
        ($name:literal) => {
            (
                $name,
                include_bytes!(concat!("../tests/fixtures/codecs/rows-", $name, ".jpg")).as_slice(),
            )
        };
    }
    let pictures = [
        (picture!("444"), (637, 475, 3)),
        (picture!("420"), (637, 475, 3)),
        (picture!("420-restart"), (637, 475, 3)),
        (picture!("422-restart"), (637, 475, 3)),
        (picture!("gray"), (637, 475, 1)),
        (picture!("cmyk"), (637, 475, 4)),
        // The colors have no code for an unchanged level.
        (picture!("no-level-code"), (16, 1376, 3)),
        // Their blocks have no code for an early end.
        (picture!("no-end-code"), (16, 1376, 3)),
        // The table of the levels is defined again behind a fill byte.
        (picture!("table-twice"), (512, 512, 1)),
        // A strip has more than 256 restart markers.
        (picture!("many-restarts"), (256, 264, 1)),
    ];
    for ((name, picture), (width, height, components)) in pictures {
        for case in 0..400 {
            let body = if case == 0 {
                picture.to_vec()
            } else {
                mutate_bytes(&mut rng, picture)
            };
            let objects = [make_stream_obj("/Filter /DCTDecode", &body)];
            let (pdf, id) = stream_from_objects(&objects, 0);
            let stream = pdf.xref().get::<Stream<'_>>(id).expect("stream");
            let params = ImageDecodeParams {
                num_components: Some(components),
                width,
                height,
                ..ImageDecodeParams::default()
            };
            let on = |cores| decode(&stream, &params, &Stop::default(), cores);
            let drawn = compare_results(&format!("{name} {case}"), on(1), on(5));
            assert!(drawn || case > 0, "{name}");
        }
    }
}

fn jpx_dims_bounded(data: &[u8]) -> bool {
    const MAX_DIM: u32 = 2048;
    for w in data.windows(16) {
        if &w[0..4] == b"ihdr" {
            let h = u32::from_be_bytes([w[4], w[5], w[6], w[7]]);
            let wid = u32::from_be_bytes([w[8], w[9], w[10], w[11]]);
            if h > MAX_DIM || wid > MAX_DIM {
                return false;
            }
        }
    }
    for i in 0..data.len().saturating_sub(36) {
        if data[i] == 0xFF && data[i + 1] == 0x51 {
            let xsiz = u32::from_be_bytes([data[i + 6], data[i + 7], data[i + 8], data[i + 9]]);
            let ysiz = u32::from_be_bytes([data[i + 10], data[i + 11], data[i + 12], data[i + 13]]);
            let xtsiz =
                u32::from_be_bytes([data[i + 22], data[i + 23], data[i + 24], data[i + 25]]);
            let ytsiz =
                u32::from_be_bytes([data[i + 26], data[i + 27], data[i + 28], data[i + 29]]);
            if xsiz > MAX_DIM || ysiz > MAX_DIM || xtsiz > MAX_DIM || ytsiz > MAX_DIM {
                return false;
            }
        }
    }
    true
}

#[test]
fn diff_random_damage_fixed_seed_25000_cases() {
    let mut rng = Rng(0x5EED_C0DE_2026_1227);

    // Prepare valid seeds across all 5 supported codec families.
    let flate_seeds: Vec<(String, Vec<u8>)> = vec![
        ("/Filter /FlateDecode".to_owned(), zlib_compress(&pattern_bytes(384, 1))),
        (
            "/Filter /FlateDecode /DecodeParms << /Predictor 2 /Colors 3 /BitsPerComponent 8 /Columns 16 >>".to_owned(),
            zlib_compress(&pattern_bytes(48 * 8, 2)),
        ),
        (
            "/Filter /FlateDecode /DecodeParms << /Predictor 2 /Colors 4 /BitsPerComponent 16 /Columns 7 >>".to_owned(),
            zlib_compress(&pattern_bytes(56 * 6, 3)),
        ),
        (
            "/Filter /FlateDecode /DecodeParms << /Predictor 2 /Colors 3 /BitsPerComponent 4 /Columns 9 >>".to_owned(),
            zlib_compress(&pattern_bytes(14 * 8, 4)),
        ),
        (
            "/Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns 11 >>".to_owned(),
            zlib_compress(&png_mixed_payload(33, 10, 4)),
        ),
        (
            "/Filter /FlateDecode /DecodeParms << /Predictor 14 /Colors 4 /BitsPerComponent 16 /Columns 5 >>".to_owned(),
            zlib_compress(&png_mixed_payload(40, 8, 3)),
        ),
        (
            "/Filter /FlateDecode /DecodeParms << /Predictor 12 /Colors 1 /BitsPerComponent 1 /Columns 19 >>".to_owned(),
            zlib_compress(&png_mixed_payload(3, 12, 2)),
        ),
    ];

    let base_jpg = include_bytes!("../tests/fixtures/codecs/base.jpg");
    let prog_jpg = include_bytes!("../tests/fixtures/codecs/prog.jpg");
    let prog_gray = include_bytes!("../tests/fixtures/codecs/prog-gray.jpg");
    let dct_seeds: Vec<(&str, Vec<u8>, Option<u8>)> = vec![
        ("/Filter /DCTDecode", base_jpg.to_vec(), Some(3)),
        ("/Filter /DCTDecode", prog_gray.to_vec(), Some(1)),
        (
            "/Filter [/FlateDecode /DCTDecode]",
            zlib_compress(base_jpg),
            Some(3),
        ),
        (
            "/Filter [/FlateDecode /DCTDecode] /DecodeParms [null << /ColorTransform 0 >>]",
            zlib_compress(prog_jpg),
            Some(3),
        ),
        (
            "/Filter [/FlateDecode /DCTDecode]",
            zlib_compress(prog_gray),
            Some(1),
        ),
    ];

    let generic_jb2 = include_bytes!("../tests/fixtures/codecs/generic.jb2");
    let symbols_jb2 = include_bytes!("../tests/fixtures/codecs/symbols.jb2");
    let symbols_globals = include_bytes!("../tests/fixtures/codecs/symbols.globals");

    let g4 = include_bytes!("../tests/fixtures/codecs/g4.fax");
    let g3_1d = include_bytes!("../tests/fixtures/codecs/g3-1d.fax");
    let g3_2d = include_bytes!("../tests/fixtures/codecs/g3-2d.fax");
    let ccitt_seeds: [(&[u8], i32); 3] = [(g4, -1), (g3_1d, 0), (g3_2d, 4)];

    let one_jp2 = include_bytes!("../tests/fixtures/codecs/one.jp2");
    let tiles_j2k = include_bytes!("../tests/fixtures/codecs/tiles.j2k");
    let checker_jp2 = include_bytes!("../tests/fixtures/checkerboard-mask.jp2");
    let palette_jp2 = build_palette_jp2(checker_jp2);
    let (alpha_jp2, alpha_w, alpha_h) = extract_jpx_from_pdf(include_bytes!(
        "../../../tests/fixtures/scan-raster-jpx/rgb-alpha.pdf"
    ));
    let (gray16_jp2, g16_w, g16_h) = extract_jpx_from_pdf(include_bytes!(
        "../../../tests/fixtures/scan-raster-jpx/gray16.pdf"
    ));
    let jpx_seeds: [(&[u8], u32, u32); 6] = [
        (one_jp2, 128, 128),
        (tiles_j2k, 128, 128),
        (checker_jp2, 128, 128),
        (&palette_jp2, 128, 128),
        (&alpha_jp2, alpha_w, alpha_h),
        (&gray16_jp2, g16_w, g16_h),
    ];

    let mut total = 0_usize;
    let mut ok_counts = [0_usize; 5];
    let mut err_counts = [0_usize; 5];

    // Family 0: Flate + predictors (6,000 cases).
    for case in 0..6_000_usize {
        let (seed_dict, src) = &flate_seeds[rng.next_usize(flate_seeds.len())];
        let body = if case % 40 == 0 {
            src.clone()
        } else {
            mutate_bytes(&mut rng, src)
        };
        let bad_dict;
        let dict = if case % 50 == 49 {
            bad_dict = "/Filter /FlateDecode /DecodeParms << /Predictor 99 /Columns 8 >>";
            bad_dict
        } else {
            seed_dict.as_str()
        };
        let ok = check_single_stream(
            &format!("fuzz-flate-{case}"),
            dict,
            &body,
            &[],
            &ImageDecodeParams::default(),
        );
        if ok {
            ok_counts[0] += 1;
        } else {
            err_counts[0] += 1;
        }
        total += 1;
    }

    // Family 1: DCT + Flate-wrapped DCT (5,000 cases).
    for case in 0..5_000_usize {
        let (dict, src, nc) = &dct_seeds[rng.next_usize(dct_seeds.len())];
        let body = if case % 40 == 0 {
            src.clone()
        } else {
            mutate_bytes(&mut rng, src)
        };
        let params = ImageDecodeParams {
            width: 256,
            height: 256,
            num_components: *nc,
            ..ImageDecodeParams::default()
        };
        let ok = check_single_stream(&format!("fuzz-dct-{case}"), dict, &body, &[], &params);
        if ok {
            ok_counts[1] += 1;
        } else {
            err_counts[1] += 1;
        }
        total += 1;
    }

    // Family 2: JBIG2 with and without Globals (4,500 cases).
    for case in 0..4_500_usize {
        let with_globals = rng.next_bool();
        let is_indexed = rng.next_bool();
        let params = ImageDecodeParams {
            is_indexed,
            width: 256,
            height: 256,
            ..ImageDecodeParams::default()
        };
        let ok = if with_globals {
            let body = if case % 30 == 0 {
                symbols_jb2.to_vec()
            } else {
                mutate_bytes(&mut rng, symbols_jb2)
            };
            let glob = if rng.next_usize(4) == 0 {
                mutate_bytes(&mut rng, symbols_globals)
            } else {
                symbols_globals.to_vec()
            };
            let extra = vec![make_stream_obj("", &glob)];
            check_single_stream(
                &format!("fuzz-jbig2-glob-{case}"),
                "/Filter /JBIG2Decode /DecodeParms << /JBIG2Globals 4 0 R >>",
                &body,
                &extra,
                &params,
            )
        } else {
            let body = if case % 30 == 0 {
                generic_jb2.to_vec()
            } else {
                mutate_bytes(&mut rng, generic_jb2)
            };
            check_single_stream(
                &format!("fuzz-jbig2-plain-{case}"),
                "/Filter /JBIG2Decode",
                &body,
                &[],
                &params,
            )
        };
        if ok {
            ok_counts[2] += 1;
        } else {
            err_counts[2] += 1;
        }
        total += 1;
    }

    // Family 3: CCITT K<0, 0, >0 + flags + Rows (5,000 cases).
    for case in 0..5_000_usize {
        let (src, k) = ccitt_seeds[rng.next_usize(ccitt_seeds.len())];
        let body = if case % 40 == 0 {
            src.to_vec()
        } else {
            mutate_bytes(&mut rng, src)
        };
        let black_is_1 = rng.next_bool();
        let byte_align = rng.next_usize(5) == 0;
        let is_indexed = rng.next_bool();
        let rows = [0_u32, 32, 256, 300][rng.next_usize(4)];
        let param_h = if rng.next_bool() { rows } else { 0 };
        let dict = format!(
            "/Filter /CCITTFaxDecode /DecodeParms << /K {k} /Columns 256 /Rows {rows} /BlackIs1 {black_is_1} /EncodedByteAlign {byte_align} >>"
        );
        let params = ImageDecodeParams {
            is_indexed,
            width: 256,
            height: param_h,
            ..ImageDecodeParams::default()
        };
        let ok = check_single_stream(&format!("fuzz-ccitt-{case}"), &dict, &body, &[], &params);
        if ok {
            ok_counts[3] += 1;
        } else {
            err_counts[3] += 1;
        }
        total += 1;
    }

    // Family 4: JPEG 2000 (JP2, J2K, palette, alpha, 16-bit, reduced size) (4,500 cases).
    for case in 0..4_500_usize {
        let (src, w, h) = jpx_seeds[rng.next_usize(jpx_seeds.len())];
        let body = if case % 30 == 0 {
            src.to_vec()
        } else {
            loop {
                let cand = mutate_bytes(&mut rng, src);
                if jpx_dims_bounded(&cand) {
                    break cand;
                }
            }
        };
        let is_indexed = rng.next_bool();
        let target = match rng.next_usize(3) {
            0 => None,
            1 => Some((32_u32, 32_u32)),
            _ => Some((64_u32, 64_u32)),
        };
        let params = ImageDecodeParams {
            is_indexed,
            target_dimension: target,
            width: w,
            height: h,
            ..ImageDecodeParams::default()
        };
        let ok = check_single_stream(
            &format!("fuzz-jpx-{case}"),
            "/Filter /JPXDecode",
            &body,
            &[],
            &params,
        );
        if ok {
            ok_counts[4] += 1;
        } else {
            err_counts[4] += 1;
        }
        total += 1;
    }

    assert_eq!(
        total, 25_000,
        "must run 25,000 fixed-seed random-damage cases"
    );
    // Ensure every family exercised BOTH succeeding and failing paths (not trivially degenerate).
    for (idx, name) in ["flate", "dct", "jbig2", "ccitt", "jpx"].iter().enumerate() {
        assert!(
            ok_counts[idx] > 0 && err_counts[idx] > 0,
            "{name} fuzz family must exercise both pass and fail (ok={}, err={})",
            ok_counts[idx],
            err_counts[idx]
        );
    }
}
