//! The slice's image cache must never change pixels: every case here renders
//! through the slice and through stock hayro 0.10.0 and compares them.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use evb_pdf_wasm_support::NativeErrorCode;
use hayro::hayro_interpret::{InterpreterSettings, RenderContent, Stop};
use hayro::hayro_syntax::Pdf;
use hayro::kurbo::Affine;
use hayro::vello_cpu::peniko::ImageAlphaType;
use hayro::vello_cpu::{RenderContext, RenderSettings as VelloRenderSettings, Resources};

use super::{SinglePageSlice, TileBackground, TileSession};

/// The tile renderer before it owned image decoding: stock hayro with a fresh cache.
fn stock_render(pdf: &[u8], w: u16, h: u16, bg: TileBackground, matrix: [f64; 6]) -> Vec<u8> {
    let pdf = Pdf::new(pdf.to_vec()).unwrap();
    let cache = hayro::RenderCache::new();
    let interpreter = InterpreterSettings {
        render_content: RenderContent::PAGE,
        ..InterpreterSettings::default()
    };
    let settings = hayro::RenderSettings {
        force_image_interpolation: false,
        aliasing_threshold: None,
        hinting: true,
        glyph_caching: false,
    };
    let mut ctx = RenderContext::new_with(
        w,
        h,
        VelloRenderSettings {
            num_threads: 0,
            ..VelloRenderSettings::default()
        },
    );
    hayro::render_into(
        &pdf.pages()[0],
        &cache,
        &interpreter,
        &settings,
        &mut ctx,
        Affine::new(matrix),
    );
    let mut pixmap = None;
    let resources = &mut Resources::new();
    super::paint(&mut ctx, &mut pixmap, bg, resources, 1, &Stop::default());
    pixmap.unwrap().take_rgba8(match bg {
        TileBackground::Transparent => ImageAlphaType::Alpha,
        TileBackground::OpaqueWhite => ImageAlphaType::AlphaPremultiplied,
    })
}

/// Builds a PDF from numbered objects; the last object is the catalog.
fn build_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (index, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", index + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes(),
    );
    for offset in &offsets {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root {} 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len() + 1,
            offsets.len()
        )
        .as_bytes(),
    );
    out
}

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\nendstream");
    out
}

/// One page drawing `content` with `resources`, after the given leading objects.
fn page_pdf(
    mut objects: Vec<Vec<u8>>,
    media: (f64, f64),
    resources: &str,
    content: &str,
) -> Vec<u8> {
    objects.push(stream("", content.as_bytes()));
    let contents = objects.len();
    let page = contents + 1;
    objects.push(
        format!(
            "<< /Type /Page /Parent {} 0 R /MediaBox [0 0 {} {}] /Resources << {resources} >> /Contents {contents} 0 R >>",
            page + 1,
            media.0,
            media.1
        )
        .into_bytes(),
    );
    objects.push(format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>").into_bytes());
    objects.push(format!("<< /Type /Catalog /Pages {} 0 R >>", page + 1).into_bytes());
    build_pdf(&objects)
}

/// A 1-bit "scanned text" bitmap: lines of word-like runs, MSB first.
fn bilevel_text_bitmap(width: usize, height: usize) -> Vec<u8> {
    let row_bytes = width.div_ceil(8);
    let mut data = vec![0xFF; row_bytes * height];
    let mut seed = 0x2545_f491_u32;
    for y in 0..height {
        let in_line = y % 36 >= 8 && y % 36 < 26;
        for x in 0..width {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let in_word = (x / 7 + y / 36) % 9 != 0;
            if in_line && in_word && seed % 5 < 3 {
                data[y * row_bytes + x / 8] &= !(0x80 >> (x % 8));
            }
        }
    }
    data
}

/// Renders a `cols x rows` tile grid of the page at `zoom` through `slice` and
/// stock hayro, asserting identical pixels for every tile.
fn assert_tiles_match_stock(
    slice: &mut SinglePageSlice,
    pdf: &[u8],
    media: (f64, f64),
    zoom: f64,
    grid: (u32, u32),
    bg: TileBackground,
) {
    let full_w = (media.0 * zoom).ceil() as u32;
    let full_h = (media.1 * zoom).ceil() as u32;
    let tile_w = full_w.div_ceil(grid.0);
    let tile_h = full_h.div_ceil(grid.1);
    for row in 0..grid.1 {
        for col in 0..grid.0 {
            let (x, y) = (col * tile_w, row * tile_h);
            let w = tile_w.min(full_w - x);
            let h = tile_h.min(full_h - y);
            let matrix = [
                zoom,
                0.0,
                0.0,
                -zoom,
                -f64::from(x),
                media.1 * zoom - f64::from(y),
            ];
            let (ours, _) = slice.render_tile(w, h, bg, matrix).unwrap().shown();
            let stock = stock_render(pdf, w as u16, h as u16, bg, matrix);
            assert!(
                ours == stock,
                "zoom {zoom}, tile ({col}, {row}) differs from stock hayro"
            );
        }
    }
}

#[test]
fn scan_tiles_reuse_one_decode_and_one_resample_per_zoom() {
    let (width, height) = (960, 1280);
    let bitmap = bilevel_text_bitmap(width, height);
    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&bitmap, 6);
    let media = (230.4, 307.2);
    let pdf = page_pdf(
        vec![stream(
            &format!(
                "/Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /FlateDecode"
            ),
            &compressed,
        )],
        media,
        "/XObject << /Im 1 0 R >>",
        "q 230.4 0 0 307.2 0 0 cm /Im Do Q",
    );
    let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();

    // Downscaled: 960 px drawn into 139 px, so hayro resamples before drawing.
    // The first tile decodes 1-bit Flate directly into a compact packed bitmap
    // (8x smaller than Luma8) and draws the pixmap; the rest reuse the pixmap
    // while keeping the decoded pixels warm within the budget for later zooms.
    assert_tiles_match_stock(
        &mut slice,
        &pdf,
        media,
        0.6,
        (3, 3),
        TileBackground::OpaqueWhite,
    );
    let packed_bytes = width.div_ceil(8) * height;
    assert_eq!(
        slice.image_cache_stats(),
        (packed_bytes + 139 * 185 * 4, 1, 1)
    );

    // Another zoom reuses the retained decoded pixels without re-decoding.
    assert_tiles_match_stock(
        &mut slice,
        &pdf,
        media,
        4.5,
        (4, 4),
        TileBackground::Transparent,
    );
    assert_eq!(
        slice.image_cache_stats(),
        (packed_bytes + (139 * 185 + width * height) * 4, 1, 2)
    );
}

#[test]
fn a_new_source_in_the_session_is_never_served_the_previous_pixels() {
    // Same object numbers and image geometry, different pixels.
    let page = |gray: u8| {
        page_pdf(
            vec![stream(
                "/Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceGray /BitsPerComponent 8",
                &vec![gray; 64 * 64],
            )],
            (64.0, 64.0),
            "/XObject << /Im 1 0 R >>",
            "q 64 0 0 64 0 0 cm /Im Do Q",
        )
    };
    let matrix: [f64; 6] = [0.5, 0.0, 0.0, -0.5, 0.0, 32.0];
    let mut session = TileSession::new();
    for gray in [0x20, 0xE0, 0x20] {
        let pdf = page(gray);
        let mut open = b"EVPT".to_vec();
        open.extend_from_slice(&1u32.to_le_bytes());
        open.extend_from_slice(&1u32.to_le_bytes());
        open.extend_from_slice(&pdf);
        session.handle_request(&open).unwrap();
        let mut render = b"EVPT".to_vec();
        render.extend_from_slice(&1u32.to_le_bytes());
        render.extend_from_slice(&2u32.to_le_bytes());
        for value in [32u32, 32, 1] {
            render.extend_from_slice(&value.to_le_bytes());
        }
        for value in matrix {
            render.extend_from_slice(&value.to_le_bytes());
        }
        let tile = session.handle_request(&render).unwrap();
        assert_eq!(&tile[..4], &[gray, gray, gray, 255]);
        assert_eq!(
            tile,
            stock_render(&pdf, 32, 32, TileBackground::OpaqueWhite, matrix)
        );
    }
}

#[test]
fn jpx_soft_mask_is_decoded_at_each_draw_size() {
    // A 128x128 grayscale checkerboard with 2x2 squares, encoded losslessly
    // with opj_compress -n 5. At 16x16 it decodes to a flat gray mask.
    let mask = include_bytes!("../tests/fixtures/checkerboard-mask.jp2");
    let image = "/Type /XObject /Subtype /Image /Width 128 /Height 128 /BitsPerComponent 8 /ColorSpace /DeviceGray";
    let pdf = page_pdf(
        vec![
            stream(&format!("{image} /SMask 2 0 R"), &[0; 128 * 128]),
            stream(&format!("{image} /Filter /JPXDecode"), mask),
        ],
        (144.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 16 0 0 16 128 0 cm /Im Do Q q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();
    let matrix = [1.0, 0.0, 0.0, -1.0, 0.0, 128.0];
    let bg = TileBackground::OpaqueWhite;
    let ours = slice
        .render_tile(144, 128, bg, matrix)
        .and_then(crate::Rendered::complete)
        .unwrap();
    assert!(ours == stock_render(&pdf, 144, 128, bg, matrix));
}

fn unequal_mask_pdf(content: &str, mask_size: usize, group: bool) -> Vec<u8> {
    let mask: Vec<u8> = (0..mask_size * mask_size)
        .map(|i| ((i * 71 + 127) & 255) as u8)
        .collect();
    let resources =
        "/XObject << /Im 1 0 R >> /ExtGState << /Mul << /BM /Multiply >> /Half << /ca 0.5 >> >>";
    let mut objects = vec![
        stream("/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 /ColorSpace [/Indexed /DeviceRGB 1 <ff00000000ff>] /SMask 2 0 R", &[0, 1, 1, 0]),
        stream(
            &format!("/Type /XObject /Subtype /Image /Width {mask_size} /Height {mask_size} /BitsPerComponent 8 /ColorSpace /DeviceGray /Interpolate true"),
            &mask,
        ),
    ];
    if group {
        objects.push(stream(
            &format!("/Type /XObject /Subtype /Form /BBox [0 0 256 256] /Group << /S /Transparency /I true /K false >> /Resources << {resources} >>"),
            content.as_bytes(),
        ));
        page_pdf(objects, (256.0, 256.0), "/XObject << /G 3 0 R >>", "/G Do")
    } else {
        page_pdf(objects, (256.0, 256.0), resources, content)
    }
}

fn render_unequal_mask(
    pdf: &[u8],
    bg: TileBackground,
    zoom: u32,
    force_old: bool,
) -> (Vec<u8>, (u64, u64)) {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            crate::render::force_unbounded_alpha(self.0);
        }
    }
    let _restore = Restore(crate::render::force_unbounded_alpha(force_old));
    crate::render::take_alpha_layer_cost();
    let mut slice = SinglePageSlice::open(pdf.to_vec()).unwrap();
    let side = 256 * zoom;
    let z = f64::from(zoom);
    let pixels = slice
        .render_tile(side, side, bg, [z, 0., 0., -z, 0., f64::from(side)])
        .and_then(crate::Rendered::complete)
        .unwrap();
    (pixels, crate::render::take_alpha_layer_cost())
}

#[test]
fn unequal_alpha_layer_bounds_preserve_pixels() {
    // Fractional edges, mirrored, rotated by 30 degrees, partly off the
    // viewport, and a minified image. Keep the exact original sampling.
    let draws = "q 14 0 0 8 20.3 20.2 cm /Im Do Q \
        q -14 0 0 8 60.3 20.2 cm /Im Do Q \
        q 12.124356 7 -4 6.928203 90.3 30.2 cm /Im Do Q \
        q 14 0 0 8 250.3 40.2 cm /Im Do Q \
        q 0.8 0 0 0.9 150.3 20.2 cm /Im Do Q";
    for (prefix, suffix, group, eligible) in [
        ("", "", false, true),
        ("q 15 15 200 200 re W n ", " Q", false, true),
        ("q 19.5 19.5 190 190 re W n ", " Q", false, false),
        ("q /Half gs ", " Q", false, true),
        (
            "0.25 0.6 0.7 rg 0 0 256 256 re f q /Mul gs ",
            " Q",
            false,
            true,
        ),
        ("", "", true, true),
    ] {
        let content = format!("{prefix}{draws}{suffix}");
        for mask_size in [1, 4] {
            let pdf = unequal_mask_pdf(&content, mask_size, group);
            for zoom in [1, 2] {
                for bg in [TileBackground::OpaqueWhite, TileBackground::Transparent] {
                    let (bounded, small) = render_unequal_mask(&pdf, bg, zoom, false);
                    let (expected, large) = render_unequal_mask(&pdf, bg, zoom, true);
                    assert_eq!(bounded, expected, "{prefix} {group} {mask_size} {zoom}");
                    assert!(large.0 > 0);
                    assert!(small.1 < large.1, "{prefix} {group} {mask_size} {zoom}");
                    if !eligible {
                        // Without work bounds, the fractional clip (19.5) takes the old
                        // full-height scope at 1x, and becomes whole-pixel (39.0) at 2x.
                        struct DisableWorkBounds(bool);
                        impl Drop for DisableWorkBounds {
                            fn drop(&mut self) {
                                crate::render::force_disable_work_bounds_alpha(self.0);
                            }
                        }
                        let _disable =
                            DisableWorkBounds(crate::render::force_disable_work_bounds_alpha(true));
                        let (integral_px, integral_cost) =
                            render_unequal_mask(&pdf, bg, zoom, false);
                        assert_eq!(integral_px, expected, "{prefix} {group} {mask_size} {zoom}");
                        if zoom == 1 {
                            assert_eq!(
                                integral_cost.1, large.1,
                                "fractional clip at 1x must take the old integral-clip scope"
                            );
                        } else {
                            assert!(
                                integral_cost.1 < large.1,
                                "19.5 becomes integral at 2x and may use the bounded integral scope"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn unequal_alpha_layer_bounds_limit_destructive_layer_rows() {
    let content: String = (0..200)
        .map(|i| {
            format!(
                "q 8 0 0 6 {} {} cm /Im Do Q ",
                4 + (i % 20) * 12,
                4 + (i / 20) * 12
            )
        })
        .collect();
    let pdf = unequal_mask_pdf(&content, 4, false);
    let (bounded, small) = render_unequal_mask(&pdf, TileBackground::OpaqueWhite, 1, false);
    let (expected, large) = render_unequal_mask(&pdf, TileBackground::OpaqueWhite, 1, true);
    assert_eq!(small.0, 200);
    assert_eq!(large, (200, 200 * 64));
    assert!(small.1 < large.1 / 8);
    assert_eq!(bounded, expected);
}

#[test]
fn draw_dependent_decodes_are_not_reused() {
    // One gray image drawn plainly, then under an inverting transfer function,
    // then through two forms whose /CS0 names different color spaces.
    let image = stream(
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 8",
        &[0, 1, 1, 0],
    );
    let named = stream(
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /CS0 /BitsPerComponent 8",
        &[0, 1, 1, 0],
    );
    let form = |cs: &str| {
        stream(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << /ColorSpace << /CS0 {cs} >> /XObject << /Im 2 0 R >> >>"
            ),
            b"q 1 0 0 1 0 0 cm /Im Do Q",
        )
    };
    let objects = vec![
        image,
        named,
        form("/DeviceGray"),
        form("[/Indexed /DeviceRGB 1 <FF000000FF00>]"),
        b"<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>".to_vec(),
    ];
    let pdf = page_pdf(
        objects,
        (40.0, 10.0),
        "/XObject << /Im 1 0 R /F1 3 0 R /F2 4 0 R >> /ExtGState << /Inv << /TR 5 0 R >> >>",
        "q 10 0 0 10 0 0 cm /Im Do Q q /Inv gs 10 0 0 10 10 0 cm /Im Do Q \
         q 10 0 0 10 20 0 cm /F1 Do Q q 10 0 0 10 30 0 cm /F2 Do Q",
    );
    let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();
    let matrix = [4.0, 0.0, 0.0, -4.0, 0.0, 40.0];
    for _ in 0..2 {
        let ours = slice
            .render_tile(160, 40, TileBackground::OpaqueWhite, matrix)
            .and_then(crate::Rendered::complete)
            .unwrap();
        assert!(ours == stock_render(&pdf, 160, 40, TileBackground::OpaqueWhite, matrix));
    }
    assert_eq!(
        slice.image_cache_stats(),
        (0, 0, 0),
        "transfer functions disable reuse"
    );

    // `/TR /Identity` sets no transfer function, so the device-space image is
    // reused, and the named one is still decoded per draw.
    let pdf = String::from_utf8_lossy(&pdf).replace("/TR 5 0 R", "/TR /Identity");
    let pdf = rebuild_xref(pdf.as_bytes());
    let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();
    for _ in 0..2 {
        let ours = slice
            .render_tile(160, 40, TileBackground::OpaqueWhite, matrix)
            .and_then(crate::Rendered::complete)
            .unwrap();
        assert!(ours == stock_render(&pdf, 160, 40, TileBackground::OpaqueWhite, matrix));
    }
    let (_, decoded, drawn) = slice.image_cache_stats();
    assert_eq!(
        (decoded, drawn),
        (1, 1),
        "only the device-space image is reused"
    );
}

/// Re-derives object offsets after an in-place text edit of a `build_pdf` file.
fn rebuild_xref(pdf: &[u8]) -> Vec<u8> {
    let text = String::from_utf8_lossy(pdf);
    let body_end = text.find("xref\n").unwrap();
    let mut objects = Vec::new();
    let mut rest = &text["%PDF-1.7\n".len()..body_end];
    while let Some(start) = rest.find(" 0 obj\n") {
        let end = rest.find("\nendobj\n").unwrap();
        objects.push(rest.as_bytes()[start + " 0 obj\n".len()..end].to_vec());
        rest = &rest[end + "\nendobj\n".len()..];
    }
    build_pdf(&objects)
}

/// Images whose whole drawn pixmap exceeds the slice budget (above 16 MP) are
/// expanded only where a tile samples them, and drawn from a pixmap whose origin
/// is the crop corner. That changes nothing but the magnitude of the sample
/// coordinates the rasterizer computes and steps along a row in `f32`, so a
/// sample within a few `f32` steps of a source pixel boundary can land on the
/// other side of it. The tolerance is that and nothing more: every pixel must
/// equal, within one level per channel, the stock render of the same tile with
/// the page shifted by at most 1/256 device pixel in x and y. A wrong crop,
/// transform or color fails it. (Stock hayro shows the same effect between
/// tile grids: on a 35 MP 600 dpi bilevel page at 8.5x, moving the tile origin
/// by 512 px changes 0.10% of its pixels, while this path differs from stock on
/// 0.05%, all within that shift; 1/512 px does not cover that page.)
/// The budget is set to zero here so small repository pages take this path.
#[test]
fn tile_region_path_differs_from_stock_only_by_sample_rounding() {
    const SHIFT: f64 = 1.0 / 256.0;
    let root = {
        let mut dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        while !dir.join("tests/fixtures/pdf-raster/crop.pdf").is_file() {
            assert!(dir.pop());
        }
        dir
    };
    for rel in [
        "tests/fixtures/page-engine/fax-decimals.pdf",
        "tests/fixtures/electron/test-scanned.pdf",
        "tests/fixtures/electron/scans/reckendorf-1895-scan-1-page.pdf",
        "tests/fixtures/pdf-raster/complex49.pdf",
        "tests/fixtures/browser/rtl-ocr/sources/arabic.pdf",
        "tests/fixtures/scan-raster-jpx/rgb-alpha.pdf",
        "tests/fixtures/source-raster/jbig2-softmask/input.pdf",
        "tests/fixtures/source-raster/softmask-down/input.pdf",
        "tests/fixtures/source-raster/down-uneven-interpolate/input.pdf",
        "tests/fixtures/source-raster/stencil-down-true/input.pdf",
    ] {
        let bytes = std::fs::read(root.join(rel)).unwrap();
        let pdf = Pdf::new(bytes.clone()).unwrap();
        let page = &pdf.pages()[0];
        let (page_w, page_h) = page.render_dimensions();
        let base = {
            use hayro::hayro_interpret::util::TransformExt;
            page.initial_transform(true).to_kurbo()
        };
        let mut slice = SinglePageSlice::open(bytes.clone()).unwrap();
        slice.set_image_budget(0);
        for (name, zoom, [a, b, c, d]) in [
            ("fit 0.37", 0.37, [1.0, 0.0, 0.0, 1.0]),
            ("1x", 1.0, [1.0, 0.0, 0.0, 1.0]),
            ("fractional 1.7", 1.7, [1.0, 0.0, 0.0, 1.0]),
            ("rotate 90", 0.83, [0.0, 1.0, -1.0, 0.0]),
            ("rotate 180", 1.3, [-1.0, 0.0, 0.0, -1.0]),
            ("shear", 0.9, [1.0, 0.0, 0.35, 1.0]),
            ("reflect", 1.15, [-1.0, 0.0, 0.0, 1.0]),
        ] {
            let area = f64::from(page_w) * f64::from(page_h) * zoom * zoom;
            let zoom = if area > 1.0e6 {
                zoom * (1.0e6 / area).sqrt()
            } else {
                zoom
            };
            let view = Affine::new([a, b, c, d, 0.0, 0.0]) * Affine::scale(zoom);
            let bounds = view.transform_rect_bbox(hayro::kurbo::Rect::new(
                0.0,
                0.0,
                f64::from(page_w),
                f64::from(page_h),
            ));
            let full = Affine::translate((-bounds.x0, -bounds.y0)) * view * base;
            let (full_w, full_h) = (bounds.width().ceil() as u32, bounds.height().ceil() as u32);
            let bg = TileBackground::OpaqueWhite;
            let (tile_w, tile_h) = (full_w.div_ceil(3), full_h.div_ceil(3));
            for row in 0..3 {
                for col in 0..3 {
                    let (x, y) = (col * tile_w, row * tile_h);
                    if x >= full_w || y >= full_h {
                        continue;
                    }
                    let (w, h) = (tile_w.min(full_w - x), tile_h.min(full_h - y));
                    let matrix = Affine::translate((-f64::from(x), -f64::from(y))) * full;
                    let ours = slice
                        .render_tile(w, h, bg, matrix.as_coeffs())
                        .and_then(crate::Rendered::complete)
                        .unwrap();
                    let stock = stock_render(&bytes, w as u16, h as u16, bg, matrix.as_coeffs());
                    if ours == stock {
                        continue;
                    }
                    let shifted: Vec<Vec<u8>> = [-SHIFT, 0.0, SHIFT]
                        .into_iter()
                        .flat_map(|dy| [-SHIFT, 0.0, SHIFT].map(|dx| (dx, dy)))
                        .map(|(dx, dy)| {
                            let m = Affine::translate((dx, dy)) * matrix;
                            stock_render(&bytes, w as u16, h as u16, bg, m.as_coeffs())
                        })
                        .collect();
                    for (index, pixel) in ours.chunks_exact(4).enumerate() {
                        let i = index * 4;
                        let explained = shifted.iter().any(|alternative| {
                            pixel
                                .iter()
                                .zip(&alternative[i..i + 4])
                                .all(|(a, b)| a.abs_diff(*b) <= 1)
                        });
                        assert!(
                            explained,
                            "{rel} {name}: tile ({x}, {y}) pixel ({}, {}) is {pixel:?}, stock {:?}",
                            index as u32 % w,
                            index as u32 / w,
                            &stock[i..i + 4]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn stencil_mask_tiles_reuse_cached_pixmap_and_match_stock_with_invisible_ocr() {
    let (width, height) = (320, 400);
    let bitmap = bilevel_text_bitmap(width, height);
    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&bitmap, 6);
    let media = (160.0, 200.0);
    let pdf = page_pdf(
        vec![
            stream(
                &format!(
                    "/Type /XObject /Subtype /Image /Width {width} /Height {height} /ImageMask true /BitsPerComponent 1 /Filter /FlateDecode"
                ),
                &compressed,
            ),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ],
        media,
        "/XObject << /Im0 1 0 R >> /Font << /F0 2 0 R >>",
        "0 0 0 rg 0 0 160 200 re f \
         1 1 1 rg q 160 0 0 200 0 0 cm /Im0 Do Q \
         BT /F0 12 Tf 3 Tr 10 100 Td (Hidden OCR text layer) Tj ET",
    );
    let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();

    // Downscaled multi-tile grid caches the drawn stencil pixmap across tiles
    // while retaining the decoded stencil within the budget for later zooms.
    assert_tiles_match_stock(
        &mut slice,
        &pdf,
        media,
        0.75,
        (2, 2),
        TileBackground::OpaqueWhite,
    );
    let (bytes, decoded, drawn) = slice.image_cache_stats();
    assert_eq!((decoded, drawn), (1, 1));
    assert!(bytes > 0);

    // Upscaled multi-tile grid reuses the retained stencil and matches stock.
    assert_tiles_match_stock(
        &mut slice,
        &pdf,
        media,
        2.5,
        (2, 2),
        TileBackground::Transparent,
    );
    let (_, decoded2, drawn2) = slice.image_cache_stats();
    assert_eq!((decoded2, drawn2), (1, 2));
}

#[test]
fn decoded_retention_respects_tight_budget_and_releases_on_close() {
    let (width, height) = (240usize, 320usize);
    let gray: Vec<u8> = (0..width * height)
        .map(|i| ((i * 37 + (i / width) * 13) & 0xFF) as u8)
        .collect();
    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&gray, 6);
    let media = (120.0, 160.0);
    let pdf = page_pdf(
        vec![stream(
            &format!(
                "/Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"
            ),
            &compressed,
        )],
        media,
        "/XObject << /Im 1 0 R >>",
        "q 120 0 0 160 0 0 cm /Im Do Q",
    );

    // Budget holds the drawn downscale (120*160*4 = 76,800 B) OR the decoded
    // plane (240*320 = 76,800 B), but NOT both simultaneously (153,600 B > 100,000 B).
    let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();
    slice.set_image_budget(100_000);
    assert_tiles_match_stock(
        &mut slice,
        &pdf,
        media,
        1.0,
        (2, 2),
        TileBackground::OpaqueWhite,
    );
    let (bytes, decoded, drawn) = slice.image_cache_stats();
    assert!(
        bytes <= 100_000,
        "retained bytes {bytes} exceeded tight budget"
    );
    assert_eq!((decoded, drawn), (0, 1));

    // A single-tile whole-page fit render under the same tight budget retains
    // `decoded` rather than evicting it for a fit-page `drawn` pixmap, so a
    // subsequent zoom reuses `decoded` without re-decoding.
    let mut fit_slice = SinglePageSlice::open(pdf.clone()).unwrap();
    fit_slice.set_image_budget(100_000);
    let fit_matrix = [1.0, 0.0, 0.0, -1.0, 0.0, 160.0];
    let ours_fit = fit_slice
        .render_tile(120, 160, TileBackground::OpaqueWhite, fit_matrix)
        .and_then(crate::Rendered::complete)
        .unwrap();
    let stock_fit = stock_render(&pdf, 120, 160, TileBackground::OpaqueWhite, fit_matrix);
    assert_eq!(ours_fit, stock_fit);
    let (fit_bytes, fit_decoded, fit_drawn) = fit_slice.image_cache_stats();
    assert!(fit_bytes <= 100_000);
    assert_eq!((fit_decoded, fit_drawn), (1, 0));

    // TileSession::close drops the slice and frees all retained state cleanly
    // across repeated open/render/close cycles (G09 invariant).
    let mut session = TileSession::new();
    for _ in 0..10 {
        let mut open = b"EVPT".to_vec();
        open.extend_from_slice(&1u32.to_le_bytes());
        open.extend_from_slice(&1u32.to_le_bytes());
        open.extend_from_slice(&pdf);
        session.handle_request(&open).unwrap();
        assert!(session.is_open());
        let mut render = b"EVPT".to_vec();
        render.extend_from_slice(&1u32.to_le_bytes());
        render.extend_from_slice(&2u32.to_le_bytes());
        for value in [120u32, 160, 1] {
            render.extend_from_slice(&value.to_le_bytes());
        }
        for value in [1.0f64, 0.0, 0.0, -1.0, 0.0, 160.0] {
            render.extend_from_slice(&value.to_le_bytes());
        }
        let tile = session.handle_request(&render).unwrap();
        assert_eq!(tile.len(), 120 * 160 * 4);
        session.close();
        assert!(!session.is_open());
    }
}

#[test]
fn jpx_nearby_scales_share_single_decoded_entry_and_match_stock() {
    let mask = include_bytes!("../tests/fixtures/checkerboard-mask.jp2");
    let pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 128 /Height 128 /BitsPerComponent 8 /ColorSpace /DeviceGray /Filter /JPXDecode",
            mask,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();
    // 0.25 -> target 32x32 (skip=2), 0.26 -> target 34x34 (128/34=3 -> ilog2=1),
    // 0.24 -> target 31x31 (128/31=4 -> ilog2=2, shares decoded entry with 0.25!).
    for zoom in [0.25f64, 0.24f64, 0.23f64] {
        let w = (128.0 * zoom).ceil() as u32;
        let matrix = [zoom, 0.0, 0.0, -zoom, 0.0, 128.0 * zoom];
        let ours = slice
            .render_tile(w, w, TileBackground::OpaqueWhite, matrix)
            .and_then(crate::Rendered::complete)
            .unwrap();
        let stock = stock_render(
            &pdf,
            w as u16,
            w as u16,
            TileBackground::OpaqueWhite,
            matrix,
        );
        assert_eq!(ours, stock, "JPX zoom {zoom} diverged from stock hayro");
    }
    let (_, decoded, drawn) = slice.image_cache_stats();
    assert_eq!(
        decoded, 1,
        "all 3 nearby scales in skip=2 must share 1 decoded entry"
    );
    // 0.25 matches the 32x32 skip=2 decode 1:1 and renders directly from
    // `decoded` without an intermediate `drawn` pixmap; 0.24 and 0.23 downscale.
    assert_eq!(drawn, 2);
}

#[test]
fn direct_blit_matches_stock_for_margined_rot90_stencil_overwritten_ocr_and_roi() {
    let (width, height) = (320usize, 400usize);
    let rgb: Vec<u8> = (0..width * height * 3)
        .map(|i| ((i * 29 + (i / (width * 3)) * 17) & 0xFF) as u8)
        .collect();
    let rgb_flate = miniz_oxide::deflate::compress_to_vec_zlib(&rgb, 4);

    // 1. Margined opaque RGB scan on white background.
    let media = (200.0, 260.0);
    let margined_pdf = page_pdf(
        vec![stream(
            &format!(
                "/Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode"
            ),
            &rgb_flate,
        )],
        media,
        "/XObject << /Im 1 0 R >>",
        "q 164 0 0 224 18 18 cm /Im Do Q",
    );
    let mut slice = SinglePageSlice::open(margined_pdf.clone()).unwrap();
    for zoom in [0.75, 1.8, 3.2] {
        assert_tiles_match_stock(
            &mut slice,
            &margined_pdf,
            media,
            zoom,
            (2, 2),
            TileBackground::OpaqueWhite,
        );
    }

    // 2. Visible `0 Tr` OCR text drawn before a full-page opaque scan plus an
    // off-tile footer after the scan.
    let ocr_pdf = page_pdf(
        vec![
            stream(
                &format!(
                    "/Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode"
                ),
                &rgb_flate,
            ),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ],
        media,
        "/XObject << /Im 1 0 R >> /Font << /F0 2 0 R >>",
        "0 0 0 rg BT /F0 10 Tf 0 Tr 12 120 Td (OCR text overwritten by scan) Tj ET \
         q 200 0 0 260 0 0 cm /Im Do Q \
         BT /F0 8 Tf 0 Tr 10 4 Td (Bottom footer) Tj ET",
    );
    let mut ocr_slice = SinglePageSlice::open(ocr_pdf.clone()).unwrap();
    for zoom in [0.7, 2.4] {
        assert_tiles_match_stock(
            &mut ocr_slice,
            &ocr_pdf,
            media,
            zoom,
            (3, 3),
            TileBackground::OpaqueWhite,
        );
    }

    // 3. Solid-color 1-bit Flate stencil directly over OpaqueWhite.
    let bitmap = bilevel_text_bitmap(width, height);
    let stencil_flate = miniz_oxide::deflate::compress_to_vec_zlib(&bitmap, 4);
    let stencil_pdf = page_pdf(
        vec![stream(
            &format!(
                "/Type /XObject /Subtype /Image /Width {width} /Height {height} /ImageMask true /BitsPerComponent 1 /Filter /FlateDecode"
            ),
            &stencil_flate,
        )],
        media,
        "/XObject << /Im 1 0 R >>",
        "0.12 0.24 0.36 rg q 200 0 0 260 0 0 cm /Im Do Q",
    );
    let mut stencil_slice = SinglePageSlice::open(stencil_pdf.clone()).unwrap();
    for zoom in [0.65, 2.2] {
        assert_tiles_match_stock(
            &mut stencil_slice,
            &stencil_pdf,
            media,
            zoom,
            (2, 2),
            TileBackground::OpaqueWhite,
        );
    }

    // 4. 90-degree rotated scan (exercises blit_direct_nn_rot90).
    let mut rot_slice = SinglePageSlice::open(ocr_pdf.clone()).unwrap();
    for matrix in [
        [0.0, 1.3, 1.3, 0.0, 0.0, 0.0],
        [0.0, -1.3, -1.3, 0.0, 338.0, 260.0],
        [0.0, 2.5, 2.5, 0.0, -120.0, -90.0],
    ] {
        let ours = rot_slice
            .render_tile(200, 200, TileBackground::OpaqueWhite, matrix)
            .and_then(crate::Rendered::complete)
            .unwrap();
        let stock = stock_render(&ocr_pdf, 200, 200, TileBackground::OpaqueWhite, matrix);
        assert_eq!(ours, stock, "rot90 matrix {matrix:?} diverged from stock");
    }

    // 5. Cropped `!plan.whole` ROI (> 16 MiB virtual downscale) preserves exact
    // uncropped `f32` stepping parity even on wide tiles crossing x >= 958.
    let (lw, lh) = (2480usize, 3508usize);
    let mut luma = vec![235u8; lw * lh];
    for y in 0..lh {
        if (y % 40) < 16 {
            let row = &mut luma[y * lw..(y + 1) * lw];
            for (x, px) in row.iter_mut().enumerate() {
                if (x % 23) < 9 {
                    *px = 55;
                }
            }
        }
    }
    let luma_flate = miniz_oxide::deflate::compress_to_vec_zlib(&luma, 1);
    let large_pdf = page_pdf(
        vec![stream(
            &format!(
                "/Type /XObject /Subtype /Image /Width {lw} /Height {lh} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"
            ),
            &luma_flate,
        )],
        (595.0, 842.0),
        "/XObject << /Im 1 0 R >>",
        "q 595 0 0 842 0 0 cm /Im Do Q",
    );
    let mut large_slice = SinglePageSlice::open(large_pdf.clone()).unwrap();
    let z2: f64 = (1400.0 / 842.0) * 2.5;
    let cx = ((595.0 * z2 - 1024.0) * 0.5).floor();
    let cy = ((842.0 * z2 - 1024.0) * 0.5).floor();
    let m = [z2, 0.0, 0.0, -z2, -cx, 842.0 * z2 - cy];
    let ours = large_slice
        .render_tile(1024, 1024, TileBackground::OpaqueWhite, m)
        .and_then(crate::Rendered::complete)
        .unwrap();
    let stock = stock_render(&large_pdf, 1024, 1024, TileBackground::OpaqueWhite, m);
    assert_eq!(
        ours, stock,
        "cropped !plan.whole ROI tile diverged from stock"
    );
}

#[test]
fn compact_luma_cache_rotation_reuse_and_cover_image_fallbacks() {
    // 1. Compact DrawnPixels::Luma caching when 4 B/px exceeds budget but 1 B/px fits,
    //    plus rotation-invariant DrawnKey reuse and fractional-edge vello_cpu parity.
    let (w, h) = (320usize, 400usize);
    let gray: Vec<u8> = (0..w * h)
        .map(|i| ((i * 29 + (i / w) * 17) & 0xFF) as u8)
        .collect();
    let flate = miniz_oxide::deflate::compress_to_vec_zlib(&gray, 6);
    let media = (160.25, 200.25);
    let pdf = page_pdf(
        vec![stream(
            &format!(
                "/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"
            ),
            &flate,
        )],
        media,
        "/XObject << /Im 1 0 R >>",
        "q 160.25 0 0 200.25 0 0 cm /Im Do Q",
    );
    let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();
    // 161*201*4 = 129,444 B > 80,000 B (won't fit as RGBA Pixmap),
    // but 161*201*1 = 32,361 B <= 80,000 B (fits as compact Luma).
    slice.set_image_budget(80_000);
    assert_tiles_match_stock(
        &mut slice,
        &pdf,
        media,
        1.0,
        (2, 2),
        TileBackground::OpaqueWhite,
    );
    let (bytes_before_rot, _, drawn_before_rot) = slice.image_cache_stats();
    assert!(bytes_before_rot <= 80_000);
    assert_eq!(drawn_before_rot, 1);

    // 90-degree rotation at the exact same scale hits the cached DrawnKey (including
    // fractional-edge tiles that fall back to vello_cpu).
    for (tx, ty) in [(0.0, 0.0), (100.0, 0.0), (0.0, 80.0), (100.0, 80.0)] {
        let m = [0.0, 1.0, 1.0, 0.0, -tx, -ty];
        let ours = slice
            .render_tile(101, 81, TileBackground::OpaqueWhite, m)
            .and_then(crate::Rendered::complete)
            .unwrap();
        let stock = stock_render(&pdf, 101, 81, TileBackground::OpaqueWhite, m);
        assert_eq!(ours, stock, "compact Luma rot90 ({tx},{ty}) diverged");
    }
    let (_, _, drawn_after_rot) = slice.image_cache_stats();
    assert_eq!(drawn_after_rot, 1);

    // 2. Visible (0 Tr) OCR text painted BEFORE a full-page opaque cover scan
    //    exercises the CoverImage fast path and stays bit-identical to stock.
    let font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec();
    let cover_ocr_pdf = page_pdf(
        vec![
            font.clone(),
            stream(
                &format!(
                    "/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"
                ),
                &flate,
            ),
        ],
        (160.0, 200.0),
        "/Font << /F1 1 0 R >> /XObject << /Im 2 0 R >>",
        "BT /F1 14 Tf 0 Tr 12 100 Td (Occluded OCR text) Tj ET q 160 0 0 200 0 0 cm /Im Do Q",
    );
    let mut cover_slice = SinglePageSlice::open(cover_ocr_pdf.clone()).unwrap();
    assert_tiles_match_stock(
        &mut cover_slice,
        &cover_ocr_pdf,
        (160.0, 200.0),
        1.0,
        (2, 2),
        TileBackground::OpaqueWhite,
    );
    let rot_m = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    assert_eq!(
        cover_slice
            .render_tile(200, 160, TileBackground::OpaqueWhite, rot_m)
            .and_then(crate::Rendered::complete)
            .unwrap(),
        stock_render(&cover_ocr_pdf, 200, 160, TileBackground::OpaqueWhite, rot_m)
    );

    // 3. Corrupt cover image painted over visible text must fall back to full
    //    interpretation so the underlying text still renders identically to stock.
    let corrupt_cover_pdf = page_pdf(
        vec![
            font.clone(),
            stream(
                "/Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
                b"not-a-valid-jpeg",
            ),
        ],
        (160.0, 200.0),
        "/Font << /F1 1 0 R >> /XObject << /Im 2 0 R >>",
        "BT /F1 14 Tf 0 Tr 12 100 Td (Fallback text) Tj ET q 160 0 0 200 0 0 cm /Im Do Q",
    );
    let mut corrupt_slice = SinglePageSlice::open(corrupt_cover_pdf.clone()).unwrap();
    assert_tiles_match_stock(
        &mut corrupt_slice,
        &corrupt_cover_pdf,
        (160.0, 200.0),
        1.0,
        (2, 2),
        TileBackground::OpaqueWhite,
    );

    // 4. Visible text painted AFTER a full-page scan must not be skipped.
    let overlay_text_pdf = page_pdf(
        vec![
            font,
            stream(
                &format!(
                    "/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"
                ),
                &flate,
            ),
        ],
        (160.0, 200.0),
        "/Font << /F1 1 0 R >> /XObject << /Im 2 0 R >>",
        "q 160 0 0 200 0 0 cm /Im Do Q BT /F1 14 Tf 0 Tr 12 100 Td (Foreground) Tj ET",
    );
    let mut overlay_slice = SinglePageSlice::open(overlay_text_pdf.clone()).unwrap();
    assert_tiles_match_stock(
        &mut overlay_slice,
        &overlay_text_pdf,
        (160.0, 200.0),
        1.0,
        (2, 2),
        TileBackground::OpaqueWhite,
    );
}

#[test]
fn desktop_cache_retains_a_300_dpi_rgb_plane_across_tiles() {
    for (width, height) in [(2480, 3508), (2550, 3300)] {
        let bytes = width * height * 3;
        let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&vec![91; bytes], 1);
        let pdf = page_pdf(
            vec![stream(
                &format!("/Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode"),
                &compressed,
            )],
            (width as f64, height as f64),
            "/XObject << /Im 1 0 R >>",
            &format!("q {width} 0 0 {height} 0 0 cm /Im Do Q"),
        );
        // The page keeps its instructions decoded.
        let pdf_bytes = pdf.len() + format!("q {width} 0 0 {height} 0 0 cm /Im Do Q").len();
        let mut standard = SinglePageSlice::open(pdf.clone()).unwrap();
        let budget = super::ImageBudget::new(128 << 20, || false).with_cache_bytes(32 << 20);
        let mut desktop = SinglePageSlice::open_with_image_budget(pdf, budget.clone()).unwrap();
        for x in [0.0, -256.0] {
            let matrix = [1.0, 0.0, 0.0, -1.0, x, height as f64];
            let bg = TileBackground::OpaqueWhite;
            let expected = standard
                .render_tile(256, 128, bg, matrix)
                .and_then(crate::Rendered::complete)
                .unwrap();
            let pixels = desktop
                .render_tile(256, 128, bg, matrix)
                .and_then(crate::Rendered::complete)
                .unwrap();
            assert_eq!(pixels, expected);
            assert_eq!(&pixels[..4], &[91, 91, 91, 255]);
            assert_eq!(standard.image_cache_stats(), (0, 0, 0));
            let (retained, decoded, drawn) = desktop.image_cache_stats();
            assert_eq!((decoded, drawn), (1, 0));
            assert!((bytes..=32 << 20).contains(&retained));
            assert_eq!(desktop.retained_bytes(), pdf_bytes + retained);
            assert_eq!(standard.retained_bytes(), pdf_bytes);
            assert!(desktop.reuse_with_image_budget(&budget));
        }
        assert!(!desktop.reuse_with_image_budget(&budget.with_cache_bytes(24 << 20)));
    }
}

#[test]
fn a_held_oversized_picture_draws_the_same_tiles_and_is_freed_on_request() {
    let (width, height) = (300usize, 400usize);
    let gray: Vec<u8> = (0..width * height)
        .map(|i| ((i * 37 + (i / width) * 13) & 0xff) as u8)
        .collect();
    let picture = stream(
        &format!("/Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"),
        &miniz_oxide::deflate::compress_to_vec_zlib(&gray, 1),
    );
    let content = "q 150 0 0 200 0 0 cm /Im Do Q 1 0 0 rg 5.3 5.7 40 60 re f";
    let pdf = page_pdf(
        vec![picture],
        (150.0, 200.0),
        "/XObject << /Im 1 0 R >>",
        content,
    );
    let kept = pdf.len() + content.len();
    let open = || {
        let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();
        slice.set_image_budget(1000);
        slice
    };
    let (mut plain, mut held) = (open(), open());
    held.hold_oversized_picture(true);
    for matrix in [
        [1.3, 0.0, 0.0, -1.3, 0.0, 260.0],
        [3.1, 0.0, 0.0, -3.1, -40.25, 620.5],
        [0.0, 1.7, 1.7, 0.0, 0.0, 0.0],
    ] {
        for (x, y) in [(0.0, 0.0), (64.0, 0.0), (128.0, 64.0)] {
            let mut tile = matrix;
            tile[4] -= x;
            tile[5] -= y;
            let bg = TileBackground::OpaqueWhite;
            assert_eq!(
                held.render_tile(64, 64, bg, tile)
                    .and_then(crate::Rendered::complete)
                    .unwrap(),
                plain
                    .render_tile(64, 64, bg, tile)
                    .and_then(crate::Rendered::complete)
                    .unwrap()
            );
            assert_eq!(plain.retained_bytes(), kept);
            assert_eq!(held.retained_bytes(), kept + gray.len());
        }
    }
    held.hold_oversized_picture(false);
    assert_eq!(held.retained_bytes(), kept);
}

#[test]
fn large_jpeg_scan_renders_at_fit_and_full_zoom() {
    // Synthetic 10,000 × 16,000 PPM with red and blue halves, encoded using
    // cjpeg -quality 85. Compress the repeated JPEG blocks for the repository.
    let jpeg = miniz_oxide::inflate::decompress_to_vec_zlib(include_bytes!(
        "../tests/fixtures/large-red-blue.jpg.zlib"
    ))
    .unwrap();
    let picture = |data: &[u8], height, colors: &str, extra: &str| {
        page_pdf(
            vec![
                stream(
                    &format!(
                        "/Type /XObject /Subtype /Image /Width 10000 /Height {height} /ColorSpace {colors} /BitsPerComponent 8 {extra}"
                    ),
                    data,
                ),
                stream("/N 3", b"no profile"),
            ],
            (1000.0, 1600.0),
            "/XObject << /Im 1 0 R >>",
            "q 1000 0 0 1600 0 0 cm /Im Do Q",
        )
    };
    let pdf = |height, extra: &str| {
        picture(
            &jpeg,
            height,
            "/DeviceRGB",
            &format!("/Filter /DCTDecode {extra}"),
        )
    };
    let fit = |pdf| {
        SinglePageSlice::open(pdf)
            .unwrap()
            .render_tile(
                100,
                160,
                TileBackground::OpaqueWhite,
                [0.1, 0.0, 0.0, -0.1, 0.0, 160.0],
            )
            .and_then(crate::Rendered::complete)
            .unwrap()
    };
    let whole = fit(pdf(16000, ""));
    let red = |pixel: &[u8]| pixel[0] > 185 && pixel[2] < 35 && pixel[3] == 255;
    let blue = |pixel: &[u8]| pixel[0] < 30 && pixel[2] > 195 && pixel[3] == 255;
    assert!(red(&whole[(40 * 100 + 50) * 4..][..4]));
    assert!(blue(&whole[(120 * 100 + 50) * 4..][..4]));

    // The scanline decoder requires a known height even for a legal DNL.
    let mut deferred = jpeg.clone();
    let frame = deferred
        .windows(2)
        .position(|pair| pair == [0xff, 0xc0])
        .unwrap();
    deferred[frame + 5..frame + 7].fill(0);
    let end = deferred.len() - 2;
    deferred.splice(end..end, [0xff, 0xdc, 0, 4, 0x3e, 0x80]);
    assert!(
        fit(picture(
            &deferred,
            16000,
            "/DeviceRGB",
            "/Filter /DCTDecode"
        )) == whole
    );

    let zoom = SinglePageSlice::open(pdf(16000, ""))
        .unwrap()
        .render_tile(
            32,
            32,
            TileBackground::OpaqueWhite,
            [10.0, 0.0, 0.0, -10.0, -5000.0, 7900.0],
        )
        .and_then(crate::Rendered::complete)
        .unwrap();
    assert!(zoom.chunks_exact(4).all(blue));

    // Colours behind an unusable profile are those of the JPEG. Calibrated
    // ones match a small picture that takes the ordinary path.
    let filters = "/Filter [/DCTDecode] /DecodeParms [<< /ColorTransform 1 >>]";
    assert!(fit(picture(&jpeg, 16000, "[/ICCBased 2 0 R]", filters)) == whole);
    let calibrated = "[/CalRGB << /WhitePoint [.9505 1 1.089] /Gamma [1 1 1] >>]";
    let shown = fit(picture(&jpeg, 16000, calibrated, filters));
    assert!(shown != whole);
    for y in [40, 120] {
        let at = (y * 100 + 50) * 4;
        let sample = page_pdf(
            vec![stream(
                &format!("/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace {calibrated} /BitsPerComponent 8"),
                &whole[at..at + 3],
            )],
            (1000.0, 1600.0),
            "/XObject << /Im 1 0 R >>",
            "q 1000 0 0 1600 0 0 cm /Im Do Q",
        );
        assert_eq!(shown[at..at + 4], fit(sample)[at..at + 4]);
    }

    let exceeded = SinglePageSlice::open(pdf(16001, "")).unwrap_err();
    assert!(exceeded.message.contains("10000x16001 (160010000 px)"));
    assert!(exceeded.message.contains("160000000 px ceiling"));
    // A frame that announces more rows than the dictionary shows those of the
    // dictionary.
    assert!(fit(pdf(15999, "")).chunks_exact(4).take(100 * 78).all(red));
    assert!(fit(pdf(15999, "")).chunks_exact(4).skip(100 * 82).all(blue));
    let masked = SinglePageSlice::open(pdf(16000, "/Mask [0 0 0 0 0 0]")).unwrap_err();
    assert!(masked.message.contains("64000000 px ceiling"));
}

/// The tile lies beside a picture of 160 megapixels, so nothing but the
/// question whether the picture is cut reads its data.
#[test]
fn a_request_can_be_cancelled_while_a_large_jpeg_is_judged() {
    let jpeg = miniz_oxide::inflate::decompress_to_vec_zlib(include_bytes!(
        "../tests/fixtures/large-red-blue.jpg.zlib"
    ))
    .unwrap();
    // Allowed budget checks before the request is cancelled.
    let left = Arc::new(AtomicUsize::new(usize::MAX));
    let budget = || {
        let left = left.clone();
        super::ImageBudget::new(128 << 20, move || left.fetch_sub(1, Ordering::Relaxed) == 1)
    };
    let open = |jpeg: &[u8]| {
        let pdf = page_pdf(
            vec![stream(
                "/Type /XObject /Subtype /Image /Width 10000 /Height 16000 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
                jpeg,
            )],
            (1000.0, 1600.0),
            "/XObject << /Im 1 0 R >>",
            "q 500 0 0 1600 0 0 cm /Im Do Q",
        );
        SinglePageSlice::open_with_image_budget(pdf, budget()).unwrap()
    };
    let render = |page: &mut SinglePageSlice| {
        let matrix = [1.0, 0.0, 0.0, -1.0, -600.0, 1600.0];
        page.render_tile(32, 32, TileBackground::OpaqueWhite, matrix)
    };
    // Without its end marker the picture has to be decoded.
    for (len, cut) in [(jpeg.len() - 2, false), (jpeg.len() / 2, true)] {
        let mut page = open(&jpeg[..len]);
        left.store(10, Ordering::Relaxed);
        let error = render(&mut page).expect_err("cancelled");
        assert_eq!(error.code, NativeErrorCode::Timeout);
        // The next request does not take that for a verdict.
        left.store(usize::MAX, Ordering::Relaxed);
        assert!(page.reuse_with_image_budget(&budget()));
        assert_eq!(render(&mut page).unwrap().shown().1, cut);
    }
}

/// Long crossing strokes, a clip, opacity and a group, far beyond one scene.
fn drawing(strokes: usize, group: bool) -> Vec<u8> {
    let mut content = String::from("q 5 5 180 170 re W n .3 w /GS gs\n");
    if group {
        content.push_str("/G gs /F Do ");
    }
    let mut lines = String::new();
    for i in 0..strokes {
        let (x, y) = ((i * 37) % 200, (i * 91) % 200);
        lines.push_str(&format!(
            "{} {} .5 RG {x} 0 m {} 200 l S 0 {y} m 200 {} l S\n",
            (i % 10) as f32 / 10.,
            (i % 7) as f32 / 7.,
            200 - x,
            200 - y
        ));
    }
    let form = stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Group << /S /Transparency >> /Resources << /ExtGState << /GS << /CA .5 >> >> >>",
        lines.as_bytes(),
    );
    if !group {
        content.push_str(&lines);
    }
    content.push_str(" Q 1 0 0 rg 150 150 40 40 re f");
    page_pdf(
        vec![form],
        (200., 200.),
        "/XObject << /F 1 0 R >> /ExtGState << /GS << /CA .5 >> /G << /ca .5 >> >>",
        &content,
    )
}

#[test]
fn a_drawing_painted_in_many_scenes_matches_one_scene() {
    for bg in [TileBackground::OpaqueWhite, TileBackground::Transparent] {
        for group in [false, true] {
            let pdf = drawing(60, group);
            let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();
            for zoom in [1., 2.3] {
                assert_tiles_match_stock(&mut slice, &pdf, (200., 200.), zoom, (2, 2), bg);
            }
        }
    }
}

#[test]
fn a_blend_after_an_early_part_still_sees_all_of_the_backdrop() {
    let mut content = String::new();
    for i in 0..60 {
        content.push_str(&format!(
            ".2 .{} .9 RG 3 w {} 0 m 0 {} l S\n",
            i % 10,
            i * 7,
            i * 5
        ));
    }
    content.push_str("/M gs .9 .8 .1 rg 20 20 150 150 re f");
    let pdf = page_pdf(
        vec![],
        (200., 200.),
        "/ExtGState << /M << /BM /Multiply >> >>",
        &content,
    );
    // The first tile of a page finds the blend. One of 200 pixels is too small
    // to be drawn in halves.
    for zoom in [1., 1.5] {
        let mut slice = SinglePageSlice::open(pdf.clone()).unwrap();
        assert_tiles_match_stock(
            &mut slice,
            &pdf,
            (200., 200.),
            zoom,
            (1, 1),
            TileBackground::OpaqueWhite,
        );
    }
}

/// A page with one of everything that takes long, small enough to stop it at
/// many places. The last drawing has several scenes.
fn busy_page() -> Vec<u8> {
    let group = "/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Group << /S /Transparency /CS /DeviceGray >>";
    let picture =
        |dict: &str, data: &[u8]| stream(&format!("/Type /XObject /Subtype /Image {dict}"), data);
    let mut lines = String::new();
    for i in 0..40 {
        lines.push_str(&format!(
            ".{} 0 .5 RG {} 0 m 0 {} l S\n",
            i % 10,
            i * 9,
            i * 9
        ));
    }
    let content = format!(
        "/G gs /F Do /S gs .9 .2 0 rg 0 0 90 90 re f /G gs \
         /Pattern cs /T scn 100 0 90 90 re f \
         q 0 100 90 90 re W n /H sh Q q 100 100 90 90 re W n /M sh Q \
         BT /B 9 Tf 5 180 Td (Several letters in a row) Tj ET \
         q 40 0 0 40 10 10 cm /J Do Q q 40 0 0 40 60 10 cm /P Do Q \
         q 40 0 0 40 110 10 cm /X Do Q q 40 0 0 40 10 60 cm /R Do Q \
         {lines}"
    );
    page_pdf(
        vec![
            stream(group, lines.as_bytes()),
            stream(
                group,
                b"1 g 0 0 100 100 re f .5 g 20 20 40 40 re f",
            ),
            stream(
                "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 9 9] /XStep 9 /YStep 9 /Resources << >>",
                b"0 .5 0 rg 1 1 5 5 re f",
            ),
            stream(
                "/ShadingType 4 /ColorSpace /DeviceRGB /BitsPerCoordinate 8 /BitsPerComponent 8 /BitsPerFlag 8 /Decode [0 200 0 200 0 1 0 1 0 1]",
                &[
                    0, 120, 120, 255, 0, 0, 0, 240, 120, 0, 255, 0, 0, 180, 240, 0, 0, 255,
                ],
            ),
            picture(
                "/Width 128 /Height 128 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
                include_bytes!("../tests/fixtures/codecs/base.jpg"),
            ),
            picture(
                "/Width 128 /Height 128 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter [/DCTDecode] /DecodeParms [null]",
                include_bytes!("../tests/fixtures/codecs/prog.jpg"),
            ),
            picture(
                "/Width 128 /Height 128 /Filter /JPXDecode",
                include_bytes!("../tests/fixtures/checkerboard-mask.jp2"),
            ),
            picture(
                "/Width 256 /Height 256 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /JBIG2Decode",
                include_bytes!("../tests/fixtures/codecs/generic.jb2"),
            ),
            stream(
                "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1]",
                b"{ 2 copy mul }",
            ),
        ],
        (200., 200.),
        "/ExtGState << /G << /ca .8 /SMask /None >> /S << /SMask << /S /Luminosity /G 2 0 R >> >> >> \
         /Font << /B << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> \
         /Pattern << /T 3 0 R >> \
         /Shading << /M 4 0 R /H << /ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 1 0 1] \
         /Matrix [100 0 0 100 0 100] /Function 9 0 R >> >> \
         /XObject << /F 1 0 R /J 5 0 R /P 6 0 R /X 7 0 R /R 8 0 R >>",
        &content,
    )
}

/// Wherever a request is told to stop, it ends as cancelled, and the page then
/// draws for the next request as if nothing had happened.
#[test]
fn a_request_can_stop_anywhere_and_leaves_nothing_behind() {
    let left = Arc::new(AtomicUsize::new(usize::MAX));
    let budget = || {
        let left = left.clone();
        super::ImageBudget::new(128 << 20, move || {
            left.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            })
            .is_err()
        })
    };
    let render = |page: &mut SinglePageSlice| {
        page.render_tile(
            200,
            200,
            TileBackground::OpaqueWhite,
            [1., 0., 0., -1., 0., 200.],
        )
    };
    let asked = || usize::MAX - left.swap(usize::MAX, Ordering::Relaxed);
    let scan = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /JBIG2Decode",
            include_bytes!("../tests/fixtures/codecs/generic.jb2"),
        )],
        (200., 200.),
        "/XObject << /X 1 0 R >>",
        "q 180 0 0 180 10 10 cm /X Do Q",
    );
    // The small page is stopped at every point, the busy one at some.
    for (pdf, least, points) in [(busy_page(), 1000, 60), (scan, 180, usize::MAX)] {
        asked();
        let mut page = SinglePageSlice::open_with_image_budget(pdf.clone(), budget()).unwrap();
        let to_open = asked();
        let whole = render(&mut page).unwrap();
        let to_draw = asked();
        assert!(to_open > 0 && to_draw > least, "{to_open} {to_draw}");

        for stop in 0..to_open {
            left.store(stop, Ordering::Relaxed);
            let error = SinglePageSlice::open_with_image_budget(pdf.clone(), budget()).unwrap_err();
            assert_eq!(error.code, NativeErrorCode::Timeout, "opening, {stop}");
        }
        for stop in (0..to_draw).step_by((to_draw / points).max(1)) {
            left.store(usize::MAX, Ordering::Relaxed);
            let mut page = SinglePageSlice::open_with_image_budget(pdf.clone(), budget()).unwrap();
            left.store(stop, Ordering::Relaxed);
            let error = render(&mut page).unwrap_err();
            assert_eq!(error.code, NativeErrorCode::Timeout, "drawing, {stop}");
            left.store(usize::MAX, Ordering::Relaxed);
            assert!(page.reuse_with_image_budget(&budget()));
            assert_eq!(render(&mut page).unwrap(), whole, "drawing after {stop}");
        }
    }
}

/// The colour at each point of a 100 point page, from the left and the top.
fn colours<const N: usize>(
    objects: Vec<Vec<u8>>,
    resources: &str,
    content: &str,
    points: [(usize, usize); N],
) -> [[u8; 3]; N] {
    let pixels = page_pixels(objects, resources, content);
    points.map(|(x, y)| {
        let at = (y * 100 + x) * 4;
        [pixels[at], pixels[at + 1], pixels[at + 2]]
    })
}

fn page_pixels(objects: Vec<Vec<u8>>, resources: &str, content: &str) -> Vec<u8> {
    let pdf = page_pdf(objects, (100., 100.), resources, content);
    let mut slice = SinglePageSlice::open(pdf).unwrap();
    let matrix = [1., 0., 0., -1., 0., 100.];
    let tile = slice.render_tile(100, 100, TileBackground::OpaqueWhite, matrix);
    tile.unwrap().shown().0
}

fn picture(dict: &str, data: &[u8]) -> Vec<u8> {
    let dict = format!("/Type /XObject /Subtype /Image /BitsPerComponent 8 {dict}");
    stream(&dict, data)
}

const RED: [u8; 3] = [255, 0, 0];
const GREEN: [u8; 3] = [0, 255, 0];
const BLACK: [u8; 3] = [0, 0, 0];
const WHITE: [u8; 3] = [255, 255, 255];

#[test]
fn a_colour_table_that_ends_early_keeps_the_colours_it_has() {
    let table = "/Width 3 /Height 1 /ColorSpace [/Indexed /DeviceRGB 255 <FF000000FF00>]";
    let seen = colours(
        vec![picture(table, &[0, 1, 2])],
        "/XObject << /P 1 0 R >>",
        "q 90 0 0 100 0 0 cm /P Do Q",
        [(15, 50), (45, 50), (75, 50)],
    );
    assert_eq!(seen, [RED, GREEN, BLACK]);
}

#[test]
fn a_picture_whose_profile_does_not_unpack_keeps_its_colours() {
    let seen = colours(
        vec![
            picture(
                "/Width 1 /Height 1 /ColorSpace [/ICCBased 2 0 R]",
                &[255, 0, 0],
            ),
            stream("/N 3 /Filter /ASCIIHexDecode", b"not a profile"),
        ],
        "/XObject << /P 1 0 R >>",
        "q 100 0 0 100 0 0 cm /P Do Q",
        [(50, 50)],
    );
    assert_eq!(seen, [RED]);
}

#[test]
fn a_short_decode_array_does_not_lose_the_picture() {
    let seen = colours(
        vec![picture(
            "/Width 1 /Height 1 /ColorSpace /DeviceRGB /Decode [1 0]",
            &[0, 255, 0],
        )],
        "/XObject << /P 1 0 R >>",
        "q 100 0 0 100 0 0 cm /P Do Q",
        [(50, 50)],
    );
    assert_eq!(seen, [[255, 255, 0]]);
}

#[test]
fn the_letters_of_an_uncoloured_pattern_take_its_colour() {
    let pattern = stream(
        "/PatternType 1 /PaintType 2 /TilingType 1 /BBox [0 0 100 100] /XStep 100 /YStep 100 \
         /Resources << /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> >> >>",
        b"BT /F 120 Tf 10 5 Td (I) Tj ET",
    );
    let pixels = page_pixels(
        vec![pattern],
        "/ColorSpace << /C [/Pattern /DeviceRGB] >> /Pattern << /P 1 0 R >>",
        "/C cs 1 0 0 /P scn 0 0 100 100 re f",
    );
    let count = |colour: [u8; 3]| pixels.chunks(4).filter(|p| p[..3] == colour).count();
    assert!(count(RED) > 500);
    assert_eq!(count(BLACK), 0);
}

#[test]
fn a_line_of_no_width_in_a_pattern_is_one_pixel_wide() {
    let pattern = |width: &str| {
        stream(
            "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 100 100] /XStep 100 /YStep 100 /Resources << >>",
            format!("{width} w 50.5 0 m 50.5 100 l S").as_bytes(),
        )
    };
    let seen = |width: &str| {
        let [line] = colours(
            vec![pattern(width)],
            "/Pattern << /P 1 0 R >>",
            "/Pattern cs /P scn 0 0 100 100 re f",
            [(50, 50)],
        );
        line[0]
    };
    assert_eq!(seen("0"), 0);
    // A thin line keeps its width, or a dense hatch turns solid.
    assert!((190..220).contains(&seen(".2")));
}

/// Black on the left half, white on the right one.
fn half_mask(colour_space: &str) -> Vec<u8> {
    stream(
        &format!(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency {colour_space} >>"
        ),
        b"0 g 0 0 50 100 re f 1 g 50 0 50 100 re f",
    )
}

#[test]
fn a_picture_that_denies_a_mask_of_its_own_keeps_the_one_of_the_page() {
    let resources =
        "/XObject << /P 1 0 R >> /ExtGState << /G << /SMask << /S /Luminosity /G 2 0 R >> >> >>";
    let seen = |own: &str| {
        colours(
            vec![
                picture(
                    &format!("/Width 1 /Height 1 /ColorSpace /DeviceRGB {own}"),
                    &[255, 0, 0],
                ),
                half_mask("/CS /DeviceGray"),
            ],
            resources,
            "/G gs q 100 0 0 100 0 0 cm /P Do Q",
            [(25, 50), (75, 50)],
        )
    };
    assert_eq!(seen(""), [WHITE, RED]);
    assert_eq!(seen("/SMaskInData 0"), [WHITE, RED]);
}

#[test]
fn a_luminosity_mask_without_a_colour_space_still_masks() {
    let seen = colours(
        vec![half_mask("")],
        "/ExtGState << /G << /SMask << /S /Luminosity /G 1 0 R >> >> >>",
        "/G gs 1 0 0 rg 0 0 100 100 re f",
        [(25, 50), (75, 50)],
    );
    assert_eq!(seen, [WHITE, RED]);
}
