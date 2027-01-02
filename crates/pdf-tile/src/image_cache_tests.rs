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

    // A host that names its memory has no other limit, for a picture read in
    // rows or decoded whole.
    let open = |pdf: Vec<u8>, mb: usize| {
        let view = super::ImageBudget::new(0, || false).with_picture_bytes(mb << 20);
        SinglePageSlice::open_with_image_budget(pdf.clone(), view)?;
        SinglePageSlice::open_with_image_budget(pdf, super::ImageBudget::for_job(mb << 20))
    };
    let mut taller = jpeg.clone();
    taller[frame + 5..frame + 7].copy_from_slice(&16_001_u16.to_be_bytes());
    let taller = picture(&taller, 16_001, "/DeviceRGB", "/Filter /DCTDecode");
    open(taller, 512).unwrap();
    open(pdf(16000, "/Mask [0 0 0 0 0 0]"), 2048).unwrap();
    let small = open(pdf(16000, "/Mask [0 0 0 0 0 0]"), 1024).unwrap_err();
    assert!(small.message.contains("10000x16000 (160000000 px)"));
    assert!(small.message.contains("exceeds the 145402538 px ceiling"));
}

/// The tile lies beside a picture of 160 megapixels, so nothing but the
/// question whether the picture is cut reads its data.
#[test]
fn a_request_can_be_cancelled_while_a_large_jpeg_is_judged() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    let jpeg = miniz_oxide::inflate::decompress_to_vec_zlib(include_bytes!(
        "../tests/fixtures/large-red-blue.jpg.zlib"
    ))
    .unwrap();
    // Allowed budget checks before the request is cancelled.
    let left = Arc::new(AtomicUsize::new(usize::MAX));
    let budget = || {
        let left = left.clone();
        super::ImageBudget::new(128 << 20, move || {
            left.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                Some(n.saturating_sub(1))
            })
            .unwrap()
                <= 1
        })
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

/// Minimal valid JPEG encoder (DC-only 8x8 blocks, 1x1 sampling) for deterministic
/// cooperative-cancellation tests across baseline, progressive, CMYK/YCCK, and grayscale.
fn synthetic_jpeg(
    width: u16,
    height: u16,
    comps: u8,
    progressive: bool,
    adobe_transform: Option<u8>,
) -> Vec<u8> {
    struct BitOut<'a> {
        out: &'a mut Vec<u8>,
        buf: u32,
        bits: u8,
    }
    impl BitOut<'_> {
        fn put(&mut self, code: u16, len: u8) {
            self.buf = (self.buf << len) | u32::from(code);
            self.bits += len;
            while self.bits >= 8 {
                self.bits -= 8;
                let byte = ((self.buf >> self.bits) & 0xff) as u8;
                self.out.push(byte);
                if byte == 0xff {
                    self.out.push(0x00);
                }
            }
        }
        fn flush(&mut self) {
            if self.bits > 0 {
                let pad = 8 - self.bits;
                self.put((1u16 << pad) - 1, pad);
            }
        }
    }
    // Standard Annex K DC luminance codes for categories 0..=11.
    const DC_CODE: [(u16, u8); 12] = [
        (0b00, 2),
        (0b010, 3),
        (0b011, 3),
        (0b100, 3),
        (0b101, 3),
        (0b110, 3),
        (0b1110, 4),
        (0b11110, 5),
        (0b111110, 6),
        (0b1111110, 7),
        (0b11111110, 8),
        (0b111111110, 9),
    ];
    let emit_dc = |bw: &mut BitOut<'_>, diff: i16| {
        let abs = diff.unsigned_abs();
        let cat = if abs == 0 {
            0
        } else {
            (16 - abs.leading_zeros()) as usize
        };
        let (code, len) = DC_CODE[cat];
        bw.put(code, len);
        if cat > 0 {
            let amp = if diff < 0 {
                (diff + ((1 << cat) - 1)) as u16
            } else {
                diff as u16
            };
            bw.put(amp, cat as u8);
        }
    };
    let dc_val = |bx: usize, by: usize, c: usize, bw_blocks: usize, bh_blocks: usize| -> i16 {
        let right = bx >= bw_blocks / 2;
        let bottom = by >= bh_blocks / 2;
        match (c, right, bottom) {
            (0, false, false) => 64,
            (0, true, false) => -48,
            (0, false, true) => 16,
            (0, true, true) => -80,
            (1, false, false) => -60,
            (1, true, false) => 70,
            (1, false, true) => -20,
            (1, true, true) => 40,
            (2, false, false) => 50,
            (2, true, false) => -30,
            (2, false, true) => 80,
            (2, true, true) => -50,
            _ => {
                if right ^ bottom {
                    30
                } else {
                    -30
                }
            }
        }
    };

    let mut out = vec![0xff, 0xd8];
    if let Some(transform) = adobe_transform {
        out.extend_from_slice(&[
            0xff, 0xee, 0x00, 0x0e, b'A', b'd', b'o', b'b', b'e', 0, 100, 0, 0, 0, 0, transform,
        ]);
    }
    // DQT table 0: q[0] = 8 so DC coeff maps directly to sample - 128.
    out.extend_from_slice(&[0xff, 0xdb, 0x00, 0x43, 0x00, 8]);
    out.extend(std::iter::repeat_n(1u8, 63));
    // SOF0 (baseline) or SOF2 (progressive), 1x1 sampling for all components.
    let sof_marker = if progressive { 0xc2 } else { 0xc0 };
    let sof_len = 8 + 3 * u16::from(comps);
    out.extend_from_slice(&[0xff, sof_marker]);
    out.extend_from_slice(&sof_len.to_be_bytes());
    out.push(8);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(comps);
    for c in 1..=comps {
        out.extend_from_slice(&[c, 0x11, 0]);
    }
    // DHT DC table 0.
    out.extend_from_slice(&[
        0xff, 0xc4, 0x00, 31, 0x00, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4,
        5, 6, 7, 8, 9, 10, 11,
    ]);
    // DHT AC table 0: 00 = EOB (0x00), 01 = ZRL (0xf0).
    out.extend_from_slice(&[
        0xff, 0xc4, 0x00, 21, 0x10, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0xf0,
    ]);

    let bw_blocks = usize::from(width).div_ceil(8);
    let bh_blocks = usize::from(height).div_ceil(8);
    let comps_usize = usize::from(comps);
    if !progressive {
        let sos_len = 6 + 2 * u16::from(comps);
        out.extend_from_slice(&[0xff, 0xda]);
        out.extend_from_slice(&sos_len.to_be_bytes());
        out.push(comps);
        for c in 1..=comps {
            out.extend_from_slice(&[c, 0x00]);
        }
        out.extend_from_slice(&[0, 63, 0]);
        let mut bw = BitOut {
            out: &mut out,
            buf: 0,
            bits: 0,
        };
        let mut prev = [0i16; 4];
        for by in 0..bh_blocks {
            for bx in 0..bw_blocks {
                for (c, prev_dc) in prev.iter_mut().enumerate().take(comps_usize) {
                    let v = dc_val(bx, by, c, bw_blocks, bh_blocks);
                    emit_dc(&mut bw, v - *prev_dc);
                    *prev_dc = v;
                    bw.put(0b00, 2); // AC EOB
                }
            }
        }
        bw.flush();
    } else {
        // Scan 1: interleaved DC scan (Ss=0, Se=0).
        let sos_len = 6 + 2 * u16::from(comps);
        out.extend_from_slice(&[0xff, 0xda]);
        out.extend_from_slice(&sos_len.to_be_bytes());
        out.push(comps);
        for c in 1..=comps {
            out.extend_from_slice(&[c, 0x00]);
        }
        out.extend_from_slice(&[0, 0, 0]);
        let mut bw = BitOut {
            out: &mut out,
            buf: 0,
            bits: 0,
        };
        let mut prev = [0i16; 4];
        for by in 0..bh_blocks {
            for bx in 0..bw_blocks {
                for (c, prev_dc) in prev.iter_mut().enumerate().take(comps_usize) {
                    let v = dc_val(bx, by, c, bw_blocks, bh_blocks);
                    emit_dc(&mut bw, v - *prev_dc);
                    *prev_dc = v;
                }
            }
        }
        bw.flush();
        // Scans 2..: per-component AC scan (Ss=1, Se=63).
        for c in 1..=comps {
            out.extend_from_slice(&[0xff, 0xda, 0x00, 0x08, 1, c, 0x00, 1, 63, 0]);
            let mut bw = BitOut {
                out: &mut out,
                buf: 0,
                bits: 0,
            };
            for _ in 0..(bw_blocks * bh_blocks) {
                bw.put(0b00, 2); // AC EOB
            }
            bw.flush();
        }
    }
    out.extend_from_slice(&[0xff, 0xd9]);
    out
}

fn gated_jpeg_stop_case(
    label: &str,
    pdf: &[u8],
    bg: TileBackground,
    stop_polls: &[usize],
    require_empty_cache: bool,
) -> (usize, Vec<u8>) {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let matrix = [1.0, 0.0, 0.0, -1.0, 0.0, 128.0];
    // 1. Uncancelled baseline run: count exact polls and verify byte-identical stock hayro parity.
    let probe_polls = Arc::new(AtomicUsize::new(0));
    let p = probe_polls.clone();
    let mut baseline = SinglePageSlice::open_with_image_budget(
        pdf.to_vec(),
        super::ImageBudget::new(128 << 20, move || {
            p.fetch_add(1, Ordering::Relaxed);
            false
        }),
    )
    .unwrap();
    let expected = baseline
        .render_tile(128, 128, bg, matrix)
        .unwrap()
        .complete()
        .unwrap_or_else(|e| panic!("{label}: uncancelled render marked partial: {e:?}"));
    let total_polls = probe_polls.load(Ordering::Relaxed);
    assert!(
        total_polls > 12,
        "{label}: expected > 12 cooperative stop polls, got {total_polls}"
    );
    assert_tiles_match_stock(&mut baseline, pdf, (128.0, 128.0), 1.0, (1, 1), bg);

    // 2. For every requested stop point (mid-decode, mid-conversion, mid-mask, after-last-row):
    //    verify Timeout (never damaged/partial), empty cache, and byte-identical recovery on reuse.
    for &stop_at in stop_polls {
        let stop_at = stop_at.clamp(1, total_polls);
        let polls = Arc::new(AtomicUsize::new(0));
        let p = polls.clone();
        let opened = SinglePageSlice::open_with_image_budget(
            pdf.to_vec(),
            super::ImageBudget::new(128 << 20, move || {
                p.fetch_add(1, Ordering::Relaxed) + 1 >= stop_at
            }),
        );
        let mut page = match opened {
            Err(err) => {
                assert_eq!(
                    err.code,
                    NativeErrorCode::Timeout,
                    "{label}: open stop at {stop_at} reported wrong error: {err:?}"
                );
                if stop_at < total_polls {
                    assert!(
                        polls.load(Ordering::Relaxed) < total_polls,
                        "{label}: open stop at {stop_at} did not abort early (ran {} of {total_polls} polls)",
                        polls.load(Ordering::Relaxed)
                    );
                }
                let mut fresh = SinglePageSlice::open_with_image_budget(
                    pdf.to_vec(),
                    super::ImageBudget::new(128 << 20, || false),
                )
                .unwrap();
                let recovered = fresh
                    .render_tile(128, 128, bg, matrix)
                    .unwrap()
                    .complete()
                    .unwrap_or_else(|e| {
                        panic!("{label}: recovery after open stop {stop_at} marked partial: {e:?}")
                    });
                assert_eq!(
                    recovered, expected,
                    "{label}: recovery after open stop {stop_at} diverged"
                );
                continue;
            }
            Ok(page) => page,
        };
        let err = page.render_tile(128, 128, bg, matrix).expect_err(&format!(
            "{label}: expected stop at poll {stop_at}/{total_polls}"
        ));
        assert_eq!(
            err.code,
            NativeErrorCode::Timeout,
            "{label}: stop at {stop_at} reported wrong error: {err:?}"
        );
        if stop_at < total_polls {
            assert!(
                polls.load(Ordering::Relaxed) < total_polls,
                "{label}: stop at {stop_at} did not abort early (ran {} of {total_polls} polls)",
                polls.load(Ordering::Relaxed)
            );
        }
        if require_empty_cache {
            assert_eq!(
                page.image_cache_stats(),
                (0, 0, 0),
                "{label}: stop at {stop_at} leaked into image cache"
            );
        }
        // Old request stays latched; a fresh budget on the same slice recovers cleanly.
        assert!(page.reuse_with_image_budget(&super::ImageBudget::new(128 << 20, || false)));
        let recovered = page
            .render_tile(128, 128, bg, matrix)
            .unwrap()
            .complete()
            .unwrap_or_else(|e| panic!("{label}: recovery after stop {stop_at} failed: {e:?}"));
        assert_eq!(
            recovered, expected,
            "{label}: recovery pixels after stop {stop_at} diverged"
        );
    }

    (total_polls, expected)
}

#[test]
fn jpeg_stop_cancels_mid_decode_conversion_mask_and_after_last_row() {
    // 1024x1024 = 16,384 8x8 MCUs (~16 zune-jpeg polls at 1024-MCU interval)
    // and 1,048,576 pixels (16 PART_PIXELS chunks in colour conversion).
    let baseline_jpg = synthetic_jpeg(1024, 1024, 3, false, None);
    let baseline_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 1024 /Height 1024 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
            &baseline_jpg,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let (base_polls, _) = gated_jpeg_stop_case(
        "baseline",
        &baseline_pdf,
        TileBackground::OpaqueWhite,
        &[8, 16],
        true,
    );
    // Stop arriving after the last JPEG row (during post-decode / before cache insert)
    // and at the very last polls (after image build, before tile delivery).
    gated_jpeg_stop_case(
        "baseline-after-last-row",
        &baseline_pdf,
        TileBackground::OpaqueWhite,
        &[base_polls - 4, base_polls - 3],
        true,
    );
    gated_jpeg_stop_case(
        "baseline-at-finish",
        &baseline_pdf,
        TileBackground::OpaqueWhite,
        &[base_polls - 2, base_polls - 1, base_polls],
        false,
    );

    // Progressive RGB JPEG (SOF2, DC + 3 AC scans).
    let progressive_jpg = synthetic_jpeg(1024, 1024, 3, true, None);
    let progressive_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 1024 /Height 1024 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
            &progressive_jpg,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let (prog_polls, _) = gated_jpeg_stop_case(
        "progressive",
        &progressive_pdf,
        TileBackground::OpaqueWhite,
        &[8, 24],
        true,
    );
    gated_jpeg_stop_case(
        "progressive-after-last-row",
        &progressive_pdf,
        TileBackground::OpaqueWhite,
        &[prog_polls - 4, prog_polls - 3],
        true,
    );
    gated_jpeg_stop_case(
        "progressive-at-finish",
        &progressive_pdf,
        TileBackground::OpaqueWhite,
        &[prog_polls - 2, prog_polls - 1, prog_polls],
        false,
    );

    // CMYK + ICCBased(4) JPEG: tests mid-JPEG decode AND mid-ICC/CMYK colour conversion chunks.
    let icc_bytes =
        include_bytes!("../../hayro-interpret-compat/assets/CGATS001Compat-v2-micro.icc");
    let cmyk_jpg = synthetic_jpeg(1024, 1024, 4, false, Some(0));
    let icc_pdf = page_pdf(
        vec![
            stream("/N 4", icc_bytes),
            stream(
                "/Type /XObject /Subtype /Image /Width 1024 /Height 1024 /ColorSpace [/ICCBased 1 0 R] /BitsPerComponent 8 /Filter /DCTDecode",
                &cmyk_jpg,
            ),
        ],
        (128.0, 128.0),
        "/XObject << /Im 2 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    // Mid-JPEG decode (poll 8), mid-ICC colour conversion (base_polls + 8), and after last row.
    let (icc_polls, _) = gated_jpeg_stop_case(
        "cmyk-icc",
        &icc_pdf,
        TileBackground::OpaqueWhite,
        &[8, base_polls + 8],
        true,
    );
    assert!(
        icc_polls >= base_polls + 14,
        "CMYK/ICC should poll during colour conversion chunks too (icc={icc_polls}, base={base_polls})"
    );
    gated_jpeg_stop_case(
        "cmyk-icc-after-last-row",
        &icc_pdf,
        TileBackground::OpaqueWhite,
        &[icc_polls - 4, icc_polls - 3],
        true,
    );
    gated_jpeg_stop_case(
        "cmyk-icc-at-finish",
        &icc_pdf,
        TileBackground::OpaqueWhite,
        &[icc_polls - 2, icc_polls - 1, icc_polls],
        false,
    );

    // YCCK JPEG (APP14 transform=2) with DeviceCMYK: checks YCCK chunked pass + CMYK ICC pass.
    let ycck_jpg = synthetic_jpeg(1024, 1024, 4, false, Some(2));
    let ycck_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 1024 /Height 1024 /ColorSpace /DeviceCMYK /BitsPerComponent 8 /Filter /DCTDecode",
            &ycck_jpg,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    gated_jpeg_stop_case(
        "ycck-cmyk",
        &ycck_pdf,
        TileBackground::OpaqueWhite,
        &[8, base_polls + 8, base_polls + 24],
        true,
    );

    // JPEG with a JPEG /SMask: stop strictly AFTER main image decoded, in the middle of mask decode.
    let mask_jpg = synthetic_jpeg(1024, 1024, 1, false, None);
    let masked_pdf = page_pdf(
        vec![
            stream(
                "/Type /XObject /Subtype /Image /Width 1024 /Height 1024 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode",
                &mask_jpg,
            ),
            stream(
                "/Type /XObject /Subtype /Image /Width 1024 /Height 1024 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /SMask 1 0 R",
                &baseline_jpg,
            ),
        ],
        (128.0, 128.0),
        "/XObject << /Im 2 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let (mask_polls, masked_pixels) = gated_jpeg_stop_case(
        "smask",
        &masked_pdf,
        TileBackground::Transparent,
        &[8, base_polls + 8],
        true,
    );
    assert!(
        mask_polls >= base_polls + 12,
        "SMask decode should add its own stop polls (mask={mask_polls}, base={base_polls})"
    );
    // Confirm the recovered image genuinely carries non-opaque alpha from /SMask.
    assert!(
        masked_pixels.chunks_exact(4).any(|px| px[3] != 255),
        "recovered SMask image lost alpha"
    );
    gated_jpeg_stop_case(
        "smask-after-last-row",
        &masked_pdf,
        TileBackground::Transparent,
        &[mask_polls - 10],
        true,
    );
    gated_jpeg_stop_case(
        "smask-at-finish",
        &masked_pdf,
        TileBackground::Transparent,
        &[mask_polls - 5, mask_polls - 2, mask_polls],
        false,
    );
}

fn encode_ascii85(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((data.len() * 5) / 4 + 4);
    for chunk in data.chunks(4) {
        if chunk.len() == 4 && chunk == [0, 0, 0, 0] {
            out.push(b'z');
            continue;
        }
        let mut word = 0u32;
        for (i, &b) in chunk.iter().enumerate() {
            word |= u32::from(b) << (24 - i * 8);
        }
        let mut digits = [0u8; 5];
        for slot in digits.iter_mut().rev() {
            *slot = (word % 85) as u8 + b'!';
            word /= 85;
        }
        out.extend_from_slice(&digits[..chunk.len() + 1]);
    }
    out.extend_from_slice(b"~>");
    out
}

fn gated_stop_case(
    label: &str,
    pdf: &[u8],
    bg: TileBackground,
    min_polls: usize,
    stop_polls: &[usize],
    require_empty_cache: bool,
) -> (usize, Vec<u8>) {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let matrix = [1.0, 0.0, 0.0, -1.0, 0.0, 128.0];
    let probe_polls = Arc::new(AtomicUsize::new(0));
    let p = probe_polls.clone();
    let mut baseline = SinglePageSlice::open_with_image_budget(
        pdf.to_vec(),
        super::ImageBudget::new(128 << 20, move || {
            p.fetch_add(1, Ordering::Relaxed);
            false
        }),
    )
    .unwrap();
    let expected = baseline
        .render_tile(128, 128, bg, matrix)
        .unwrap()
        .complete()
        .unwrap_or_else(|e| panic!("{label}: uncancelled render marked partial: {e:?}"));
    let total_polls = probe_polls.load(Ordering::Relaxed);
    assert!(
        total_polls >= min_polls,
        "{label}: expected >= {min_polls} cooperative stop polls, got {total_polls}"
    );
    assert_tiles_match_stock(&mut baseline, pdf, (128.0, 128.0), 1.0, (1, 1), bg);

    for &stop_at in stop_polls {
        let stop_at = stop_at.clamp(1, total_polls);
        let polls = Arc::new(AtomicUsize::new(0));
        let p = polls.clone();
        let opened = SinglePageSlice::open_with_image_budget(
            pdf.to_vec(),
            super::ImageBudget::new(128 << 20, move || {
                p.fetch_add(1, Ordering::Relaxed) + 1 >= stop_at
            }),
        );
        let mut page = match opened {
            Err(err) => {
                assert_eq!(
                    err.code,
                    NativeErrorCode::Timeout,
                    "{label}: open stop at {stop_at} reported wrong error: {err:?}"
                );
                if stop_at < total_polls {
                    assert!(
                        polls.load(Ordering::Relaxed) < total_polls,
                        "{label}: open stop at {stop_at} did not abort early (ran {} of {total_polls} polls)",
                        polls.load(Ordering::Relaxed)
                    );
                }
                let mut fresh = SinglePageSlice::open_with_image_budget(
                    pdf.to_vec(),
                    super::ImageBudget::new(128 << 20, || false),
                )
                .unwrap();
                let recovered = fresh
                    .render_tile(128, 128, bg, matrix)
                    .unwrap()
                    .complete()
                    .unwrap_or_else(|e| {
                        panic!("{label}: recovery after open stop {stop_at} marked partial: {e:?}")
                    });
                assert_eq!(
                    recovered, expected,
                    "{label}: recovery after open stop {stop_at} diverged"
                );
                continue;
            }
            Ok(page) => page,
        };
        let err = page.render_tile(128, 128, bg, matrix).expect_err(&format!(
            "{label}: expected stop at poll {stop_at}/{total_polls}"
        ));
        assert_eq!(
            err.code,
            NativeErrorCode::Timeout,
            "{label}: stop at {stop_at} reported wrong error: {err:?}"
        );
        if stop_at < total_polls {
            assert!(
                polls.load(Ordering::Relaxed) < total_polls,
                "{label}: stop at {stop_at} did not abort early (ran {} of {total_polls} polls)",
                polls.load(Ordering::Relaxed)
            );
        }
        if require_empty_cache {
            assert_eq!(
                page.image_cache_stats(),
                (0, 0, 0),
                "{label}: stop at {stop_at} leaked into image cache"
            );
        }
        assert!(page.reuse_with_image_budget(&super::ImageBudget::new(128 << 20, || false)));
        let recovered = page
            .render_tile(128, 128, bg, matrix)
            .unwrap()
            .complete()
            .unwrap_or_else(|e| panic!("{label}: recovery after stop {stop_at} failed: {e:?}"));
        assert_eq!(
            recovered, expected,
            "{label}: recovery pixels after stop {stop_at} diverged"
        );
    }

    (total_polls, expected)
}

#[test]
fn jpx_and_wrapped_jpeg_stop_mid_decode_and_recover() {
    // 1. Single-tile JP2 and multi-tile J2K codestreams stop inside hayro-jpeg2000.
    for (label, bytes) in [
        (
            "jpx-one",
            include_bytes!("../tests/fixtures/codecs/one.jp2").as_slice(),
        ),
        (
            "jpx-tiles",
            include_bytes!("../tests/fixtures/codecs/tiles.j2k").as_slice(),
        ),
        (
            "jpx-checker",
            include_bytes!("../tests/fixtures/checkerboard-mask.jp2").as_slice(),
        ),
    ] {
        let pdf = page_pdf(
            vec![stream(
                "/Type /XObject /Subtype /Image /Width 128 /Height 128 /Filter /JPXDecode",
                bytes,
            )],
            (128.0, 128.0),
            "/XObject << /Im 1 0 R >>",
            "q 128 0 0 128 0 0 cm /Im Do Q",
        );
        let (polls, _) =
            gated_stop_case(label, &pdf, TileBackground::OpaqueWhite, 6, &[4, 5], true);
        gated_stop_case(
            &format!("{label}-late"),
            &pdf,
            TileBackground::OpaqueWhite,
            6,
            &[polls - 3, polls - 1],
            false,
        );
    }

    // 2. JPEG behind FlateDecode (including explicit multi-filter DecodeParms).
    let baseline_jpg = synthetic_jpeg(1024, 1024, 3, false, None);
    let flate_jpg = miniz_oxide::deflate::compress_to_vec_zlib(&baseline_jpg, 4);
    let flate_dct_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 1024 /Height 1024 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter [/FlateDecode /DCTDecode] /DecodeParms [null << /ColorTransform 1 >>]",
            &flate_jpg,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let (flate_polls, _) = gated_stop_case(
        "flate-dct",
        &flate_dct_pdf,
        TileBackground::OpaqueWhite,
        16,
        &[4, 10, 16],
        true,
    );
    gated_stop_case(
        "flate-dct-late",
        &flate_dct_pdf,
        TileBackground::OpaqueWhite,
        16,
        &[flate_polls - 4, flate_polls - 1],
        false,
    );

    // 3. Non-Flate outer chains (ASCII85+DCT, Flate+JPX) go straight to hayro-syntax
    //    and remain byte-identical to stock rendering.
    let a85_jpg = encode_ascii85(&baseline_jpg);
    let a85_dct_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 1024 /Height 1024 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter [/ASCII85Decode /DCTDecode]",
            &a85_jpg,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let mut a85_slice = SinglePageSlice::open(a85_dct_pdf.clone()).unwrap();
    assert_tiles_match_stock(
        &mut a85_slice,
        &a85_dct_pdf,
        (128.0, 128.0),
        1.0,
        (1, 1),
        TileBackground::OpaqueWhite,
    );

    let flate_jpx = miniz_oxide::deflate::compress_to_vec_zlib(
        include_bytes!("../tests/fixtures/codecs/tiles.j2k"),
        4,
    );
    let flate_jpx_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 128 /Height 128 /Filter [/FlateDecode /JPXDecode]",
            &flate_jpx,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let mut flate_jpx_slice = SinglePageSlice::open(flate_jpx_pdf.clone()).unwrap();
    assert_tiles_match_stock(
        &mut flate_jpx_slice,
        &flate_jpx_pdf,
        (128.0, 128.0),
        1.0,
        (1, 1),
        TileBackground::OpaqueWhite,
    );
}

#[test]
fn jbig2_and_layered_jpx_scan_stop_mid_decode_without_fallback() {
    let generic_jb2 = include_bytes!("../tests/fixtures/codecs/generic.jb2");
    let symbols_jb2 = include_bytes!("../tests/fixtures/codecs/symbols.jb2");
    let symbols_globals = include_bytes!("../tests/fixtures/codecs/symbols.globals");
    let bg_jp2 = include_bytes!("../tests/fixtures/codecs/one.jp2");

    // 1. Packed JBIG2 generic-region fast path (raster & stencil): stops mid-decode
    //    without falling back to hayro_jbig2.
    let generic_raster_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /JBIG2Decode",
            generic_jb2,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let (generic_polls, _) = gated_stop_case(
        "jbig2-fast-raster",
        &generic_raster_pdf,
        TileBackground::OpaqueWhite,
        12,
        &[6, 10],
        true,
    );
    gated_stop_case(
        "jbig2-fast-raster-late",
        &generic_raster_pdf,
        TileBackground::OpaqueWhite,
        12,
        &[generic_polls - 3, generic_polls - 1],
        false,
    );

    // 2. Ordinary hayro_jbig2 with /JBIG2Globals (both packed fast-cache path and
    //    indexed colour space routed through hayro-interpret codec.rs).
    let symbols_pdf = page_pdf(
        vec![
            stream("", symbols_globals),
            stream(
                "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /JBIG2Decode /DecodeParms << /JBIG2Globals 1 0 R >>",
                symbols_jb2,
            ),
        ],
        (128.0, 128.0),
        "/XObject << /Im 2 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    gated_stop_case(
        "jbig2-symbols-packed",
        &symbols_pdf,
        TileBackground::OpaqueWhite,
        6,
        &[4, 5],
        true,
    );

    let indexed_jbig2_pdf = page_pdf(
        vec![
            stream("", symbols_globals),
            stream(
                "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace [/Indexed /DeviceRGB 1 <112233eeddcc>] /BitsPerComponent 1 /Filter /JBIG2Decode /DecodeParms << /JBIG2Globals 1 0 R >>",
                symbols_jb2,
            ),
        ],
        (128.0, 128.0),
        "/XObject << /Im 2 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    gated_stop_case(
        "jbig2-indexed-codec",
        &indexed_jbig2_pdf,
        TileBackground::OpaqueWhite,
        6,
        &[4, 5],
        true,
    );

    // 3. Layered MRC scan: JPEG 2000 background + JBIG2 stencil mask foreground.
    //    Stops cleanly during background JPX decode AND during foreground JBIG2 mask decode.
    let layered_pdf = page_pdf(
        vec![
            stream(
                "/Type /XObject /Subtype /Image /Width 128 /Height 128 /Filter /JPXDecode",
                bg_jp2,
            ),
            stream(
                "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ImageMask true /Filter /JBIG2Decode",
                generic_jb2,
            ),
        ],
        (128.0, 128.0),
        "/XObject << /Bg 1 0 R /Fg 2 0 R >>",
        "q 128 0 0 128 0 0 cm /Bg Do Q q 0.1 0.1 0.1 rg 128 0 0 128 0 0 cm /Fg Do Q",
    );
    let (layered_polls, _) = gated_stop_case(
        "layered-jpx-jbig2",
        &layered_pdf,
        TileBackground::OpaqueWhite,
        18,
        &[4, 12, 16],
        false,
    );
    assert!(layered_polls >= 18);
}

#[test]
fn flate_and_ccitt_stop_mid_decode_and_integrity_check_without_fallback() {
    let g4 = include_bytes!("../tests/fixtures/codecs/g4.fax");
    let g3_1d = include_bytes!("../tests/fixtures/codecs/g3-1d.fax");
    let g3_2d = include_bytes!("../tests/fixtures/codecs/g3-2d.fax");

    // 1. CCITT Group 4 raster: stops during first-view integrity check AND during
    //    packed fast-path decode, never caching partial/decoded or falling back.
    let g4_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 256 /Rows 256 >>",
            g4,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let (g4_polls, _) = gated_stop_case(
        "ccitt-g4-raster",
        &g4_pdf,
        TileBackground::OpaqueWhite,
        14,
        &[4, 7, 11],
        true,
    );
    gated_stop_case(
        "ccitt-g4-raster-late",
        &g4_pdf,
        TileBackground::OpaqueWhite,
        14,
        &[g4_polls - 3, g4_polls - 1],
        false,
    );

    // 2. CCITT Group 3 1D and 2D (ordinary hayro_ccitt path) + indexed CCITT (codec.rs).
    for (label, dict, bytes) in [
        (
            "ccitt-g3-1d",
            "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K 0 /Columns 256 /Rows 256 >>",
            g3_1d.as_slice(),
        ),
        (
            "ccitt-g3-2d",
            "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K 4 /Columns 256 /Rows 256 >>",
            g3_2d.as_slice(),
        ),
        (
            "ccitt-g4-indexed",
            "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace [/Indexed /DeviceRGB 1 <001122ddeeff>] /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 256 /Rows 256 >>",
            g4.as_slice(),
        ),
    ] {
        let pdf = page_pdf(
            vec![stream(dict, bytes)],
            (128.0, 128.0),
            "/XObject << /Im 1 0 R >>",
            "q 128 0 0 128 0 0 cm /Im Do Q",
        );
        gated_stop_case(label, &pdf, TileBackground::OpaqueWhite, 8, &[4, 7], true);
    }

    // 3. Flate 8-bit RGB raster (SIMD try_decode_flate_u8_raster) — 1024x1024 = 3 MiB
    //    spans 3 x 1 MiB chunks so mid-inflate stop fires promptly.
    let mut rgb = vec![0u8; 1024 * 1024 * 3];
    for (i, byte) in rgb.iter_mut().enumerate() {
        *byte = ((i * 31 + (i >> 8) * 17) & 0xff) as u8;
    }
    let flate_rgb = miniz_oxide::deflate::compress_to_vec_zlib(&rgb, 4);
    let flate_rgb_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 1024 /Height 1024 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode",
            &flate_rgb,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let (flate_polls, _) = gated_stop_case(
        "flate-rgb-u8",
        &flate_rgb_pdf,
        TileBackground::OpaqueWhite,
        14,
        &[4, 8, 12],
        true,
    );
    gated_stop_case(
        "flate-rgb-u8-mid-render",
        &flate_rgb_pdf,
        TileBackground::OpaqueWhite,
        14,
        &[flate_polls * 2 / 3, flate_polls - 3, flate_polls - 1],
        false,
    );

    // 4. Flate with PNG Paeth predictor (routed through hayro-interpret codec.rs).
    let mut predicted = Vec::with_capacity(512 * (512 * 3 + 1));
    for y in 0..512usize {
        predicted.push(4); // Paeth filter byte
        for x in 0..512usize {
            let base = ((x ^ y) & 0xff) as u8;
            predicted.push(base);
            predicted.push(base.wrapping_mul(3));
            predicted.push(base.wrapping_add(7));
        }
    }
    let flate_paeth = miniz_oxide::deflate::compress_to_vec_zlib(&predicted, 4);
    let flate_paeth_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 512 /Height 512 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns 512 >>",
            &flate_paeth,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let (paeth_polls, _) = gated_stop_case(
        "flate-png-paeth",
        &flate_paeth_pdf,
        TileBackground::OpaqueWhite,
        8,
        &[4, 7],
        true,
    );
    gated_stop_case(
        "flate-png-paeth-mid-render",
        &flate_paeth_pdf,
        TileBackground::OpaqueWhite,
        8,
        &[paeth_polls * 2 / 3, paeth_polls - 1],
        false,
    );

    // 5. Open-time Flate validation stops cooperatively on cancel without DamagedImage.
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    let polls = Arc::new(AtomicUsize::new(0));
    let seen = polls.clone();
    let budget =
        super::ImageBudget::new(64 << 20, move || seen.fetch_add(1, Ordering::Relaxed) >= 3);
    let opened = SinglePageSlice::open_with_image_budget(flate_rgb_pdf.clone(), budget);
    let err = opened.expect_err("open-time Flate validation must stop on cancel");
    assert_eq!(err.code, NativeErrorCode::Timeout);
    assert!(
        polls.load(Ordering::Relaxed) < 12,
        "open-time Flate validation did not stop promptly (polls={})",
        polls.load(Ordering::Relaxed)
    );
}

#[test]
fn stopped_decode_never_caches_finished_or_failed_image() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };

    let font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec();
    let base_jpg = synthetic_jpeg(512, 512, 3, false, None);
    let flate_jpg = miniz_oxide::deflate::compress_to_vec_zlib(&base_jpg, 4);
    let g4 = include_bytes!("../tests/fixtures/codecs/g4.fax");
    let g3 = include_bytes!("../tests/fixtures/codecs/g3-1d.fax");
    let generic_jb2 = include_bytes!("../tests/fixtures/codecs/generic.jb2");
    let symbols_jb2 = include_bytes!("../tests/fixtures/codecs/symbols.jb2");
    let symbols_globals = include_bytes!("../tests/fixtures/codecs/symbols.globals");
    let jpx = include_bytes!("../tests/fixtures/codecs/tiles.j2k");

    let mut rgb = vec![0u8; 1024 * 1024 * 3];
    for (i, b) in rgb.iter_mut().enumerate() {
        *b = ((i * 29 + (i >> 8) * 13) & 0xff) as u8;
    }
    let flate_rgb = miniz_oxide::deflate::compress_to_vec_zlib(&rgb, 4);

    let mut paeth = Vec::with_capacity(512 * (512 * 3 + 1));
    for y in 0..512usize {
        paeth.push(4);
        for x in 0..512usize {
            let v = ((x ^ y) & 0xff) as u8;
            paeth.extend_from_slice(&[v, v.wrapping_mul(3), v.wrapping_add(7)]);
        }
    }
    let flate_paeth = miniz_oxide::deflate::compress_to_vec_zlib(&paeth, 4);

    // Every case has visible OCR text underneath the full-page cover image so a
    // poisoned `cover_image = Some(None)` or `decode_failed = true` flag would
    // visibly corrupt or mis-cache the subsequent uncancelled render.
    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "jpx-cover",
            page_pdf(
                vec![
                    font.clone(),
                    stream(
                        "/Type /XObject /Subtype /Image /Width 128 /Height 128 /Filter /JPXDecode",
                        jpx,
                    ),
                ],
                (128.0, 128.0),
                "/Font << /F1 1 0 R >> /XObject << /Im 2 0 R >>",
                "BT /F1 12 Tf 0 Tr 8 64 Td (Underneath) Tj ET q 128 0 0 128 0 0 cm /Im Do Q",
            ),
        ),
        (
            "flate-dct-cover",
            page_pdf(
                vec![
                    font.clone(),
                    stream(
                        "/Type /XObject /Subtype /Image /Width 512 /Height 512 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter [/FlateDecode /DCTDecode]",
                        &flate_jpg,
                    ),
                ],
                (128.0, 128.0),
                "/Font << /F1 1 0 R >> /XObject << /Im 2 0 R >>",
                "BT /F1 12 Tf 0 Tr 8 64 Td (Underneath) Tj ET q 128 0 0 128 0 0 cm /Im Do Q",
            ),
        ),
        (
            "jbig2-fast-cover",
            page_pdf(
                vec![
                    font.clone(),
                    stream(
                        "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /JBIG2Decode",
                        generic_jb2,
                    ),
                ],
                (128.0, 128.0),
                "/Font << /F1 1 0 R >> /XObject << /Im 2 0 R >>",
                "BT /F1 12 Tf 0 Tr 8 64 Td (Underneath) Tj ET q 128 0 0 128 0 0 cm /Im Do Q",
            ),
        ),
        (
            "jbig2-globals-cover",
            page_pdf(
                vec![
                    font.clone(),
                    stream("", symbols_globals),
                    stream(
                        "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /JBIG2Decode /DecodeParms << /JBIG2Globals 2 0 R >>",
                        symbols_jb2,
                    ),
                ],
                (128.0, 128.0),
                "/Font << /F1 1 0 R >> /XObject << /Im 3 0 R >>",
                "BT /F1 12 Tf 0 Tr 8 64 Td (Underneath) Tj ET q 128 0 0 128 0 0 cm /Im Do Q",
            ),
        ),
        (
            "ccitt-g4-cover",
            page_pdf(
                vec![
                    font.clone(),
                    stream(
                        "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 256 /Rows 256 >>",
                        g4,
                    ),
                ],
                (128.0, 128.0),
                "/Font << /F1 1 0 R >> /XObject << /Im 2 0 R >>",
                "BT /F1 12 Tf 0 Tr 8 64 Td (Underneath) Tj ET q 128 0 0 128 0 0 cm /Im Do Q",
            ),
        ),
        (
            "ccitt-g3-cover",
            page_pdf(
                vec![
                    font.clone(),
                    stream(
                        "/Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K 0 /Columns 256 /Rows 256 >>",
                        g3,
                    ),
                ],
                (128.0, 128.0),
                "/Font << /F1 1 0 R >> /XObject << /Im 2 0 R >>",
                "BT /F1 12 Tf 0 Tr 8 64 Td (Underneath) Tj ET q 128 0 0 128 0 0 cm /Im Do Q",
            ),
        ),
        (
            "flate-u8-cover",
            page_pdf(
                vec![
                    font.clone(),
                    stream(
                        "/Type /XObject /Subtype /Image /Width 1024 /Height 1024 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode",
                        &flate_rgb,
                    ),
                ],
                (128.0, 128.0),
                "/Font << /F1 1 0 R >> /XObject << /Im 2 0 R >>",
                "BT /F1 12 Tf 0 Tr 8 64 Td (Underneath) Tj ET q 128 0 0 128 0 0 cm /Im Do Q",
            ),
        ),
        (
            "flate-paeth-cover",
            page_pdf(
                vec![
                    font,
                    stream(
                        "/Type /XObject /Subtype /Image /Width 512 /Height 512 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns 512 >>",
                        &flate_paeth,
                    ),
                ],
                (128.0, 128.0),
                "/Font << /F1 1 0 R >> /XObject << /Im 2 0 R >>",
                "BT /F1 12 Tf 0 Tr 8 64 Td (Underneath) Tj ET q 128 0 0 128 0 0 cm /Im Do Q",
            ),
        ),
    ];

    let matrix = [1.0, 0.0, 0.0, -1.0, 0.0, 128.0];
    for (label, pdf) in cases {
        let expected = stock_render(&pdf, 128, 128, TileBackground::OpaqueWhite, matrix);

        // Open cleanly (cancel stays false during open), then arm cancel mid-decode during render.
        let armed = Arc::new(AtomicBool::new(false));
        let polls = Arc::new(AtomicUsize::new(0));
        let a = armed.clone();
        let p = polls.clone();
        let budget = super::ImageBudget::new(128 << 20, move || {
            if !a.load(Ordering::Relaxed) {
                return false;
            }
            p.fetch_add(1, Ordering::Relaxed) >= 2
        });
        let mut page = SinglePageSlice::open_with_image_budget(pdf.clone(), budget).unwrap();

        armed.store(true, Ordering::Relaxed);
        let err = page
            .render_tile(128, 128, TileBackground::OpaqueWhite, matrix)
            .expect_err(&format!("{label}: expected Timeout on mid-decode stop"));
        assert_eq!(
            err.code,
            NativeErrorCode::Timeout,
            "{label}: wrong error code"
        );

        // Must NOT have stored a finished, partial, or failed entry in any cache.
        assert_eq!(
            page.image_cache_stats(),
            (0, 0, 0),
            "{label}: stopped decode leaked into image cache"
        );

        // Reusing the SAME page with an uncancelled budget must decode cleanly,
        // NOT hit a cached failure or partial draw, and match stock byte-for-byte.
        assert!(page.reuse_with_image_budget(&super::ImageBudget::new(128 << 20, || false)));
        let rendered = page
            .render_tile(128, 128, TileBackground::OpaqueWhite, matrix)
            .unwrap()
            .complete()
            .unwrap_or_else(|e| {
                panic!("{label}: subsequent uncancelled render saw cached partial/failure: {e:?}")
            });
        assert_eq!(
            rendered, expected,
            "{label}: recovered render diverged from stock"
        );
        let (bytes, decoded, drawn) = page.image_cache_stats();
        assert!(
            bytes > 0 && (decoded > 0 || drawn > 0),
            "{label}: real render should populate image cache (got {bytes}, {decoded}, {drawn})"
        );
    }
}

#[test]
fn decompression_bomb_hits_same_limit_as_before() {
    // Stream-compress 1 GiB of zeros into a tiny (~1 MiB) valid zlib payload without
    // ever holding 1 GiB in memory.
    let mut bomb = Vec::with_capacity(2 << 20);
    {
        use zlib_rs::{Deflate, DeflateFlush, Status};
        let chunk = vec![0_u8; 64 * 1024];
        let mut out = vec![0_u8; 64 * 1024];
        let mut stream = Deflate::new(9, true, 15);
        let mut fed = 0_usize;
        let target = 1_usize << 30; // 1 GiB
        while fed < target {
            let mut off = 0_usize;
            let flush = if fed + chunk.len() >= target {
                DeflateFlush::Finish
            } else {
                DeflateFlush::NoFlush
            };
            loop {
                let before_in = stream.total_in();
                let before_out = stream.total_out();
                let status = stream
                    .compress(&chunk[off..], &mut out, flush)
                    .expect("zlib compress chunk failed");
                let consumed = (stream.total_in() - before_in) as usize;
                let produced = (stream.total_out() - before_out) as usize;
                bomb.extend_from_slice(&out[..produced]);
                off += consumed;
                if status == Status::StreamEnd
                    || (off == chunk.len() && flush == DeflateFlush::NoFlush)
                {
                    break;
                }
            }
            fed += chunk.len();
        }
    }
    assert!(
        bomb.len() < 2 * 1024 * 1024,
        "1 GiB zero bomb should compress under 2 MiB (got {} B)",
        bomb.len()
    );

    // 1. Single /FlateDecode bomb on a small declared image.
    let flate_bomb_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",
            &bomb,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let err = SinglePageSlice::open_with_image_budget(
        flate_bomb_pdf,
        super::ImageBudget::new(128 << 20, || false),
    )
    .expect_err("1 GiB FlateDecode bomb must be rejected at open");
    assert_eq!(err.code, NativeErrorCode::TooLarge);

    // 2. Wrapped [/FlateDecode /DCTDecode] bomb must hit the exact same TooLarge ceiling.
    let wrapped_bomb_pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter [/FlateDecode /DCTDecode]",
            &bomb,
        )],
        (128.0, 128.0),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let err = SinglePageSlice::open_with_image_budget(
        wrapped_bomb_pdf,
        super::ImageBudget::new(128 << 20, || false),
    )
    .expect_err("1 GiB Flate+DCT bomb must be rejected at open");
    assert_eq!(err.code, NativeErrorCode::TooLarge);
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

#[test]
fn a_job_refuses_a_progressive_scan_when_only_reduced_detail_fits() {
    use super::ImageBudget;
    let pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 8100 /Height 8000 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode",
            &synthetic_jpeg(8100, 8000, 1, true, None),
        )],
        (128., 128.),
        "/XObject << /Im 1 0 R >>",
        "q 128 0 0 128 0 0 cm /Im Do Q",
    );
    let open = |budget| SinglePageSlice::open_with_image_budget(pdf.clone(), budget);
    open(
        ImageBudget::new(128 << 20, || false)
            .with_scan_bytes(320 << 20)
            .with_picture_bytes(320 << 20),
    )
    .unwrap();
    open(ImageBudget::for_job(512 << 20)).unwrap();
    assert_eq!(
        open(ImageBudget::for_job(320 << 20)).unwrap_err().code,
        NativeErrorCode::TooLarge
    );
}

#[test]
fn adobe_marker_overrides_the_pdf_colour_transform() {
    for (adobe, pdf, expected) in [(1, 0, [255, 177, 86]), (0, 1, [192, 68, 178])] {
        let mut jpeg = synthetic_jpeg(512, 512, 3, false, Some(adobe));
        jpeg.splice(18..18, *b"\xff\xe0\x00\x10JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
        let data = page_pdf(
            vec![stream(&format!("/Type /XObject /Subtype /Image /Width 512 /Height 512 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /DecodeParms << /ColorTransform {pdf} >>"), &jpeg)],
            (512., 512.),
            "/XObject << /Im 1 0 R >>",
            "q 512 0 0 512 0 0 cm /Im Do Q",
        );
        for cores in [1, 4] {
            let budget = crate::ImageBudget::default().with_cores(cores);
            let pixels = SinglePageSlice::open_with_image_budget(data.clone(), budget)
                .unwrap()
                .render_tile(
                    16,
                    16,
                    TileBackground::OpaqueWhite,
                    [1., 0., 0., -1., 0., 512.],
                )
                .and_then(crate::Rendered::complete)
                .unwrap();
            let pixel = &pixels[4 * (8 * 16 + 8)..][..3];
            assert!(
                pixel.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1),
                "Adobe {adobe}, PDF {pdf}, {cores} cores: {pixel:?}"
            );
        }
    }
}

#[test]
fn single_cell_matches_whole_row_for_upscaled_images() {
    // High-contrast 1-px vertical stripes in a 2480x16 RGB image mapped onto
    // 595x842 pt at 404%@2x (S = 10.773333 px/pt, 3584-px row vs 512-px cell
    // at x = 1024). Exercises direct.rs (fill_sx_span), PlainNNImagePainter
    // (image + vector overlay), PlainBilinearImagePainter (/Interpolate true),
    // and cropped !plan.whole rendering.
    let (iw, ih) = (2480u32, 16u32);
    let mut rgb = Vec::with_capacity((iw * ih * 3) as usize);
    for _y in 0..ih {
        for x in 0..iw {
            let v = if x % 2 == 0 { 16u8 } else { 240u8 };
            rgb.extend_from_slice(&[v, v.wrapping_add(17), 255 - v]);
        }
    }
    let s = 4.04 * 2.0 * 96.0 / 72.0;
    let tall = 842.0 * s;
    let row_m = [s, 0.0, 0.0, -s, 0.0, tall - 1024.0];
    let cell_m = [s, 0.0, 0.0, -s, -1024.0, tall - 1024.0];
    let h = 16u16;

    let cases: [(&str, &str, &str, usize, u8); 4] = [
        (
            "direct_nn",
            "/Width 2480 /Height 16 /ColorSpace /DeviceRGB /BitsPerComponent 8",
            "q 595 0 0 842 0 0 cm /Im Do Q",
            64 << 20,
            0,
        ),
        (
            "vello_plain_nn",
            "/Width 2480 /Height 16 /ColorSpace /DeviceRGB /BitsPerComponent 8",
            "q 595 0 0 842 0 0 cm /Im Do Q 0 0 0 rg 0 0 1 1 re f",
            64 << 20,
            0,
        ),
        (
            "vello_plain_bilinear",
            "/Width 2480 /Height 16 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Interpolate true",
            "q 595 0 0 842 0 0 cm /Im Do Q",
            64 << 20,
            1,
        ),
        (
            "vello_cropped_not_whole",
            "/Width 2480 /Height 16 /ColorSpace /DeviceRGB /BitsPerComponent 8",
            "q 595 0 0 842 0 0 cm /Im Do Q 0 0 0 rg 0 0 1 1 re f",
            1024,
            0,
        ),
    ];

    for (name, dict, content, cache_bytes, max_allowed) in cases {
        let pdf = page_pdf(
            vec![picture(dict, &rgb)],
            (595.0, 842.0),
            "/XObject << /Im 1 0 R >>",
            content,
        );
        let budget = crate::ImageBudget::new(cache_bytes, || false);
        let row = SinglePageSlice::open_with_image_budget(pdf.clone(), budget.clone())
            .unwrap()
            .render_tile(3584, u32::from(h), TileBackground::OpaqueWhite, row_m)
            .and_then(crate::Rendered::complete)
            .unwrap();
        let cell = SinglePageSlice::open_with_image_budget(pdf.clone(), budget)
            .unwrap()
            .render_tile(512, u32::from(h), TileBackground::OpaqueWhite, cell_m)
            .and_then(crate::Rendered::complete)
            .unwrap();
        if name == "direct_nn" {
            let stock = stock_render(&pdf, 512, h, TileBackground::OpaqueWhite, cell_m);
            assert_eq!(cell, stock, "direct_nn diverged from vello_cpu");
        }

        let mut max_diff = 0u8;
        let mut diff_cols = Vec::new();
        for x in 0..512usize {
            let mut col_max = 0u8;
            for y in 0..usize::from(h) {
                let ri = (y * 3584 + 1024 + x) * 4;
                let ci = (y * 512 + x) * 4;
                for c in 0..4 {
                    col_max = col_max.max(row[ri + c].abs_diff(cell[ci + c]));
                }
            }
            if col_max > max_allowed {
                max_diff = max_diff.max(col_max);
                diff_cols.push(x);
            }
        }
        assert_eq!(
            diff_cols,
            Vec::<usize>::new(),
            "{name}: single cell (1024,1024) differed from row slice by more than {max_allowed} (max_diff={max_diff})"
        );
    }
}

/// A page filled by a JPEG 2000 picture of 128 x 128, drawn at four times its
/// size in eight rows of tiles. The store takes `cache_bytes`, which is too
/// little to keep the page as drawn.
struct JpxRows(SinglePageSlice);

impl JpxRows {
    const DECODED: usize = 128 * 128 * 3;

    fn open(cache_bytes: usize) -> Self {
        let pdf = page_pdf(
            vec![stream(
                "/Type /XObject /Subtype /Image /Width 128 /Height 128 /Filter /JPXDecode",
                include_bytes!("../tests/fixtures/codecs/one.jp2"),
            )],
            (128.0, 128.0),
            "/XObject << /Im 1 0 R >>",
            "q 128 0 0 128 0 0 cm /Im Do Q",
        );
        let budget = Self::budget(cache_bytes, || false);
        Self(SinglePageSlice::open_with_image_budget(pdf, budget).unwrap())
    }

    fn budget(
        cache_bytes: usize,
        cancelled: impl Fn() -> bool + Send + Sync + 'static,
    ) -> super::ImageBudget {
        super::ImageBudget::new(128 << 20, cancelled).with_cache_bytes(cache_bytes)
    }

    fn draw(&mut self, row: u32) -> Result<Vec<u8>, evb_pdf_wasm_support::NativeError> {
        let matrix = [4.0, 0.0, 0.0, -4.0, 0.0, 512.0 - f64::from(row) * 64.0];
        self.0
            .render_tile(512, 64, TileBackground::OpaqueWhite, matrix)?
            .complete()
    }
}

#[test]
fn a_picture_read_row_by_row_looks_as_it_does_at_once() {
    let mut whole = JpxRows::open(1 << 20);
    // One that the store keeps, and one that it cannot keep.
    for cache_bytes in [JpxRows::DECODED, JpxRows::DECODED - 1] {
        let mut page = JpxRows::open(cache_bytes);
        for row in 0..8 {
            assert_eq!(page.draw(row).unwrap(), whole.draw(row).unwrap());
        }
    }
}

#[test]
fn a_cancel_ends_the_decode_of_a_picture_read_row_by_row() {
    let expected = JpxRows::open(1 << 20).draw(0).unwrap();
    let mut ended = 0;
    for stop_at in 1.. {
        let mut page = JpxRows::open(JpxRows::DECODED);
        let asked = AtomicUsize::new(0);
        let budget = JpxRows::budget(JpxRows::DECODED, move || {
            asked.fetch_add(1, Ordering::Relaxed) >= stop_at
        });
        assert!(page.0.reuse_with_image_budget(&budget));
        match page.draw(0) {
            Ok(pixels) => {
                assert_eq!(pixels, expected);
                break;
            }
            Err(error) => assert_eq!(error.code, NativeErrorCode::Timeout),
        }
        ended += 1;
        let budget = JpxRows::budget(JpxRows::DECODED, || false);
        assert!(page.0.reuse_with_image_budget(&budget));
        assert_eq!(page.draw(0).unwrap(), expected);
    }
    assert!(ended > 10, "the decode asks often whether to end: {ended}");
}
#[test]
fn cancelled_large_jpeg_strip_keeps_checkpoints_for_next_strip() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    let jpeg = miniz_oxide::inflate::decompress_to_vec_zlib(include_bytes!(
        "../tests/fixtures/large-red-blue.jpg.zlib"
    ))
    .unwrap();
    let pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 10000 /Height 16000 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
            &jpeg,
        )],
        (1000.0, 1600.0),
        "/XObject << /Im 1 0 R >>",
        "q 1000 0 0 1600 0 0 cm /Im Do Q",
    );
    let left = Arc::new(AtomicUsize::new(usize::MAX));
    let budget = || {
        let left = left.clone();
        super::ImageBudget::new(128 << 20, move || {
            left.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                Some(n.saturating_sub(1))
            })
            .unwrap()
                <= 1
        })
    };
    let asked = || usize::MAX - left.swap(usize::MAX, Ordering::Relaxed);
    // Zoomed-in 32x32 tile near row 12,000 of the 16,000-row scan.
    let matrix = [10.0, 0.0, 0.0, -10.0, -5000.0, 4000.0];

    let mut cold = SinglePageSlice::open_with_image_budget(pdf.clone(), budget()).unwrap();
    asked();
    let expected = cold
        .render_tile(32, 32, TileBackground::OpaqueWhite, matrix)
        .and_then(crate::Rendered::complete)
        .unwrap();
    let cold_calls = asked();
    assert!(
        cold_calls > 200,
        "unexpectedly few stop checks: {cold_calls}"
    );

    // Cancel roughly halfway through skipping to row 12,000.
    let mut page = SinglePageSlice::open_with_image_budget(pdf, budget()).unwrap();
    let base_bytes = page.retained_bytes();
    left.store(cold_calls / 2, Ordering::Relaxed);
    let err = page
        .render_tile(32, 32, TileBackground::OpaqueWhite, matrix)
        .unwrap_err();
    assert_eq!(err.code, NativeErrorCode::Timeout);
    assert!(
        page.retained_bytes() > base_bytes,
        "checkpoints captured before cancel must stay in ImageCache"
    );

    // Next strip resumes from the last saved checkpoint with far fewer checks and exact pixels.
    left.store(usize::MAX, Ordering::Relaxed);
    assert!(page.reuse_with_image_budget(&budget()));
    asked();
    let resumed = page
        .render_tile(32, 32, TileBackground::OpaqueWhite, matrix)
        .and_then(crate::Rendered::complete)
        .unwrap();
    let resumed_calls = asked();
    assert_eq!(resumed, expected);
    assert!(
        resumed_calls < cold_calls * 3 / 4,
        "expected resume from checkpoint: resumed_calls={resumed_calls}, cold_calls={cold_calls}"
    );
}

#[test]
fn damaged_or_truncated_large_jpeg_matches_uncached_strips_and_caches_nothing_on_error() {
    let jpeg = miniz_oxide::inflate::decompress_to_vec_zlib(include_bytes!(
        "../tests/fixtures/large-red-blue.jpg.zlib"
    ))
    .unwrap();
    let make_pdf = |data: &[u8]| {
        page_pdf(
            vec![stream(
                "/Type /XObject /Subtype /Image /Width 10000 /Height 16000 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
                data,
            )],
            (1000.0, 1600.0),
            "/XObject << /Im 1 0 R >>",
            "q 1000 0 0 1600 0 0 cm /Im Do Q",
        )
    };
    let truncated = jpeg[..jpeg.len() * 55 / 100].to_vec();
    let mut damaged = jpeg.clone();
    let mid = damaged.len() * 55 / 100;
    damaged[mid..mid + 16].copy_from_slice(&[
        0xff, 0xaa, 0x00, 0x00, 0xff, 0xbb, 0x12, 0x34, 0xff, 0xcc, 0x56, 0x78, 0xff, 0xdd, 0x00,
        0x00,
    ]);
    let mut premature_eoi = jpeg.clone();
    premature_eoi[mid] = 0xff;
    premature_eoi[mid + 1] = 0xd9;

    // Strips at source rows ~200, ~4000, ~12000 (downwards then upwards).
    let strips: &[[f64; 6]] = &[
        [10.0, 0.0, 0.0, -10.0, -5000.0, 15800.0],
        [10.0, 0.0, 0.0, -10.0, -5000.0, 12000.0],
        [10.0, 0.0, 0.0, -10.0, -5000.0, 4000.0],
        [10.0, 0.0, 0.0, -10.0, -5000.0, 12000.0],
        [10.0, 0.0, 0.0, -10.0, -5000.0, 15800.0],
    ];
    let run_one = |page: &mut SinglePageSlice, m: [f64; 6]| -> Result<Vec<u8>, NativeErrorCode> {
        page.render_tile(32, 32, TileBackground::OpaqueWhite, m)
            .and_then(crate::Rendered::complete)
            .map_err(|e| e.code)
    };

    for (name, data) in [
        ("truncated", truncated),
        ("damaged", damaged),
        ("premature_eoi", premature_eoi),
    ] {
        let pdf = make_pdf(&data);

        // Failing strip alone must leave zero checkpoints in ImageCache.
        let mut fail_only = SinglePageSlice::open(pdf.clone()).unwrap();
        let base_bytes = fail_only.retained_bytes();
        let err = run_one(&mut fail_only, strips[2]).expect_err(name);
        assert_eq!(err, NativeErrorCode::DamagedImage, "{name}");
        assert_eq!(
            fail_only.retained_bytes(),
            base_bytes,
            "{name}: decode error must not record checkpoints"
        );

        // Reused page (with checkpoints) must match fresh uncached renders strip by strip, down and up.
        let mut reused = SinglePageSlice::open(pdf.clone()).unwrap();
        for (idx, &m) in strips.iter().enumerate() {
            let mut fresh = SinglePageSlice::open(pdf.clone()).unwrap();
            let got = run_one(&mut reused, m);
            let want = run_one(&mut fresh, m);
            assert_eq!(got, want, "{name} strip {idx} mismatch");
        }
    }
}

#[test]
fn scaled_jpeg_rows_match_full_across_all_scales_and_fixtures() {
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    use zune_jpeg::{JpegDecoder, JpegScale};

    let fixtures: &[(&str, &[u8])] = &[
        (
            "interleaved",
            include_bytes!("../tests/fixtures/red-blue-interleaved.jpg"),
        ),
        (
            "mixed",
            include_bytes!("../tests/fixtures/red-blue-mixed.jpg"),
        ),
        (
            "restart",
            include_bytes!("../tests/fixtures/red-blue-restart.jpg"),
        ),
        (
            "planar",
            include_bytes!("../tests/fixtures/red-blue-planar.jpg"),
        ),
    ];
    let scales = [
        JpegScale::Eighth,
        JpegScale::Quarter,
        JpegScale::ThreeEighths,
        JpegScale::Half,
        JpegScale::FiveEighths,
        JpegScale::ThreeQuarters,
        JpegScale::SevenEighths,
    ];
    for &(name, data) in fixtures {
        for scale in scales {
            let opts = || {
                DecoderOptions::default()
                    .jpeg_set_out_colorspace(ColorSpace::RGB)
                    .set_strict_mode(true)
            };
            let mut dref = JpegDecoder::new_with_options(ZCursor::new(data), opts());
            dref.decode_headers().unwrap();
            let (sw, sh) = dref.scaled_dimensions(scale).unwrap();
            let stride = sw * 3;
            let mut full = vec![0u8; sh * stride];
            dref.decode_scaled_into(scale, &mut full).unwrap();

            let mut notes = Vec::new();
            let mut dfull = JpegDecoder::new_with_options(ZCursor::new(data), opts());
            let mut got = vec![0u8; sh * stride];
            dfull
                .decode_scaled_rows(scale, 0..sh, None, Some(&mut notes), &mut got)
                .unwrap();
            assert_eq!(got, full, "{name} {scale:?}: full mismatch");

            for r in [
                0..1,
                (sh / 2)..(sh / 2 + 1).min(sh),
                (sh / 3)..sh,
                0..(sh * 2 / 3).max(1),
            ] {
                let mut d = JpegDecoder::new_with_options(ZCursor::new(data), opts());
                d.decode_headers().unwrap();
                let note = d
                    .scaled_start_mcu_row(scale, r.start)
                    .and_then(|mcu| notes.iter().rev().find(|cp| cp.mcu_row() <= mcu));
                let mut sub = vec![0u8; r.len() * stride];
                d.decode_scaled_rows(scale, r.clone(), note, None, &mut sub)
                    .unwrap();
                assert_eq!(
                    sub,
                    full[r.start * stride..r.end * stride],
                    "{name} {scale:?} {r:?}: sub-range mismatch"
                );
            }
        }
    }
}

#[test]
fn scaled_jpeg_band_reuses_checkpoints_and_keeps_them_on_cancel() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let jpeg = miniz_oxide::inflate::decompress_to_vec_zlib(include_bytes!(
        "../tests/fixtures/large-red-blue.jpg.zlib"
    ))
    .unwrap();
    // 10000x16000 photo drawn at 2000x3200 -> Quarter scaled decode (2500x4000).
    let pdf = page_pdf(
        vec![stream(
            "/Type /XObject /Subtype /Image /Width 10000 /Height 16000 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
            &jpeg,
        )],
        (2000.0, 3200.0),
        "/XObject << /Im 1 0 R >>",
        "q 2000 0 0 3200 0 0 cm /Im Do Q",
    );

    let left = Arc::new(AtomicUsize::new(usize::MAX));
    let budget = || {
        let left = left.clone();
        super::ImageBudget::new(128 << 20, move || {
            left.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                Some(n.saturating_sub(1))
            })
            .unwrap()
                <= 1
        })
    };
    let asked = || usize::MAX - left.swap(usize::MAX, Ordering::Relaxed);
    // 32x32 tile near y=2400 of the 3200px tall scaled page (source ~row 12000).
    let matrix_scaled = [1.0, 0.0, 0.0, -1.0, -1000.0, 800.0];

    let mut cold = SinglePageSlice::open_with_image_budget(pdf.clone(), budget()).unwrap();
    asked();
    let expected = cold
        .render_tile(32, 32, TileBackground::OpaqueWhite, matrix_scaled)
        .and_then(crate::Rendered::complete)
        .unwrap();
    let cold_calls = asked();
    assert!(
        cold_calls > 10,
        "expected stop checks on scaled skip: {cold_calls}"
    );

    // Cancel halfway through skipping to row 12000 on the scaled path.
    let mut page = SinglePageSlice::open_with_image_budget(pdf.clone(), budget()).unwrap();
    let base_bytes = page.retained_bytes();
    left.store((cold_calls / 2).max(2), Ordering::Relaxed);
    let err = page
        .render_tile(32, 32, TileBackground::OpaqueWhite, matrix_scaled)
        .unwrap_err();
    assert_eq!(err.code, NativeErrorCode::Timeout);
    assert!(
        page.retained_bytes() > base_bytes,
        "scaled path must keep checkpoints captured before cancel"
    );

    // Retry resumes from checkpoint with fewer stop checks and identical pixels.
    left.store(usize::MAX, Ordering::Relaxed);
    assert!(page.reuse_with_image_budget(&budget()));
    asked();
    let resumed = page
        .render_tile(32, 32, TileBackground::OpaqueWhite, matrix_scaled)
        .and_then(crate::Rendered::complete)
        .unwrap();
    let resumed_calls = asked();
    assert_eq!(resumed, expected);
    assert!(
        resumed_calls < cold_calls,
        "expected scaled resume from checkpoint: resumed={resumed_calls}, cold={cold_calls}"
    );

    // Checkpoints captured at Quarter scale also accelerate full-res streaming zoom (5x -> 10000x16000).
    let matrix_full = [5.0, 0.0, 0.0, -5.0, -5000.0, 4000.0];
    let mut cold_full = SinglePageSlice::open_with_image_budget(pdf, budget()).unwrap();
    asked();
    let want_full = cold_full
        .render_tile(32, 32, TileBackground::OpaqueWhite, matrix_full)
        .and_then(crate::Rendered::complete)
        .unwrap();
    let cold_full_calls = asked();
    asked();
    let got_full = page
        .render_tile(32, 32, TileBackground::OpaqueWhite, matrix_full)
        .and_then(crate::Rendered::complete)
        .unwrap();
    let warm_full_calls = asked();
    assert_eq!(got_full, want_full);
    assert!(
        warm_full_calls < cold_full_calls / 2,
        "expected scaled checkpoints to accelerate full-res streaming: warm={warm_full_calls}, cold={cold_full_calls}"
    );
}
