//! Synthetic page shapes, rasterization work counters, and pixel-parity tests
//! for K3 (per-row layer spans, work bounds under fractional clips, and
//! per-level integral clip tracking).

use super::{SinglePageSlice, TileBackground};

const PAGE_W: f64 = 612.0;
const PAGE_H: f64 = 792.0;

fn build_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::with_capacity(objects.len());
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

fn page_pdf(mut objects: Vec<Vec<u8>>, resources: &str, content: &str) -> Vec<u8> {
    let content_id = objects.len() + 1;
    let page_id = content_id + 1;
    let pages_id = page_id + 1;
    objects.push(stream("", content.as_bytes()));
    objects.push(
        format!(
            "<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] \
             /Resources << {resources} >> /Contents {content_id} 0 R >>"
        )
        .into_bytes(),
    );
    objects.push(format!("<< /Type /Pages /Kids [{page_id} 0 R] /Count 1 >>").into_bytes());
    objects.push(format!("<< /Type /Catalog /Pages {pages_id} 0 R >>").into_bytes());
    build_pdf(&objects)
}

/// Shape 1: 200 small transparent form XObjects scattered across a Letter page.
fn synthetic_transparent_forms_pdf() -> Vec<u8> {
    let form = stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 14 10] \
         /Group << /S /Transparency /I true /K false >>",
        b"0.8 0.2 0.1 rg 0 0 14 10 re f",
    );
    let mut content = String::new();
    for i in 0..200 {
        let col = i % 20;
        let row = i / 20;
        let x = 20 + col * 28;
        let y = 24 + row * 74;
        content.push_str(&format!("q /T gs 1 0 0 1 {x} {y} cm /F0 Do Q\n"));
    }
    page_pdf(
        vec![form],
        "/XObject << /F0 1 0 R >> /ExtGState << /T << /ca 0.65 >> >>",
        &content,
    )
}

/// Shape 2: 200 small masked pictures (2x2 color + 4x4 SMask) under a fractional clip
/// that stays non-integral at both 1x and 3x.
fn synthetic_masked_images_fractional_clip_pdf() -> Vec<u8> {
    let mask: Vec<u8> = (0..16).map(|i| ((i * 71 + 127) & 255) as u8).collect();
    let img = stream(
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 \
         /ColorSpace [/Indexed /DeviceRGB 1 <ff33222255cc>] /SMask 2 0 R",
        &[0, 1, 1, 0],
    );
    let smask = stream(
        "/Type /XObject /Subtype /Image /Width 4 /Height 4 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray /Interpolate true",
        &mask,
    );
    let mut content = String::from("q 10.3 10.3 590.4 770.4 re W n\n");
    for i in 0..200 {
        let col = i % 20;
        let row = i / 20;
        let x = 20.2 + f64::from(col) * 28.0;
        let y = 24.3 + f64::from(row) * 74.0;
        content.push_str(&format!("q 14 0 0 10 {x:.1} {y:.1} cm /Im Do Q\n"));
    }
    content.push_str("Q\n");
    page_pdf(vec![img, smask], "/XObject << /Im 1 0 R >>", &content)
}

/// Shape 3: 32 small objects, each with a distinct graphics-state soft mask.
fn synthetic_soft_mask_objects_pdf() -> Vec<u8> {
    let mut objects = Vec::new();
    let mut ext_gstate = String::from("/ExtGState << ");
    let mut content = String::new();
    for i in 0..32 {
        let col = i % 8;
        let row = i / 8;
        let x = 28 + col * 70;
        let y = 40 + row * 180;
        let form_id = objects.len() + 1;
        objects.push(stream(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 {PAGE_W} {PAGE_H}] \
                 /Group << /S /Transparency /CS /DeviceRGB /I true /K false >>"
            ),
            format!("0.75 0.75 0.75 rg {x} {y} 16 12 re f").as_bytes(),
        ));
        ext_gstate.push_str(&format!(
            "/SM{i} << /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G {form_id} 0 R >> >> "
        ));
        content.push_str(&format!(
            "q /SM{i} gs 0.15 0.45 0.85 rg {x} {y} 16 12 re f Q\n"
        ));
    }
    ext_gstate.push_str(">>");
    page_pdf(objects, &ext_gstate, &content)
}

/// Shape 4: one 40-level deep transparent form nesting with 120 small rects inside.
fn synthetic_deep_form_nesting_pdf() -> Vec<u8> {
    const DEPTH: usize = 40;
    let mut objects = Vec::with_capacity(DEPTH);
    let mut xobjects = String::from("/XObject << ");
    for level in 0..DEPTH {
        let obj_id = level + 1;
        xobjects.push_str(&format!("/F{level} {obj_id} 0 R "));
        let is_leaf = level + 1 == DEPTH;
        if is_leaf {
            let mut body = String::new();
            for i in 0..120 {
                let col = i % 10;
                let row = i / 10;
                let x = 24 + col * 56;
                let y = 24 + row * 62;
                body.push_str(&format!("0.2 0.6 0.3 rg {x} {y} 10 8 re f\n"));
            }
            objects.push(stream(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 {PAGE_W} {PAGE_H}] \
                     /Group << /S /Transparency /I true /K false >>"
                ),
                body.as_bytes(),
            ));
        } else {
            let next = level + 1;
            objects.push(stream(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 {PAGE_W} {PAGE_H}] \
                     /Group << /S /Transparency /I true /K false >>"
                ),
                format!("q /T gs /F{next} Do Q").as_bytes(),
            ));
        }
    }
    xobjects.push_str(">>");
    page_pdf(
        objects,
        &format!("{xobjects} /ExtGState << /T << /ca 0.99 >> >>"),
        "q /T gs /F0 Do Q",
    )
}

fn render_at_scale(
    pdf: &[u8],
    scale: u32,
    bg: TileBackground,
) -> (
    Vec<u8>,
    vello_cpu::perf_counters::RenderCounters,
    crate::render::LayerDiagnostics,
) {
    let w = (PAGE_W as u32) * scale;
    let h = (PAGE_H as u32) * scale;
    let s = f64::from(scale);
    vello_cpu::perf_counters::reset_counters();
    let _ = crate::render::take_layer_diagnostics();
    let mut slice = SinglePageSlice::open(pdf.to_vec()).unwrap();
    let pixels = slice
        .render_tile(w, h, bg, [s, 0.0, 0.0, -s, 0.0, f64::from(h)])
        .and_then(crate::Rendered::complete)
        .unwrap();
    let counters = vello_cpu::perf_counters::take_counters();
    let diag = crate::render::take_layer_diagnostics();
    (pixels, counters, diag)
}

#[test]
fn k3a_synthetic_shapes_report_counters_and_fallback_reasons() {
    // 1. Transparent forms: many small forms push 200 transparency groups.
    let forms_pdf = synthetic_transparent_forms_pdf();
    let (pixels, c_forms, d_forms) = render_at_scale(&forms_pdf, 1, TileBackground::OpaqueWhite);
    assert_eq!(pixels.len(), (PAGE_W as usize) * (PAGE_H as usize) * 4);
    assert_eq!(d_forms.transparency_groups, 200);
    assert!(c_forms.pixels_painted > 0);
    assert!(c_forms.pixels_composed > 0);
    assert!(c_forms.pixels_cleared > 0);

    // 2. Masked images under a fractional clip: all 200 images hit the
    // fractional-clip path.
    let masked_pdf = synthetic_masked_images_fractional_clip_pdf();
    let (_, c_masked, d_masked) = render_at_scale(&masked_pdf, 1, TileBackground::OpaqueWhite);
    assert_eq!(
        d_masked.unbounded_alpha_fractional_clip + d_masked.bounded_alpha_work_limit,
        200
    );
    assert!(c_masked.pixels_painted > 0);
    assert!(c_masked.pixels_composed > 0);
    assert!(c_masked.pixels_cleared > 0);

    // 3. Graphics-state soft masks: 32 distinct soft masks render 32 full-target masks.
    let smask_pdf = synthetic_soft_mask_objects_pdf();
    let (_, c_smask, d_smask) = render_at_scale(&smask_pdf, 1, TileBackground::OpaqueWhite);
    assert_eq!(d_smask.soft_mask_renders, 32);
    assert_eq!(
        d_smask.soft_mask_pixels,
        32 * (PAGE_W as u64) * (PAGE_H as u64)
    );
    assert!(c_smask.pixels_painted > 0);

    // 4. Deep form nesting: 40 nested transparency groups + 120 small rects inside.
    let deep_pdf = synthetic_deep_form_nesting_pdf();
    let (_, c_deep, d_deep) = render_at_scale(&deep_pdf, 1, TileBackground::OpaqueWhite);
    assert_eq!(d_deep.transparency_groups, 40);
    assert!(c_deep.pixels_painted > 0);
    assert!(c_deep.pixels_composed > 0);
    assert!(c_deep.pixels_cleared > 0);
}

struct LegacyLayerSpansGuard(bool);

impl Drop for LegacyLayerSpansGuard {
    fn drop(&mut self) {
        vello_cpu::perf_counters::set_legacy_layer_spans(self.0);
    }
}

fn render_with_legacy_layer_spans(
    pdf: &[u8],
    scale: u32,
    bg: TileBackground,
    legacy: bool,
) -> (
    Vec<u8>,
    vello_cpu::perf_counters::RenderCounters,
    crate::render::LayerDiagnostics,
) {
    let _guard = LegacyLayerSpansGuard(vello_cpu::perf_counters::set_legacy_layer_spans(legacy));
    render_at_scale(pdf, scale, bg)
}

fn nested_mixed_layers_pdf() -> Vec<u8> {
    let mask: Vec<u8> = (0..16).map(|i| ((i * 53 + 91) & 255) as u8).collect();
    let img = stream(
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 \
         /ColorSpace [/Indexed /DeviceRGB 1 <ee44111166dd>] /SMask 2 0 R",
        &[0, 1, 1, 0],
    );
    let smask = stream(
        "/Type /XObject /Subtype /Image /Width 4 /Height 4 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray /Interpolate true",
        &mask,
    );
    // Child form with non-normal blend mode + mismatched-alpha destructive image + diagonal clip.
    let child_form = stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
         /Group << /S /Transparency /I true /K false >> \
         /Resources << /XObject << /Im 1 0 R >> >>",
        b"q 40 40 24 18 re f Q \
          q 120 40 m 160 40 l 140 80 l h W n 0.2 0.7 0.4 rg 115 35 50 50 re f Q \
          q 20 0 0 16 260.4 42.3 cm /Im Do Q",
    );
    // Parent transparency group that draws nothing directly, only invokes child_form.
    let parent_form = stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
         /Group << /S /Transparency /I true /K false >> \
         /Resources << /XObject << /Child 3 0 R >> /ExtGState << /Mul << /BM /Multiply /ca 0.8 >> >> >>",
        b"q /Mul gs /Child Do Q",
    );
    page_pdf(
        vec![img, smask, child_form, parent_form],
        "/XObject << /Parent 4 0 R >> /ExtGState << /Half << /ca 0.7 >> >>",
        "0.95 0.9 0.8 rg 0 0 612 792 re f q /Half gs /Parent Do Q",
    )
}

fn multi_scene_sparse_pdf() -> Vec<u8> {
    // Enough large stroked polygons in the upper band to exceed PAINT_BYTES (64 KiB in tests)
    // and trigger intermediate `paint_scene()` flushes, followed by one tiny rect near the bottom.
    let mut content = String::from("0.2 0.3 0.8 RG 2 w\n");
    for i in 0..80 {
        let y = 20.0 + f64::from(i % 20) * 3.0;
        content.push_str(&format!(
            "20 {y:.1} m 590 {:.1} l 300 {:.1} l S\n",
            y + 20.0,
            y + 40.0
        ));
    }
    content.push_str("0.9 0.1 0.1 rg 40 720 16 12 re f\n");
    page_pdf(Vec::new(), "", &content)
}

#[test]
fn k3b_row_spans_and_srcover_skip_preserve_every_byte() {
    let forms_pdf = synthetic_transparent_forms_pdf();
    let deep_pdf = synthetic_deep_form_nesting_pdf();
    let mixed_pdf = nested_mixed_layers_pdf();
    let multi_pdf = multi_scene_sparse_pdf();

    for (name, pdf, expect_less_compose) in [
        ("transparent_forms", &forms_pdf, true),
        ("deep_form_nesting", &deep_pdf, true),
        ("nested_mixed_layers", &mixed_pdf, true),
        ("multi_scene_sparse", &multi_pdf, false),
    ] {
        for scale in [1, 2] {
            for bg in [TileBackground::OpaqueWhite, TileBackground::Transparent] {
                let (new_px, new_c, _) = render_with_legacy_layer_spans(pdf, scale, bg, false);
                let (old_px, old_c, _) = render_with_legacy_layer_spans(pdf, scale, bg, true);
                assert_eq!(new_px, old_px, "{name} scale={scale} bg={bg:?}");
                if expect_less_compose {
                    assert!(
                        new_c.pixels_composed < old_c.pixels_composed,
                        "{name} scale={scale} composed {} !< {}",
                        new_c.pixels_composed,
                        old_c.pixels_composed
                    );
                    assert!(
                        new_c.pixels_cleared < old_c.pixels_cleared,
                        "{name} scale={scale} cleared {} !< {}",
                        new_c.pixels_cleared,
                        old_c.pixels_cleared
                    );
                }
                if name == "multi_scene_sparse" {
                    assert!(
                        new_c.srcover_empty_rows_skipped > 0,
                        "expected skipped empty SrcOver rows at scale={scale}"
                    );
                    assert_eq!(new_c.srcover_empty_rows_unpacked, 0);
                    assert!(
                        old_c.srcover_empty_rows_unpacked > 0,
                        "expected legacy unpacked empty SrcOver rows at scale={scale}"
                    );
                }
            }
        }
    }
}

struct UnboundedAlphaGuard(bool);

impl Drop for UnboundedAlphaGuard {
    fn drop(&mut self) {
        crate::render::force_unbounded_alpha(self.0);
    }
}

fn render_with_unbounded_alpha(
    pdf: &[u8],
    scale: u32,
    bg: TileBackground,
    force_unbounded: bool,
) -> (
    Vec<u8>,
    vello_cpu::perf_counters::RenderCounters,
    crate::render::LayerDiagnostics,
) {
    let _guard = UnboundedAlphaGuard(crate::render::force_unbounded_alpha(force_unbounded));
    render_at_scale(pdf, scale, bg)
}

fn fractional_and_diagonal_clip_masked_pdf() -> Vec<u8> {
    let mask: Vec<u8> = (0..16).map(|i| ((i * 89 + 43) & 255) as u8).collect();
    let img = stream(
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 \
         /ColorSpace [/Indexed /DeviceRGB 1 <cc224411aa88>] /SMask 2 0 R",
        &[0, 1, 1, 0],
    );
    let smask = stream(
        "/Type /XObject /Subtype /Image /Width 4 /Height 4 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray /Interpolate true",
        &mask,
    );
    // Draws straddling a fractional rect clip edge and a diagonal triangle clip edge,
    // including rotated, mirrored, and partly off-page images.
    let content = "\
        0.92 0.94 0.96 rg 0 0 612 792 re f \
        q 19.5 19.5 190 190 re W n \
          q 14 0 0 10 14.3 15.2 cm /Im Do Q \
          q -14 0 0 10 214.3 18.2 cm /Im Do Q \
          q 12.124356 7 -4 6.928203 100.3 100.2 cm /Im Do Q \
        Q \
        q 260.3 40.7 m 420.4 55.1 l 320.7 210.9 l h W n \
          q 20 0 0 16 280.4 48.3 cm /Im Do Q \
          q 20 0 0 16 340.2 120.6 cm /Im Do Q \
        Q";
    page_pdf(vec![img, smask], "/XObject << /Im 1 0 R >>", content)
}

#[test]
fn k3c_work_bounds_under_fractional_and_nonrect_clips_preserve_every_byte() {
    let fractional_pdf = synthetic_masked_images_fractional_clip_pdf();
    let edge_pdf = fractional_and_diagonal_clip_masked_pdf();

    for (name, pdf, expect_200) in [
        ("masked_images_fractional_clip", &fractional_pdf, true),
        ("fractional_and_diagonal_edge", &edge_pdf, false),
    ] {
        for scale in [1, 2] {
            for bg in [TileBackground::OpaqueWhite, TileBackground::Transparent] {
                let (new_px, new_c, new_d) = render_with_unbounded_alpha(pdf, scale, bg, false);
                let (old_px, old_c, _) = render_with_unbounded_alpha(pdf, scale, bg, true);
                assert_eq!(new_px, old_px, "{name} scale={scale} bg={bg:?}");
                assert!(
                    new_c.pixels_composed < old_c.pixels_composed / 4,
                    "{name} scale={scale} composed {} !< {}/4",
                    new_c.pixels_composed,
                    old_c.pixels_composed
                );
                assert!(
                    new_c.pixels_cleared < old_c.pixels_cleared / 4,
                    "{name} scale={scale} cleared {} !< {}/4",
                    new_c.pixels_cleared,
                    old_c.pixels_cleared
                );
                if expect_200 {
                    assert_eq!(new_d.bounded_alpha_work_limit, 200);
                    assert_eq!(new_d.unbounded_alpha_fractional_clip, 0);
                }
            }
        }
    }

    // Disabling work bounds restores the old fractional-clip fallback.
    struct WorkBoundsGuard(bool);
    impl Drop for WorkBoundsGuard {
        fn drop(&mut self) {
            crate::render::force_disable_work_bounds_alpha(self.0);
        }
    }
    let _wb = WorkBoundsGuard(crate::render::force_disable_work_bounds_alpha(true));
    let (_, _, d_no_wb) = render_at_scale(&fractional_pdf, 1, TileBackground::OpaqueWhite);
    assert_eq!(d_no_wb.bounded_alpha_work_limit, 0);
    assert_eq!(d_no_wb.unbounded_alpha_fractional_clip, 200);
}

#[test]
fn k3d_per_level_integral_clip_avoids_stack_walks_and_preserves_bytes() {
    // 1. Deep 40-level form nesting must do zero per-draw clip-stack walks.
    let deep_pdf = synthetic_deep_form_nesting_pdf();
    for scale in [1, 2] {
        for bg in [TileBackground::OpaqueWhite, TileBackground::Transparent] {
            let (new_px, _, diag) = render_at_scale(&deep_pdf, scale, bg);
            let (old_px, _, _) = render_with_legacy_layer_spans(&deep_pdf, scale, bg, true);
            assert_eq!(new_px, old_px, "deep_form_nesting scale={scale} bg={bg:?}");
            assert_eq!(diag.known_integral_clip_walks, 0);
        }
    }

    // 2. Push integral -> push fractional (non-integral at 1x, integral at 2x) -> pop back
    // to integral: the image drawn inside the fractional clip uses work bounds at 1x and
    // integral clip at 2x, while the image drawn after popping restores the integral clip.
    let mask: Vec<u8> = (0..16).map(|i| ((i * 61 + 37) & 255) as u8).collect();
    let img = stream(
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 \
         /ColorSpace [/Indexed /DeviceRGB 1 <ff55000088ff>] /SMask 2 0 R",
        &[0, 1, 1, 0],
    );
    let smask = stream(
        "/Type /XObject /Subtype /Image /Width 4 /Height 4 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray /Interpolate true",
        &mask,
    );
    let content = "\
        q 10 10 300 300 re W n \
          q 19.5 19.5 180 180 re W n \
            q 14 0 0 10 30 30 cm /Im Do Q \
          Q \
          q 14 0 0 10 60 60 cm /Im Do Q \
        Q";
    let pdf = page_pdf(vec![img, smask], "/XObject << /Im 1 0 R >>", content);
    for scale in [1, 2] {
        for bg in [TileBackground::OpaqueWhite, TileBackground::Transparent] {
            let (new_px, _, diag) = render_with_unbounded_alpha(&pdf, scale, bg, false);
            let (old_px, _, _) = render_with_unbounded_alpha(&pdf, scale, bg, true);
            assert_eq!(new_px, old_px, "clip_restore scale={scale} bg={bg:?}");
            assert_eq!(diag.known_integral_clip_walks, 0);
            if scale == 1 {
                assert_eq!(diag.bounded_alpha_work_limit, 1);
                assert_eq!(diag.bounded_alpha_integral_clip, 1);
            } else {
                assert_eq!(diag.bounded_alpha_work_limit, 0);
                assert_eq!(diag.bounded_alpha_integral_clip, 2);
            }
        }
    }
}
