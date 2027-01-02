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

#[test]
fn k3_direct_renderer_layer_spans_and_empty_work_bounds() {
    use kurbo::{Affine, Rect};
    use vello_cpu::color::AlphaColor;
    use vello_cpu::peniko::{BlendMode, Compose, Mix};
    use vello_cpu::{Pixmap, RasterizerSettings, RenderContext, Resources, TargetInit};

    const W: u16 = 37;
    const H: u16 = 19;
    const ALL_COMPOSE: [Compose; 14] = [
        Compose::Clear,
        Compose::Copy,
        Compose::Dest,
        Compose::SrcOver,
        Compose::DestOver,
        Compose::SrcIn,
        Compose::DestIn,
        Compose::SrcOut,
        Compose::DestOut,
        Compose::SrcAtop,
        Compose::DestAtop,
        Compose::Xor,
        Compose::Plus,
        Compose::PlusLighter,
    ];

    fn make_checker_pixmap(w: u16, h: u16) -> Pixmap {
        let mut ctx = RenderContext::new(w, h);
        ctx.set_paint(AlphaColor::from_rgba8(35, 90, 150, 210));
        ctx.fill_rect(&Rect::new(0.0, 0.0, f64::from(w), f64::from(h)));
        ctx.set_paint(AlphaColor::from_rgba8(180, 60, 40, 255));
        ctx.fill_rect(&Rect::new(4.0, 2.0, 20.0, 14.0));
        ctx.flush();
        let mut pixmap = Pixmap::new(w, h);
        ctx.render(&mut pixmap, &mut Resources::new());
        pixmap
    }

    fn record_scene(ctx: &mut RenderContext, compose: Compose, variant: u8) {
        let (c0, c1, c2, c3) = if variant == 0 {
            (
                AlphaColor::from_rgba8(220, 60, 40, 200),
                AlphaColor::from_rgba8(40, 180, 80, 190),
                AlphaColor::from_rgba8(50, 90, 230, 180),
                AlphaColor::from_rgba8(210, 170, 30, 220),
            )
        } else {
            (
                AlphaColor::from_rgba8(30, 190, 210, 210),
                AlphaColor::from_rgba8(170, 50, 210, 175),
                AlphaColor::from_rgba8(120, 210, 50, 205),
                AlphaColor::from_rgba8(240, 110, 160, 185),
            )
        };

        // Base backdrop inside the scene (in variant 1, leave row 1 y=4..8 empty
        // so empty-row SrcOver skip is also exercised on the reused context).
        ctx.set_paint(c0);
        if variant == 0 {
            ctx.fill_rect(&Rect::new(0.0, 0.0, f64::from(W), f64::from(H)));
        } else {
            ctx.fill_rect(&Rect::new(0.0, 0.0, f64::from(W), 4.0));
            ctx.fill_rect(&Rect::new(0.0, 8.0, f64::from(W), f64::from(H)));
        }

        // Alternating narrow layers on opposite ends of consecutive 4-pixel rows,
        // including partial last column (x=36) and partial last row (y=16..19).
        let bands: [(f64, f64, f64, f64, AlphaColor<vello_cpu::color::Srgb>); 5] = if variant == 0 {
            [
                (1.0, 0.0, 5.0, 4.0, c1),
                (31.0, 4.0, 37.0, 8.0, c2),
                (2.0, 8.0, 6.0, 12.0, c3),
                (29.0, 12.0, 36.0, 16.0, c1),
                (3.0, 16.0, 11.0, 19.0, c2),
            ]
        } else {
            [
                (30.0, 0.0, 37.0, 4.0, c2),
                (0.0, 0.0, 0.0, 0.0, c1),
                (28.0, 8.0, 37.0, 12.0, c3),
                (1.0, 12.0, 7.0, 16.0, c1),
                (31.0, 16.0, 37.0, 19.0, c2),
            ]
        };

        for (x0, y0, x1, y1, color) in bands {
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            ctx.push_layer(
                None,
                Some(BlendMode::new(Mix::Normal, compose)),
                Some(0.8),
                None,
                None,
            );
            ctx.set_paint(color);
            ctx.fill_rect(&Rect::new(x0, y0, x1, y1));
            ctx.pop_layer();
        }

        if variant == 0 {
            // Non-destructive parent containing an empty destructive nested child.
            ctx.push_layer(None, None, Some(0.75), None, None);
            ctx.set_paint(c3);
            ctx.fill_rect(&Rect::new(10.0, 2.0, 18.0, 17.0));
            ctx.push_layer(
                None,
                Some(BlendMode::new(Mix::Normal, Compose::DestIn)),
                None,
                None,
                None,
            );
            ctx.pop_layer();
            ctx.pop_layer();

            // Work-bounded nested child alongside a valid partial-edge work bound.
            ctx.push_layer(None, None, Some(0.9), None, None);
            ctx.set_paint(c1);
            ctx.fill_rect(&Rect::new(20.0, 1.0, 37.0, 19.0));
            ctx.push_layer_with_work_bounds(
                Rect::new(22.0, 3.0, 37.0, 19.0),
                Some(BlendMode::new(Mix::Normal, compose)),
                Some(0.85),
                None,
            );
            ctx.set_paint(c2);
            ctx.fill_rect(&Rect::new(24.0, 5.0, 35.0, 18.0));
            ctx.pop_layer();
            ctx.pop_layer();
        } else {
            // Work-bounded nested child on rows 2..4 only, keeping row 1 empty.
            ctx.push_layer(None, None, Some(0.9), None, None);
            ctx.set_paint(c1);
            ctx.fill_rect(&Rect::new(8.0, 9.0, 25.0, 19.0));
            ctx.push_layer_with_work_bounds(
                Rect::new(10.0, 10.0, 23.0, 19.0),
                Some(BlendMode::new(Mix::Normal, compose)),
                Some(0.85),
                None,
            );
            ctx.set_paint(c2);
            ctx.fill_rect(&Rect::new(12.0, 11.0, 22.0, 18.0));
            ctx.pop_layer();
            ctx.pop_layer();
        }
    }

    fn run_pass(
        compose: Compose,
        target_init: TargetInit,
        prefilled: bool,
        offset: (i32, i32),
        legacy: bool,
    ) -> (Vec<u8>, Vec<u8>) {
        let _guard =
            LegacyLayerSpansGuard(vello_cpu::perf_counters::set_legacy_layer_spans(legacy));
        let mut ctx = RenderContext::new(W, H);
        let mut resources = Resources::new();
        let settings = RasterizerSettings {
            target_init,
            offset,
            ..Default::default()
        };

        // Scene 1
        record_scene(&mut ctx, compose, 0);
        ctx.flush();
        let mut pix1 = if prefilled {
            make_checker_pixmap(W, H)
        } else {
            Pixmap::new(W, H)
        };
        ctx.render_with(&mut pix1, &mut resources, settings);

        // Reuse the exact same context for Scene 2 with different colors/spans.
        ctx.reset();
        record_scene(&mut ctx, compose, 1);
        ctx.flush();
        let mut pix2 = if prefilled {
            make_checker_pixmap(W, H)
        } else {
            Pixmap::new(W, H)
        };
        ctx.render_with(&mut pix2, &mut resources, settings);

        (
            pix1.data_as_u8_slice().to_vec(),
            pix2.data_as_u8_slice().to_vec(),
        )
    }

    let targets = [
        (
            "transparent_clear",
            TargetInit::Clear(AlphaColor::TRANSPARENT),
            false,
        ),
        (
            "opaque_clear",
            TargetInit::Clear(AlphaColor::from_rgba8(240, 235, 220, 255)),
            false,
        ),
        ("prefilled_srcover", TargetInit::SrcOver, true),
        ("transparent_srcover", TargetInit::SrcOver, false),
    ];

    for compose in ALL_COMPOSE {
        for &(target_name, target_init, prefilled) in &targets {
            for offset in [(0, 0), (3, 2), (-5, -3)] {
                let (new1, new2) = run_pass(compose, target_init, prefilled, offset, false);
                let (old1, old2) = run_pass(compose, target_init, prefilled, offset, true);
                assert_eq!(
                    new1, old1,
                    "scene1 compose={compose:?} target={target_name} offset={offset:?}"
                );
                assert_eq!(
                    new2, old2,
                    "scene2 compose={compose:?} target={target_name} offset={offset:?}"
                );
            }
        }
    }

    // Empty fractional, inverted, non-finite, and off-target work bounds must never
    // acquire a destructive area or erase any pixel of a pre-painted parent.
    let blue = AlphaColor::from_rgba8(20, 70, 210, 255);
    let mut base_ctx = RenderContext::new(W, H);
    base_ctx.set_paint(blue);
    base_ctx.fill_rect(&Rect::new(0.0, 0.0, f64::from(W), f64::from(H)));
    base_ctx.flush();
    let mut expected = Pixmap::new(W, H);
    base_ctx.render(&mut expected, &mut Resources::new());

    let empty_or_invalid_bounds = [
        Rect::new(5.25, 0.0, 5.25, 8.0),
        Rect::new(5.75, 0.0, 5.25, 8.0),
        Rect::new(2.0, 6.5, 10.0, 6.5),
        Rect::new(2.0, 6.75, 10.0, 6.25),
        Rect::new(f64::NAN, 0.0, 10.0, 8.0),
        Rect::new(0.0, f64::INFINITY, 10.0, 8.0),
        Rect::new(-1e308, 0.0, 1e308, 8.0),
        Rect::new(-10.0, 0.0, -0.25, 8.0),
        Rect::new(f64::from(W) + 0.25, 0.0, f64::from(W) + 5.0, 8.0),
    ];

    for bad_rect in empty_or_invalid_bounds {
        for compose in [
            Compose::Clear,
            Compose::DestIn,
            Compose::SrcIn,
            Compose::Copy,
        ] {
            let mut ctx = RenderContext::new(W, H);
            ctx.set_transform(Affine::IDENTITY);
            ctx.set_paint(blue);
            ctx.fill_rect(&Rect::new(0.0, 0.0, f64::from(W), f64::from(H)));
            ctx.push_layer_with_work_bounds(
                bad_rect,
                Some(BlendMode::new(Mix::Normal, compose)),
                None,
                None,
            );
            ctx.set_paint(AlphaColor::from_rgba8(255, 0, 0, 255));
            ctx.fill_rect(&Rect::new(0.0, 0.0, f64::from(W), f64::from(H)));
            ctx.pop_layer();
            ctx.flush();

            let mut actual = Pixmap::new(W, H);
            ctx.render(&mut actual, &mut Resources::new());
            assert_eq!(
                actual.data_as_u8_slice(),
                expected.data_as_u8_slice(),
                "bad_rect={bad_rect:?} compose={compose:?} must not alter parent"
            );
        }
    }
}

#[test]
fn k3c_rotated_masked_picture_across_two_tile_edges_and_degenerate_transforms() {
    let mask: Vec<u8> = (0..16).map(|i| ((i * 53 + 29) & 255) as u8).collect();
    let img = stream(
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 \
         /ColorSpace [/Indexed /DeviceRGB 1 <ee44221199dd>] /SMask 2 0 R",
        &[0, 1, 1, 0],
    );
    let smask = stream(
        "/Type /XObject /Subtype /Image /Width 4 /Height 4 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray /Interpolate true",
        &mask,
    );

    // Nonzero CropBox [20 30 220 230] (200x200 pt) inside MediaBox [0 0 300 300].
    // Rotated masked picture centered across the vertical (x=100) and horizontal (y=100)
    // tile seams under a fractional clip, plus singular/zero-area transforms and large
    // negative translations.
    let content = "\
        0.95 0.94 0.91 rg 20 30 200 200 re f \
        q 25.3 35.7 188.4 188.4 re W n \
          q 52 30 -24 42 104 106 cm /Im Do Q \
          q 0 0 0 20 60 60 cm /Im Do Q \
          q 20 0 0 0 60 60 cm /Im Do Q \
          q 14 0 0 10 -10000 -10000 cm /Im Do Q \
          q 14 0 0 10 -1000000000 -1000000000 cm /Im Do Q \
        Q";
    let objects = vec![
        img,
        smask,
        stream("", content.as_bytes()),
        b"<< /Type /Page /Parent 5 0 R /MediaBox [0 0 300 300] /CropBox [20 30 220 230] \
           /Resources << /XObject << /Im 1 0 R >> >> /Contents 3 0 R >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Catalog /Pages 5 0 R >>".to_vec(),
    ];
    let pdf = build_pdf(&objects);

    let full_w: u32 = 200;
    let full_h: u32 = 200;
    let tile_w: u32 = 100;
    let tile_h: u32 = 100;
    // Map CropBox [20, 220] x [30, 230] -> [0, 200] x [0, 200] with y flipped.
    let full_matrix = [1.0, 0.0, 0.0, -1.0, -20.0, 230.0];

    for bg in [TileBackground::OpaqueWhite, TileBackground::Transparent] {
        let mut slice = SinglePageSlice::open(pdf.clone()).expect("open rotated crop pdf");
        let full = slice
            .render_tile(full_w, full_h, bg, full_matrix)
            .and_then(super::Rendered::complete)
            .expect("render full crop");

        // Compare bounded vs unbounded on the full render.
        let _ub = UnboundedAlphaGuard(crate::render::force_unbounded_alpha(true));
        let mut ub_slice = SinglePageSlice::open(pdf.clone()).expect("open rotated crop pdf");
        let full_ub = ub_slice
            .render_tile(full_w, full_h, bg, full_matrix)
            .and_then(super::Rendered::complete)
            .expect("render full crop unbounded");
        drop(_ub);
        assert_eq!(full, full_ub, "full render bounded vs unbounded bg={bg:?}");

        // Render four 100x100 tiles covering the 2x2 grid (the rotated masked picture crosses
        // both the x=100 and y=100 tile seams) and stitch them into a 200x200 image.
        let mut stitched = vec![0u8; (full_w * full_h * 4) as usize];
        for ty in 0..2u32 {
            for tx in 0..2u32 {
                let ox = tx * tile_w;
                let oy = ty * tile_h;
                let tile_matrix = [
                    full_matrix[0],
                    full_matrix[1],
                    full_matrix[2],
                    full_matrix[3],
                    full_matrix[4] - f64::from(ox),
                    full_matrix[5] - f64::from(oy),
                ];
                let tile = slice
                    .render_tile(tile_w, tile_h, bg, tile_matrix)
                    .and_then(super::Rendered::complete)
                    .expect("render quadrant tile");
                for row in 0..tile_h {
                    let dst_off = (((oy + row) * full_w + ox) * 4) as usize;
                    let src_off = (row * tile_w * 4) as usize;
                    let row_bytes = (tile_w * 4) as usize;
                    stitched[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&tile[src_off..src_off + row_bytes]);
                }
            }
        }
        assert_eq!(
            stitched, full,
            "stitched 2x2 tiles across seams must match single larger render bg={bg:?}"
        );
    }
}

#[test]
fn pattern_painted_stencil_uses_work_bounds_and_matches_mask_path() {
    // 4x4 1-bit stencil checkerboard (0xA0 / 0x50 = 1010 / 0101 per byte-aligned row).
    let stencil = stream(
        "/Type /XObject /Subtype /Image /ImageMask true /Width 4 /Height 4 /BitsPerComponent 1",
        &[0xA0, 0x50, 0xA0, 0x50],
    );
    // Colored tiling pattern (2-tone stripes) used as fill paint for the stencils.
    let pattern = stream(
        "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
         /BBox [0 0 8 8] /XStep 8 /YStep 8 /Resources << >>",
        b"0.85 0.25 0.15 rg 0 0 4 8 re f 0.15 0.45 0.85 rg 4 0 4 8 re f",
    );
    let mut content = String::from(
        "0.95 0.94 0.90 rg 0 0 612 792 re f \n\
         /Pattern cs /P0 scn\n\
         q 10.3 10.3 590.4 770.4 re W n\n",
    );
    for i in 0..80 {
        let col = i % 10;
        let row = i / 10;
        let x = 24 + col * 52;
        let y = 32 + row * 84;
        content.push_str(&format!("q 16 0 0 16 {x} {y} cm /Mask Do Q\n"));
    }
    content.push_str("Q\n");
    let pdf = page_pdf(
        vec![stencil, pattern],
        "/XObject << /Mask 1 0 R >> /Pattern << /P0 2 0 R >>",
        &content,
    );

    let full_tile_area = 80 * (PAGE_W as u64) * (PAGE_H as u64);
    for bg in [TileBackground::OpaqueWhite, TileBackground::Transparent] {
        let (new_px, new_c, _) = render_with_unbounded_alpha(&pdf, 1, bg, false);
        let (old_px, old_c, _) = render_with_unbounded_alpha(&pdf, 1, bg, true);
        assert_eq!(new_px, old_px, "pattern stencil parity bg={bg:?}");
        // Work-bounded path uses two tight layers (outer + DestIn) and skips
        // the full-tile child render + Mask::new_luminance pass of the fallback.
        assert!(
            new_c.push_bufs > old_c.push_bufs,
            "expected work-bounded 2-layer DestIn path ({} <= {}) bg={bg:?}",
            new_c.push_bufs,
            old_c.push_bufs
        );
        assert!(
            new_c.pixels_composed < full_tile_area / 100,
            "composed {} >= {}/100 bg={bg:?}",
            new_c.pixels_composed,
            full_tile_area
        );
        assert!(
            new_c.pixels_cleared < full_tile_area / 100,
            "cleared {} >= {}/100 bg={bg:?}",
            new_c.pixels_cleared,
            full_tile_area
        );
    }
}
