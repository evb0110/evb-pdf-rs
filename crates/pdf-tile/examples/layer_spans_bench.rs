//! Benchmark and counter harness for the four K3 synthetic page shapes
//! at fit size (1x: 612x792) and 300% (3x: 1836x2376).

use std::time::Instant;

use evb_pdf_tile::{Rendered, SinglePageSlice, TileBackground};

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

fn transparent_forms_pdf() -> Vec<u8> {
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

fn masked_images_fractional_clip_pdf() -> Vec<u8> {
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

fn soft_mask_objects_pdf() -> Vec<u8> {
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

fn deep_form_nesting_pdf() -> Vec<u8> {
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

fn measure_shape(name: &str, pdf: &[u8], scale: u32, runs: usize) -> (f64, u64, u64, u64) {
    let w = (PAGE_W as u32) * scale;
    let h = (PAGE_H as u32) * scale;
    let s = f64::from(scale);
    let matrix = [s, 0.0, 0.0, -s, 0.0, f64::from(h)];

    // Cold single pass to capture exact rasterization work counters.
    vello_cpu::perf_counters::reset_counters();
    let mut slice = SinglePageSlice::open(pdf.to_vec()).expect("open synthetic pdf");
    let _ = slice
        .render_tile(w, h, TileBackground::OpaqueWhite, matrix)
        .and_then(Rendered::complete)
        .expect("render synthetic pdf");
    let counters = vello_cpu::perf_counters::take_counters();

    // Timed cold-slice median over `runs` passes.
    let mut times_ms = Vec::with_capacity(runs);
    for _ in 0..runs {
        let mut slice = SinglePageSlice::open(pdf.to_vec()).expect("open synthetic pdf");
        let t0 = Instant::now();
        let _ = slice
            .render_tile(w, h, TileBackground::OpaqueWhite, matrix)
            .and_then(Rendered::complete)
            .expect("render synthetic pdf");
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let median_ms = times_ms[times_ms.len() / 2];

    let ratio = if counters.pixels_painted > 0 {
        (counters.pixels_composed + counters.pixels_cleared) as f64 / counters.pixels_painted as f64
    } else {
        0.0
    };
    println!(
        "{name:<30} | {scale}x ({w}x{h}) | {median_ms:8.2} ms | painted={:>10} | composed={:>12} | cleared={:>12} | (comp+clr)/paint={ratio:6.1}x",
        counters.pixels_painted, counters.pixels_composed, counters.pixels_cleared
    );
    (
        median_ms,
        counters.pixels_painted,
        counters.pixels_composed,
        counters.pixels_cleared,
    )
}

fn main() {
    let shapes: [(&str, Vec<u8>); 4] = [
        ("transparent_forms", transparent_forms_pdf()),
        (
            "masked_images_fractional_clip",
            masked_images_fractional_clip_pdf(),
        ),
        ("soft_mask_objects", soft_mask_objects_pdf()),
        ("deep_form_nesting", deep_form_nesting_pdf()),
    ];

    println!("shape                          | scale          |    median   | painted    | composed     | cleared      | overhead");
    println!("-------------------------------+----------------+-------------+------------+--------------+--------------+---------");
    let mut worst_1x = ("", 0.0_f64);
    let mut worst_3x = ("", 0.0_f64);
    for (name, pdf) in &shapes {
        let (ms_1x, _, _, _) = measure_shape(name, pdf, 1, 5);
        if ms_1x > worst_1x.1 {
            worst_1x = (name, ms_1x);
        }
        let (ms_3x, _, _, _) = measure_shape(name, pdf, 3, 3);
        if ms_3x > worst_3x.1 {
            worst_3x = (name, ms_3x);
        }
    }
    println!(
        "WORST: fit(1x)={} ({:.2} ms), 300%(3x)={} ({:.2} ms)",
        worst_1x.0, worst_1x.1, worst_3x.0, worst_3x.1
    );
}
