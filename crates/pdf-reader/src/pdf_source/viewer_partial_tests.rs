use super::read_viewer_page_slice;
use lopdf::{Document, Object};
use std::fmt::Write as _;

/// One page whose dictionary ends with `page`, then `rest` from object 4 on.
fn pdf(page: &str, rest: &[&str]) -> Vec<u8> {
    let page = format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] {page} >>");
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        &page,
    ];
    objects.extend(rest);
    let mut out = String::from("%PDF-1.7\n");
    let mut table = String::from("0000000000 65535 f \n");
    for (index, object) in objects.iter().enumerate() {
        writeln!(table, "{:010} 00000 n ", out.len()).unwrap();
        writeln!(out, "{} 0 obj\n{object}\nendobj", index + 1).unwrap();
    }
    let (size, start) = (objects.len() + 1, out.len());
    write!(
        out,
        "xref\n0 {size}\n{table}trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
    )
    .unwrap();
    out.into_bytes()
}

fn slice(bytes: &[u8]) -> crate::types::Result<Document> {
    let slice = read_viewer_page_slice(bytes, bytes.len() as u64, 1, 1 << 20)?;
    Ok(Document::load_mem(&slice)?)
}

/// The page's instructions, and whether the slice says that something is lost.
fn shown(document: &Document) -> (Vec<u8>, bool) {
    let id = document.page_iter().next().unwrap();
    let page = document.get_dictionary(id).unwrap();
    (
        document.get_page_content(id),
        page.get(b"EVBPartial").is_ok(),
    )
}

const DRAW: &str = "<< /Length 5 >>\nstream\n0 0 m\nendstream";
const FORM: &str = "<< /Type /XObject /Subtype /Form /BBox [0 0 9 9] /Resources 6 0 R /Length 5 >>\nstream\n9 9 l\nendstream";

#[test]
fn a_page_opens_without_the_parts_that_cannot_be_read() {
    let form = "/Contents 4 0 R /Resources << /XObject << /X 5 0 R >> >>";
    for (name, page, rest, content, partial) in [
        ("whole", form, vec![DRAW, FORM, "<< >>"], true, false),
        ("no contents", "", vec![], false, false),
        (
            "null contents",
            "/Contents 4 0 R",
            vec!["null"],
            false,
            false,
        ),
        (
            "a malformed font",
            "/Contents 4 0 R /Resources << /Font << /F 5 0 R >> >>",
            vec![DRAW, "<< /Type /Font /BaseFont ) >>"],
            true,
            true,
        ),
        (
            "contents in place of resources",
            "/Contents 4 0 R /Resources 4 0 R",
            vec![DRAW],
            true,
            true,
        ),
        (
            "direct resources of the wrong kind",
            "/Contents 4 0 R /Resources [1]",
            vec![DRAW],
            true,
            true,
        ),
        (
            "form resources of the wrong kind",
            form,
            vec![DRAW, FORM, "[/Pattern]"],
            true,
            true,
        ),
        (
            "contents with a number and a dictionary in it",
            "/Contents [7 5 0 R 4 0 R]",
            vec![DRAW, "<< >>"],
            true,
            true,
        ),
        (
            "malformed contents",
            "/Contents 4 0 R",
            vec!["<< /Length ) >>\nstream\n0 0 m\nendstream"],
            false,
            true,
        ),
        (
            "contents of the wrong kind",
            "/Contents 7",
            vec![],
            false,
            true,
        ),
    ] {
        let document = slice(&pdf(page, &rest)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let (bytes, says) = shown(&document);
        assert_eq!(says, partial, "{name}");
        assert_eq!(bytes.starts_with(b"0 0 m"), content, "{name}");
        if rest.contains(&FORM) {
            let forms = document.objects.values().filter(
                |object| matches!(object, Object::Stream(stream) if stream.dict.has(b"BBox")),
            );
            assert_eq!(forms.count(), 1, "{name}");
        }
    }
}

#[test]
fn a_file_cannot_say_that_its_own_page_is_partial() {
    let bytes = pdf("/Contents 4 0 R /EVBPartial true", &[DRAW]);
    assert!(!shown(&slice(&bytes).unwrap()).1);
}

#[test]
fn a_repair_still_gets_a_file_whose_index_is_wrong() {
    // Object 4 exists, but the index does not know it or points beside it.
    let whole = String::from_utf8(pdf("/Contents 4 0 R", &[DRAW])).unwrap();
    let entry = format!("{:010} 00000 n ", whole.find("4 0 obj").unwrap());
    let free = whole.replace(&entry, "0000000000 00000 f ");
    let other = format!("{:010} 00000 n ", whole.find("3 0 obj").unwrap());
    let beside = whole.replace(&entry, &other);
    for bytes in [free, beside] {
        assert_ne!(bytes, whole);
        slice(bytes.as_bytes()).unwrap_err();
    }
}

#[test]
fn a_report_reads_a_file_that_nothing_can_be_appended_to() {
    use crate::pdf_source::{open_append_base_index, open_report_index, TargetedLoader};
    let whole = pdf("/Contents 4 0 R", &[DRAW]);
    let mut shifted = b"a mail header\n".to_vec();
    shifted.extend_from_slice(&whole);
    // The last marker lies too far from the end for the strict search.
    let mut trailed = whole.clone();
    trailed.extend(vec![b' '; 1100]);
    for (name, bytes, appends) in [
        ("whole", whole, true),
        ("shifted", shifted, false),
        ("trailed", trailed, false),
    ] {
        let len = bytes.len() as u64;
        let bytes = bytes.as_slice();
        assert_eq!(
            open_append_base_index(&bytes, len).is_ok(),
            appends,
            "{name}"
        );
        let (reader, index) = open_report_index(&bytes, len).unwrap();
        let mut target = TargetedLoader::new(&reader, &index);
        target.load_page_tree_all(true).unwrap();
        assert_eq!(target.document.page_iter().count(), 1, "{name}");
    }
}

#[test]
fn recovered_page_streams_can_be_viewed_but_cannot_swallow_an_append() {
    use crate::pdf_source::{open_append_base_index, open_report_index, SourcePdf, TargetedLoader};
    use evb_pdf_wasm_support::{NativeError, NativeErrorCode};

    for (length, end, safe) in [
        ("5", "endstream", true),
        ("5000", "endstream", false),
        ("2", "endstream", false),
        ("5000", "", false),
        ("5", "", false),
    ] {
        for indirect in [false, true] {
            let declared = if indirect { "6 0 R" } else { length };
            let stream = format!("<< /Length {declared} >>\nstream\n0 0 m\n{end}");
            let bytes = if indirect {
                pdf("/Contents 4 0 R", &["[5 0 R 5 0 R]", &stream, length])
            } else {
                pdf("/Contents 4 0 R", &[&stream])
            };
            let data = bytes.as_slice();
            let len = data.len() as u64;
            assert!(shown(&slice(data).unwrap()).0.starts_with(b"0 0 m"));
            let (report_reader, report_index) = open_report_index(&data, len).unwrap();
            TargetedLoader::new(&report_reader, &report_index)
                .load_page_tree_all(true)
                .unwrap();

            let (reader, index) = open_append_base_index(&data, len).unwrap();
            let mut target = TargetedLoader::new(&reader, &index);
            let sparse = target.load_page_tree_all(true);
            let full = SourcePdf::open_append_base(data, len).map(|_| ());
            // Repairing the page tree also appends a revision to the original bytes.
            let repair = SourcePdf::open_append_base_for_repair(data, len).map(|_| ());
            let admission = SourcePdf::inspect_append_page_tree(data, len).map(|_| ());
            for (name, result) in [
                ("sparse", sparse),
                ("full", full),
                ("repair", repair),
                ("admission", admission),
            ] {
                if safe {
                    result.unwrap_or_else(|e| panic!("{name} failed: {e}"));
                } else {
                    let error = result.expect_err(&format!(
                        "{name}: an append could become page content (length={length}, end={end}, indirect={indirect})"
                    ));
                    let error = error.downcast_ref::<NativeError>().unwrap();
                    assert_eq!(error.code, NativeErrorCode::CorruptXref, "{name}: {error}");
                }
            }
        }
    }
}

/// Builds a PDF with custom `/Pages` extras, page-1 and page-2 extras, and objects from 5 onward.
fn two_page_pdf(pages_extra: &str, page1: &str, page2: &str, rest: &[&str]) -> Vec<u8> {
    let pages = format!("<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 {pages_extra} >>");
    let p1 = format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] {page1} >>");
    let p2 = format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] {page2} >>");
    let mut objects: Vec<&str> = vec!["<< /Type /Catalog /Pages 2 0 R >>", &pages, &p1, &p2];
    objects.extend(rest);
    let mut out = String::from("%PDF-1.7\n");
    let mut table = String::from("0000000000 65535 f \n");
    for (index, object) in objects.iter().enumerate() {
        writeln!(table, "{:010} 00000 n ", out.len()).unwrap();
        writeln!(out, "{} 0 obj\n{object}\nendobj", index + 1).unwrap();
    }
    let (size, start) = (objects.len() + 1, out.len());
    write!(
        out,
        "xref\n0 {size}\n{table}trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
    )
    .unwrap();
    out.into_bytes()
}

fn assert_append_verdict(name: &str, bytes: &[u8], safe: bool) {
    use crate::pdf_source::{open_append_base_index, open_report_index, SourcePdf, TargetedLoader};
    use evb_pdf_wasm_support::{NativeError, NativeErrorCode};

    let len = bytes.len() as u64;
    // Reading, reports, and conformance stay tolerant.
    read_viewer_page_slice(bytes, len, 1, 1 << 20)
        .unwrap_or_else(|e| panic!("{name}: page 1 slice failed: {e}"));
    let (report_reader, report_index) = open_report_index(&bytes, len).unwrap();
    TargetedLoader::new(&report_reader, &report_index)
        .load_page_tree_all(true)
        .unwrap_or_else(|e| panic!("{name}: report failed: {e}"));
    SourcePdf::open_conformance(bytes, len)
        .unwrap_or_else(|e| panic!("{name}: conformance failed: {e}"));

    let (reader, index) = open_append_base_index(&bytes, len).unwrap();
    let mut target = TargetedLoader::new(&reader, &index);
    let sparse = target.load_page_tree_all(true);
    let full = SourcePdf::open_append_base(bytes, len).map(|_| ());
    let repair = SourcePdf::open_append_base_for_repair(bytes, len).map(|_| ());
    let admission = SourcePdf::inspect_append_page_tree(bytes, len).map(|_| ());
    for (path, result) in [
        ("sparse", sparse),
        ("full", full),
        ("repair", repair),
        ("admission", admission),
    ] {
        if safe {
            result.unwrap_or_else(|e| panic!("{name} ({path}) should allow append: {e}"));
        } else {
            let Err(error) = result else {
                panic!("{name} ({path}) must refuse append");
            };
            let error = error
                .downcast_ref::<NativeError>()
                .unwrap_or_else(|| panic!("{name} ({path}) non-native error: {error}"));
            assert_eq!(
                error.code,
                NativeErrorCode::CorruptXref,
                "{name} ({path}): {error}"
            );
        }
    }
}

#[test]
fn untouched_form_xobjects_and_painting_streams_cannot_swallow_an_append() {
    for (len_decl, safe) in [("5", true), ("5000", false), ("2", false)] {
        let form = format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 9 9] /Length {len_decl} >>\nstream\n0 0 m\nendstream"
        );
        // 1. Direct Form XObject on untouched page 2.
        let direct_form = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 6 0 R /Resources << /XObject << /F 7 0 R >> >>",
            &[DRAW, "<< /Length 5 >>\nstream\n/F Do\nendstream", &form],
        );
        assert_append_verdict(&format!("direct-form-{len_decl}"), &direct_form, safe);

        // 2. Indirect /Resources -> indirect /XObject -> Form XObject on untouched page 2.
        let indirect_form = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 6 0 R /Resources 7 0 R",
            &[
                DRAW,
                "<< /Length 5 >>\nstream\n/F Do\nendstream",
                "<< /XObject 8 0 R >>",
                "<< /F 9 0 R >>",
                &form,
            ],
        );
        assert_append_verdict(&format!("indirect-form-{len_decl}"), &indirect_form, safe);

        // 3. Inherited /Pages /Resources holding a Form XObject.
        let inherited_form = two_page_pdf(
            "/Resources << /XObject << /F 6 0 R >> >>",
            "/Contents 5 0 R",
            "/Contents 5 0 R",
            &[DRAW, &form],
        );
        assert_append_verdict(&format!("inherited-form-{len_decl}"), &inherited_form, safe);

        // 4. Nested Form XObject (outer has exact length, inner has bad length).
        let outer = "<< /Type /XObject /Subtype /Form /BBox [0 0 9 9] /Resources << /XObject << /Inner 8 0 R >> >> /Length 9 >>\nstream\n/Inner Do\nendstream";
        let nested_form = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 6 0 R /Resources << /XObject << /Outer 7 0 R >> >>",
            &[
                DRAW,
                "<< /Length 9 >>\nstream\n/Outer Do\nendstream",
                outer,
                &form,
            ],
        );
        assert_append_verdict(&format!("nested-form-{len_decl}"), &nested_form, safe);

        // 5. Soft-mask Form XObject under /ExtGState /SMask /G.
        let smask_form = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Resources << /ExtGState << /G1 << /SMask << /S /Alpha /G 6 0 R >> >> >> >>",
            &[DRAW, &form],
        );
        assert_append_verdict(&format!("smask-form-{len_decl}"), &smask_form, safe);

        // 6. Tiling Pattern stream under /Resources /Pattern.
        let pattern = format!(
            "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 9 9] /XStep 9 /YStep 9 /Length {len_decl} >>\nstream\n0 0 m\nendstream"
        );
        let tiling_pattern = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Resources << /Pattern << /P1 6 0 R >> >>",
            &[DRAW, &pattern],
        );
        assert_append_verdict(&format!("tiling-pattern-{len_decl}"), &tiling_pattern, safe);

        // 7. Untouched annotation appearance Form XObject (/AP /N direct ref and state dict).
        let annot_ap = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Annots [6 0 R]",
            &[
                DRAW,
                "<< /Type /Annot /Subtype /Stamp /Rect [0 0 9 9] /AP << /N 7 0 R >> >>",
                &form,
            ],
        );
        assert_append_verdict(&format!("annot-ap-{len_decl}"), &annot_ap, safe);

        let annot_ap_states = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Annots [6 0 R]",
            &[
                DRAW,
                "<< /Type /Annot /Subtype /Widget /Rect [0 0 9 9] /AP << /N << /On 7 0 R >> >> >>",
                &form,
            ],
        );
        assert_append_verdict(
            &format!("annot-ap-states-{len_decl}"),
            &annot_ap_states,
            safe,
        );

        // 8. Type 3 font /CharProcs stream.
        let type3 = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Resources << /Font << /F3 6 0 R >> >>",
            &[
                DRAW,
                "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 9 9] /FontMatrix [1 0 0 1 0 0] /CharProcs << /a 7 0 R >> >>",
                &format!("<< /Length {len_decl} >>\nstream\n0 0 m\nendstream"),
            ],
        );
        assert_append_verdict(&format!("type3-charproc-{len_decl}"), &type3, safe);

        // 9. Cyclic Form XObjects terminate cleanly.
        let form_a = "<< /Type /XObject /Subtype /Form /BBox [0 0 9 9] /Resources << /XObject << /B 7 0 R >> >> /Length 5 >>\nstream\n/B Do\nendstream";
        let form_b = format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 9 9] /Resources << /XObject << /A 6 0 R >> >> /Length {len_decl} >>\nstream\n0 0 m\nendstream"
        );
        let cyclic = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Resources << /XObject << /A 6 0 R >> >>",
            &[DRAW, form_a, &form_b],
        );
        assert_append_verdict(&format!("cyclic-forms-{len_decl}"), &cyclic, safe);
    }
}

#[test]
fn contradicting_duplicate_stream_lengths_refuse_append_but_still_read() {
    use crate::pdf_source::{open_append_base_index, open_report_index, SourcePdf, TargetedLoader};
    use evb_pdf_wasm_support::{NativeError, NativeErrorCode};

    for (name, stream_dict, extra, safe) in [
        (
            "first-long-last-exact",
            "/Length 5000 /Length 5",
            &[][..],
            false,
        ),
        (
            "first-exact-last-long",
            "/Length 5 /Length 5000",
            &[][..],
            false,
        ),
        (
            "triple-first-long",
            "/Length 5000 /Length 5 /Length 5",
            &[][..],
            false,
        ),
        (
            "first-non-int-last-exact",
            "/Length (bad) /Length 5",
            &[][..],
            false,
        ),
        (
            "first-negative-last-exact",
            "/Length -5 /Length 5",
            &[][..],
            false,
        ),
        (
            "first-dangling-last-exact",
            "/Length 99 0 R /Length 5",
            &[][..],
            false,
        ),
        (
            "indirect-contradicting-direct",
            "/Length 5 0 R /Length 5",
            &["5000"][..],
            false,
        ),
        (
            "indirect-contradicting-indirect",
            "/Length 5 0 R /Length 6 0 R",
            &["5000", "5"][..],
            false,
        ),
        (
            "matching-direct-duplicates",
            "/Length 5 /Length 5",
            &[][..],
            true,
        ),
        (
            "matching-indirect-and-direct",
            "/Length 5 0 R /Length 5",
            &["5"][..],
            true,
        ),
        (
            "nested-dict-duplicate-length-is-not-stream-length",
            "/Length 5 /Sub << /Length 1 /Length 2 >>",
            &[][..],
            true,
        ),
    ] {
        let stream = format!("<< {stream_dict} >>\nstream\n0 0 m\nendstream");
        let mut rest = vec![stream.as_str()];
        rest.extend_from_slice(extra);
        let bytes = pdf("/Contents 4 0 R", &rest);
        assert!(
            shown(&slice(&bytes).unwrap()).0.starts_with(b"0 0 m"),
            "{name}"
        );
        assert_append_verdict(name, &bytes, safe);
    }

    // Contradicting duplicate /Length on an untouched Form XObject on page 2.
    let form = "<< /Type /XObject /Subtype /Form /BBox [0 0 9 9] /Length 5000 /Length 5 >>\nstream\n0 0 m\nendstream";
    let bytes = two_page_pdf(
        "",
        "/Contents 5 0 R",
        "/Contents 5 0 R /Resources << /XObject << /F 6 0 R >> >>",
        &[DRAW, form],
    );
    read_viewer_page_slice(bytes.as_slice(), bytes.len() as u64, 2, 1 << 20).unwrap();
    assert_append_verdict("untouched-form-dup-length", &bytes, false);

    // Contradicting duplicate /Length on a plain non-stream dictionary does not
    // refuse an append (only stream dictionaries are ambiguous).
    let plain_dict_dup = pdf(
        "/Contents 4 0 R /Extra 5 0 R",
        &[DRAW, "<< /Length 1 /Length 2 >>"],
    );
    assert_append_verdict("plain-dict-dup-length", &plain_dict_dup, true);

    // Contradicting duplicate /Length on a cross-reference stream refuses append
    // (CorruptXref) while reading, reports, and conformance remain tolerant.
    let xref_dup = {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R >>",
            DRAW,
        ];
        let mut out = b"%PDF-1.5\n".to_vec();
        let mut offsets = vec![0usize];
        for (i, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
        }
        let xref_offset = out.len();
        offsets.push(xref_offset);
        let mut xref_data = Vec::new();
        for (i, &off) in offsets.iter().enumerate() {
            let kind = if i == 0 { 0u8 } else { 1u8 };
            xref_data.push(kind);
            xref_data.extend_from_slice(&(off as u32).to_be_bytes());
            xref_data.push(0);
        }
        out.extend(
            format!(
                "5 0 obj\n<< /Type /XRef /Size 6 /W [1 4 1] /Root 1 0 R /Length 999 /Length {} >>\nstream\n",
                xref_data.len()
            )
            .bytes(),
        );
        out.extend_from_slice(&xref_data);
        out.extend(format!("\nendstream\nendobj\nstartxref\n{xref_offset}\n%%EOF\n").bytes());
        out
    };
    let xref_slice = xref_dup.as_slice();
    let xref_len = xref_slice.len() as u64;
    read_viewer_page_slice(xref_slice, xref_len, 1, 1 << 20).unwrap();
    let (r, idx) = open_report_index(&xref_slice, xref_len).unwrap();
    TargetedLoader::new(&r, &idx)
        .load_page_tree_all(true)
        .unwrap();
    SourcePdf::open_conformance(xref_slice, xref_len).unwrap();
    for (label, err) in [
        ("index", open_append_base_index(&xref_slice, xref_len).err()),
        (
            "full",
            SourcePdf::open_append_base(xref_slice, xref_len).err(),
        ),
        (
            "repair",
            SourcePdf::open_append_base_for_repair(xref_slice, xref_len).err(),
        ),
        (
            "admission",
            SourcePdf::inspect_append_page_tree(xref_slice, xref_len).err(),
        ),
    ] {
        let error = err.unwrap_or_else(|| panic!("xref-dup ({label}) must refuse append"));
        let error = error
            .downcast_ref::<NativeError>()
            .unwrap_or_else(|| panic!("xref-dup ({label}) non-native error: {error}"));
        assert_eq!(
            error.code,
            NativeErrorCode::CorruptXref,
            "xref-dup ({label}): {error}"
        );
    }
}

#[test]
fn embedded_endstream_inside_binary_data_is_accepted_when_exact_and_refused_when_truncated() {
    let prefix = b"0 0 m % ";
    let fake_end = b"\nendstream\n";
    let fake_glued = b"endstreamJUNK ";
    let suffix = b"1 1 l\n";
    let mut payload = Vec::new();
    payload.extend_from_slice(prefix);
    payload.extend_from_slice(fake_end);
    payload.extend_from_slice(fake_glued);
    payload.extend_from_slice(suffix);

    let build = |declared_len: usize| -> Vec<u8> {
        let mut out = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in [
            b"<< /Type /Catalog /Pages 2 0 R >>".as_slice(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R >>",
        ]
        .iter()
        .enumerate()
        {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            out.extend_from_slice(body);
            out.extend_from_slice(b"\nendobj\n");
        }
        offsets.push(out.len());
        out.extend_from_slice(
            format!("4 0 obj\n<< /Length {declared_len} >>\nstream\n").as_bytes(),
        );
        out.extend_from_slice(&payload);
        out.extend_from_slice(b"\nendstream\nendobj\n");
        let xref = out.len();
        out.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
        for off in offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        out
    };

    // Exact /Length crossing embedded `endstream` and `endstreamJUNK`: append stays allowed.
    assert_append_verdict("embedded-endstream-exact", &build(payload.len()), true);
    // Truncated /Length landing right before embedded `\nendstream\n`: must refuse append.
    assert_append_verdict("embedded-endstream-truncated", &build(prefix.len()), false);
    // Truncated /Length landing right before embedded `endstreamJUNK`: must refuse append.
    assert_append_verdict(
        "embedded-endstream-glued",
        &build(prefix.len() + fake_end.len()),
        false,
    );
}

#[test]
fn additional_untouched_painting_streams_cannot_swallow_an_append() {
    for (len_decl, safe) in [("5", true), ("5000", false), ("2", false)] {
        let icc = format!("<< /N 3 /Length {len_decl} >>\nstream\n12345\nendstream");
        let func = format!(
            "<< /FunctionType 4 /Domain [0 1] /Range [0 1] /Length {len_decl} >>\nstream\n{{ 0 }}\nendstream"
        );
        let cmap = format!("<< /Length {len_decl} >>\nstream\n12345\nendstream");

        // 1. Page /Group /CS ICCBased profile on untouched page 2.
        let page_group = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Group << /Type /Group /S /Transparency /CS [/ICCBased 6 0 R] >>",
            &[DRAW, &icc],
        );
        assert_append_verdict(&format!("page-group-icc-{len_decl}"), &page_group, safe);

        // 2. Annotation /AP Form XObject /Group /CS ICCBased profile on untouched page 2.
        let annot_ap_group = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Annots [6 0 R]",
            &[
                DRAW,
                "<< /Type /Annot /Subtype /Highlight /Rect [0 0 9 9] /AP << /N 7 0 R >> >>",
                "<< /Type /XObject /Subtype /Form /BBox [0 0 9 9] /Group << /Type /Group /S /Transparency /CS [/ICCBased 8 0 R] >> /Length 5 >>\nstream\n0 0 m\nendstream",
                &icc,
            ],
        );
        assert_append_verdict(
            &format!("annot-ap-group-icc-{len_decl}"),
            &annot_ap_group,
            safe,
        );

        // 3. Separation color space tintTransform function stream on untouched page 2.
        let sep_func = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Resources << /ColorSpace << /CS1 [/Separation /Spot /DeviceGray 6 0 R] >> >>",
            &[DRAW, &func],
        );
        assert_append_verdict(&format!("separation-tint-fn-{len_decl}"), &sep_func, safe);

        // 4. Shading /Function stream on untouched page 2.
        let shading_fn = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Resources << /Shading << /Sh1 << /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 1 1] /Function 6 0 R >> >> >>",
            &[DRAW, &func],
        );
        assert_append_verdict(&format!("shading-fn-{len_decl}"), &shading_fn, safe);

        // 5. Font /CIDToGIDMap stream on untouched page 2.
        let cid_map = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Resources << /Font << /F1 << /Type /Font /Subtype /Type0 /BaseFont /F /DescendantFonts [6 0 R] >> >> >>",
            &[
                DRAW,
                "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /F /CIDToGIDMap 7 0 R >>",
                &cmap,
            ],
        );
        assert_append_verdict(&format!("font-cidtogidmap-{len_decl}"), &cid_map, safe);

        // 6. Font /Encoding CMap stream on untouched page 2.
        let font_enc = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Resources << /Font << /F1 << /Type /Font /Subtype /Type0 /BaseFont /F /Encoding 6 0 R >> >> >>",
            &[DRAW, &cmap],
        );
        assert_append_verdict(&format!("font-encoding-cmap-{len_decl}"), &font_enc, safe);

        // 7. ExtGState /TR transfer function stream on untouched page 2.
        let gs_tr = two_page_pdf(
            "",
            "/Contents 5 0 R",
            "/Contents 5 0 R /Resources << /ExtGState << /GS1 << /Type /ExtGState /TR 6 0 R >> >> >>",
            &[DRAW, &func],
        );
        assert_append_verdict(&format!("extgstate-tr-fn-{len_decl}"), &gs_tr, safe);
    }
}

#[test]
fn indirect_length_in_objstm_hybrid_xref_and_incremental_revisions_are_checked_accurately() {
    // 1. Indirect /Length stored inside an Object Stream (/ObjStm).
    for (declared, safe) in [(5usize, true), (5000, false)] {
        let mut out = b"%PDF-1.5\n".to_vec();
        let mut offsets = [0usize; 6];
        for (id, body) in [
            (1usize, "<< /Type /Catalog /Pages 2 0 R >>"),
            (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (
                3,
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R >>",
            ),
            (4, "<< /Length 5 0 R >>\nstream\n0 0 m\nendstream"),
        ] {
            offsets[id] = out.len();
            out.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
        }
        let header = b"5 0 ";
        let objstm_body = format!("5 0 {declared}");
        let objstm_off = out.len();
        out.extend_from_slice(
            format!(
                "6 0 obj\n<< /Type /ObjStm /N 1 /First {} /Length {} >>\nstream\n{objstm_body}\nendstream\nendobj\n",
                header.len(),
                objstm_body.len()
            )
            .as_bytes(),
        );
        let xref_off = out.len();
        let mut xref_data = Vec::new();
        let mut push_entry = |t: u8, f2: u32, f3: u8| {
            xref_data.push(t);
            xref_data.extend_from_slice(&f2.to_be_bytes());
            xref_data.push(f3);
        };
        push_entry(0, 0, 255);
        for &off in &offsets[1..=4] {
            push_entry(1, off as u32, 0);
        }
        push_entry(2, 6, 0); // object 5 compressed inside objstm 6 at index 0
        push_entry(1, objstm_off as u32, 0);
        push_entry(1, xref_off as u32, 0);
        out.extend_from_slice(
            format!(
                "7 0 obj\n<< /Type /XRef /Size 8 /W [1 4 1] /Root 1 0 R /Length {} >>\nstream\n",
                xref_data.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(&xref_data);
        out.extend_from_slice(
            format!("\nendstream\nendobj\nstartxref\n{xref_off}\n%%EOF\n").as_bytes(),
        );
        assert_append_verdict(&format!("objstm-indirect-len-{declared}"), &out, safe);
    }

    // 2. Hybrid xref (/XRefStm) with a compressed stream-length / object stream.
    for (declared, safe) in [(5usize, true), (5000, false)] {
        let mut out = b"%PDF-1.5\n".to_vec();
        let mut offsets = [0usize; 6];
        for (id, body) in [
            (1usize, "<< /Type /Catalog /Pages 2 0 R >>"),
            (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (
                3,
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R >>",
            ),
            (4, "<< /Length 5 0 R >>\nstream\n0 0 m\nendstream"),
        ] {
            offsets[id] = out.len();
            out.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
        }
        let header = b"5 0 ";
        let objstm_body = format!("5 0 {declared}");
        let objstm_off = out.len();
        out.extend_from_slice(
            format!(
                "6 0 obj\n<< /Type /ObjStm /N 1 /First {} /Length {} >>\nstream\n{objstm_body}\nendstream\nendobj\n",
                header.len(),
                objstm_body.len()
            )
            .as_bytes(),
        );
        let xrefstm_off = out.len();
        let mut xref_data = Vec::new();
        xref_data.push(2);
        xref_data.extend_from_slice(&6u32.to_be_bytes());
        xref_data.push(0);
        xref_data.push(1);
        xref_data.extend_from_slice(&(objstm_off as u32).to_be_bytes());
        xref_data.push(0);
        xref_data.push(1);
        xref_data.extend_from_slice(&(xrefstm_off as u32).to_be_bytes());
        xref_data.push(0);
        out.extend_from_slice(
            format!(
                "7 0 obj\n<< /Type /XRef /Size 8 /Index [5 3] /W [1 4 1] /Length {} >>\nstream\n",
                xref_data.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(&xref_data);
        out.extend_from_slice(b"\nendstream\nendobj\n");
        let classic_xref = out.len();
        out.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
        for &off in &offsets[1..=4] {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size 8 /Root 1 0 R /XRefStm {xrefstm_off} >>\nstartxref\n{classic_xref}\n%%EOF\n"
            )
            .as_bytes(),
        );
        assert_append_verdict(&format!("hybrid-xrefstm-{declared}"), &out, safe);
    }

    // 3. Multi-revision PDF: rev 1 bad stream overridden by rev 2 valid stream is allowed;
    //    rev 2 bad stream overriding rev 1 valid stream is refused.
    let append_rev2 = |base: &[u8], rev2_declared: usize| -> Vec<u8> {
        let base_str = std::str::from_utf8(base).unwrap();
        let prev_xref: usize = base_str
            .rsplit_once("startxref\n")
            .unwrap()
            .1
            .lines()
            .next()
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let mut out = base.to_vec();
        let obj4_off = out.len();
        out.extend_from_slice(
            format!("4 0 obj\n<< /Length {rev2_declared} >>\nstream\n0 0 m\nendstream\nendobj\n")
                .as_bytes(),
        );
        let xref2 = out.len();
        out.extend_from_slice(
            format!(
                "xref\n4 1\n{obj4_off:010} 00000 n \ntrailer\n<< /Size 5 /Root 1 0 R /Prev {prev_xref} >>\nstartxref\n{xref2}\n%%EOF\n"
            )
            .as_bytes(),
        );
        out
    };
    let rev1_bad = pdf(
        "/Contents 4 0 R",
        &["<< /Length 5000 >>\nstream\n0 0 m\nendstream"],
    );
    assert_append_verdict("rev1-bad-rev2-valid", &append_rev2(&rev1_bad, 5), true);
    let rev1_ok = pdf("/Contents 4 0 R", &[DRAW]);
    assert_append_verdict("rev1-ok-rev2-bad", &append_rev2(&rev1_ok, 5000), false);
}

#[test]
fn healthy_stream_with_long_comments_before_endobj_never_counts_as_damaged() {
    use crate::pdf_source::SourcePdf;

    let payload = b"0 0 m 10 10 l S";
    let comment_350 = format!("% {}\n", "c".repeat(350));
    let comment_5000 = format!("% {}\n% {}\n", "a".repeat(2500), "b".repeat(2500));
    let spaces_400 = " \t\r\n".repeat(100);
    let comment_after_endobj = format!("% {}\n", "z".repeat(400));

    let build = |between_endstream_and_endobj: &str, after_endobj: &str| -> Vec<u8> {
        let mut out = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 99 99] /Contents 4 0 R >>",
        ]
        .iter()
        .enumerate()
        {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
        }
        offsets.push(out.len());
        out.extend_from_slice(
            format!("4 0 obj\n<< /Length {} >>\nstream\n", payload.len()).as_bytes(),
        );
        out.extend_from_slice(payload);
        out.extend_from_slice(b"\nendstream");
        out.extend_from_slice(between_endstream_and_endobj.as_bytes());
        out.extend_from_slice(b"endobj\n");
        out.extend_from_slice(after_endobj.as_bytes());
        offsets.push(out.len());
        out.extend_from_slice(b"5 0 obj\n<< /Type /Metadata >>\nendobj\n");
        let xref = out.len();
        out.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
        for off in offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        out
    };

    for (label, between, after) in [
        ("comment-350-with-newline", format!("\n{comment_350}"), ""),
        (
            "comment-350-directly-after-endstream",
            comment_350.clone(),
            "",
        ),
        (
            "comment-5000-crossing-chunk-boundary",
            format!("\n{comment_5000}   \t\r\n"),
            "",
        ),
        ("spaces-400-before-endobj", spaces_400.clone(), ""),
        (
            "comment-before-and-after-endobj",
            format!("\n{comment_350}"),
            comment_after_endobj.as_str(),
        ),
    ] {
        let bytes = build(&between, after);
        let len = bytes.len() as u64;
        // Show (viewer slice) preserves exact stream bytes.
        let (shown_bytes, partial) =
            shown(&slice(&bytes).unwrap_or_else(|e| panic!("{label}: {e}")));
        assert!(!partial, "{label}");
        assert_eq!(
            shown_bytes.strip_suffix(b"\n").unwrap_or(&shown_bytes),
            payload,
            "{label}"
        );
        // Read-only, report, conformance, strict verify, and ALL append paths accept cleanly.
        SourcePdf::open_plaintext(bytes.as_slice(), len)
            .unwrap_or_else(|e| panic!("{label} plaintext: {e}"));
        SourcePdf::open_conformance(bytes.as_slice(), len)
            .unwrap_or_else(|e| panic!("{label} conformance: {e}"));
        SourcePdf::open_strict_verify(bytes.as_slice(), len)
            .unwrap_or_else(|e| panic!("{label} strict: {e}"));
        assert_append_verdict(label, &bytes, true);
    }

    // XRef stream with a >256-byte comment between endstream and endobj stays valid everywhere.
    let xref_long_comment = {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R >>",
            DRAW,
        ];
        let mut out = b"%PDF-1.5\n".to_vec();
        let mut offsets = vec![0usize];
        for (i, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
        }
        let xref_offset = out.len();
        offsets.push(xref_offset);
        let mut xref_data = Vec::new();
        for (i, &off) in offsets.iter().enumerate() {
            xref_data.push(if i == 0 { 0u8 } else { 1u8 });
            xref_data.extend_from_slice(&(off as u32).to_be_bytes());
            xref_data.push(0);
        }
        out.extend_from_slice(
            format!(
                "5 0 obj\n<< /Type /XRef /Size 6 /W [1 4 1] /Root 1 0 R /Length {} >>\nstream\n",
                xref_data.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(&xref_data);
        out.extend_from_slice(
            format!("\nendstream\n{comment_350}endobj\nstartxref\n{xref_offset}\n%%EOF\n")
                .as_bytes(),
        );
        out
    };
    let xlen = xref_long_comment.len() as u64;
    SourcePdf::open_strict_verify(xref_long_comment.as_slice(), xlen).unwrap();
    assert_append_verdict("xref-stream-long-comment", &xref_long_comment, true);
}

#[test]
fn short_length_with_marker_like_bytes_never_silently_truncates_page_drawing() {
    use crate::pdf_source::SourcePdf;
    use evb_pdf_wasm_support::{NativeError, NativeErrorCode};

    let build_with_tail = |payload: &[u8], declared_len: usize, tail: &[u8]| -> Vec<u8> {
        let mut out = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in [
            b"<< /Type /Catalog /Pages 2 0 R >>".as_slice(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 99 99] /Contents 4 0 R >>",
        ]
        .iter()
        .enumerate()
        {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            out.extend_from_slice(body);
            out.extend_from_slice(b"\nendobj\n");
        }
        offsets.push(out.len());
        out.extend_from_slice(
            format!("4 0 obj\n<< /Length {declared_len} >>\nstream\n").as_bytes(),
        );
        out.extend_from_slice(payload);
        out.extend_from_slice(tail);
        offsets.push(out.len());
        out.extend_from_slice(b"5 0 obj\n<< /Type /Metadata >>\nendobj\n");
        let xref = out.len();
        out.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
        for off in offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        out
    };

    // 1. Short /Length landing on bare `endstream` (no `endobj`) or `endstream)` or
    //    `endstreamJUNK`: append refuses, while tolerant show recovers the COMPLETE stream
    //    including the later drawing `1 1 l S` (never silently truncating at the fake marker).
    let later = b"1 1 l S";
    for (label, prefix, fake) in [
        (
            "bare-eol-endstream",
            b"0 0 m % ".as_slice(),
            b"\nendstream\n".as_slice(),
        ),
        (
            "string-endstream",
            b"0 0 m (".as_slice(),
            b"endstream) Tj ".as_slice(),
        ),
        (
            "glued-endstream",
            b"0 0 m % ".as_slice(),
            b"endstreamJUNK\n".as_slice(),
        ),
    ] {
        let mut payload = Vec::new();
        payload.extend_from_slice(prefix);
        payload.extend_from_slice(fake);
        payload.extend_from_slice(later);
        let bytes = build_with_tail(&payload, prefix.len(), b"\nendstream\nendobj\n");
        assert_append_verdict(label, &bytes, false);
        let (shown_bytes, _) = shown(&slice(&bytes).unwrap_or_else(|e| panic!("{label}: {e}")));
        assert_eq!(
            shown_bytes.strip_suffix(b"\n").unwrap_or(&shown_bytes),
            payload.as_slice(),
            "{label}: tolerant show must keep later drawing, not truncate at fake marker"
        );
    }

    // 2. Short /Length landing on a complete fake `\nendstream\nendobj\n` followed by later
    //    drawing `1 1 l S` and the real `\nendstream\nendobj\n`: BOTH append AND tolerant show
    //    must refuse with CorruptXref rather than silently showing a page missing `1 1 l S`.
    let fake_complete_prefix = b"0 0 m";
    let mut complete_fake_payload = Vec::new();
    complete_fake_payload.extend_from_slice(fake_complete_prefix);
    complete_fake_payload.extend_from_slice(b"\nendstream\nendobj\n");
    complete_fake_payload.extend_from_slice(later);

    // Exact /Length across embedded `\nendstream\nendobj\n`: accepted everywhere with full drawing.
    let exact_bytes = build_with_tail(
        &complete_fake_payload,
        complete_fake_payload.len(),
        b"\nendstream\nendobj\n",
    );
    assert_append_verdict("embedded-endstream-endobj-exact", &exact_bytes, true);
    let exact_shown = shown(&slice(&exact_bytes).unwrap()).0;
    assert_eq!(
        exact_shown.strip_suffix(b"\n").unwrap_or(&exact_shown),
        complete_fake_payload.as_slice()
    );

    let assert_all_refuse = |label: &str, bytes: &[u8]| {
        use crate::pdf_source::{open_append_base_index, TargetedLoader};

        let len = bytes.len() as u64;
        let (reader, index) = open_append_base_index(&bytes, len).unwrap();
        let mut target = TargetedLoader::new(&reader, &index);
        for (mode, err) in [
            ("viewer-slice", slice(bytes).err()),
            ("plaintext", SourcePdf::open_plaintext(bytes, len).err()),
            ("append-sparse", target.load_page_tree_all(true).err()),
            ("append-full", SourcePdf::open_append_base(bytes, len).err()),
            (
                "append-repair",
                SourcePdf::open_append_base_for_repair(bytes, len).err(),
            ),
            (
                "append-admission",
                SourcePdf::inspect_append_page_tree(bytes, len).err(),
            ),
        ] {
            let error = err.unwrap_or_else(|| {
                panic!("{label} ({mode}): ambiguous short /Length must refuse, never drop drawing")
            });
            assert_eq!(
                error.downcast_ref::<NativeError>().map(|e| e.code),
                Some(NativeErrorCode::CorruptXref),
                "{label} ({mode}): {error}"
            );
        }
    };

    // Short /Length landing right on embedded `\nendstream\nendobj\n` (with real terminator later):
    // must be refused by BOTH append and tolerant viewer slice.
    let short_ambiguous = build_with_tail(
        &complete_fake_payload,
        fake_complete_prefix.len(),
        b"\nendstream\nendobj\n",
    );
    assert_all_refuse("embedded-endstream-endobj-short", &short_ambiguous);

    // 3. Short /Length landing on embedded `\nendstream\nendobj\n` followed by later drawing with
    //    NO real second terminator before next object: must refuse (not at object boundary).
    let short_trailing_data =
        build_with_tail(&complete_fake_payload, fake_complete_prefix.len(), b"\n");
    assert_all_refuse("trailing-data-after-endobj", &short_trailing_data);

    // 4. Hostile stream with many repeated `\nendstream\n% ...` markers and a wrong /Length:
    //    the fallback scanner stays linear (each comment stops before the next candidate's EOL)
    //    and recovers the complete stream with the final drawing intact.
    let mut hostile = b"0 0 m\n".to_vec();
    for _ in 0..1000 {
        hostile.extend_from_slice(b"\nendstream\n% ");
        hostile.extend(std::iter::repeat_n(b'c', 40));
    }
    hostile.push(b'\n');
    hostile.extend_from_slice(later);
    let hostile_pdf = build_with_tail(&hostile, 5, b"\nendstream\nendobj\n");
    assert_append_verdict("hostile-repeated-endstream", &hostile_pdf, false);
    let (hostile_shown, _) = shown(&slice(&hostile_pdf).unwrap());
    assert_eq!(
        hostile_shown.strip_suffix(b"\n").unwrap_or(&hostile_shown),
        hostile.as_slice()
    );
}
