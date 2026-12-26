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
