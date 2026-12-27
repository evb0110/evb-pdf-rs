use super::{read_selected_page_slice, read_viewer_page_slice};
use crate::pdf_source::viewer::{appearances::ReaderSliceOptions, ViewerSourceSession};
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
fn display_only_endobj_stream_recovery_marks_slice_partial() {
    let bytes = pdf("/Contents 4 0 R", &["<< /Length 999 >>\nstream\n0 0 m"]);
    let doc = slice(&bytes).expect("Display slice recovers sole-endobj stream");
    let (content, partial) = shown(&doc);
    assert!(content.starts_with(b"0 0 m"), "surviving prefix is kept");
    assert!(
        partial,
        "Display-only sole-endobj stream recovery must mark /EVBPartial true"
    );
}

#[test]
fn foreign_partial_marker_in_complete_user_pdf_is_ignored() {
    let bytes = pdf("/Contents 4 0 R /EVBPartial true", &[DRAW]);
    let mut session = ViewerSourceSession::request(bytes.as_slice(), bytes.len() as u64).unwrap();
    let sliced = read_selected_page_slice(
        &session.source,
        session.len,
        &mut session.indexes,
        1,
        1 << 20,
        0,
        &ReaderSliceOptions::default(),
    )
    .unwrap();
    assert!(
        sliced.complete,
        "foreign /EVBPartial true in a complete user PDF must produce a complete PageSlice"
    );
    let doc = Document::load_mem(&sliced.bytes).unwrap();
    assert!(
        !shown(&doc).1,
        "foreign /EVBPartial true in a complete user PDF must not be copied into the slice"
    );
}

#[test]
fn incomplete_slice_stays_incomplete_when_resliced() {
    let bytes = pdf("/Contents 4 0 R", &["<< /Length 999 >>\nstream\n0 0 m"]);
    let mut session = ViewerSourceSession::request(bytes.as_slice(), bytes.len() as u64).unwrap();
    let first = read_selected_page_slice(
        &session.source,
        session.len,
        &mut session.indexes,
        1,
        1 << 20,
        0,
        &ReaderSliceOptions::default(),
    )
    .unwrap();
    assert!(!first.complete, "first slice must be incomplete");
    let mut reslice_session =
        ViewerSourceSession::request(first.bytes.as_slice(), first.bytes.len() as u64).unwrap();
    let resliced = read_selected_page_slice(
        &reslice_session.source,
        reslice_session.len,
        &mut reslice_session.indexes,
        1,
        1 << 20,
        0,
        &ReaderSliceOptions {
            prior_incomplete: !first.complete,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !resliced.complete,
        "re-slicing an incomplete PageSlice must stay incomplete"
    );
    let doc = Document::load_mem(&resliced.bytes).unwrap();
    assert!(
        shown(&doc).1,
        "re-sliced incomplete PageSlice must still carry /EVBPartial for the renderer"
    );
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
