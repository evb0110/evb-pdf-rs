//! Integration and unit tests for `evb-pdf-reader`:
//! - Sparse plaintext range reading
//! - Standard ISO 32000-1/2 bounded decryption (owner-locked, user-password,
//!   L-02 unsupported crypt filters, oversized encrypted PDFs)
//! - Read-only `outline` and `metadata` viewer queries
//! - Read-only `/AP /N` appearance flattening (`viewer_flatten_readonly`)
//! - `ReaderRequestRunner` `EPPO` v6 framing (op 54, op 55, `close`, invalid ops)

use crate::load_policy::MAX_ENCODED_PDF_BYTES;
use crate::pdf_source::{ByteSource, ViewerSourceSession};
use crate::reader_runner::{
    ReaderHostIo, ReaderRequestRunner, BYTES_HEADER_BYTES, OP_READ_VIEWER_DATA,
    OP_READ_VIEWER_SLICE, REQUEST_MAGIC, REQUEST_VERSION_FILES, RESPONSE_JSON,
    RESPONSE_VIEWER_SLICE,
};
use evb_pdf_wasm_support::{NativeError, NativeErrorCode};
use lopdf::encryption::crypt_filters::{Aes128CryptFilter, CryptFilter};
use lopdf::{
    dictionary, Document, EncryptionState, EncryptionVersion, Object, Permissions, Stream,
    StringFormat,
};
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::rc::Rc;
use std::sync::Arc;

#[derive(Clone)]
struct RecordingHost {
    bytes: Rc<Vec<u8>>,
    bytes_read: Rc<Cell<u64>>,
    reads: Rc<RefCell<Vec<(u64, usize)>>>,
}

impl RecordingHost {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes: Rc::new(bytes),
            bytes_read: Rc::new(Cell::new(0)),
            reads: Rc::new(RefCell::new(Vec::new())),
        }
    }

    fn total_bytes_read(&self) -> u64 {
        self.bytes_read.get()
    }
}

impl ByteSource for RecordingHost {
    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> io::Result<()> {
        self.bytes_read
            .set(self.bytes_read.get().saturating_add(buffer.len() as u64));
        self.reads.borrow_mut().push((offset, buffer.len()));
        self.bytes.as_slice().read_at(offset, buffer)
    }

    fn copy_range(&self, offset: u64, len: u64, output: &mut impl Write) -> io::Result<()> {
        self.bytes_read
            .set(self.bytes_read.get().saturating_add(len));
        self.bytes.as_slice().copy_range(offset, len, output)
    }
}

impl ReaderHostIo for RecordingHost {
    fn source_len(&self, source: u32) -> io::Result<u64> {
        if source != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid source index",
            ));
        }
        Ok(self.bytes.len() as u64)
    }

    fn source_read(&self, source: u32, offset: u64, buffer: &mut [u8]) -> io::Result<()> {
        if source != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid source index",
            ));
        }
        self.read_at(offset, buffer)
    }
}

fn build_eppo_v6_request(
    operation: u32,
    source_count: u32,
    session_id: u32,
    pages: &[u32],
    payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + pages.len() * 4 + payload.len());
    out.extend_from_slice(REQUEST_MAGIC);
    out.extend_from_slice(&REQUEST_VERSION_FILES.to_le_bytes());
    out.extend_from_slice(&operation.to_le_bytes());
    out.extend_from_slice(&source_count.to_le_bytes());
    out.extend_from_slice(&session_id.to_le_bytes());
    out.extend_from_slice(&(pages.len() as u32).to_le_bytes());
    for &page in pages {
        out.extend_from_slice(&page.to_le_bytes());
    }
    out.extend_from_slice(payload);
    out
}

fn decode_framed_response(bytes: &[u8]) -> (u32, &[u8]) {
    assert!(bytes.len() >= BYTES_HEADER_BYTES);
    let kind = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    assert_eq!(bytes.len(), BYTES_HEADER_BYTES + len);
    (kind, &bytes[BYTES_HEADER_BYTES..])
}

fn native_error_code(error: &(dyn std::error::Error + 'static)) -> Option<NativeErrorCode> {
    error.downcast_ref::<NativeError>().map(|e| e.code)
}

fn utf16be_bom_string(text: &str) -> Object {
    let mut bytes = vec![0xFE, 0xFF];
    for unit in text.encode_utf16() {
        bytes.extend_from_slice(&unit.to_be_bytes());
    }
    Object::String(bytes, StringFormat::Hexadecimal)
}

fn build_rich_test_document(spacer_bytes_per_extra_page: usize) -> Document {
    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });
    let resources_id = doc.add_object(dictionary! {
        "Font" => dictionary! { "F1" => font_id },
    });

    let content_1 = doc.add_object(Stream::new(
        dictionary! {},
        b"BT /F1 14 Tf 72 720 Td (Hello Reader Page One) Tj ET".to_vec(),
    ));
    let page_1 = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Resources" => resources_id,
        "Contents" => content_1,
    });

    let mut page_2_content = b"BT /F1 14 Tf 72 720 Td (Second Page Body) Tj ET".to_vec();
    if spacer_bytes_per_extra_page > 0 {
        let spacer_id = doc.add_object(Stream::new(
            dictionary! {},
            vec![b'A'; spacer_bytes_per_extra_page],
        ));
        let _ = spacer_id;
        page_2_content.extend_from_slice(&[b' '; 64]);
    }
    let content_2 = doc.add_object(Stream::new(dictionary! {}, page_2_content));
    let page_2 = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Resources" => resources_id,
        "Contents" => content_2,
    });

    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page_1.into(), page_2.into()],
            "Count" => 2,
        }),
    );

    // Outlines: Chapter 1 -> Page 1 (with child Section 1.1 -> named dest "sec11"), Chapter 2 -> Page 2.
    let outlines_id = doc.new_object_id();
    let ch1_id = doc.new_object_id();
    let sec11_id = doc.new_object_id();
    let ch2_id = doc.new_object_id();

    doc.objects.insert(
        sec11_id,
        Object::Dictionary(dictionary! {
            "Title" => Object::string_literal("Section 1.1"),
            "Parent" => ch1_id,
            "Dest" => Object::string_literal("sec11"),
        }),
    );
    doc.objects.insert(
        ch1_id,
        Object::Dictionary(dictionary! {
            "Title" => Object::string_literal("Chapter 1"),
            "Parent" => outlines_id,
            "Next" => ch2_id,
            "First" => sec11_id,
            "Last" => sec11_id,
            "Count" => 1,
            "Dest" => vec![page_1.into(), Object::Name(b"Fit".to_vec())],
        }),
    );
    doc.objects.insert(
        ch2_id,
        Object::Dictionary(dictionary! {
            "Title" => utf16be_bom_string("Глава 2"),
            "Parent" => outlines_id,
            "Prev" => ch1_id,
            "Dest" => vec![page_2.into(), Object::Name(b"Fit".to_vec())],
        }),
    );
    doc.objects.insert(
        outlines_id,
        Object::Dictionary(dictionary! {
            "Type" => "Outlines",
            "First" => ch1_id,
            "Last" => ch2_id,
            "Count" => 3,
        }),
    );

    let dests_id = doc.add_object(dictionary! {
        "Names" => vec![
            Object::string_literal("sec11"),
            Object::Array(vec![page_2.into(), Object::Name(b"Fit".to_vec())]),
        ],
    });
    let names_id = doc.add_object(dictionary! {
        "Dests" => dests_id,
    });

    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
        "Outlines" => outlines_id,
        "Names" => names_id,
    });
    let info_id = doc.add_object(dictionary! {
        "Title" => utf16be_bom_string("EVB Reader Spec — Тест"),
        "Author" => Object::string_literal("EVB Authors"),
        "Subject" => Object::string_literal("PDF Reader Core"),
        "Keywords" => Object::string_literal("pdf, reader, wasm"),
        "Creator" => Object::string_literal("EVB Test Suite"),
        "Producer" => Object::string_literal("lopdf"),
        "CreationDate" => Object::string_literal("D:20260401120000Z"),
        "ModDate" => Object::string_literal("D:20260402130000Z"),
    });
    doc.trailer.set("Root", catalog_id);
    doc.trailer.set("Info", info_id);
    doc.trailer.set(
        "ID",
        Object::Array(vec![
            Object::String((1u8..=16).collect(), StringFormat::Literal),
            Object::String((1u8..=16).rev().collect(), StringFormat::Literal),
        ]),
    );
    doc
}

fn save_doc(doc: &mut Document) -> Vec<u8> {
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

fn encrypt_v4_aes128(mut doc: Document, owner_password: &str, user_password: &str) -> Vec<u8> {
    let mut crypt_filters = BTreeMap::new();
    crypt_filters.insert(
        b"StdCF".to_vec(),
        Arc::new(Aes128CryptFilter) as Arc<dyn CryptFilter>,
    );
    let state = EncryptionState::try_from(EncryptionVersion::V4 {
        document: &doc,
        encrypt_metadata: true,
        crypt_filters,
        stream_filter: b"StdCF".to_vec(),
        string_filter: b"StdCF".to_vec(),
        owner_password,
        user_password,
        permissions: Permissions::all(),
    })
    .unwrap();
    doc.encrypt(&state).unwrap();
    save_doc(&mut doc)
}

#[test]
fn page_geometry_hints_at_oversized_contents_without_reading_the_stream() {
    let mut doc = build_rich_test_document(0);
    let page = doc.get_pages()[&2];
    let large = doc.add_object(Stream::new(dictionary! {}, vec![b' '; 17 * 1024 * 1024]));
    doc.get_dictionary_mut(page).unwrap().set("Contents", large);
    let bytes = save_doc(&mut doc);
    let len = bytes.len() as u64;
    let host = RecordingHost::new(bytes);
    let mut session = ViewerSourceSession::request(host.clone(), len).unwrap();
    let mut geometry = |page_number| -> Value {
        let query = json!({"kind": "page", "pageNumber": page_number}).to_string();
        serde_json::from_slice(&session.read_viewer_data(query.as_bytes()).unwrap()).unwrap()
    };
    assert!(geometry(1).get("largeContentSpan").is_none());
    assert_eq!(geometry(2)["largeContentSpan"], true);
    assert!(host.total_bytes_read() < 512 * 1024);
}

#[test]
fn plaintext_range_reading_is_sparse_and_avoids_reading_unrelated_streams() {
    let mut doc = build_rich_test_document(512 * 1024);
    let pdf_bytes = save_doc(&mut doc);
    assert!(pdf_bytes.len() > 512 * 1024);

    let host = RecordingHost::new(pdf_bytes.clone());
    let mut session =
        ViewerSourceSession::persistent_decrypting(host.clone(), pdf_bytes.len() as u64).unwrap();

    let doc_json: Value =
        serde_json::from_slice(&session.read_viewer_data(br#"{"kind":"document"}"#).unwrap())
            .unwrap();
    assert_eq!(doc_json["kind"], "document");
    assert_eq!(doc_json["pageCount"], 2);
    assert_eq!(doc_json["hasDestinations"], true);

    let meta_json: Value =
        serde_json::from_slice(&session.read_viewer_data(br#"{"kind":"metadata"}"#).unwrap())
            .unwrap();
    assert_eq!(meta_json["kind"], "metadata");
    assert_eq!(meta_json["isEncrypted"], false);
    assert_eq!(meta_json["title"], "EVB Reader Spec — Тест");

    let slice = session
        .read_viewer_slice_with_prefix(1, br#"{"intent":"display","box":"view"}"#, 0)
        .unwrap();
    let parsed_slice = Document::load_mem(&slice).unwrap();
    assert_eq!(parsed_slice.get_pages().len(), 1);

    // Sparse range reader must never read the 512 KiB unrelated spacer stream.
    assert!(
        host.total_bytes_read() < (pdf_bytes.len() as u64) / 3,
        "expected sparse read << file size, read {} of {} bytes",
        host.total_bytes_read(),
        pdf_bytes.len()
    );
}

#[test]
fn owner_locked_pdf_decrypts_automatically_for_document_text_metadata_outline_and_slice() {
    let pdf_bytes = encrypt_v4_aes128(build_rich_test_document(0), "owner-secret", "");

    // First verify default `RefuseEncrypted` policy still returns `Encrypted` (preserving pdf-page-ops).
    let mut strict_session =
        ViewerSourceSession::request(pdf_bytes.as_slice(), pdf_bytes.len() as u64).unwrap();
    let strict_err = strict_session
        .read_viewer_data(br#"{"kind":"document"}"#)
        .unwrap_err();
    assert_eq!(
        native_error_code(strict_err.as_ref()),
        Some(NativeErrorCode::Encrypted)
    );

    // Now verify `DecryptBounded` automatically unlocks owner-locked PDFs when password is omitted.
    let mut session =
        ViewerSourceSession::persistent_decrypting(pdf_bytes.as_slice(), pdf_bytes.len() as u64)
            .unwrap();

    let doc_json: Value =
        serde_json::from_slice(&session.read_viewer_data(br#"{"kind":"document"}"#).unwrap())
            .unwrap();
    assert_eq!(doc_json["pageCount"], 2);

    let meta_json: Value =
        serde_json::from_slice(&session.read_viewer_data(br#"{"kind":"metadata"}"#).unwrap())
            .unwrap();
    assert_eq!(meta_json["isEncrypted"], true);
    assert_eq!(meta_json["title"], "EVB Reader Spec — Тест");
    assert_eq!(meta_json["author"], "EVB Authors");

    let text_json: Value = serde_json::from_slice(
        &session
            .read_viewer_data(
                br#"{"kind":"text","pageNumber":1,"options":{"includeMarkedContent":false,"disableNormalization":false}}"#,
            )
            .unwrap(),
    )
    .unwrap();
    assert_eq!(text_json["kind"], "text");
    let joined_text: String = text_json["content"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item["str"].as_str())
        .collect();
    assert!(
        joined_text.contains("Hello Reader Page One"),
        "expected decrypted page text, got: {joined_text:?}"
    );

    let outline_json: Value =
        serde_json::from_slice(&session.read_viewer_data(br#"{"kind":"outline"}"#).unwrap())
            .unwrap();
    assert_eq!(outline_json["kind"], "outline");
    assert_eq!(outline_json["items"].as_array().unwrap().len(), 2);

    let slice = session
        .read_viewer_slice_with_prefix(1, br#"{"intent":"display","box":"view"}"#, 0)
        .unwrap();
    let parsed_slice = Document::load_mem(&slice).unwrap();
    assert!(!parsed_slice.is_encrypted());
    assert_eq!(parsed_slice.get_pages().len(), 1);
}

#[test]
fn user_password_pdf_rejects_wrong_password_and_unlocks_with_correct_password() {
    let pdf_bytes = encrypt_v4_aes128(build_rich_test_document(0), "owner-secret", "user-pass-42");

    let mut session =
        ViewerSourceSession::persistent_decrypting(pdf_bytes.as_slice(), pdf_bytes.len() as u64)
            .unwrap();

    // Missing password -> NeedsPassword.
    let err_missing = session
        .read_viewer_data(br#"{"kind":"document"}"#)
        .unwrap_err();
    assert_eq!(
        native_error_code(err_missing.as_ref()),
        Some(NativeErrorCode::NeedsPassword)
    );

    // Wrong password -> NeedsPassword.
    let err_wrong = session
        .read_viewer_data(br#"{"kind":"document","password":"wrong"}"#)
        .unwrap_err();
    assert_eq!(
        native_error_code(err_wrong.as_ref()),
        Some(NativeErrorCode::NeedsPassword)
    );

    // Right password -> unlocks and caches decrypted session!
    let doc_json: Value = serde_json::from_slice(
        &session
            .read_viewer_data(br#"{"kind":"document","password":"user-pass-42"}"#)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(doc_json["pageCount"], 2);

    // Subsequent queries on the same session reuse the decrypted buffer without resending password.
    let meta_json: Value =
        serde_json::from_slice(&session.read_viewer_data(br#"{"kind":"metadata"}"#).unwrap())
            .unwrap();
    assert_eq!(meta_json["isEncrypted"], true);
    assert_eq!(meta_json["author"], "EVB Authors");

    let text_json: Value = serde_json::from_slice(
        &session
            .read_viewer_data(
                br#"{"kind":"text","pageNumber":1,"options":{"includeMarkedContent":false,"disableNormalization":false}}"#,
            )
            .unwrap(),
    )
    .unwrap();
    let joined_text: String = text_json["content"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item["str"].as_str())
        .collect();
    assert!(joined_text.contains("Hello Reader Page One"));

    // Stateless slice with password directly in slice options also works.
    let mut slice_session =
        ViewerSourceSession::request_decrypting(pdf_bytes.as_slice(), pdf_bytes.len() as u64)
            .unwrap();
    let slice_err = slice_session
        .read_viewer_slice_with_prefix(1, br#"{"intent":"display","password":"nope"}"#, 0)
        .unwrap_err();
    assert_eq!(
        native_error_code(slice_err.as_ref()),
        Some(NativeErrorCode::NeedsPassword)
    );
    let slice = slice_session
        .read_viewer_slice_with_prefix(1, br#"{"intent":"display","password":"user-pass-42"}"#, 0)
        .unwrap();
    let parsed_slice = Document::load_mem(&slice).unwrap();
    assert_eq!(parsed_slice.get_pages().len(), 1);
}

#[test]
fn l02_preflight_refuses_undefined_stmf_and_separate_eff_with_embedded_files() {
    // Case A: /StmF names a filter not declared in /CF -> UnsupportedFilter.
    let mut doc_undefined_stmf = build_rich_test_document(0);
    let mut cf_a = BTreeMap::new();
    cf_a.insert(
        b"StdCF".to_vec(),
        Arc::new(Aes128CryptFilter) as Arc<dyn CryptFilter>,
    );
    let state_a = EncryptionState::try_from(EncryptionVersion::V4 {
        document: &doc_undefined_stmf,
        encrypt_metadata: true,
        crypt_filters: cf_a,
        stream_filter: b"StdCF".to_vec(),
        string_filter: b"StdCF".to_vec(),
        owner_password: "owner",
        user_password: "",
        permissions: Permissions::all(),
    })
    .unwrap();
    doc_undefined_stmf.encrypt(&state_a).unwrap();
    let enc_id_a = doc_undefined_stmf
        .trailer
        .get(b"Encrypt")
        .unwrap()
        .as_reference()
        .unwrap();
    doc_undefined_stmf
        .get_object_mut(enc_id_a)
        .unwrap()
        .as_dict_mut()
        .unwrap()
        .set("StmF", Object::Name(b"Bogus".to_vec()));
    let bytes_undefined_stmf = save_doc(&mut doc_undefined_stmf);

    let mut session = ViewerSourceSession::request_decrypting(
        bytes_undefined_stmf.as_slice(),
        bytes_undefined_stmf.len() as u64,
    )
    .unwrap();
    let err = session
        .read_viewer_data(br#"{"kind":"document"}"#)
        .unwrap_err();
    assert_eq!(
        native_error_code(err.as_ref()),
        Some(NativeErrorCode::UnsupportedFilter),
        "expected UnsupportedFilter for undefined /StmF, got: {err}"
    );

    // Case B: Separate /EFF != /StmF with an /EmbeddedFile stream -> UnsupportedFilter.
    let mut doc = build_rich_test_document(0);
    let ef_id = doc.add_object(Stream::new(
        dictionary! { "Type" => "EmbeddedFile" },
        b"embedded payload".to_vec(),
    ));
    let catalog_id = doc.trailer.get(b"Root").unwrap().as_reference().unwrap();
    doc.get_object_mut(catalog_id)
        .unwrap()
        .as_dict_mut()
        .unwrap()
        .set("XEmbedded", ef_id);
    let mut crypt_filters = BTreeMap::new();
    crypt_filters.insert(
        b"StdCF".to_vec(),
        Arc::new(Aes128CryptFilter) as Arc<dyn CryptFilter>,
    );
    let state = EncryptionState::try_from(EncryptionVersion::V4 {
        document: &doc,
        encrypt_metadata: true,
        crypt_filters,
        stream_filter: b"StdCF".to_vec(),
        string_filter: b"StdCF".to_vec(),
        owner_password: "owner",
        user_password: "",
        permissions: Permissions::all(),
    })
    .unwrap();
    doc.encrypt(&state).unwrap();
    let enc_id = doc.trailer.get(b"Encrypt").unwrap().as_reference().unwrap();
    doc.get_object_mut(enc_id)
        .unwrap()
        .as_dict_mut()
        .unwrap()
        .set("EFF", Object::Name(b"Identity".to_vec()));
    let eff_bytes = save_doc(&mut doc);

    let mut eff_session =
        ViewerSourceSession::request_decrypting(eff_bytes.as_slice(), eff_bytes.len() as u64)
            .unwrap();
    let eff_err = eff_session
        .read_viewer_data(br#"{"kind":"document"}"#)
        .unwrap_err();
    assert_eq!(
        native_error_code(eff_err.as_ref()),
        Some(NativeErrorCode::UnsupportedFilter),
        "expected UnsupportedFilter for separate /EFF with EmbeddedFile, got: {eff_err}"
    );
}

#[test]
fn oversized_encrypted_pdf_returns_too_large_without_reading_body() {
    // Construct a virtual sparse file > MAX_ENCODED_PDF_BYTES whose header is
    // at offset 0 and whose xref/trailer (carrying /Encrypt) lives at the tail,
    // with a huge unreadable hole in the middle.
    struct OversizedEncryptedSource {
        header: Vec<u8>,
        tail_offset: u64,
        tail: Vec<u8>,
        total_len: u64,
    }

    impl ByteSource for OversizedEncryptedSource {
        fn read_at(&self, offset: u64, buffer: &mut [u8]) -> io::Result<()> {
            let end = offset
                .checked_add(buffer.len() as u64)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "overflow"))?;
            if end > self.total_len {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof"));
            }
            if end <= self.header.len() as u64 {
                buffer.copy_from_slice(&self.header[offset as usize..end as usize]);
                return Ok(());
            }
            if offset >= self.tail_offset {
                let start = (offset - self.tail_offset) as usize;
                buffer.copy_from_slice(&self.tail[start..start + buffer.len()]);
                return Ok(());
            }
            // Any read spanning the virtual hole fails immediately to prove
            // the body was never touched.
            panic!("unexpected read of oversized encrypted body at {offset}..{end}");
        }

        fn copy_range(&self, _: u64, _: u64, _: &mut impl Write) -> io::Result<()> {
            panic!("unexpected copy_range on oversized encrypted PDF");
        }
    }

    let mut header = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
    // Pad header window so Reader::new's initial header probe succeeds, while
    // any read into the body between header and tail panics.
    header.resize(4096, b' ');
    let tail_offset = MAX_ENCODED_PDF_BYTES as u64 + 65_536;
    // Pad the start of the tail window with 128 KiB of whitespace so the
    // 64 KiB tail probe never touches the 512 MiB unreadable body hole.
    let mut tail = vec![b' '; 128 * 1024];
    let obj1_off = tail_offset + tail.len() as u64;
    tail.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let obj2_off = tail_offset + tail.len() as u64;
    tail.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    let obj3_off = tail_offset + tail.len() as u64;
    tail.extend_from_slice(b"3 0 obj\n<< /Filter /Standard /V 2 /R 3 /Length 128 >>\nendobj\n");
    let xref_off = tail_offset + tail.len() as u64;
    tail.extend_from_slice(
        format!(
            "xref\n0 4\n0000000000 65535 f \n{obj1_off:010} 00000 n \n{obj2_off:010} 00000 n \n{obj3_off:010} 00000 n \ntrailer\n<< /Size 4 /Root 1 0 R /Encrypt 3 0 R >>\nstartxref\n{xref_off}\n%%EOF\n"
        )
        .as_bytes(),
    );
    let total_len = tail_offset + tail.len() as u64;
    assert!(total_len > MAX_ENCODED_PDF_BYTES as u64);

    let source = OversizedEncryptedSource {
        header,
        tail_offset,
        tail,
        total_len,
    };

    let mut session = ViewerSourceSession::request_decrypting(source, total_len).unwrap();
    let err = session
        .read_viewer_data(br#"{"kind":"document"}"#)
        .unwrap_err();
    assert_eq!(
        native_error_code(err.as_ref()),
        Some(NativeErrorCode::TooLarge),
        "expected TooLarge for oversized encrypted PDF, got: {err}"
    );
}

#[test]
fn outline_and_metadata_queries_cover_rich_and_minimal_documents() {
    let mut rich_doc = build_rich_test_document(0);
    let rich_bytes = save_doc(&mut rich_doc);
    let mut session =
        ViewerSourceSession::persistent_decrypting(rich_bytes.as_slice(), rich_bytes.len() as u64)
            .unwrap();

    // Rich metadata check.
    let meta: Value =
        serde_json::from_slice(&session.read_viewer_data(br#"{"kind":"metadata"}"#).unwrap())
            .unwrap();
    assert_eq!(
        meta,
        json!({
            "kind": "metadata",
            "title": "EVB Reader Spec — Тест",
            "author": "EVB Authors",
            "subject": "PDF Reader Core",
            "keywords": "pdf, reader, wasm",
            "creator": "EVB Test Suite",
            "producer": "lopdf",
            "creationDate": "D:20260401120000Z",
            "modDate": "D:20260402130000Z",
            "pdfVersion": "1.7",
            "isEncrypted": false,
        })
    );

    // Rich nested outline check.
    let outline: Value =
        serde_json::from_slice(&session.read_viewer_data(br#"{"kind":"outline"}"#).unwrap())
            .unwrap();
    assert_eq!(outline["kind"], "outline");
    let items = outline["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["title"], "Chapter 1");
    assert_eq!(items[0]["pageIndex"], 0);
    let children = items[0]["items"].as_array().unwrap();
    assert_eq!(children.len(), 1);
    assert_eq!(children[0]["title"], "Section 1.1");
    assert_eq!(children[0]["namedDest"], "sec11");
    assert_eq!(children[0]["pageIndex"], 1);
    assert_eq!(items[1]["title"], "Глава 2");
    assert_eq!(items[1]["pageIndex"], 1);

    // Minimal document with no /Info and no /Outlines.
    let mut minimal = Document::with_version("1.4");
    let pages_id = minimal.new_object_id();
    let page_id = minimal.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 200.into(), 200.into()],
    });
    minimal.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page_id.into()],
            "Count" => 1,
        }),
    );
    let cat_id = minimal.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    minimal.trailer.set("Root", cat_id);
    let mut min_bytes = save_doc(&mut minimal);
    assert!(min_bytes.starts_with(b"%PDF-"));
    min_bytes[5..8].copy_from_slice(b"1.4");

    let mut min_session =
        ViewerSourceSession::persistent_decrypting(min_bytes.as_slice(), min_bytes.len() as u64)
            .unwrap();
    let min_meta: Value = serde_json::from_slice(
        &min_session
            .read_viewer_data(br#"{"kind":"metadata"}"#)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(min_meta["title"], Value::Null);
    assert_eq!(min_meta["author"], Value::Null);
    assert_eq!(min_meta["pdfVersion"], "1.4");
    assert_eq!(min_meta["isEncrypted"], false);

    let min_outline: Value = serde_json::from_slice(
        &min_session
            .read_viewer_data(br#"{"kind":"outline"}"#)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(min_outline, json!({"kind": "outline", "items": []}));
}

#[test]
fn readonly_slice_flattens_ap_n_widget_states_opacity_and_norotate() {
    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
    let content_id = doc.add_object(Stream::new(dictionary! {}, b"q Q".to_vec()));

    // Normal stamp annotation with /AP /N stream, /CA 0.5, /BM /Multiply, and NoRotate flag (16) + Print (4).
    let ap_stream_id = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject",
            "Subtype" => "Form",
            "BBox" => vec![0.into(), 0.into(), 50.into(), 20.into()],
        },
        b"0 0 50 20 re f".to_vec(),
    ));
    let stamp_annot = doc.add_object(dictionary! {
        "Type" => "Annot",
        "Subtype" => "Stamp",
        "Rect" => vec![10.into(), 20.into(), 60.into(), 40.into()],
        "F" => 20, // Print (4) | NoRotate (16)
        "CA" => 0.5_f32,
        "BM" => "Multiply",
        "AP" => dictionary! { "N" => ap_stream_id },
    });

    // Checkbox widget with state dictionary /AP /N << /Yes ..., /Off ... >> and /AS /Yes.
    let yes_stream = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject",
            "Subtype" => "Form",
            "BBox" => vec![0.into(), 0.into(), 12.into(), 12.into()],
        },
        b"0 0 12 12 re S".to_vec(),
    ));
    let off_stream = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject",
            "Subtype" => "Form",
            "BBox" => vec![0.into(), 0.into(), 12.into(), 12.into()],
        },
        b"".to_vec(),
    ));
    let widget_annot = doc.add_object(dictionary! {
        "Type" => "Annot",
        "Subtype" => "Widget",
        "FT" => "Btn",
        "Rect" => vec![100.into(), 100.into(), 112.into(), 112.into()],
        "F" => 4,
        "AS" => "Yes",
        "AP" => dictionary! {
            "N" => dictionary! {
                "Yes" => yes_stream,
                "Off" => off_stream,
            }
        },
    });

    let page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 300.into(), 400.into()],
        "Rotate" => 90,
        "Contents" => content_id,
        "Annots" => vec![stamp_annot.into(), widget_annot.into()],
    });
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page_id.into()],
            "Count" => 1,
        }),
    );
    let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", catalog_id);
    let pdf_bytes = save_doc(&mut doc);

    let mut session =
        ViewerSourceSession::request_decrypting(pdf_bytes.as_slice(), pdf_bytes.len() as u64)
            .unwrap();
    let slice = session
        .read_viewer_slice_with_prefix(1, br#"{"intent":"display","box":"view"}"#, 0)
        .unwrap();
    let sliced_doc = Document::load_mem(&slice).unwrap();
    let sliced_page_id = *sliced_doc.get_pages().get(&1).unwrap();
    let sliced_page = sliced_doc.get_dictionary(sliced_page_id).unwrap();

    // Flattened slice strips /Annots and paints both appearances via Form XObjects + ExtGState.
    assert!(sliced_page.get(b"Annots").is_err());
    let resources = sliced_page
        .get(b"Resources")
        .unwrap()
        .as_dict()
        .or_else(|_| {
            sliced_doc.get_dictionary(
                sliced_page
                    .get(b"Resources")
                    .unwrap()
                    .as_reference()
                    .unwrap(),
            )
        })
        .unwrap();
    let xobjects = resources
        .get(b"XObject")
        .unwrap()
        .as_dict()
        .or_else(|_| {
            sliced_doc.get_dictionary(resources.get(b"XObject").unwrap().as_reference().unwrap())
        })
        .unwrap();
    assert!(
        xobjects.len() >= 2,
        "expected flattened Form XObjects for stamp + widget, got {}",
        xobjects.len()
    );
    let ext_gstate = resources
        .get(b"ExtGState")
        .unwrap()
        .as_dict()
        .or_else(|_| {
            sliced_doc.get_dictionary(resources.get(b"ExtGState").unwrap().as_reference().unwrap())
        })
        .unwrap();
    assert!(
        !ext_gstate.is_empty(),
        "expected ExtGState for /BM /Multiply"
    );
    for (_, state) in ext_gstate {
        let state = sliced_doc.dereference(state).unwrap().1.as_dict().unwrap();
        assert_eq!(state.get(b"BM").unwrap().as_name().unwrap(), b"Multiply");
        // The appearance has its opacity inside.
        assert!(!state.has(b"ca") && !state.has(b"CA"));
    }
    let content = sliced_doc.get_page_content(sliced_page_id);
    let content_str = String::from_utf8_lossy(&content);
    assert!(content_str.contains("Do"), "expected Do paint commands");
    assert!(content_str.contains("gs"), "expected gs ExtGState command");
}

#[test]
fn reader_request_runner_speaks_eppo_v6_for_op54_op55_close_and_rejects_other_ops() {
    let pdf_bytes = encrypt_v4_aes128(build_rich_test_document(0), "owner", "pass123");
    let host = RecordingHost::new(pdf_bytes);
    let runner = ReaderRequestRunner::new(host);

    // Op 54 document query with password under session 7.
    let req_doc = build_eppo_v6_request(
        OP_READ_VIEWER_DATA,
        1,
        7,
        &[],
        br#"{"kind":"document","password":"pass123"}"#,
    );
    let raw_resp = runner.execute_raw(&req_doc).unwrap();
    let (kind, body) = decode_framed_response(&raw_resp);
    assert_eq!(kind, RESPONSE_JSON);
    let doc_json: Value = serde_json::from_slice(body).unwrap();
    assert_eq!(doc_json["pageCount"], 2);

    // Op 54 outline query reuses session 7 without re-sending password.
    let req_outline =
        build_eppo_v6_request(OP_READ_VIEWER_DATA, 1, 7, &[], br#"{"kind":"outline"}"#);
    let raw_outline = runner.execute_raw(&req_outline).unwrap();
    let (kind, body) = decode_framed_response(&raw_outline);
    assert_eq!(kind, RESPONSE_JSON);
    let outline_json: Value = serde_json::from_slice(body).unwrap();
    assert_eq!(outline_json["items"].as_array().unwrap().len(), 2);

    // Op 55 slice query reuses session 7 without re-sending password.
    let req_slice = build_eppo_v6_request(
        OP_READ_VIEWER_SLICE,
        1,
        7,
        &[1],
        br#"{"intent":"display","box":"view"}"#,
    );
    let raw_slice = runner.execute_raw(&req_slice).unwrap();
    let (kind, slice_pdf) = decode_framed_response(&raw_slice);
    assert_eq!(kind, RESPONSE_VIEWER_SLICE);
    let parsed = Document::load_mem(slice_pdf).unwrap();
    assert_eq!(parsed.get_pages().len(), 1);

    // Explicit session close: op 54, session 7, 0 sources, 0 pages, "close".
    let req_close = build_eppo_v6_request(OP_READ_VIEWER_DATA, 0, 7, &[], b"close");
    let raw_close = runner.execute_raw(&req_close).unwrap();
    let (kind, body) = decode_framed_response(&raw_close);
    assert_eq!(kind, RESPONSE_JSON);
    assert_eq!(body, b"{}");

    // After closing session 7, querying without password must ask for password again.
    let req_after_close =
        build_eppo_v6_request(OP_READ_VIEWER_DATA, 1, 7, &[], br#"{"kind":"document"}"#);
    let err = runner.execute_raw(&req_after_close).unwrap_err();
    assert_eq!(
        native_error_code(err.as_ref()),
        Some(NativeErrorCode::NeedsPassword)
    );

    // Non-viewer op (e.g., op 1 = delete pages) is refused as InvalidRequest.
    let req_bad_op = build_eppo_v6_request(1, 1, 0, &[1], b"");
    let bad_err = runner.execute_raw(&req_bad_op).unwrap_err();
    assert_eq!(
        native_error_code(bad_err.as_ref()),
        Some(NativeErrorCode::InvalidRequest)
    );
}

/// A one-page document encrypted as `state` says.
fn encrypted_page(state: impl FnOnce(&Document) -> EncryptionState) -> Document {
    let mut document = Document::with_version("1.7");
    let id = Object::String(vec![7; 16], StringFormat::Hexadecimal);
    document.trailer.set("ID", vec![id.clone(), id]);
    let content = document.add_object(Stream::new(dictionary! {}, b"0 0 10 10 re f".to_vec()));
    let pages = document.new_object_id();
    let page = document.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages,
        "MediaBox" => vec![0.into(), 0.into(), 200.into(), 100.into()],
        "Contents" => content,
    });
    document.set_object(
        pages,
        dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 },
    );
    let catalog = document.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    document.trailer.set("Root", catalog);
    let state = state(&document);
    document.encrypt(&state).unwrap();
    document
}

fn encrypt_dictionary(document: &mut Document) -> &mut lopdf::Dictionary {
    let id = document.trailer.get(b"Encrypt").unwrap();
    let id = id.as_reference().unwrap();
    document.get_dictionary_mut(id).unwrap()
}

fn saved(mut document: Document) -> Vec<u8> {
    let mut bytes = Vec::new();
    document.save_to(&mut bytes).unwrap();
    bytes
}

fn aes256_page(user_password: &str) -> Document {
    use lopdf::encryption::crypt_filters::Aes256CryptFilter;

    encrypted_page(|_| {
        EncryptionState::try_from(EncryptionVersion::V5 {
            encrypt_metadata: true,
            crypt_filters: BTreeMap::from([(
                b"StdCF".to_vec(),
                Arc::new(Aes256CryptFilter) as Arc<dyn CryptFilter>,
            )]),
            file_encryption_key: &[9; 32],
            stream_filter: b"StdCF".to_vec(),
            string_filter: b"StdCF".to_vec(),
            owner_password: "reader",
            user_password,
            permissions: Permissions::all(),
        })
        .unwrap()
    })
}

#[allow(deprecated)]
fn rc4_page(key_length: usize, prepare: impl FnOnce(&mut Document)) -> Document {
    encrypted_page(|document| {
        let mut document = document.clone();
        prepare(&mut document);
        EncryptionState::try_from(EncryptionVersion::V2 {
            document: &document,
            owner_password: "reader",
            user_password: "test",
            key_length,
            permissions: Permissions::all(),
        })
        .unwrap()
    })
}

/// A one-page AES-256 (revision 6) file whose `/Encrypt` dictionary sits
/// directly in the trailer, as MuPDF writes it.
fn direct_encrypt_dictionary_pdf(user_password: &str) -> Vec<u8> {
    let mut document = aes256_page(user_password);
    let reference = document
        .trailer
        .get(b"Encrypt")
        .unwrap()
        .as_reference()
        .unwrap();
    let dictionary = document.objects.remove(&reference).unwrap();
    document.trailer.set("Encrypt", dictionary);
    saved(document)
}

#[test]
fn encryption_that_other_readers_accept_opens() {
    use crate::decrypt::decrypt_source_to_vec;

    // Values of the dictionary, and of a dictionary in it, as their own objects.
    let mut references = aes256_page("test");
    let mut filters = encrypt_dictionary(&mut references)
        .remove(b"CF")
        .unwrap()
        .as_dict()
        .unwrap()
        .clone();
    let filter = references.add_object(filters.remove(b"StdCF").unwrap());
    filters.set("StdCF", filter);
    let filters = references.add_object(filters);
    let owner = encrypt_dictionary(&mut references).remove(b"O").unwrap();
    let owner = references.add_object(owner);
    let encrypt = encrypt_dictionary(&mut references);
    encrypt.set("CF", filters);
    encrypt.set("O", owner);

    // The key of a file without /ID is derived from an empty one.
    let empty = || Object::string_literal("");
    let mut no_id = rc4_page(128, |document| {
        document.trailer.set("ID", vec![empty(), empty()]);
    });
    no_id.trailer.remove(b"ID");

    let mut short_key = rc4_page(40, |_| ());
    let encrypt = encrypt_dictionary(&mut short_key);
    encrypt.set("V", 4);
    encrypt.set("R", 4);
    encrypt.set("StmF", "StdCF");
    encrypt.set("StrF", "StdCF");
    let filter = dictionary! { "CFM" => "V2", "AuthEvent" => "DocOpen", "Length" => 5 };
    encrypt.set("CF", dictionary! { "StdCF" => filter });

    // The length in bytes, not in bits.
    let mut byte_length = aes256_page("test");
    encrypt_dictionary(&mut byte_length).set("Length", 32);

    for (name, document) in [
        ("references", references),
        ("no /ID", no_id),
        ("short key", short_key),
        ("length in bytes", byte_length),
    ] {
        let bytes = saved(document);
        let decrypt =
            |password| decrypt_source_to_vec(bytes.as_slice(), bytes.len() as u64, password);
        let plain = decrypt(Some("test"))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .unwrap();
        let document = Document::load_mem(&plain).unwrap();
        let page = document.page_iter().next().unwrap();
        assert_eq!(
            document.get_page_content(page),
            b"0 0 10 10 re f\n",
            "{name}"
        );
        for password in [Some("Test"), None] {
            let error = decrypt(password).unwrap_err();
            assert_eq!(
                error.downcast_ref::<NativeError>().unwrap().code,
                NativeErrorCode::NeedsPassword,
                "{name}: {password:?}"
            );
        }
    }
}

#[test]
fn a_direct_encrypt_dictionary_opens_with_either_password_only() {
    use crate::decrypt::decrypt_source_to_vec;
    use evb_pdf_wasm_support::{NativeError, NativeErrorCode};

    let bytes = direct_encrypt_dictionary_pdf("test");
    let decrypt = |password| decrypt_source_to_vec(bytes.as_slice(), bytes.len() as u64, password);
    for password in ["test", "reader"] {
        let plain = decrypt(Some(password)).unwrap().unwrap();
        let document = lopdf::Document::load_mem(&plain).unwrap();
        assert!(!document.trailer.has(b"Encrypt"), "{password}");
        let page = document.page_iter().next().unwrap();
        assert_eq!(
            document.get_page_content(page),
            b"0 0 10 10 re f\n",
            "{password}"
        );
    }
    for password in [Some("Test"), Some(""), None] {
        let error = decrypt(password).unwrap_err();
        assert_eq!(
            error.downcast_ref::<NativeError>().unwrap().code,
            NativeErrorCode::NeedsPassword,
            "{password:?}"
        );
    }

    let restricted = direct_encrypt_dictionary_pdf("");
    let opened = decrypt_source_to_vec(restricted.as_slice(), restricted.len() as u64, None);
    assert!(opened.unwrap().is_some());
}

/// A document of `pages` empty pages with these entries in its catalog.
fn paged_document(
    pages: usize,
    add: impl FnOnce(&mut Document, &mut lopdf::Dictionary),
) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let tree = doc.new_object_id();
    let kids: Vec<Object> = (0..pages)
        .map(|_| {
            doc.add_object(dictionary! {
                "Type" => "Page", "Parent" => tree,
                "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
            })
            .into()
        })
        .collect();
    doc.objects.insert(
        tree,
        dictionary! { "Type" => "Pages", "Kids" => kids, "Count" => pages as i64 }.into(),
    );
    let mut catalog = dictionary! { "Type" => "Catalog", "Pages" => tree };
    add(&mut doc, &mut catalog);
    let catalog = doc.add_object(catalog);
    doc.trailer.set("Root", catalog);
    save_doc(&mut doc)
}

fn read_outline(bytes: &[u8]) -> Value {
    let mut session = ViewerSourceSession::persistent(bytes, bytes.len() as u64).unwrap();
    serde_json::from_slice(&session.read_viewer_data(br#"{"kind":"outline"}"#).unwrap()).unwrap()
}

#[test]
fn a_bookmark_that_gives_its_page_by_number_leads_there() {
    let bytes = paged_document(3, |doc, catalog| {
        let outlines = doc.new_object_id();
        let item = |target: Object| {
            dictionary! { "Title" => Object::string_literal("x"), "Parent" => outlines,
            "Dest" => vec![target, Object::Name(b"XYZ".to_vec()), 0.into(), 600.into(), Object::Null] }
        };
        let last = doc.add_object(item(3.into()));
        let mut first = item(1.into());
        first.set("Next", last);
        let first = doc.add_object(first);
        doc.objects.insert(
            outlines,
            dictionary! { "Type" => "Outlines", "First" => first, "Last" => last, "Count" => 2 }
                .into(),
        );
        catalog.set("Outlines", outlines);
    });
    let outline = read_outline(&bytes);
    let items = outline["items"].as_array().unwrap();
    assert_eq!(items[0]["pageIndex"], 1);
    assert_eq!(items[0]["pageYRatio"], 0.25);
    assert_eq!(items[0]["originalDestination"]["sourceTarget"], 1);
    // There is no fourth page.
    assert!(items[1]["pageIndex"].is_null());
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn a_bookmark_of_a_tagged_document_does_not_read_its_structure() {
    let bytes = paged_document(1, |doc, catalog| {
        let root = doc.new_object_id();
        let kids: Vec<Object> = (0..1000)
            .map(|_| {
                doc.add_object(dictionary! { "Type" => "StructElem", "S" => "P", "P" => root })
                    .into()
            })
            .collect();
        let element = kids[0].clone();
        doc.objects.insert(
            root,
            dictionary! { "Type" => "StructTreeRoot", "K" => kids }.into(),
        );
        let outlines = doc.new_object_id();
        let item = doc.add_object(dictionary! {
            "Title" => Object::string_literal("x"), "Parent" => outlines, "SE" => element,
        });
        doc.objects.insert(
            outlines,
            dictionary! { "Type" => "Outlines", "First" => item, "Last" => item, "Count" => 1 }
                .into(),
        );
        catalog.set("Outlines", outlines);
        catalog.set("StructTreeRoot", root);
    });
    crate::pdf_source::reset_source_pdf_loaded_object_count();
    assert_eq!(read_outline(&bytes)["items"][0]["title"], "x");
    let loaded = crate::pdf_source::source_pdf_loaded_object_count();
    assert!(loaded < 20, "read {loaded} objects");
}

#[test]
fn the_last_of_a_repeated_key_counts() {
    use crate::pdf_source::SourcePdf;
    let mut bytes = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (index, body) in [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200.0000001 100] /MediaBox [0 0 300 400] \
         /Rotate 90 /Rotate 0 >>",
    ]
    .iter()
    .enumerate()
    {
        offsets.push(bytes.len());
        bytes.extend(format!("{} 0 obj\n{body}\nendobj\n", index + 1).bytes());
    }
    let xref = bytes.len();
    bytes.extend(b"xref\n0 4\n0000000000 65535 f \n");
    for offset in offsets {
        bytes.extend(format!("{offset:010} 00000 n \n").bytes());
    }
    bytes.extend(format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").bytes());
    let pdf = SourcePdf::open(bytes.as_slice(), bytes.len() as u64).unwrap();
    let page = pdf.document.get_dictionary((3, 0)).unwrap();
    let media: Vec<i64> = page
        .get(b"MediaBox")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|side| side.as_i64().unwrap())
        .collect();
    assert_eq!(media, [0, 0, 300, 400]);
    assert_eq!(page.get(b"Rotate").unwrap().as_i64().unwrap(), 0);
    // The spelling of the number that no longer counts is gone with it.
    assert!(pdf.reals().values().all(|reals| reals.is_empty()));
}

/// Many writers give all pages one list of all pictures. A page takes only its
/// own, also when that list stands beside an ordinary graphics state.
#[test]
fn a_page_takes_only_its_own_pictures_from_a_shared_list() {
    let slice_images = |state: lopdf::Dictionary| {
        let mut doc = Document::with_version("1.7");
        let tree = doc.new_object_id();
        let picture = |doc: &mut Document| {
            doc.add_object(Stream::new(
                dictionary! {
                    "Type" => "XObject", "Subtype" => "Image", "Width" => 1, "Height" => 1,
                    "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8,
                },
                vec![7],
            ))
        };
        let (a, b) = (picture(&mut doc), picture(&mut doc));
        let resources = doc.add_object(dictionary! {
            "XObject" => dictionary! { "A" => a, "B" => b },
            "ExtGState" => dictionary! { "G" => state },
        });
        let content = doc.add_object(Stream::new(dictionary! {}, b"/G gs /A Do".to_vec()));
        let page = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => tree, "Resources" => resources, "Contents" => content,
            "MediaBox" => vec![0.into(), 0.into(), 9.into(), 9.into()],
        });
        doc.objects.insert(
            tree,
            dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 }.into(),
        );
        let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
        doc.trailer.set("Root", catalog);
        let bytes = save_doc(&mut doc);
        let mut session =
            ViewerSourceSession::persistent(bytes.as_slice(), bytes.len() as u64).unwrap();
        let slice = session
            .read_viewer_slice_with_prefix(1, br#"{"intent":"display"}"#, 0)
            .unwrap();
        let slice = Document::load_mem(&slice).unwrap();
        slice
            .objects
            .values()
            .filter_map(|object| object.as_stream().ok())
            .filter(|stream| stream.dict.has(b"ColorSpace"))
            .count()
    };
    assert_eq!(slice_images(dictionary! { "ca" => 0.5_f32 }), 1);
    assert_eq!(slice_images(dictionary! { "SMask" => "None" }), 1);
    // A mask can lead to pictures of its own, so nothing is left out.
    let mask = dictionary! { "SMask" => dictionary! { "S" => "Alpha" } };
    assert_eq!(slice_images(mask), 2);
}

#[test]
fn encrypted_stream_with_wrong_length_recovers_with_eol_and_refuses_dropped_objects() {
    use crate::decrypt::{decrypt_source_to_sink, decrypt_source_to_vec};
    use crate::pdf_source::SourcePdf;
    use evb_pdf_wasm_support::{NativeError, NativeErrorCode};

    fn mutate_first_stream_length(
        bytes: &[u8],
        delta: isize,
        strip_eol_before_endstream: bool,
    ) -> Vec<u8> {
        let mut out = bytes.to_vec();
        let needle = b"/Length ";
        let pos = out
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("stream /Length");
        let start = pos + needle.len();
        let mut end = start;
        while end < out.len() && out[end].is_ascii_digit() {
            end += 1;
        }
        let width = end - start;
        let orig: usize = std::str::from_utf8(&out[start..end])
            .unwrap()
            .parse()
            .unwrap();
        let max_val = 10usize.pow(width as u32) - 1;
        let mutated = if delta < 0 {
            orig.saturating_sub((-delta) as usize).max(1)
        } else {
            orig.saturating_add(delta as usize).min(max_val)
        };
        assert_ne!(mutated, orig, "length mutation must differ from original");
        let replacement = format!("{mutated:0width$}");
        out[start..end].copy_from_slice(replacement.as_bytes());
        if strip_eol_before_endstream {
            // Preserve exact byte length and xref offsets: `\nendstream` -> `endstream `.
            let marker = b"\nendstream";
            let mpos = out[end..]
                .windows(marker.len())
                .position(|w| w == marker)
                .map(|rel| end + rel)
                .expect("EOL before endstream");
            assert!(
                !matches!(out.get(mpos.saturating_sub(1)), Some(b'\r' | b'\n')),
                "ciphertext ended with an EOL byte, which would re-introduce EOL before endstream"
            );
            out[mpos..mpos + marker.len()].copy_from_slice(b"endstream ");
        }
        out
    }

    fn saved_without_trailing_eol_ciphertext(mut make: impl FnMut() -> Document) -> Vec<u8> {
        // AES-256 uses a random IV per encryption; ensure the final ciphertext
        // byte before `\nendstream` is not itself `\r` or `\n` so the no-EOL
        // mutation truly has no EOL preceding `endstream`.
        let marker = b"\nendstream";
        for _ in 0..64 {
            let raw = saved(make());
            let mpos = raw
                .windows(marker.len())
                .position(|w| w == marker)
                .expect("EOL before endstream");
            if !matches!(raw.get(mpos.saturating_sub(1)), Some(b'\r' | b'\n')) {
                return raw;
            }
        }
        panic!("could not generate encrypted stream without trailing EOL byte");
    }

    for (name, raw, password) in [
        (
            "rc4-128",
            saved_without_trailing_eol_ciphertext(|| rc4_page(128, |_| ())),
            Some("test"),
        ),
        (
            "aes-256",
            saved_without_trailing_eol_ciphertext(|| aes256_page("test")),
            Some("test"),
        ),
        (
            "aes-256-empty-user",
            saved_without_trailing_eol_ciphertext(|| aes256_page("")),
            None,
        ),
    ] {
        // 1. With EOL before `endstream`, lopdf recovers the encrypted stream intact;
        //    decryption preserves the page content and rewrites a valid /Length.
        for delta in [-4isize, 3] {
            let mutated = mutate_first_stream_length(&raw, delta, false);
            let plain = decrypt_source_to_vec(mutated.as_slice(), mutated.len() as u64, password)
                .unwrap_or_else(|e| panic!("{name} (eol delta={delta}): {e}"))
                .expect("must decrypt");
            let doc = Document::load_mem(&plain).unwrap();
            let page = doc.page_iter().next().unwrap();
            assert_eq!(
                doc.get_page_content(page),
                b"0 0 10 10 re f\n",
                "{name} (eol delta={delta}) must keep page content intact"
            );
            SourcePdf::open_append_base(plain.as_slice(), plain.len() as u64)
                .unwrap_or_else(|e| panic!("{name} decrypted copy must be appendable: {e}"));
        }

        // 2. Without EOL before `endstream` (permitted by PDF 1.7 §7.3.8.1 and emitted by qpdf),
        //    lopdf cannot recover the wrong-/Length stream and skips the object. Decryption must
        //    refuse with CorruptXref instead of silently emitting a blank page.
        for delta in [-4isize, 3] {
            let mutated = mutate_first_stream_length(&raw, delta, true);
            let err = decrypt_source_to_vec(mutated.as_slice(), mutated.len() as u64, password)
                .expect_err(&format!(
                    "{name} (no-eol delta={delta}) must refuse dropped encrypted content stream"
                ));
            assert_eq!(
                err.downcast_ref::<NativeError>().unwrap().code,
                NativeErrorCode::CorruptXref,
                "{name} (no-eol delta={delta}): {err}"
            );
            let mut sink = Vec::new();
            let sink_err = decrypt_source_to_sink(
                mutated.as_slice(),
                mutated.len() as u64,
                password,
                &mut sink,
            )
            .expect_err(&format!(
                "{name} sink (no-eol delta={delta}) must refuse dropped encrypted content stream"
            ));
            assert_eq!(
                sink_err.downcast_ref::<NativeError>().unwrap().code,
                NativeErrorCode::CorruptXref,
                "{name} sink (no-eol delta={delta}): {sink_err}"
            );
        }
    }
}
