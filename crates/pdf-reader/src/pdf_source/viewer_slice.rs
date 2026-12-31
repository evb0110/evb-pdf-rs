//! Range-backed extraction of a single self-contained PDF page for supplemental
//! tile rendering of content unsupported by the main display list.
//!
//! Reads only the cross-reference index, the requested page's branch, inherited
//! geometry/resources, paint-relevant subgraphs, optional content, and output
//! intents via `TargetedLoader`. A bounded scan of the page program can exclude
//! unused sibling images. Binary resources stay as unread ranges until
//! admitted under `max_bytes` and streamed directly into a bounded writer.

use super::ViewerSourceSession;
use super::{appearances, layers, ViewerIndexes};
use crate::load_policy::{MAX_PDF_OBJECTS, MAX_PDF_STRUCTURAL_NESTING};
use crate::page_geometry::materialize_inherited_page_properties;
use crate::pdf_source::{corrupt, ByteSource, ReadPolicy, TargetedLoader};
use crate::pdf_writer::write_document;
use crate::pdf_writer::BoundedPdfWriter;
use crate::types::{domain_error, PdfObjectSource, Result, PDF_REFERENCE_LIMIT};
use evb_pdf_wasm_support::{NativeError, NativeErrorCode};
use lopdf::{dictionary, Dictionary, Document, Object, ObjectId, Stream, StringFormat};
use std::collections::{HashMap, HashSet};
use std::error::Error;

#[path = "viewer_jpx.rs"]
mod jpx;
#[path = "viewer_knockout.rs"]
mod knockout;
#[path = "viewer_packed_scan.rs"]
pub mod packed_scan;

const SLICE_CATALOG_ID: ObjectId = (1, 0);
const SLICE_PAGES_ID: ObjectId = (2, 0);
const SLICE_PAGE_ID: ObjectId = (3, 0);
const FIRST_COPIED_OBJECT_NUMBER: u32 = 4;
// An upper bound on compressed input work, never an allocation size.
const MAX_FILE_SCAN_BYTES: u64 = 320 << 20;

/// Physical lower bound on bytes per emitted indirect object (header + body +
/// endobj + 20-byte xref entry is >= 35 bytes); used as a fast DoS cap during
/// discovery before serialization.
const MIN_BYTES_PER_INDIRECT_OBJECT: usize = 16;

const INHERITABLE_GEOMETRY_KEYS: &[&[u8]] = &[b"MediaBox", b"CropBox", b"Rotate"];

const DIRECT_PAINT_PAGE_KEYS: &[&[u8]] = &[
    b"Contents",
    b"Group",
    b"UserUnit",
    b"BleedBox",
    b"TrimBox",
    b"ArtBox",
];

/// ISO 32000-1 Table 33: complete set of standard `/Resources` dictionary keys.
const RESOURCE_CATEGORY_KEYS: &[&[u8]] = &[
    b"ExtGState",
    b"ColorSpace",
    b"Pattern",
    b"Shading",
    b"XObject",
    b"Font",
    b"ProcSet",
    b"Properties",
];

/// ISO 32000-1 Table 100: Optional Content configuration dictionary (`/D`) keys.
const OC_CONFIG_KEYS: &[&[u8]] = &[
    b"Name",
    b"Creator",
    b"BaseState",
    b"ON",
    b"OFF",
    b"Intent",
    b"AS",
    b"Order",
    b"ListMode",
    b"RBGroups",
    b"Locked",
];

/// Object `/Type` values that must never be admitted into a single-page paint
/// slice (prevents pulling in other pages, page-tree nodes, annotations,
/// interactive actions, navigation, structure trees, or XMP metadata).
const FORBIDDEN_OBJECT_TYPES: &[&[u8]] = &[
    b"Page",
    b"Pages",
    b"Catalog",
    b"Annot",
    b"Action",
    b"Outlines",
    b"Outline",
    b"StructTreeRoot",
    b"StructElem",
    b"Metadata",
    b"Threads",
    b"Bead",
    b"Sig",
    b"ObjStm",
    b"XRef",
];

/// Keys stripped from stream dictionaries and typed PDF dictionaries so
/// metadata, interactive hooks, structure links, and page-tree backlinks are
/// neither loaded nor emitted. Never applied to arbitrary resource-name maps
/// (such as `/Resources /Font` or Type 3 `/CharProcs`).
const STRIPPED_NON_PAINT_KEYS: &[&[u8]] = &[
    b"Parent",
    b"Annots",
    b"AA",
    b"OpenAction",
    b"JS",
    b"JavaScript",
    b"Metadata",
    b"PieceInfo",
    b"LastModified",
    b"StructParent",
    b"StructParents",
    b"StructTreeRoot",
    b"Outlines",
    b"AcroForm",
    b"Thumb",
    b"Threads",
    b"PageLabels",
    b"ViewerPreferences",
    b"OPI",
    b"Measure",
    b"PTData",
];

/// Tells the renderer that the page lacks something. The page dictionary of a
/// slice holds known keys only, so a file cannot set it.
const PARTIAL_PAGE: &str = "EVBPartial";

#[derive(Clone, Copy, PartialEq, Eq)]
enum VisitKind {
    General,
    Resources,
    OcConfig,
}

fn slice_too_large(max_bytes: usize) -> Box<dyn Error> {
    domain_error(
        NativeErrorCode::TooLarge,
        format!("Viewer page slice exceeds the {max_bytes}-byte admission ceiling"),
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageSlice {
    pub bytes: Vec<u8>,
    pub complete: bool,
}

/// Extracts 1-based `page_number` from `source` (`len` bytes) into a
/// self-contained single-page PDF byte vector bounded by `max_bytes`.
pub fn read_viewer_page_slice<S: ByteSource>(
    source: S,
    len: u64,
    page_number: u32,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let mut session = ViewerSourceSession::request(source, len)?;
    read_selected_page_slice(
        &session.source,
        len,
        &mut session.indexes,
        page_number,
        max_bytes,
        0,
        &appearances::ReaderSliceOptions::default(),
    )
    .map(|s| s.bytes)
}

/// Byte range for the one image omitted from a desktop render-only slice.
/// The range and renumbered object ID come from the reader's own graph walk.
/// A PDF cannot supply a path, offset or external stream via a dictionary.
#[derive(Debug, Clone, Copy)]
pub struct FileScan {
    pub object: u32,
    pub offset: u64,
    pub len: u64,
}

fn file_scan_candidate(dict: &Dictionary) -> bool {
    let filter = match dict.get(b"Filter") {
        Ok(Object::Array(filters)) if filters.len() == 1 => &filters[0],
        Ok(filter) => filter,
        Err(_) => return false,
    };
    dict.get(b"Subtype").and_then(Object::as_name).ok() == Some(b"Image".as_slice())
        && filter.as_name().ok() == Some(b"FlateDecode".as_slice())
}

pub fn read_selected_page_slice<B: ByteSource + ?Sized>(
    source: &B,
    len: u64,
    indexes: &mut ViewerIndexes,
    page_number: u32,
    max_bytes: usize,
    prefix_len: usize,
    options: &impl appearances::SliceHooks,
) -> Result<PageSlice> {
    if max_bytes == 0 {
        return Err(slice_too_large(max_bytes));
    }
    let max_slice_objects = (max_bytes / MIN_BYTES_PER_INDIRECT_OBJECT).min(MAX_PDF_OBJECTS);
    if max_slice_objects < 3 {
        return Err(slice_too_large(max_bytes));
    }

    let file_scan = options.file_scan();
    // Keep streaming large Flate images even when this host could copy them.
    let inline = max_bytes.min(appearances::MAX_SLICE_BYTES);
    if let Some(output) = file_scan {
        output.set(None);
    }
    let mut candidate = None;
    // Whether something the page needs is unreadable and left out of the slice.
    let mut partial = !options.prior_complete();
    let (catalog_dict, mut page_dict, admitted, alias_map, forbidden_ids, parts) = {
        let page_tree = indexes.page_tree_cache(ReadPolicy::Display);
        let (reader, index, object_streams) = indexes.reader(source, len, ReadPolicy::Display)?;
        let mut target = TargetedLoader::sharing_object_streams(&reader, index, object_streams);
        let (verified_page_id, raw_ancestors) =
            target.load_verified_viewer_page_branch(page_number, &page_tree)?;
        // The page itself is sound. One unreadable font or picture of it is no
        // reason to show nothing.
        target.loader.skip_malformed = true;

        let mut alias_map: HashMap<ObjectId, Option<ObjectId>> = HashMap::new();
        let mut forbidden_ids: HashSet<ObjectId> = HashSet::new();

        let root_id = target
            .document
            .trailer
            .get(b"Root")?
            .as_reference()
            .map_err(|_| corrupt("PDF trailer /Root must be an indirect reference"))?;
        let catalog_id =
            resolve_alias_strict(&mut target, root_id, &mut alias_map, &forbidden_ids)?
                .ok_or_else(|| corrupt("PDF catalog object is missing or null"))?;
        let resolved_page_id = resolve_alias_strict(
            &mut target,
            verified_page_id,
            &mut alias_map,
            &forbidden_ids,
        )?
        .ok_or_else(|| corrupt("Selected PDF page object is missing or null"))?;

        let mut resolved_ancestors = Vec::with_capacity(raw_ancestors.len());
        for &ancestor_id in &raw_ancestors {
            let resolved =
                resolve_alias_strict(&mut target, ancestor_id, &mut alias_map, &forbidden_ids)?
                    .ok_or_else(|| corrupt("PDF page tree ancestor is missing or null"))?;
            resolved_ancestors.push(resolved);
        }

        preload_inherited_page_keys(
            &mut target,
            resolved_page_id,
            &resolved_ancestors,
            &mut alias_map,
            &forbidden_ids,
        )?;

        let mut page_dict = Dictionary::new();
        materialize_inherited_page_properties(
            &target.document,
            resolved_page_id,
            &mut page_dict,
            Some(&resolved_ancestors),
        )?;
        if page_dict
            .get_deref(b"Resources", &target.document)
            .is_ok_and(|value| !matches!(value, Object::Dictionary(_) | Object::Null))
        {
            page_dict.remove(b"Resources");
            partial = true;
        }

        // Copy only direct non-inheritable paint-relevant page keys (never
        // clone the full page dictionary, which may carry a large inline /Annots
        // or a foreign /EVBPartial entry).
        {
            let source_page = target.document.get_dictionary(resolved_page_id)?;
            for &key in DIRECT_PAINT_PAGE_KEYS {
                if let Ok(value) = source_page.get(key) {
                    if !matches!(value, Object::Null) {
                        page_dict.set(key.to_vec(), value.clone());
                    }
                }
            }
        }

        // Now that the page branch has been materialized, forbid re-entering
        // the original catalog, page-tree ancestors, or source page object.
        forbidden_ids.insert(root_id);
        forbidden_ids.insert(catalog_id);
        forbidden_ids.insert(verified_page_id);
        forbidden_ids.insert(resolved_page_id);
        for &id in raw_ancestors.iter().chain(resolved_ancestors.iter()) {
            forbidden_ids.insert(id);
        }
        if let Ok(Object::Reference(pages_ref)) =
            target.document.get_dictionary(catalog_id)?.get(b"Pages")
        {
            forbidden_ids.insert(*pages_ref);
        }

        options.select(&mut target, resolved_page_id, page_number, &mut page_dict)?;
        let streams = validate_page_contents(
            &mut target,
            &mut page_dict,
            &mut alias_map,
            &forbidden_ids,
            &mut partial,
        )?;
        // A single-annotation slice has no page content. Delete-only edits
        // remove annotations before scanning so unused shared images can be
        // pruned; append/replace edits import writer appearances afterward
        // that may inherit page resources, so keep every page XObject then.
        let inherited = !target
            .document
            .get_dictionary(resolved_page_id)?
            .has(b"Resources");
        if !options.has_added_appearances() && (!streams.is_empty() || (inherited && !partial)) {
            if let Some(resources) = scan_image_resources(
                &mut target,
                &page_dict,
                &streams,
                inherited,
                &mut alias_map,
                &forbidden_ids,
                max_bytes,
            ) {
                page_dict.set("Resources", resources);
            }
        }

        let mut pending: Vec<(ObjectId, VisitKind)> = Vec::new();
        let catalog_dict = build_sanitized_catalog(
            &mut target,
            catalog_id,
            &mut alias_map,
            &forbidden_ids,
            &mut pending,
        )?;

        sanitize_and_collect_root_page(&mut page_dict, &forbidden_ids, &mut pending)?;

        let mut admitted: Vec<ObjectId> = Vec::new();
        let mut admitted_set: HashSet<ObjectId> = HashSet::new();
        let mut admitted_stream_bytes: u64 = 0;

        while let Some((raw_id, mut kind)) = pending.pop() {
            if forbidden_ids.contains(&raw_id) {
                continue;
            }
            let Some(terminal_id) =
                resolve_alias_strict(&mut target, raw_id, &mut alias_map, &forbidden_ids)?
            else {
                continue;
            };
            if forbidden_ids.contains(&terminal_id) || admitted_set.contains(&terminal_id) {
                continue;
            }
            if is_forbidden_object(&mut target, terminal_id, &mut alias_map, &forbidden_ids)? {
                forbidden_ids.insert(terminal_id);
                alias_map.insert(raw_id, None);
                alias_map.insert(terminal_id, None);
                continue;
            }

            match kind {
                VisitKind::Resources
                    if !matches!(
                        target.document.objects.get(&terminal_id),
                        Some(Object::Dictionary(_))
                    ) =>
                {
                    // The form or font draws what it can without them.
                    kind = VisitKind::General;
                    partial = true;
                }
                VisitKind::OcConfig
                    if !matches!(
                        target.document.objects.get(&terminal_id),
                        Some(Object::Dictionary(_))
                    ) =>
                {
                    return Err(corrupt("PDF catalog /OCProperties /D must be a dictionary"));
                }
                _ => {}
            }

            if matches!(
                target.document.objects.get(&terminal_id),
                Some(Object::Stream(_))
            ) {
                check_stream_supported(&mut target, terminal_id, &mut alias_map, &forbidden_ids)?;
                let (offset, stream_len) = target
                    .loader
                    .streams
                    .get(&terminal_id)
                    .copied()
                    .ok_or_else(|| {
                        domain_error(
                            NativeErrorCode::CorruptXref,
                            "PDF stream is not backed by a readable byte range",
                        )
                    })?;
                if offset.checked_add(stream_len).is_none_or(|end| end > len) {
                    return Err(domain_error(
                        NativeErrorCode::CorruptXref,
                        "PDF stream byte range exceeds source length",
                    ));
                }
                // Retain at most one large image range as a candidate. All
                // other streams and the slice itself keep their normal bounds.
                if file_scan.is_some()
                    && candidate.is_none()
                    && stream_len > (inline / 2) as u64
                    && stream_len <= MAX_FILE_SCAN_BYTES
                    && file_scan_candidate(
                        &target.document.get_object(terminal_id)?.as_stream()?.dict,
                    )
                {
                    candidate = Some(terminal_id);
                } else {
                    admitted_stream_bytes = admitted_stream_bytes
                        .checked_add(stream_len)
                        .ok_or_else(|| slice_too_large(max_bytes))?;
                    if admitted_stream_bytes > max_bytes as u64 {
                        return Err(slice_too_large(max_bytes));
                    }
                }
            }

            // 3 synthetic root objects (Catalog, Pages, Page) + admitted objects.
            let next_object_count = admitted.len().saturating_add(4);
            if next_object_count > max_slice_objects {
                return Err(slice_too_large(max_bytes));
            }
            admitted_set.insert(terminal_id);
            admitted.push(terminal_id);

            if let Some(object) = target.document.objects.get_mut(&terminal_id) {
                sanitize_and_collect_object(object, kind, &forbidden_ids, &mut pending)?;
            }
        }

        partial |=
            target.loader.skipped || target.loader.unverified_extent || index.unverified_extent;
        (
            catalog_dict,
            page_dict,
            admitted,
            alias_map,
            forbidden_ids,
            target.into_parts(),
        )
    };

    if partial {
        page_dict.set(PARTIAL_PAGE, true);
    }

    let mut source_objects = parts.document.objects;
    let source_streams = parts.streams;

    let mut id_map: HashMap<ObjectId, ObjectId> = HashMap::with_capacity(admitted.len());
    let mut output_streams: HashMap<ObjectId, (u64, u64)> = HashMap::new();
    for (idx, &src_id) in admitted.iter().enumerate() {
        let new_num = FIRST_COPIED_OBJECT_NUMBER
            .checked_add(u32::try_from(idx).map_err(|_| slice_too_large(max_bytes))?)
            .ok_or_else(|| slice_too_large(max_bytes))?;
        let new_id = (new_num, 0);
        id_map.insert(src_id, new_id);
        if let Some(&(offset, stream_len)) = source_streams.get(&src_id) {
            if stream_len > 0 {
                output_streams.insert(new_id, (offset, stream_len));
            }
        }
    }

    let mut slice_doc = Document::with_version(parts.document.version);
    slice_doc.max_id = FIRST_COPIED_OBJECT_NUMBER
        .saturating_sub(1)
        .saturating_add(admitted.len() as u32);

    // Rewrite source references BEFORE installing the synthetic slice root IDs.
    let mut catalog_obj = Object::Dictionary(catalog_dict);
    rewrite_references_in_place(&mut catalog_obj, &alias_map, &id_map, &forbidden_ids)?;
    if let Object::Dictionary(ref mut dict) = catalog_obj {
        dict.set("Type", "Catalog");
        dict.set("Pages", SLICE_PAGES_ID);
    }

    let mut page_obj = Object::Dictionary(page_dict);
    rewrite_references_in_place(&mut page_obj, &alias_map, &id_map, &forbidden_ids)?;
    if let Object::Dictionary(ref mut dict) = page_obj {
        dict.set("Type", "Page");
        dict.set("Parent", SLICE_PAGES_ID);
    }

    let pages_obj = Object::Dictionary(dictionary! {
        "Type" => "Pages",
        "Kids" => vec![Object::Reference(SLICE_PAGE_ID)],
        "Count" => 1_i64,
    });

    slice_doc.objects.insert(SLICE_CATALOG_ID, catalog_obj);
    slice_doc.objects.insert(SLICE_PAGES_ID, pages_obj);
    slice_doc.objects.insert(SLICE_PAGE_ID, page_obj);

    for src_id in admitted {
        let new_id = id_map[&src_id];
        let mut object = source_objects.remove(&src_id).ok_or_else(|| {
            corrupt(format!(
                "Admitted PDF object {}R{} disappeared before serialization",
                src_id.0, src_id.1
            ))
        })?;
        rewrite_references_in_place(&mut object, &alias_map, &id_map, &forbidden_ids)?;
        slice_doc.objects.insert(new_id, object);
    }

    slice_doc.trailer = dictionary! {
        "Root" => SLICE_CATALOG_ID,
    };

    packed_scan::tile_oversized_bilevel_scan(
        &source,
        &mut slice_doc,
        SLICE_PAGE_ID,
        &mut output_streams,
        max_bytes,
        options.large_packed_scans(),
        file_scan.is_some(),
    )?;

    options.apply_edits(&mut slice_doc, SLICE_PAGE_ID, max_bytes)?;

    layers::apply_slice_layers(
        &mut slice_doc,
        SLICE_CATALOG_ID,
        SLICE_PAGE_ID,
        options.layer_config(),
    )?;

    options.flatten_appearances(&mut slice_doc, SLICE_PAGE_ID, &output_streams)?;

    knockout::clip_knockout_fills(&source, &mut slice_doc, &mut output_streams);

    let write = |streams: &HashMap<_, _>, max_bytes| {
        write_slice(
            &source,
            &slice_doc,
            streams,
            max_bytes,
            prefix_len,
            slice_too_large,
        )
    };
    // Never divert an existing success. write_slice checks total payload
    // before allocating the output, including for incompressible scans.
    let finish = |bytes| PageSlice {
        bytes,
        complete: !partial,
    };
    let result = write(
        &output_streams,
        if candidate.is_some() {
            inline
        } else {
            max_bytes
        },
    );
    let (Some(output), Some(id)) = (file_scan, candidate.and_then(|id| id_map.get(&id))) else {
        return result.map(finish);
    };
    if !matches!(&result, Err(e) if e.downcast_ref::<NativeError>()
        .is_some_and(|e| e.code == NativeErrorCode::TooLarge))
    {
        return result.map(finish);
    }
    let Some((offset, len)) = output_streams.remove(id) else {
        return result.map(finish);
    };
    let bytes = write(&output_streams, max_bytes)?;
    output.set(Some(FileScan {
        object: id.0,
        offset,
        len,
    }));
    Ok(finish(bytes))
}

pub(super) fn decoded_stream<S: ByteSource>(
    source: &S,
    doc: &Document,
    streams: &HashMap<ObjectId, (u64, u64)>,
    id: ObjectId,
    limit: usize,
) -> Option<Vec<u8>> {
    let raw = read_stream_raw(source, doc, streams, id, limit).ok()?;
    let dict = &doc.get_object(id).ok()?.as_stream().ok()?.dict;
    if !dict.has(b"Filter") {
        return Some(raw);
    }
    crate::load_policy::decompressed_stream_with_limit_in_document(
        doc,
        &Stream::new(dict.clone(), raw),
        limit,
    )
    .ok()
}

fn read_stream_raw<S: ByteSource>(
    source: &S,
    doc: &Document,
    streams: &HashMap<ObjectId, (u64, u64)>,
    id: ObjectId,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let stream = doc.get_object(id)?.as_stream()?;
    if !stream.content.is_empty() {
        return (stream.content.len() <= max_bytes)
            .then(|| stream.content.clone())
            .ok_or_else(|| {
                domain_error(
                    NativeErrorCode::TooLarge,
                    "PDF stream exceeds slice ceiling",
                )
            });
    }
    let Some(&(offset, len)) = streams.get(&id) else {
        return Ok(Vec::new());
    };
    if len > max_bytes as u64 {
        return Err(domain_error(
            NativeErrorCode::TooLarge,
            "PDF stream exceeds slice ceiling",
        ));
    }
    let mut buf = vec![0u8; len as usize];
    source.read_at(offset, &mut buf)?;
    Ok(buf)
}

fn resolved_entry<'a>(doc: &'a Document, dict: &'a Dictionary, key: &[u8]) -> Option<&'a Object> {
    doc.resolved(dict.get(key).ok()?).ok()
}
fn entry_name<'a>(doc: &'a Document, dict: &'a Dictionary, key: &[u8]) -> Option<&'a [u8]> {
    resolved_entry(doc, dict, key)?.as_name().ok()
}
fn entry_bool(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<bool> {
    resolved_entry(doc, dict, key)?.as_bool().ok()
}

/// Page and stamp slices use the same frame, stream ranges, and size accounting.
/// Only stream payloads can reject an input here. The estimate for dictionaries,
/// object wrappers and the xref is a capacity hint, never an admission decision.
pub fn write_slice<S: ByteSource>(
    source: &S,
    doc: &Document,
    streams: &HashMap<ObjectId, (u64, u64)>,
    max_bytes: usize,
    prefix_len: usize,
    too_large: fn(usize) -> Box<dyn Error>,
) -> Result<Vec<u8>> {
    let mut payload = 0u64;
    let mut overhead = 128usize;
    for (id, object) in &doc.objects {
        if let Object::Stream(stream) = object {
            let length = match streams.get(id) {
                Some((_, len)) if stream.content.is_empty() => *len,
                _ => stream.content.len() as u64,
            };
            payload = payload.saturating_add(length);
            if payload > max_bytes as u64 {
                return Err(too_large(max_bytes));
            }
        }
        if overhead < max_bytes {
            overhead = overhead
                .saturating_add(48)
                .saturating_add(estimated_object_bytes(object));
        }
    }
    let hint = (payload as usize).saturating_add(overhead);
    let mut writer = BoundedPdfWriter::with_prefix_and_capacity(max_bytes, prefix_len, hint);
    let plain = jpx::SliceStream::original(source);
    let rgb = jpx::rgb_streams(source, doc, streams)?;
    let result = write_document(
        doc,
        |id| {
            streams
                .get(&id)
                .map(|&(start, len)| (rgb.get(&id).unwrap_or(&plain), start, len))
        },
        |_, _, _| None,
        &mut writer,
    )
    .map(|_| ());
    if writer.limit_exceeded {
        return Err(too_large(max_bytes));
    }
    result?;
    Ok(writer.bytes)
}

// Walk only direct objects, whose nesting is bounded by the source parser.
// Indirect references are counted separately by the outer document loop.
fn estimated_object_bytes(object: &Object) -> usize {
    fn dictionary_bytes(dict: &Dictionary) -> usize {
        dict.iter().fold(4usize, |sum, (key, value)| {
            sum.saturating_add(key.len() + 4)
                .saturating_add(estimated_object_bytes(value))
        })
    }
    match object {
        Object::Null | Object::Boolean(_) => 6,
        Object::Integer(-999..=9999) => 5,
        Object::Integer(_) => 12,
        Object::Real(_) | Object::Reference(_) => 16,
        Object::Name(name) => name.len() + 4,
        Object::String(bytes, StringFormat::Hexadecimal) => {
            bytes.len().saturating_mul(2).saturating_add(2)
        }
        Object::String(bytes, StringFormat::Literal) => bytes.len() + 8,
        Object::Array(items) => items.iter().fold(items.len() + 2, |sum, item| {
            sum.saturating_add(estimated_object_bytes(item))
        }),
        Object::Dictionary(dict) => dictionary_bytes(dict),
        Object::Stream(stream) => dictionary_bytes(&stream.dict).saturating_add(32),
    }
}

/// Resolves an indirect reference chain starting at `start` strictly, failing
/// on alias cycles or chains exceeding `PDF_REFERENCE_LIMIT`. Returns `Ok(None)`
/// when the chain targets a forbidden ID, `null`, or a free/missing object.
fn resolve_alias_strict<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    start: ObjectId,
    alias_map: &mut HashMap<ObjectId, Option<ObjectId>>,
    forbidden_ids: &HashSet<ObjectId>,
) -> Result<Option<ObjectId>> {
    if forbidden_ids.contains(&start) {
        return Ok(None);
    }
    if let Some(&cached) = alias_map.get(&start) {
        return Ok(cached.filter(|id| !forbidden_ids.contains(id)));
    }

    let mut current = start;
    let mut hops: Vec<ObjectId> = Vec::new();
    for _ in 0..PDF_REFERENCE_LIMIT {
        if forbidden_ids.contains(&current) {
            for hop in hops {
                alias_map.insert(hop, None);
            }
            alias_map.insert(current, None);
            return Ok(None);
        }
        if let Some(&cached) = alias_map.get(&current) {
            let resolved = cached.filter(|id| !forbidden_ids.contains(id));
            for hop in hops {
                alias_map.insert(hop, resolved);
            }
            return Ok(resolved);
        }
        if hops.contains(&current) {
            return Err(corrupt("PDF indirect reference chain contains a cycle"));
        }
        hops.push(current);
        target.ensure_object(current)?;
        match target.document.objects.get(&current) {
            Some(Object::Reference(next_id)) => current = *next_id,
            Some(Object::Null) | None => {
                for hop in hops {
                    alias_map.insert(hop, None);
                }
                return Ok(None);
            }
            Some(_) => {
                for hop in hops {
                    alias_map.insert(hop, Some(current));
                }
                return Ok(Some(current));
            }
        }
    }
    Err(corrupt(
        "PDF reference chain exceeded the dereference limit",
    ))
}

fn preload_direct_key_elements<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    value: &Object,
    alias_map: &mut HashMap<ObjectId, Option<ObjectId>>,
    forbidden_ids: &HashSet<ObjectId>,
) -> Result<bool> {
    let mut stack: Vec<(Object, usize)> = vec![(value.clone(), 0)];
    let mut root_non_null = false;
    let mut first = true;
    while let Some((current, depth)) = stack.pop() {
        if depth > MAX_PDF_STRUCTURAL_NESTING {
            return Err(corrupt("PDF page geometry nesting exceeded limit"));
        }
        let resolved_obj = match current {
            Object::Reference(id) => {
                match resolve_alias_strict(target, id, alias_map, forbidden_ids)? {
                    Some(terminal) => target.document.objects.get(&terminal).cloned(),
                    None => None,
                }
            }
            Object::Null => None,
            other => Some(other),
        };
        let Some(obj) = resolved_obj else {
            first = false;
            continue;
        };
        if first {
            root_non_null = true;
            first = false;
        }
        if let Object::Array(items) = obj {
            for item in items {
                if matches!(item, Object::Reference(_) | Object::Array(_)) {
                    stack.push((item, depth + 1));
                }
            }
        }
    }
    Ok(root_non_null)
}

/// Loads only the winning inherited values for `MediaBox`, `CropBox`, `Rotate`,
/// and `Resources` bottom-up along the verified branch, never loading shadowed
/// ancestor `/Resources` or following `/Parent`.
fn preload_inherited_page_keys<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    resolved_page_id: ObjectId,
    resolved_ancestors: &[ObjectId],
    alias_map: &mut HashMap<ObjectId, Option<ObjectId>>,
    forbidden_ids: &HashSet<ObjectId>,
) -> Result<()> {
    for &key in INHERITABLE_GEOMETRY_KEYS {
        for node_id in
            std::iter::once(resolved_page_id).chain(resolved_ancestors.iter().rev().copied())
        {
            let value = target
                .document
                .get_dictionary(node_id)?
                .get(key)
                .ok()
                .cloned();
            let Some(value) = value else {
                continue;
            };
            if preload_direct_key_elements(target, &value, alias_map, forbidden_ids)? {
                break;
            }
        }
    }

    for node_id in std::iter::once(resolved_page_id).chain(resolved_ancestors.iter().rev().copied())
    {
        let value = target
            .document
            .get_dictionary(node_id)?
            .get(b"Resources")
            .ok()
            .cloned();
        let Some(value) = value else {
            continue;
        };
        match value {
            Object::Null => continue,
            Object::Reference(id) => {
                let Some(terminal) = resolve_alias_strict(target, id, alias_map, forbidden_ids)?
                else {
                    continue;
                };
                match target.document.objects.get(&terminal) {
                    Some(Object::Null) | None => continue,
                    Some(_) => break,
                }
            }
            _ => break,
        }
    }
    Ok(())
}

// Bounds on the optional scan only. Larger programs use the full graph.
const MAX_SCAN_STREAMS: usize = 32;
const MAX_SCAN_BYTES: usize = 256 * 1024;

/// A graphics state can select another program through a font or a soft mask.
fn check_scan_states(
    resources: &Dictionary,
    mut resolve: impl FnMut(&Object) -> Option<Object>,
) -> Option<()> {
    if let Ok(states) = resources.get(b"ExtGState") {
        let states = resolve(states)?;
        let states = states.as_dict().ok()?;
        if states.len() > 256 {
            return None;
        }
        for (_, state) in states {
            let state = resolve(state)?;
            let state = state.as_dict().ok()?;
            let masks = match state.get(b"SMask") {
                Ok(mask) => !matches!(resolve(mask)?, Object::Name(name) if name == b"None"),
                Err(_) => false,
            };
            if masks || state.has(b"Font") {
                return None;
            }
        }
    }
    Some(())
}

/// A book of scans may put all of its images in one inherited dictionary.
/// Only narrow the page-local copy if every possible Do is accounted for.
/// Declining this optimization leaves the original graph walk in charge.
fn scan_image_resources<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    page: &Dictionary,
    streams: &[ObjectId],
    inherited: bool,
    aliases: &mut HashMap<ObjectId, Option<ObjectId>>,
    forbidden: &HashSet<ObjectId>,
    max_bytes: usize,
) -> Option<Dictionary> {
    // Inherited resources are already loaded. Avoid cloning large font
    // dictionaries on pages with no image or Form resources.
    let raw = page
        .get_deref(b"Resources", &target.document)
        .ok()?
        .as_dict()
        .ok()?;
    if !raw.has(b"XObject") {
        return None;
    }
    let appearances = inheriting_appearance_streams(target, page, aliases, forbidden)?;
    if streams.len() + appearances.len() > MAX_SCAN_STREAMS {
        return None;
    }

    // Both these dictionaries become direct objects in the slice. Apply
    // the same reference exclusions as the ordinary graph walk first.
    let mut resolve = |value: &Object| match value {
        Object::Reference(id) => {
            let id = resolve_alias_strict(target, *id, aliases, forbidden).ok()??;
            if is_forbidden_object(target, id, aliases, forbidden).ok()? {
                return None;
            }
            target.document.objects.get(&id).cloned()
        }
        value => Some(value.clone()),
    };
    let Object::Dictionary(mut resources) = resolve(page.get(b"Resources").ok()?)? else {
        return None;
    };
    let Object::Dictionary(images) = resolve(resources.get(b"XObject").ok()?)? else {
        return None;
    };
    if images.is_empty() || images.len() > 16_384 || (!inherited && images.len() == 1) {
        return None;
    }
    if let Ok(group) = page.get(b"Group") {
        if resolve(group)?.as_dict().ok()?.has(b"Resources") {
            return None;
        }
    }
    check_scan_states(&resources, &mut resolve)?;
    for key in [b"Pattern".as_slice(), b"Shading"] {
        if let Ok(value) = resources.get(key) {
            if !resolve(value)?.as_dict().ok()?.is_empty() {
                return None;
            }
        }
    }
    if let Ok(fonts) = resources.get(b"Font") {
        let Object::Dictionary(fonts) = resolve(fonts)? else {
            return None;
        };
        if fonts.len() > 64 {
            return None;
        }
        for (_, font) in &fonts {
            let Object::Dictionary(font) = resolve(font)? else {
                return None;
            };
            if font.has(b"Resources")
                || font.has(b"CharProcs")
                || !matches!(
                    resolve(font.get(b"Subtype").ok()?)?.as_name().ok()?,
                    b"Type1" | b"MMType1" | b"TrueType" | b"Type0"
                )
            {
                return None;
            }
        }
    }

    let names = painted_image_names(target, streams, &appearances, max_bytes)?;
    // A text-only page can inherit the sole scan drawn by its neighbour.
    if (!inherited && names.is_empty()) || names.len() >= images.len() {
        return None;
    }
    let mut used = Dictionary::new();
    for (name, value) in &images {
        if !names.contains(name) {
            continue;
        }
        let Object::Stream(image) = target.ensure_resolved_object(value.clone()).ok()? else {
            return None;
        };
        let subtype = target
            .ensure_resolved_object(image.dict.get(b"Subtype").ok()?.clone())
            .ok()?;
        if image.dict.has(b"Resources") || subtype.as_name().ok()? != b"Image" {
            return None;
        }
        used.set(name.clone(), value.clone());
    }
    if used.len() != names.len() {
        return None;
    }
    resources.set("XObject", used);
    Some(resources)
}

/// The selected appearance streams that can paint the page's XObjects: those
/// without an XObject dictionary of their own fall back to the page's
/// resources. Declines (`None`) when an appearance cannot be read, names the
/// page's own resource objects, or carries a transparency group with
/// resources, so the page keeps every image.
fn inheriting_appearance_streams<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    page: &Dictionary,
    aliases: &mut HashMap<ObjectId, Option<ObjectId>>,
    forbidden: &HashSet<ObjectId>,
) -> Option<Vec<ObjectId>> {
    let Ok(annots) = page.get(b"Annots") else {
        return Some(Vec::new());
    };
    // The value behind `value`'s references: `Some(None)` for a null target,
    // `None` when the chain cannot be followed.
    let resolve = |target: &mut TargetedLoader<'_, '_, S>,
                   aliases: &mut HashMap<ObjectId, Option<ObjectId>>,
                   value: &Object| match value {
        Object::Reference(id) => {
            let id = resolve_alias_strict(target, *id, aliases, forbidden).ok()?;
            Some(id.and_then(|id| target.document.objects.get(&id).cloned()))
        }
        value => Some(Some(value.clone())),
    };
    let page_resources = page.get(b"Resources").ok()?.clone();
    let page_xobjects = match resolve(target, aliases, &page_resources)? {
        Some(Object::Dictionary(resources)) => resources.get(b"XObject").ok()?.clone(),
        _ => return None,
    };
    let mut streams = Vec::new();
    // `select` copies each kept annotation into a direct dictionary whose
    // normal appearance is a stream reference.
    for annot in annots.as_array().ok()? {
        let annot = annot.as_dict().ok()?;
        let Ok(appearance) = annot.get(b"AP") else {
            continue;
        };
        let Object::Reference(normal) = appearance.as_dict().ok()?.get(b"N").ok()? else {
            return None;
        };
        let id = resolve_alias_strict(target, *normal, aliases, forbidden).ok()??;
        if is_forbidden_object(target, id, aliases, forbidden).ok()? {
            return None;
        }
        let Some(Object::Stream(stream)) = target.document.objects.get(&id) else {
            return None;
        };
        let group = stream.dict.get(b"Group").ok().cloned();
        let resources = stream.dict.get(b"Resources").ok().cloned();
        if let Some(group) = group {
            match resolve(target, aliases, &group)? {
                None => {}
                Some(Object::Dictionary(group)) if !group.has(b"Resources") => {}
                _ => return None,
            }
        }
        let own_xobjects = match resources {
            None => None,
            Some(resources) if resources == page_resources => return None,
            Some(resources) => match resolve(target, aliases, &resources)? {
                None => None,
                Some(Object::Dictionary(resources)) => match resources.get(b"XObject") {
                    Err(_) => None,
                    Ok(xobjects) if *xobjects == page_xobjects => return None,
                    Ok(xobjects) => resolve(target, aliases, xobjects)?,
                },
                Some(_) => return None,
            },
        };
        match own_xobjects {
            None | Some(Object::Null) => {
                if !streams.contains(&id) {
                    streams.push(id);
                }
            }
            Some(Object::Dictionary(_)) => {}
            Some(_) => return None,
        }
    }
    Some(streams)
}

/// The image names `Do` paints in the page content and in `appearances`.
/// Page content streams concatenate; each appearance is a stream of its own.
fn painted_image_names<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    streams: &[ObjectId],
    appearances: &[ObjectId],
    max_bytes: usize,
) -> Option<HashSet<Vec<u8>>> {
    let mut names = HashSet::new();
    let mut raw_left = max_bytes.min(MAX_SCAN_BYTES);
    let mut decoded_left = raw_left;
    let page_streams = streams
        .iter()
        .enumerate()
        .map(|(i, id)| (id, i + 1 == streams.len(), true));
    // The page states were checked above. Check each appearance separately.
    let appearances = appearances.iter().map(|id| (id, true, false));
    for (id, ends_stream, allow_states) in page_streams.chain(appearances) {
        let (offset, length) = *target.loader.streams.get(id)?;
        let length = usize::try_from(length).ok()?;
        raw_left = raw_left.checked_sub(length)?;
        let dict = target
            .document
            .objects
            .get(id)?
            .as_stream()
            .ok()?
            .dict
            .clone();
        // A highlight can set its blend mode without drawing the inherited scan.
        // Limit this proof to local, direct states with no further resource graph.
        let allow_states = allow_states
            || dict
                .get(b"Resources")
                .and_then(Object::as_dict)
                .is_ok_and(|resources| {
                    resources
                        .iter()
                        .all(|(key, _)| matches!(key.as_slice(), b"ExtGState" | b"ProcSet"))
                        && check_scan_states(resources, |value| Some(value.clone())).is_some()
                });
        if dict.has(b"F") {
            return None;
        }
        let mut bytes = vec![0; length];
        target
            .loader
            .reader
            .bytes
            .read_at(offset, &mut bytes)
            .ok()?;
        if dict.has(b"Filter") {
            target.load_stream_filters_for_scan_cleanup(&dict).ok()?;
            bytes = crate::load_policy::decompressed_stream_with_limit_in_document(
                &target.document,
                &Stream::new(dict, bytes),
                decoded_left,
            )
            .ok()?;
        }
        decoded_left = decoded_left.checked_sub(bytes.len())?;
        // A comment may end at EOF. Only the final page stream and each
        // appearance have an implicit end of line. Decline ambiguous tokens
        // split between page streams.
        if ends_stream {
            bytes.push(b'\n');
        }
        crate::content_parse::collect_direct_image_names(&bytes, allow_states, &mut names)?;
    }
    Some(names)
}

fn validate_page_contents<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    page_dict: &mut Dictionary,
    alias_map: &mut HashMap<ObjectId, Option<ObjectId>>,
    forbidden_ids: &HashSet<ObjectId>,
    partial: &mut bool,
) -> Result<Vec<ObjectId>> {
    // A null part draws nothing. One that the index does not list may still be
    // in the file, where a repair finds it.
    let mut resolve = |target: &mut TargetedLoader<'_, '_, S>, id: ObjectId| {
        let terminal = resolve_alias_strict(target, id, alias_map, forbidden_ids)?;
        if terminal.is_none() && target.loader.index.entry(id.0).is_none() {
            return Err(corrupt("PDF page /Contents reference is missing"));
        }
        Ok(terminal)
    };
    let resolved = match page_dict.get(b"Contents").ok().cloned() {
        None => return Ok(Vec::new()),
        Some(Object::Reference(id)) => match resolve(target, id)? {
            None => Object::Null,
            Some(terminal) => match target.document.objects.get(&terminal) {
                Some(Object::Stream(_)) => return Ok(vec![terminal]),
                other => other.cloned().unwrap_or(Object::Null),
            },
        },
        Some(other) => other,
    };

    let items = match resolved {
        Object::Array(items) => items,
        other => {
            *partial |= !matches!(other, Object::Null);
            page_dict.remove(b"Contents");
            return Ok(Vec::new());
        }
    };
    let count = items.len();
    let mut kept = Vec::with_capacity(count);
    let mut streams = Vec::new();
    for item in items {
        let terminal = match item {
            Object::Reference(id) => resolve(target, id)?,
            Object::Null => None,
            _ => {
                *partial = true;
                None
            }
        };
        let Some(terminal) = terminal else {
            continue;
        };
        if matches!(
            target.document.objects.get(&terminal),
            Some(Object::Stream(_))
        ) {
            kept.push(item);
            streams.push(terminal);
        } else {
            *partial = true;
        }
    }
    if kept.len() != count {
        page_dict.set("Contents", kept);
    }
    // scan_image_resources checks the stream limit. An empty list means a
    // genuinely blank page and must never stand for an over-limit array.
    Ok(streams)
}

fn build_sanitized_catalog<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    catalog_id: ObjectId,
    alias_map: &mut HashMap<ObjectId, Option<ObjectId>>,
    forbidden_ids: &HashSet<ObjectId>,
    pending: &mut Vec<(ObjectId, VisitKind)>,
) -> Result<Dictionary> {
    let (version_obj, intents_obj, oc_obj) = {
        let source_catalog = target.document.get_dictionary(catalog_id)?;
        (
            source_catalog.get(b"Version").ok().cloned(),
            source_catalog.get(b"OutputIntents").ok().cloned(),
            source_catalog.get(b"OCProperties").ok().cloned(),
        )
    };
    let mut catalog = Dictionary::new();

    if let Some(version_obj) = version_obj {
        let resolved = match &version_obj {
            Object::Reference(id) => resolve_alias_strict(target, *id, alias_map, forbidden_ids)?
                .and_then(|terminal| target.document.objects.get(&terminal)),
            other => Some(other),
        };
        if let Some(Object::Name(name)) = resolved {
            catalog.set("Version", Object::Name(name.clone()));
        }
    }

    if let Some(intents_obj) = intents_obj {
        if !matches!(intents_obj, Object::Null) {
            let resolved_kind = match &intents_obj {
                Object::Reference(id) => {
                    match resolve_alias_strict(target, *id, alias_map, forbidden_ids)? {
                        Some(terminal) => target.document.objects.get(&terminal),
                        None => None,
                    }
                }
                other => Some(other),
            };
            // A print shop's color target, not something to draw. One of the
            // wrong kind is left out.
            if let Some(Object::Array(_)) = resolved_kind {
                let mut entry = intents_obj;
                sanitize_and_collect_object(
                    &mut entry,
                    VisitKind::General,
                    forbidden_ids,
                    pending,
                )?;
                catalog.set("OutputIntents", entry);
            }
        }
    }

    if let Some(oc_obj) = oc_obj {
        if !matches!(oc_obj, Object::Null) {
            let oc_parts = match &oc_obj {
                Object::Reference(id) => {
                    match resolve_alias_strict(target, *id, alias_map, forbidden_ids)? {
                        Some(terminal) => match target.document.objects.get(&terminal) {
                            Some(Object::Dictionary(oc_props)) => Some((
                                oc_props.get(b"OCGs").ok().cloned(),
                                oc_props.get(b"D").ok().cloned(),
                            )),
                            Some(Object::Null) | None => None,
                            Some(_) => {
                                return Err(corrupt(
                                    "PDF catalog /OCProperties must be a dictionary",
                                ));
                            }
                        },
                        None => None,
                    }
                }
                Object::Dictionary(oc_props) => Some((
                    oc_props.get(b"OCGs").ok().cloned(),
                    oc_props.get(b"D").ok().cloned(),
                )),
                _ => {
                    return Err(corrupt("PDF catalog /OCProperties must be a dictionary"));
                }
            };
            // A list of groups alone supplies no active configuration. Like
            // the viewer oracle, ignore it when /D is absent or null. Keep
            // rejecting malformed explicit configurations below.
            if let Some((ocgs_opt, Some(mut cfg_val))) = oc_parts {
                if cfg_val.is_null() {
                    return Ok(catalog);
                }
                let mut sanitized_oc = Dictionary::new();
                if let Some(mut ocgs_val) = ocgs_opt {
                    if !matches!(ocgs_val, Object::Null) {
                        sanitize_and_collect_object(
                            &mut ocgs_val,
                            VisitKind::General,
                            forbidden_ids,
                            pending,
                        )?;
                        sanitized_oc.set("OCGs", ocgs_val);
                    }
                }
                match &mut cfg_val {
                    Object::Reference(id) => {
                        if !forbidden_ids.contains(id) {
                            pending.push((*id, VisitKind::OcConfig));
                        }
                    }
                    Object::Dictionary(_) => {
                        sanitize_and_collect_object(
                            &mut cfg_val,
                            VisitKind::OcConfig,
                            forbidden_ids,
                            pending,
                        )?;
                    }
                    _ => {
                        return Err(corrupt("PDF catalog /OCProperties /D must be a dictionary"));
                    }
                }
                sanitized_oc.set("D", cfg_val);
                catalog.set("OCProperties", Object::Dictionary(sanitized_oc));
            }
        }
    }

    Ok(catalog)
}

fn sanitize_and_collect_root_page(
    page_dict: &mut Dictionary,
    forbidden_ids: &HashSet<ObjectId>,
    pending: &mut Vec<(ObjectId, VisitKind)>,
) -> Result<()> {
    for (key, value) in page_dict.iter_mut() {
        let kind = if key.as_slice() == b"Resources" {
            VisitKind::Resources
        } else {
            VisitKind::General
        };
        match value {
            Object::Reference(id) => {
                if !forbidden_ids.contains(id) {
                    pending.push((*id, kind));
                }
            }
            _ => sanitize_and_collect_object(value, kind, forbidden_ids, pending)?,
        }
    }
    Ok(())
}

fn is_forbidden_object<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    id: ObjectId,
    alias_map: &mut HashMap<ObjectId, Option<ObjectId>>,
    forbidden_ids: &HashSet<ObjectId>,
) -> Result<bool> {
    let (type_entry, looks_like_untyped_page_tree) = {
        let dict = match target.document.objects.get(&id) {
            Some(Object::Dictionary(dict)) => dict,
            Some(Object::Stream(stream)) => &stream.dict,
            _ => return Ok(false),
        };
        let untyped = (dict.has(b"Kids") && dict.has(b"Count"))
            || (dict.has(b"MediaBox")
                && dict.has(b"Parent")
                && (dict.has(b"Contents") || dict.has(b"Annots")));
        (dict.get(b"Type").ok().cloned(), untyped)
    };

    if looks_like_untyped_page_tree {
        return Ok(true);
    }

    if let Some(kind_obj) = type_entry {
        let resolved_name = match kind_obj {
            Object::Name(name) => Some(name),
            Object::Reference(type_id) => {
                resolve_alias_strict(target, type_id, alias_map, forbidden_ids)?.and_then(
                    |terminal| match target.document.objects.get(&terminal) {
                        Some(Object::Name(name)) => Some(name.clone()),
                        _ => None,
                    },
                )
            }
            _ => None,
        };
        if let Some(name) = resolved_name {
            if FORBIDDEN_OBJECT_TYPES.contains(&name.as_slice()) {
                return Ok(true);
            }
        }
    }

    Ok(false)
}

fn check_stream_supported<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    stream_id: ObjectId,
    alias_map: &mut HashMap<ObjectId, Option<ObjectId>>,
    forbidden_ids: &HashSet<ObjectId>,
) -> Result<()> {
    let (file_spec, filter_obj) = match target.document.objects.get(&stream_id) {
        Some(Object::Stream(stream)) => (
            stream.dict.get(b"F").ok().cloned(),
            stream.dict.get(b"Filter").ok().cloned(),
        ),
        _ => return Ok(()),
    };

    if let Some(file_spec) = file_spec {
        let is_null = match &file_spec {
            Object::Null => true,
            Object::Reference(id) => {
                resolve_alias_strict(target, *id, alias_map, forbidden_ids)?.is_none()
            }
            _ => false,
        };
        if !is_null {
            return Err(domain_error(
                NativeErrorCode::InvalidRequest,
                "External PDF streams (/F) are not supported in viewer page slices",
            ));
        }
    }

    if let Some(filter_obj) = filter_obj {
        let mut inlined_filter: Option<Object> = None;
        let is_indirect = matches!(filter_obj, Object::Reference(_));
        let resolved = match filter_obj {
            Object::Reference(id) => resolve_alias_strict(target, id, alias_map, forbidden_ids)?
                .and_then(|terminal| target.document.objects.get(&terminal).cloned()),
            other => Some(other),
        };
        match resolved {
            Some(Object::Name(name)) if name == b"Crypt" => {
                return Err(domain_error(
                    NativeErrorCode::Encrypted,
                    "Crypt-filtered PDF streams are not supported in viewer page slices",
                ));
            }
            Some(Object::Name(name)) if is_indirect => {
                inlined_filter = Some(Object::Name(name));
            }
            Some(Object::Array(items)) => {
                let mut resolved_names = Vec::with_capacity(items.len());
                let mut had_indirect_item = is_indirect;
                let mut all_names = true;
                for item in items {
                    if matches!(item, Object::Reference(_)) {
                        had_indirect_item = true;
                    }
                    let resolved_item = match item {
                        Object::Reference(id) => {
                            resolve_alias_strict(target, id, alias_map, forbidden_ids)?.and_then(
                                |terminal| target.document.objects.get(&terminal).cloned(),
                            )
                        }
                        other => Some(other),
                    };
                    match resolved_item {
                        Some(Object::Name(name)) if name == b"Crypt" => {
                            return Err(domain_error(
                                NativeErrorCode::Encrypted,
                                "Crypt-filtered PDF streams are not supported in viewer page slices",
                            ));
                        }
                        Some(Object::Name(name)) => resolved_names.push(Object::Name(name)),
                        _ => all_names = false,
                    }
                }
                if had_indirect_item && all_names {
                    inlined_filter = Some(Object::Array(resolved_names));
                }
            }
            _ => {}
        }
        if let Some(direct_filter) = inlined_filter {
            if let Some(Object::Stream(stream)) = target.document.objects.get_mut(&stream_id) {
                stream.dict.set("Filter", direct_filter);
            }
        }
    }
    Ok(())
}

fn is_typed_pdf_dict(dict: &Dictionary) -> bool {
    matches!(dict.get(b"Type"), Ok(Object::Name(_)))
        || matches!(dict.get(b"Subtype"), Ok(Object::Name(_)))
        || matches!(dict.get(b"S"), Ok(Object::Name(_)))
        || matches!(dict.get(b"ShadingType"), Ok(Object::Integer(_)))
        || matches!(dict.get(b"PatternType"), Ok(Object::Integer(_)))
        || matches!(dict.get(b"FunctionType"), Ok(Object::Integer(_)))
        || matches!(dict.get(b"HalftoneType"), Ok(Object::Integer(_)))
        || matches!(dict.get(b"BaseState"), Ok(Object::Name(_)))
        || dict.has(b"DestOutputProfile")
        || dict.has(b"FontDescriptor")
}

fn retain_dict_keys(dict: &mut Dictionary, allowed: &[&[u8]]) {
    let remove_keys: Vec<Vec<u8>> = dict
        .iter()
        .map(|(k, _)| k)
        .filter(|k| !allowed.contains(&k.as_slice()))
        .cloned()
        .collect();
    for key in remove_keys {
        dict.remove(&key);
    }
}

fn strip_non_paint_keys(dict: &mut Dictionary) {
    for &key in STRIPPED_NON_PAINT_KEYS {
        dict.remove(key);
    }
}

/// Iteratively sanitizes `root` in-place, rejects non-finite reals or
/// excessive structural nesting, and pushes all surviving indirect references
/// onto `pending`.
fn sanitize_and_collect_object(
    root: &mut Object,
    root_kind: VisitKind,
    forbidden_ids: &HashSet<ObjectId>,
    pending: &mut Vec<(ObjectId, VisitKind)>,
) -> Result<()> {
    let mut stack: Vec<(&mut Object, VisitKind, usize)> = vec![(root, root_kind, 0)];
    while let Some((object, kind, depth)) = stack.pop() {
        if depth > MAX_PDF_STRUCTURAL_NESTING {
            return Err(corrupt("PDF object nesting exceeded the structural limit"));
        }
        if depth > 0
            && matches!(
                object,
                Object::Dictionary(dict)
                    if matches!(
                        dict.get(b"Type"),
                        Ok(Object::Name(name)) if FORBIDDEN_OBJECT_TYPES.contains(&name.as_slice())
                    )
            )
        {
            *object = Object::Null;
            continue;
        }
        match object {
            Object::Real(value) if !value.is_finite() => {
                return Err(corrupt("PDF object contains a non-finite real number"));
            }
            Object::Reference(id) => {
                if !forbidden_ids.contains(id) {
                    pending.push((*id, kind));
                }
            }
            Object::Array(items) => {
                for item in items.iter_mut() {
                    stack.push((item, VisitKind::General, depth + 1));
                }
            }
            Object::Dictionary(dict) => {
                match kind {
                    VisitKind::Resources => retain_dict_keys(dict, RESOURCE_CATEGORY_KEYS),
                    VisitKind::OcConfig => retain_dict_keys(dict, OC_CONFIG_KEYS),
                    VisitKind::General => {
                        if is_typed_pdf_dict(dict) {
                            strip_non_paint_keys(dict);
                        }
                    }
                }
                let dict_is_typed_or_root = kind == VisitKind::General && is_typed_pdf_dict(dict);
                for (key, value) in dict.iter_mut() {
                    let child_kind = if dict_is_typed_or_root && key.as_slice() == b"Resources" {
                        VisitKind::Resources
                    } else {
                        VisitKind::General
                    };
                    stack.push((value, child_kind, depth + 1));
                }
            }
            Object::Stream(stream) => {
                if depth > 0 {
                    return Err(corrupt("A PDF stream cannot appear as a direct sub-object"));
                }
                strip_non_paint_keys(&mut stream.dict);
                for (key, value) in stream.dict.iter_mut() {
                    let child_kind = if key.as_slice() == b"Resources" {
                        VisitKind::Resources
                    } else {
                        VisitKind::General
                    };
                    stack.push((value, child_kind, depth + 1));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn remap_id(
    raw_id: ObjectId,
    alias_map: &HashMap<ObjectId, Option<ObjectId>>,
    id_map: &HashMap<ObjectId, ObjectId>,
    forbidden_ids: &HashSet<ObjectId>,
) -> Option<ObjectId> {
    if forbidden_ids.contains(&raw_id) {
        return None;
    }
    let terminal = match alias_map.get(&raw_id) {
        Some(Some(id)) => *id,
        Some(None) => return None,
        None => raw_id,
    };
    if forbidden_ids.contains(&terminal) {
        return None;
    }
    id_map.get(&terminal).copied()
}

/// Iteratively rewrites all `Object::Reference` entries in `root` to their
/// dense slice IDs. Dictionary entries referencing stripped/forbidden objects
/// are removed; array entries referencing them become `Object::Null`.
fn rewrite_references_in_place(
    root: &mut Object,
    alias_map: &HashMap<ObjectId, Option<ObjectId>>,
    id_map: &HashMap<ObjectId, ObjectId>,
    forbidden_ids: &HashSet<ObjectId>,
) -> Result<()> {
    let mut stack: Vec<(&mut Object, usize)> = vec![(root, 0)];
    while let Some((object, depth)) = stack.pop() {
        if depth > MAX_PDF_STRUCTURAL_NESTING {
            return Err(corrupt("PDF object nesting exceeded the structural limit"));
        }
        match object {
            Object::Reference(id) => match remap_id(*id, alias_map, id_map, forbidden_ids) {
                Some(new_id) => *id = new_id,
                None => *object = Object::Null,
            },
            Object::Array(items) => {
                for item in items.iter_mut() {
                    stack.push((item, depth + 1));
                }
            }
            Object::Dictionary(dict) => {
                rewrite_dict_references(dict, alias_map, id_map, forbidden_ids, depth, &mut stack);
            }
            Object::Stream(stream) => {
                rewrite_dict_references(
                    &mut stream.dict,
                    alias_map,
                    id_map,
                    forbidden_ids,
                    depth,
                    &mut stack,
                );
            }
            _ => {}
        }
    }
    Ok(())
}

fn rewrite_dict_references<'a>(
    dict: &'a mut Dictionary,
    alias_map: &HashMap<ObjectId, Option<ObjectId>>,
    id_map: &HashMap<ObjectId, ObjectId>,
    forbidden_ids: &HashSet<ObjectId>,
    depth: usize,
    stack: &mut Vec<(&'a mut Object, usize)>,
) {
    let drop_keys: Vec<Vec<u8>> = dict
        .iter()
        .filter_map(|(k, v)| match v {
            Object::Reference(id) if remap_id(*id, alias_map, id_map, forbidden_ids).is_none() => {
                Some(k.clone())
            }
            _ => None,
        })
        .collect();
    for key in drop_keys {
        dict.remove(&key);
    }
    for (_, value) in dict.iter_mut() {
        stack.push((value, depth + 1));
    }
}

#[cfg(all(test, not(any(target_family = "wasm", target_os = "android"))))]
#[path = "viewer_file_scan_tests.rs"]
mod file_scan_tests;

#[cfg(test)]
#[path = "viewer_partial_tests.rs"]
mod partial_tests;
