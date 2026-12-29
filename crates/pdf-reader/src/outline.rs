use crate::catalog::{resolve_catalog_dictionary, CatalogWalkState};
use crate::page_geometry::{pdf_point_from_marker_point, resolve_page_rotation, resolve_page_view};
use crate::types::{pdf_string_to_text, PageTreeResolver, PdfObjectSource, Result};
pub use evb_pdf_wasm_support::pdf_catalog::normalize_bookmark_entries;
use evb_pdf_wasm_support::pdf_catalog::{
    BookmarkActionValue, BookmarkDestinationKind, BookmarkEntry, BookmarkOriginalDestination,
    BookmarkSourceTarget,
};
use lopdf::{Dictionary, Object, ObjectId};
use std::collections::{HashMap, HashSet};

pub mod actions;
pub mod names;
use actions::kept_bookmark_action;
use names::{find_named_destination, pdf_name_or_string, read_named_dest};

/// What the destinations of one document share.
#[derive(Default)]
pub(crate) struct DestinationLookup<'a> {
    names: Option<HashMap<String, &'a Object>>,
    /// The page tree, once a destination gives a page by its number.
    pages: Option<PageTreeResolver>,
    /// Where the upright top left and bottom left corners of a page lie.
    left_edges: HashMap<ObjectId, Option<LeftEdge>>,
}

type LeftEdge = ((f64, f64), (f64, f64));

type BookmarkPageTarget = (ObjectId, Option<f64>, Option<BookmarkOriginalDestination>);

struct RawPdfCombineBookmarkEntry {
    title: String,
    page_id: Option<ObjectId>,
    page_y_ratio: Option<f64>,
    original_destination: Option<BookmarkOriginalDestination>,
    named_dest: Option<(String, Option<BookmarkActionValue>)>,
    original_action: Option<BookmarkActionValue>,
    items: Vec<RawPdfCombineBookmarkEntry>,
    bold: bool,
    italic: bool,
    color: Option<String>,
}

fn read_outline_items<'a>(
    document: &'a impl PdfObjectSource,
    catalog: &'a Dictionary,
    first: Option<&Object>,
    depth: usize,
    state: &mut CatalogWalkState,
    lookup: &mut DestinationLookup<'a>,
    page_ids: &mut HashSet<ObjectId>,
) -> Result<Vec<RawPdfCombineBookmarkEntry>> {
    let mut output = Vec::new();
    let mut current = first.cloned();
    while let Some(current_object) = current {
        let Ok(dictionary) = resolve_catalog_dictionary(document, &current_object, "outline")
        else {
            break;
        };
        if !state.enter_outline(&current_object, depth)? {
            break;
        }
        let title = dictionary
            .get(b"Title")
            .ok()
            .and_then(|value| document.resolved(value).ok())
            .and_then(pdf_string_to_text)
            .unwrap_or_else(|| "Untitled".to_string());
        // Only a GoTo action targets this document; the /D of GoToR names a
        // place in another file and must not resolve against local names.
        let action = dictionary
            .get(b"A")
            .ok()
            .and_then(|action| resolve_catalog_dictionary(document, action, "outline action").ok());
        let is_go_to = action.is_some_and(|action| {
            action
                .get(b"S")
                .and_then(Object::as_name)
                .is_ok_and(|kind| kind == b"GoTo")
        });
        let destination = dictionary.get(b"Dest").ok().cloned().or_else(|| {
            action
                .filter(|_| is_go_to)
                .and_then(|action| action.get(b"D").ok().cloned())
        });
        let page_target = destination
            .as_ref()
            .and_then(|value| destination_page_target(document, catalog, lookup, value));
        let page_id = page_target.as_ref().map(|(page_id, _, _)| *page_id);
        if let Some(page_id) = page_id {
            page_ids.insert(page_id);
        }
        let first_child = dictionary.get(b"First").ok().cloned();
        let next = dictionary.get(b"Next").ok().cloned();
        let flags = dictionary
            .get(b"F")
            .ok()
            .and_then(|value| document.resolved(value).ok())
            .and_then(|value| value.as_i64().ok())
            .unwrap_or_default();
        output.push(RawPdfCombineBookmarkEntry {
            original_action: action
                .filter(|_| !is_go_to)
                .and_then(|action| kept_bookmark_action(document, action, &title)),
            title,
            page_id,
            page_y_ratio: page_target.as_ref().and_then(|(_, ratio, _)| *ratio),
            original_destination: page_target.and_then(|(_, _, destination)| destination),
            named_dest: destination
                .as_ref()
                .and_then(|value| read_named_dest(document, value)),
            items: read_outline_items(
                document,
                catalog,
                first_child.as_ref(),
                depth + 1,
                state,
                lookup,
                page_ids,
            )?,
            bold: flags & 2 != 0,
            italic: flags & 1 != 0,
            color: dictionary
                .get(b"C")
                .ok()
                .and_then(|value| document.resolved(value).ok())
                .and_then(pdf_color_to_hex),
        });
        current = next;
    }
    Ok(output)
}

/// A destination that cannot be resolved leaves only its own entry without a
/// target; its siblings and children read as they are.
pub(crate) fn destination_page_target<'a>(
    document: &'a impl PdfObjectSource,
    catalog: &'a Dictionary,
    lookup: &mut DestinationLookup<'a>,
    value: &Object,
) -> Option<BookmarkPageTarget> {
    let mut destination = document.resolved(value).ok()?.clone();
    if let Some(name) = pdf_name_or_string(&destination) {
        let named = find_named_destination(document, catalog, &mut lookup.names, &name).ok()??;
        destination = document.resolved(&named).ok()?.clone();
    }
    if let Object::Dictionary(dictionary) = &destination {
        destination = document.resolved(dictionary.get(b"D").ok()?).ok()?.clone();
    }
    let array = destination.as_array().ok()?;
    let page_id = match array.first()? {
        Object::Reference(id) => *id,
        // Only a place in another file is given by a page number, but some
        // writers do so here too, and links are read the same way.
        Object::Integer(index) => {
            if lookup.pages.is_none() {
                lookup.pages = Some(PageTreeResolver::for_viewer(document).ok()?);
            }
            let number = u32::try_from(*index).ok()?.checked_add(1)?;
            lookup.pages.as_ref()?.page_id(document, number).ok()?
        }
        _ => return None,
    };
    let ratio = destination_page_y_ratio(document, lookup, page_id, array);
    // An unsupported kind, a wrong coordinate count or a non-finite
    // coordinate omits only the original destination, not the bookmark.
    let original_destination = array
        .get(1)
        .and_then(|value| value.as_name().ok())
        .and_then(BookmarkDestinationKind::from_pdf_name)
        .filter(|kind| array.len() == 2 + kind.coordinate_count())
        .and_then(|kind| {
            let coordinates = array[2..]
                .iter()
                .map(|value| match value {
                    Object::Null => Some(None),
                    value => value
                        .as_float()
                        .ok()
                        .filter(|number| number.is_finite())
                        .map(|number| Some(f64::from(number))),
                })
                .collect::<Option<Vec<_>>>()?;
            Some(BookmarkOriginalDestination {
                kind,
                source_target: BookmarkSourceTarget::Reference {
                    num: page_id.0,
                    gen: page_id.1,
                },
                coordinates,
            })
        });
    Some((page_id, ratio, original_destination))
}

fn destination_page_y_ratio(
    document: &impl PdfObjectSource,
    lookup: &mut DestinationLookup<'_>,
    page_id: ObjectId,
    destination: &[Object],
) -> Option<f64> {
    let kind = destination.get(1).and_then(|value| value.as_name().ok());
    if matches!(kind, Some(b"Fit" | b"FitB")) {
        return Some(0.0);
    }
    let number = |index: usize| {
        destination
            .get(index)
            .and_then(|value| value.as_float().ok())
            .map(f64::from)
    };
    let (left, top) = match kind {
        Some(b"XYZ") => (number(2), number(3)),
        Some(b"FitH" | b"FitBH") => (None, number(2)),
        Some(b"FitV" | b"FitBV") => (number(2), None),
        Some(b"FitR") => (number(2), number(5)),
        _ => return None,
    };
    let (origin, bottom) = (*lookup.left_edges.entry(page_id).or_insert_with(|| {
        let view = resolve_page_view(document, page_id).ok()?;
        let rotation = resolve_page_rotation(document, page_id).ok()?;
        let point = |y| pdf_point_from_marker_point(0.0, y, view, rotation);
        Some((point(0.0), point(1.0)))
    }))?;
    let project = |x: Option<f64>, y: Option<f64>| {
        if bottom.0 != origin.0 {
            x.map(|x| (x - origin.0) / (bottom.0 - origin.0))
        } else {
            y.map(|y| (y - origin.1) / (bottom.1 - origin.1))
        }
    };
    let mut ratio = project(left, top);
    if kind == Some(b"FitR") {
        ratio = ratio
            .zip(project(number(4), number(3)))
            .map(|(a, b)| a.min(b));
    }
    ratio
        .filter(|value| value.is_finite())
        .map(|value| value.clamp(0.0, 1.0))
}

pub fn collect_catalog_page_indices(
    document: &impl PdfObjectSource,
    page_ids: &HashSet<ObjectId>,
) -> Result<HashMap<ObjectId, u32>> {
    if page_ids.is_empty() {
        return Ok(HashMap::new());
    }
    page_indices(document, &PageTreeResolver::new(document)?, page_ids)
}

fn page_indices(
    document: &impl PdfObjectSource,
    resolver: &PageTreeResolver,
    page_ids: &HashSet<ObjectId>,
) -> Result<HashMap<ObjectId, u32>> {
    let mut output = HashMap::with_capacity(page_ids.len());
    let mut page_index = 0_u32;
    resolver.for_each_page_id_with_count(document, |page_id| {
        if page_ids.contains(&page_id) {
            output.insert(page_id, page_index);
        }
        page_index = page_index
            .checked_add(1)
            .ok_or("PDF catalog page index exceeded the supported integer range")?;
        Ok(())
    })?;
    Ok(output)
}

/// Reads the outline. A name stays an entry's target only within its own
/// document; a combine resolves it, because the combined output does not carry
/// the source's name tree. This only shows the outline, so it reads every page
/// tree the viewer reads.
pub fn read_pdf_outline(
    document: &impl PdfObjectSource,
    keep_names: bool,
) -> Result<Vec<BookmarkEntry>> {
    let catalog = document.dictionary(document.root_id()?)?;
    let Ok(outlines_object) = catalog.get(b"Outlines") else {
        return Ok(Vec::new());
    };
    let outlines = resolve_catalog_dictionary(document, outlines_object, "Outlines")?;
    let first = outlines.get(b"First").ok().cloned();
    let mut page_ids = HashSet::new();
    let bookmarks = read_outline_items(
        document,
        catalog,
        first.as_ref(),
        0,
        &mut CatalogWalkState::new(),
        &mut DestinationLookup::default(),
        &mut page_ids,
    )?;
    let page_indices = if page_ids.is_empty() {
        HashMap::new()
    } else {
        page_indices(
            document,
            &PageTreeResolver::for_viewer(document)?,
            &page_ids,
        )?
    };
    Ok(bookmarks
        .into_iter()
        .map(|bookmark| finalize_bookmark(bookmark, &page_indices, keep_names))
        .collect())
}

fn finalize_bookmark(
    bookmark: RawPdfCombineBookmarkEntry,
    page_indices: &HashMap<ObjectId, u32>,
    keep_names: bool,
) -> BookmarkEntry {
    let page_index = bookmark
        .page_id
        .and_then(|page_id| page_indices.get(&page_id).copied());
    let (named_dest, original_named_dest) = bookmark.named_dest.filter(|_| keep_names).unzip();
    BookmarkEntry {
        title: bookmark.title,
        page_index,
        original_destination: bookmark
            .original_destination
            .filter(|_| named_dest.is_none())
            .and_then(|mut destination| {
                destination.source_target = BookmarkSourceTarget::PageIndex(page_index?);
                Some(destination)
            }),
        page_y_ratio: bookmark.page_y_ratio,
        named_dest,
        original_named_dest: original_named_dest.flatten(),
        original_action: bookmark.original_action,
        bold: bookmark.bold,
        italic: bookmark.italic,
        color: bookmark.color,
        items: bookmark
            .items
            .into_iter()
            .map(|item| finalize_bookmark(item, page_indices, keep_names))
            .collect(),
    }
}

fn pdf_color_to_hex(value: &Object) -> Option<String> {
    let values = value.as_array().ok()?;
    if values.len() != 3 {
        return None;
    }
    let channels = values
        .iter()
        .map(|value| value.as_float().ok())
        .collect::<Option<Vec<_>>>()?;
    if channels.iter().any(|channel| !channel.is_finite()) {
        return None;
    }
    Some(format!(
        "#{:02x}{:02x}{:02x}",
        (channels[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (channels[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (channels[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ))
}

#[test]
fn outline_depth_requires_another_entry() {
    use crate::catalog::CATALOG_WALK_DEPTH_LIMIT;
    use lopdf::{dictionary, Document};

    let mut pdf = Document::new();
    let item = Object::Reference(
        pdf.add_object(dictionary! { "Title" => Object::string_literal("Last") }),
    );
    let read = |depth| {
        read_outline_items(
            &pdf,
            &Dictionary::new(),
            Some(&item),
            depth,
            &mut CatalogWalkState::new(),
            &mut DestinationLookup::default(),
            &mut HashSet::new(),
        )
    };
    assert_eq!(read(CATALOG_WALK_DEPTH_LIMIT - 1).unwrap().len(), 1);
    assert!(read(CATALOG_WALK_DEPTH_LIMIT).is_err());
}
