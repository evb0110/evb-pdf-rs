//! Select appearances before page-local object renumbering. No annotation
//! dictionaries, actions, attachments or source-page references leave the slice.
use super::{
    annotations, collect_widget_chain, flatten_readonly_viewer_appearances, inherited_value,
    layers, slice, ViewerIndexes, ViewerSourceSession,
};
use crate::page_geometry::{intersect_rect, object_to_f64, read_normalized_rect};
use crate::pdf_source::{ByteSource, ReadPolicy, TargetedLoader};
use crate::types::{
    annotation_print_flags, domain_error, format_pdf_object_ref, parse_default_appearance_bytes,
    parse_json_sidecar_bytes, set_print_flag, Result,
};
use evb_pdf_wasm_support::NativeErrorCode;
use lopdf::{dictionary, Dictionary, Document, Object, ObjectId};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

pub const MAX_SLICE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_ANNOTATIONS: usize = 16_384;
pub const MAX_ORDINARY_TAIL_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Intent {
    #[default]
    None,
    Display,
    Print,
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum PageBox {
    #[default]
    View,
    Media,
}

/// Extension hook allowing `evb-pdf-page-ops` to plug in EVB-specific live
/// FreeText edits and full FreeText/markup appearance synthesis while sharing
/// 100% of `evb-pdf-reader`'s slice extraction, layer freezing, bilevel scan
/// tiling, knockout clipping, and JPX handling.
pub trait SliceHooks {
    /// Only an in-process tile consumer can retain a validated source range.
    /// Standalone slices must always include every stream.
    fn file_scan(&self) -> Option<&std::cell::Cell<Option<super::slice::FileScan>>> {
        None
    }

    /// Whether the largest packed scans fit this caller. A desktop job that
    /// needs a standalone slice says so itself.
    fn large_packed_scans(&self) -> bool {
        self.file_scan().is_some()
    }

    fn print(&self) -> bool;

    /// Whether live edits will append or replace annotation appearances after
    /// resource scanning (which may omit `/Resources` and inherit page XObjects).
    fn has_added_appearances(&self) -> bool {
        false
    }

    fn prior_complete(&self) -> bool {
        true
    }

    fn layer_config(&self) -> layers::LayerConfig;

    fn select<S: ByteSource + ?Sized>(
        &self,
        target: &mut TargetedLoader<'_, '_, S>,
        page_id: ObjectId,
        page_number: u32,
        page: &mut Dictionary,
    ) -> Result<()>;

    fn apply_edits(
        &self,
        _document: &mut Document,
        _page_id: ObjectId,
        _max_bytes: usize,
    ) -> Result<()> {
        Ok(())
    }

    fn flatten_appearances(
        &self,
        document: &mut Document,
        page_id: ObjectId,
        source_streams: &HashMap<ObjectId, (u64, u64)>,
    ) -> Result<()> {
        flatten_readonly_viewer_appearances(document, page_id, source_streams)
    }
}

/// Read-only slice options accepted by `evb-pdf-reader.wasm` (op 55).
#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ReaderSliceOptions {
    #[serde(default)]
    pub intent: Intent,
    #[serde(default, rename = "box")]
    pub page_box: PageBox,
    #[serde(default)]
    pub hidden_annotation_ids: HashSet<String>,
    pub annotation_id: Option<String>,
    #[serde(default)]
    pub layer_policy: layers::LayerPolicy,
    #[serde(default)]
    pub layer_intent: Option<layers::LayerIntent>,
    #[serde(default)]
    pub password: Option<String>,
    #[serde(skip)]
    pub prior_incomplete: bool,
}

pub fn flags_visible(flags: i64, print: bool) -> bool {
    if flags & 2 != 0 {
        return false;
    }
    if print {
        flags & 4 != 0
    } else {
        flags & 32 == 0
    }
}

/// Normalizes CropBox/MediaBox selection and clears `/Contents` + `/Group` when
/// rendering a single isolated annotation.
pub fn prepare_slice_page_box<S: ByteSource + ?Sized>(
    target: &TargetedLoader<'_, '_, S>,
    page_box: PageBox,
    has_single_annotation: bool,
    page: &mut Dictionary,
) {
    // Hayro clips to the raw intersection. Match resolve_page_view's
    // MediaBox fallback when the inherited CropBox has no visible area.
    let rect = |key: &[u8]| {
        read_normalized_rect(&target.document, page.get(key).ok()?)
            .ok()
            .flatten()
    };
    if page_box == PageBox::Media
        || (page.has(b"CropBox")
            && rect(b"CropBox")
                .and_then(|crop| intersect_rect(crop, rect(b"MediaBox")?))
                .is_none())
    {
        page.remove(b"CropBox");
    }
    if has_single_annotation {
        page.remove(b"Contents");
        page.remove(b"Group");
    }
}

pub fn build_untouched_appearance<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    dict: &Dictionary,
    widgets: &mut WidgetPaint,
    print: bool,
) -> Result<Option<Dictionary>> {
    target.load_dict_keys_shallow(dict, &[b"F", b"Subtype"])?;
    let flags = annotation_print_flags(&target.document, dict);
    if !flags_visible(flags, print) {
        return Ok(None);
    }
    let Ok(subtype) = dict
        .get_deref(b"Subtype", &target.document)
        .and_then(Object::as_name)
    else {
        return Ok(None);
    };
    if matches!(subtype, b"Popup" | b"FileAttachment" | b"Text") && !dict.has(b"AP") && !print {
        // The interactive text and attachment icons belong to the DOM layer.
        return Ok(None);
    }
    let mut appearance = Dictionary::new();
    appearance.set("Subtype", Object::Name(subtype.to_vec()));
    // The shared compositor accepts printable annotations. This is a
    // private copy of the entries already selected by the requested intent.
    set_print_flag(&mut appearance, flags);
    for key in [b"Rect".as_slice(), b"OC", b"CA", b"BM"] {
        if let Ok(value) = dict.get(key) {
            appearance.set(key.to_vec(), value.clone());
        }
    }
    let widget = subtype == b"Widget";
    let normal = if widget {
        widgets.select(target, dict, &mut appearance)?
    } else {
        selected_appearance(target, dict)?
    };
    if let Some(reference) = normal {
        appearance.set("AP", dictionary! { "N" => reference });
    } else if widget {
        // Never follow unrelated /Contents, /A, /AA, /Kids, or /Parent.
        for key in [b"AS".as_slice(), b"MK", b"BS", b"Border", b"RD", b"C"] {
            if let Ok(value) = dict.get(key) {
                appearance.set(key.to_vec(), value.clone());
            }
        }
    } else {
        for key in [
            b"C".as_slice(),
            b"IC",
            b"BS",
            b"Border",
            b"RD",
            b"LE",
            b"L",
            b"Vertices",
            b"InkList",
            b"QuadPoints",
            b"Contents",
            b"DA",
            b"Q",
            b"DS",
            b"IT",
            b"CL",
            b"Rotate",
            b"AS",
            b"MK",
        ] {
            if !appearance.has(key) {
                if let Ok(value) = dict.get(key) {
                    appearance.set(key.to_vec(), value.clone());
                }
            }
        }
    }
    Ok(Some(appearance))
}

impl SliceHooks for ReaderSliceOptions {
    fn prior_complete(&self) -> bool {
        !self.prior_incomplete
    }

    fn print(&self) -> bool {
        self.intent == Intent::Print
    }

    fn layer_config(&self) -> layers::LayerConfig {
        let intent = self.layer_intent.unwrap_or(match self.intent {
            Intent::Print => layers::LayerIntent::Print,
            Intent::None | Intent::Display => layers::LayerIntent::Display,
        });
        layers::LayerConfig::new(self.layer_policy, intent)
    }

    fn select<S: ByteSource + ?Sized>(
        &self,
        target: &mut TargetedLoader<'_, '_, S>,
        page_id: ObjectId,
        page_number: u32,
        page: &mut Dictionary,
    ) -> Result<()> {
        prepare_slice_page_box(target, self.page_box, self.annotation_id.is_some(), page);
        if self.intent == Intent::None {
            return Ok(());
        }
        let entries = match target
            .document
            .get_dictionary(page_id)?
            .get(b"Annots")
            .cloned()
        {
            Ok(raw) => match target.ensure_resolved_object(raw)? {
                Object::Array(entries) => entries,
                _ => Vec::new(),
            },
            Err(_) => Vec::new(),
        };
        if entries.len() > MAX_ANNOTATIONS {
            return Err(domain_error(
                NativeErrorCode::TooLarge,
                "Viewer appearance count exceeds its limit",
            ));
        }

        let mut widgets = WidgetPaint::new();
        let mut selected = Vec::new();
        let mut seen = HashSet::new();

        for (index, entry) in entries.into_iter().enumerate() {
            let id = match entry {
                Object::Reference(reference) => {
                    let actual = target.resolve_object_id(reference)?;
                    if !seen.insert(actual) {
                        continue;
                    }
                    format_pdf_object_ref(actual)
                }
                Object::Dictionary(_) => format!("inline_{page_number}_{index}"),
                _ => continue,
            };
            let excluded_by_filter = self
                .annotation_id
                .as_ref()
                .is_some_and(|selected| selected != &id)
                || self.hidden_annotation_ids.contains(&id);
            if excluded_by_filter {
                continue;
            }
            let Object::Dictionary(dict) = target.ensure_resolved_object(entry)? else {
                continue;
            };
            if let Some(appearance) =
                build_untouched_appearance(target, &dict, &mut widgets, self.print())?
            {
                selected.push(Object::Dictionary(appearance));
            }
        }
        if !selected.is_empty() {
            page.set("Annots", selected);
        }
        Ok(())
    }
}

pub fn read_viewer_slice<S: ByteSource>(
    source: S,
    len: u64,
    page_number: u32,
    tail: &[u8],
) -> Result<Vec<u8>> {
    ViewerSourceSession::request_decrypting(source, len)?.read_viewer_slice_with_prefix(
        page_number,
        tail,
        0,
    )
}

impl<S: ByteSource> ViewerSourceSession<S> {
    /// One page's rendering slice (`OP_READ_VIEWER_SLICE`) after `prefix_len`
    /// reserved bytes, using read-only appearance flattening.
    pub fn read_viewer_slice_with_prefix(
        &mut self,
        page_number: u32,
        tail: &[u8],
        prefix_len: usize,
    ) -> Result<Vec<u8>> {
        if tail.len() > MAX_ORDINARY_TAIL_BYTES {
            return Err(domain_error(
                NativeErrorCode::TooLarge,
                "Oversized viewer appearance options",
            ));
        }
        let options: ReaderSliceOptions =
            parse_json_sidecar_bytes(tail, "viewer appearance options")?;
        if options.hidden_annotation_ids.len() > MAX_ANNOTATIONS
            || options
                .hidden_annotation_ids
                .iter()
                .chain(options.annotation_id.iter())
                .any(|id| id.is_empty() || id.len() > 128)
        {
            return Err(domain_error(
                NativeErrorCode::InvalidRequest,
                "Invalid viewer appearance selection",
            ));
        }
        self.prepare_backing(ReadPolicy::Display, options.password.as_deref())?;
        let (source, len, indexes) = self.active_backing();
        slice::read_selected_page_slice(
            &source,
            len,
            indexes,
            page_number,
            MAX_SLICE_BYTES,
            prefix_len,
            &options,
        )
        .map(|s| s.bytes)
    }

    /// Runs `slice::read_selected_page_slice` with custom EVB slice hooks
    /// (edits + full EVB appearance flattener).
    pub fn read_viewer_slice_with_hooks(
        &mut self,
        page_number: u32,
        max_bytes: usize,
        prefix_len: usize,
        password: Option<&str>,
        hooks: &impl SliceHooks,
    ) -> Result<Vec<u8>> {
        self.prepare_backing(ReadPolicy::Display, password)?;
        let (source, len, indexes) = self.active_backing();
        slice::read_selected_page_slice(
            &source,
            len,
            indexes,
            page_number,
            max_bytes,
            prefix_len,
            hooks,
        )
        .map(|s| s.bytes)
    }
}

/// One lazy set of form defaults per page. The field tree, its other pages,
/// actions, and XFA packets are never copied into a rendering slice.
pub struct WidgetPaint {
    defaults: Option<Dictionary>,
    work: annotations::WorkBudget,
    stream_bytes: usize,
}

impl Default for WidgetPaint {
    fn default() -> Self {
        Self::new()
    }
}

impl WidgetPaint {
    pub fn new() -> Self {
        Self {
            defaults: None,
            work: annotations::WorkBudget::for_page(),
            stream_bytes: 1024 * 1024,
        }
    }

    pub fn select<S: ByteSource + ?Sized>(
        &mut self,
        target: &mut TargetedLoader<'_, '_, S>,
        widget: &Dictionary,
        appearance: &mut Dictionary,
    ) -> Result<Option<ObjectId>> {
        if self.defaults.is_none() {
            let raw = target
                .document
                .catalog()
                .and_then(|d| d.get(b"AcroForm"))
                .ok()
                .cloned();
            let defaults = match raw
                .map(|raw| target.ensure_resolved_object(raw))
                .transpose()?
            {
                Some(Object::Dictionary(form)) => form,
                _ => Dictionary::new(),
            };
            target.load_dict_keys_shallow(&defaults, &[b"NeedAppearances"])?;
            self.defaults = Some(defaults);
        }
        let defaults = self.defaults.as_ref().unwrap();
        let regenerate = matches!(
            defaults.get_deref(b"NeedAppearances", &target.document),
            Ok(Object::Boolean(true))
        );
        if !regenerate {
            if let Some(normal) = normal_appearance(target, widget, Some(&mut self.work.remaining))?
            {
                return Ok(Some(normal));
            }
        }
        // A stored appearance remains authoritative for button/signature
        // widgets, and for fields whose data cannot safely be reconstructed.
        let fallback = |target: &mut TargetedLoader<'_, '_, S>| {
            if regenerate {
                selected_appearance(target, widget)
            } else {
                Ok(None)
            }
        };
        let Some(chain) = collect_widget_chain(target, widget, &mut self.work.remaining)? else {
            return fallback(target);
        };
        let Some(Object::Name(kind)) = inherited_value(target, &chain, b"FT")? else {
            return fallback(target);
        };
        if !matches!(kind.as_slice(), b"Tx" | b"Ch" | b"Btn") {
            return fallback(target);
        }
        if regenerate && kind == b"Btn" {
            if let Some(normal) = normal_appearance(target, widget, Some(&mut self.work.remaining))?
            {
                return Ok(Some(normal));
            }
        }
        // Resolve scalars before object collection. In particular an indirect
        // password value must not survive as an orphan object after flattening.
        for key in [b"Ff".as_slice(), b"DA", b"Q", b"MaxLen"] {
            let mut value = inherited_value(target, &chain, key)?;
            if value.is_none() && matches!(key, b"DA" | b"Q") {
                value = inherited_value(target, std::slice::from_ref(defaults), key)?;
            }
            if let Some(value @ (Object::Integer(_) | Object::String(..))) = value {
                appearance.set(key.to_vec(), value);
            }
        }
        if kind == b"Ch" {
            if !annotations::project_choice(target, &chain, &mut self.work, appearance)? {
                return fallback(target);
            }
        } else {
            match inherited_value(target, &chain, b"V")? {
                Some(value @ (Object::Integer(_) | Object::String(..) | Object::Name(_))) => {
                    appearance.set("V", value);
                }
                Some(Object::Stream(stream)) if kind == b"Tx" => {
                    // A sparse stream is a dictionary with an unread body. Read
                    // just that range, never attach the source object to the slice.
                    let id = chain.iter().find_map(|field| {
                        let (id, value) =
                            target.document.dereference(field.get(b"V").ok()?).ok()?;
                        value.as_stream().ok()?;
                        id
                    });
                    let Some(id) = id else { return Ok(None) };
                    target.load_dict_keys_shallow(&stream.dict, &[b"Filter", b"DecodeParms"])?;
                    let Some(bytes) = slice::decoded_stream(
                        &target.loader.reader.bytes,
                        &target.document,
                        &target.loader.streams,
                        id,
                        self.stream_bytes,
                    ) else {
                        self.stream_bytes = 0;
                        return Ok(None);
                    };
                    // Repeated references consume the page budget again,
                    // even for encodings that decode to very little text.
                    let encoded = target
                        .stream_range(id)
                        .map_or(stream.content.len(), |(_, len)| len as usize);
                    self.stream_bytes = self.stream_bytes.saturating_sub(encoded.max(bytes.len()));
                    let mut value = Object::string_literal(bytes);
                    if appearance.get(b"Ff").and_then(Object::as_i64).unwrap_or(0) & (1 << 13) != 0
                    {
                        let Some(text) = crate::types::pdf_string_to_text(&value) else {
                            return Ok(None);
                        };
                        value = Object::string_literal(
                            text.chars()
                                .map(|c| match c {
                                    '\r' | '\n' => c,
                                    _ => '*',
                                })
                                .collect::<String>(),
                        );
                    }
                    appearance.set("V", value);
                }
                _ => {}
            }
        }
        if kind != b"Btn" {
            let font = appearance
                .get(b"DA")
                .ok()
                .and_then(|obj| obj.as_str().ok())
                .and_then(parse_default_appearance_bytes)
                .and_then(|parsed| parsed.da.font)
                .unwrap_or_else(|| b"Helv".to_vec());
            for dict in chain.iter().chain([defaults]) {
                let Some(value) = widget_font(target, dict, &font)? else {
                    continue;
                };
                appearance.set(
                    "DR",
                    dictionary! { "Font" => Dictionary::from_iter([(font, value)]) },
                );
                break;
            }
        }
        appearance.set("FT", Object::Name(kind));
        Ok(None)
    }
}

fn widget_font<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    dict: &Dictionary,
    name: &[u8],
) -> Result<Option<Object>> {
    let Ok(resources) = dict.get(b"DR") else {
        return Ok(None);
    };
    let Object::Dictionary(resources) = target.ensure_resolved_object(resources.clone())? else {
        return Ok(None);
    };
    let Ok(fonts) = resources.get(b"Font") else {
        return Ok(None);
    };
    let Object::Dictionary(fonts) = target.ensure_resolved_object(fonts.clone())? else {
        return Ok(None);
    };
    Ok(fonts.get(name).ok().cloned())
}

// Match the print rule: empty streams are valid; nonempty streams need a
// finite positive BBox and, if present, a nonsingular finite Matrix. The
// targeted reader stores empty stream skeletons, so consult the source extent.
fn usable_radio_state<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    widget: &Dictionary,
    state: &[u8],
) -> Result<bool> {
    let Ok(ap) = widget.get(b"AP") else {
        return Ok(false);
    };
    let Object::Dictionary(ap) = target.ensure_resolved_object(ap.clone())? else {
        return Ok(false);
    };
    let Ok(normal) = ap.get(b"N") else {
        return Ok(false);
    };
    let Object::Dictionary(states) = target.ensure_resolved_object(normal.clone())? else {
        return Ok(false);
    };
    let Ok(raw) = states.get(state) else {
        return Ok(false);
    };
    let Object::Stream(stream) = target.ensure_resolved_object(raw.clone())? else {
        return Ok(false);
    };
    let id = raw
        .as_reference()
        .ok()
        .map(|id| target.resolve_object_id(id))
        .transpose()?;
    if stream.content.is_empty()
        && id
            .and_then(|id| target.stream_range(id))
            .is_none_or(|(_, len)| len == 0)
    {
        return Ok(true);
    }
    target.load_dict_keys_shallow(&stream.dict, &[b"BBox", b"Matrix"])?;
    if stream
        .dict
        .get(b"BBox")
        .ok()
        .and_then(|bbox| read_normalized_rect(&target.document, bbox).ok().flatten())
        .is_none()
    {
        return Ok(false);
    }
    if let Ok(matrix) = stream.dict.get(b"Matrix") {
        let numbers = (|| {
            let values = target
                .document
                .dereference(matrix)
                .ok()?
                .1
                .as_array()
                .ok()?;
            if values.len() != 6 {
                return None;
            }
            values
                .iter()
                .map(|value| object_to_f64(target.document.dereference(value).ok()?.1).ok())
                .collect::<Option<Vec<_>>>()
        })();
        let Some(m) = numbers else { return Ok(false) };
        if !m.iter().all(|v| v.is_finite()) || m[0] * m[3] - m[1] * m[2] == 0.0 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Inherit the button answer for an unambiguous state or radios in unison.
fn inherited_button_value<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    widget: &Dictionary,
    remaining: &mut usize,
) -> Result<Option<Vec<u8>>> {
    let Some(chain) = collect_widget_chain(target, widget, remaining)? else {
        return Ok(None);
    };
    if !matches!(inherited_value(target, &chain, b"FT")?, Some(Object::Name(kind)) if kind == b"Btn")
    {
        return Ok(None);
    }
    let flags = match inherited_value(target, &chain, b"Ff")? {
        Some(Object::Integer(flags)) => flags,
        _ => 0,
    };
    if flags & i64::from(annotations::FIELD_FLAG_PUSHBUTTON) != 0 {
        return Ok(None);
    }
    let Some(Object::Name(name)) = inherited_value(target, &chain, b"V")? else {
        return Ok(None);
    };
    if flags & i64::from(annotations::FIELD_FLAG_RADIO) != 0 && name != b"Off" {
        let in_unison = flags & (1 << 25) != 0;
        let Some(kids) = chain.get(1).and_then(|parent| parent.get(b"Kids").ok()) else {
            return Ok(None);
        };
        let Ok(Object::Array(kids)) = target.ensure_resolved_object(kids.clone()) else {
            return Ok(None);
        };
        let Some(left) = remaining.checked_sub(kids.len()) else {
            return Ok(None);
        };
        *remaining = left;
        let mut selected = false;
        for kid in kids {
            let kid = match target.ensure_resolved_object(kid) {
                Ok(Object::Dictionary(kid)) => kid,
                Ok(_) => continue,
                Err(error) if super::super::is_parse_error(error.as_ref()) => continue,
                Err(_) => return Ok(None),
            };
            match usable_radio_state(target, &kid, &name) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(error) if super::super::is_parse_error(error.as_ref()) => continue,
                Err(_) => return Ok(None),
            }
            if !in_unison && (selected || &kid != widget) {
                return Ok(None);
            }
            selected |= &kid == widget;
        }
        if !selected {
            return Ok(None);
        }
    }
    Ok(Some(name))
}

/// Select just the normal appearance. Do not load rollover, down, or
/// unselected widget state streams.
pub fn selected_appearance<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    dict: &Dictionary,
) -> Result<Option<ObjectId>> {
    normal_appearance(target, dict, None)
}

fn normal_appearance<S: ByteSource + ?Sized>(
    target: &mut TargetedLoader<'_, '_, S>,
    dict: &Dictionary,
    remaining: Option<&mut usize>,
) -> Result<Option<ObjectId>> {
    let Ok(raw) = dict.get(b"AP") else {
        return Ok(None);
    };
    let Object::Dictionary(ap) = target.ensure_resolved_object(raw.clone())? else {
        return Ok(None);
    };
    let Ok(normal) = ap.get(b"N") else {
        return Ok(None);
    };
    let raw_id = match target.ensure_resolved_object(normal.clone())? {
        Object::Stream(_) => normal.as_reference().ok(),
        Object::Dictionary(states) => {
            target.load_dict_keys_shallow(dict, &[b"AS", b"V"])?;
            let local = dict
                .get_deref(b"AS", &target.document)
                .or_else(|_| dict.get_deref(b"V", &target.document))
                .and_then(Object::as_name)
                .ok();
            let stored = |state: &[u8]| states.get(state).and_then(Object::as_reference).ok();
            match (local, remaining) {
                (Some(state), _) => stored(state),
                (None, Some(budget)) if dict.has(b"Parent") => {
                    inherited_button_value(target, dict, budget)?
                        .as_deref()
                        .and_then(stored)
                        .or_else(|| stored(b"Off"))
                }
                _ => stored(b"Off"),
            }
        }
        _ => None,
    };
    let Some(id) = raw_id else { return Ok(None) };
    let id = target.resolve_object_id(id)?;
    Ok(match target.document.objects.get_mut(&id) {
        Some(Object::Stream(stream)) => {
            // ISO 32000 defines annotation appearance streams as Form XObjects.
            // Older writers omit the redundant subtype when under /AP.
            if !stream.dict.has(b"Subtype") {
                stream.dict.set("Subtype", "Form");
            }
            Some(id)
        }
        _ => None,
    })
}

pub fn read_selected_page_slice_pub<B: ByteSource + ?Sized>(
    source: &B,
    len: u64,
    indexes: &mut ViewerIndexes,
    page_number: u32,
    max_bytes: usize,
    prefix_len: usize,
    hooks: &impl SliceHooks,
) -> Result<Vec<u8>> {
    slice::read_selected_page_slice(
        source,
        len,
        indexes,
        page_number,
        max_bytes,
        prefix_len,
        hooks,
    )
    .map(|s| s.bytes)
}

#[cfg(test)]
mod stream_field_tests {
    use super::*;
    use crate::pdf_source::viewer::viewer_index;
    use lopdf::Stream;

    fn project(bytes: Vec<u8>, compress: bool, password: bool) -> Dictionary {
        let mut doc = Document::with_version("1.7");
        let mut stream = Stream::new(Dictionary::new(), bytes);
        if compress {
            stream.compress().unwrap();
            assert!(stream.dict.has(b"Filter"));
        }
        let value = doc.add_object(stream);
        let field = doc.add_object(dictionary! {
            "FT" => "Tx", "V" => value, "Ff" => if password { 0x3000 } else { 0x1000 },
        });
        let root = doc.add_object(dictionary! {
            "Type" => "Catalog", "AcroForm" => dictionary! { "Fields" => vec![Object::Reference(field)] },
        });
        doc.trailer.set("Root", root);
        let mut data = Vec::new();
        doc.save_to(&mut data).unwrap();
        let (reader, index) =
            viewer_index(data.as_slice(), data.len() as u64, ReadPolicy::Display).unwrap();
        let mut target = TargetedLoader::new(&reader, &index);
        target.ensure_object(root).unwrap();
        let widget = dictionary! { "Parent" => field, "Subtype" => "Widget" };
        let mut paint = Dictionary::new();
        WidgetPaint::new()
            .select(&mut target, &widget, &mut paint)
            .unwrap();
        paint
    }

    #[test]
    fn stream_field_projects_multiline_text_and_masks_passwords() {
        let text = "First\nSecond\n".repeat(40);
        for compressed in [false, true] {
            let paint = project(text.as_bytes().to_vec(), compressed, false);
            assert_eq!(paint.get(b"V").unwrap().as_str().unwrap(), text.as_bytes());
            let masked = project(text.as_bytes().to_vec(), compressed, true);
            assert_eq!(
                masked.get(b"V").unwrap().as_str().unwrap(),
                "*****\n******\n".repeat(40).as_bytes()
            );
        }
    }

    #[test]
    fn stream_field_refuses_oversized_decoded_answers() {
        let paint = project(vec![b'x'; (1 << 20) + 1], true, false);
        assert!(!paint.has(b"V") && !paint.has(b"FT"));
    }
}

#[test]
fn inherited_checkbox_value_does_not_select_radio_siblings() {
    use super::viewer_index;
    use lopdf::Stream;
    let mut doc = Document::with_version("1.7");
    let on = doc.add_object(Stream::new(
        dictionary! { "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()] },
        b"0 0 m 1 1 l S".to_vec(),
    ));
    let off = doc.add_object(Stream::new(
        dictionary! { "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()] },
        Vec::new(),
    ));
    let checkbox = doc.add_object(dictionary! { "FT" => "Btn", "V" => "Yes" });
    let radio = doc.add_object(dictionary! { "FT" => "Btn", "Ff" => 1 << 15, "V" => "Yes" });
    let root = doc.add_object(dictionary! { "Type" => "Catalog" });
    doc.trailer.set("Root", root);
    let mut data = Vec::new();
    doc.save_to(&mut data).unwrap();
    let (reader, index) =
        viewer_index(data.as_slice(), data.len() as u64, ReadPolicy::Display).unwrap();
    let mut target = TargetedLoader::new(&reader, &index);
    target.ensure_object(root).unwrap();
    let mut paint = WidgetPaint::new();
    for (parent, state, expected) in [
        (checkbox, None, on),
        (checkbox, Some("Off"), off),
        (radio, Some("Yes"), on),
        (radio, None, off),
    ] {
        let mut widget = dictionary! {
            "Subtype" => "Widget", "Parent" => parent,
            "AP" => dictionary! { "N" => dictionary! { "Yes" => on, "Off" => off } },
        };
        if let Some(name) = state {
            widget.set("AS", name);
        }
        assert_eq!(
            paint
                .select(&mut target, &widget, &mut Dictionary::new())
                .unwrap(),
            Some(expected)
        );
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
enum RadioSiblingDefect {
    MissingAppearance,
    DanglingState,
    InvalidBox,
    InvalidMatrix,
}

#[cfg(test)]
fn radio_group_paint(
    equal_states: bool,
    override_value: bool,
    in_unison: bool,
    defect: Option<RadioSiblingDefect>,
) -> [bool; 2] {
    use super::viewer_index;
    use lopdf::Stream;
    let mut doc = Document::with_version("1.7");
    let on = doc.add_object(Stream::new(
        dictionary! { "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()] },
        b"0 0 m 1 1 l S".to_vec(),
    ));
    let off = doc.add_object(Stream::new(
        dictionary! { "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()] },
        Vec::new(),
    ));
    let flags = (1 << 15) | if in_unison { 1 << 25 } else { 0 };
    let outer = doc.add_object(dictionary! { "FT" => "Btn", "Ff" => flags, "V" => "Yes" });
    let group = doc.add_object(dictionary! { "Parent" => outer });
    if override_value {
        doc.get_dictionary_mut(group).unwrap().set("V", "No");
    }
    let first = doc.add_object(dictionary! {
        "Subtype" => "Widget", "Parent" => group,
        "AP" => dictionary! { "N" => dictionary! { "Yes" => on, "Off" => off } },
    });
    let mut other = dictionary! { "Off" => off };
    other.set(if equal_states { "Yes" } else { "No" }, on);
    let mut second = dictionary! { "Subtype" => "Widget", "Parent" => group };
    match defect {
        Some(RadioSiblingDefect::DanglingState) => other.set("Yes", Object::Reference((999, 0))),
        Some(RadioSiblingDefect::InvalidBox) => {
            let invalid = doc.add_object(Stream::new(dictionary! {}, b"0 0 m 1 1 l S".to_vec()));
            other.set("Yes", invalid);
        }
        Some(RadioSiblingDefect::InvalidMatrix) => {
            let invalid = doc.add_object(Stream::new(
                dictionary! { "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()], "Matrix" => vec![0.into(); 6] },
                b"0 0 m 1 1 l S".to_vec(),
            ));
            other.set("Yes", invalid);
        }
        _ => {}
    }
    if !matches!(defect, Some(RadioSiblingDefect::MissingAppearance)) {
        second.set("AP", dictionary! { "N" => other });
    }
    let second = doc.add_object(second);
    let root = doc.add_object(dictionary! { "Type" => "Catalog" });
    doc.get_dictionary_mut(group).unwrap().set(
        "Kids",
        vec![Object::Reference(first), Object::Reference(second)],
    );
    doc.get_dictionary_mut(outer)
        .unwrap()
        .set("Kids", vec![Object::Reference(group)]);
    doc.trailer.set("Root", root);
    let mut data = Vec::new();
    doc.save_to(&mut data).unwrap();
    let (reader, index) =
        viewer_index(data.as_slice(), data.len() as u64, ReadPolicy::Display).unwrap();
    let mut target = TargetedLoader::new(&reader, &index);
    target.ensure_object(root).unwrap();
    let mut paint = WidgetPaint::new();
    [first, second].map(|id| {
        target.ensure_object(id).unwrap();
        let widget = target.document.get_dictionary(id).unwrap().clone();
        let selected = paint
            .select(&mut target, &widget, &mut Dictionary::new())
            .unwrap();
        assert!(
            matches!(selected, Some(id) if id == on || id == off)
                || (matches!(defect, Some(RadioSiblingDefect::MissingAppearance))
                    && selected.is_none())
        );
        selected == Some(on)
    })
}

#[test]
fn radio_without_as_selects_unique_inherited_state() {
    assert_eq!(radio_group_paint(false, false, false, None), [true, false]);
}

#[test]
fn radio_without_as_leaves_equal_matches_off() {
    assert_eq!(radio_group_paint(true, false, false, None), [false, false]);
}

#[test]
fn radio_without_as_selects_equal_matches_only_in_unison() {
    assert_eq!(radio_group_paint(true, false, false, None), [false, false]);
    assert_eq!(radio_group_paint(true, false, true, None), [true, true]);
    assert_eq!(radio_group_paint(false, false, true, None), [true, false]);
}

#[test]
fn radio_without_as_respects_intervening_value() {
    assert_eq!(radio_group_paint(false, true, false, None), [false, true]);
}

#[test]
fn radio_without_as_ignores_definitely_unusable_sibling_states() {
    for defect in [
        RadioSiblingDefect::MissingAppearance,
        RadioSiblingDefect::DanglingState,
        RadioSiblingDefect::InvalidBox,
        RadioSiblingDefect::InvalidMatrix,
    ] {
        assert_eq!(
            radio_group_paint(true, false, false, Some(defect)),
            [true, false]
        );
    }
}
