use std::borrow::{Borrow, Cow};
use std::collections::{HashMap, HashSet};
use std::sync::MutexGuard;

use evb_pdf_wasm_support::{NativeError, NativeErrorCode};
use hayro_interpret::hayro_syntax::content::UntypedIter;
use hayro_interpret::hayro_syntax::object::{
    Array, Dict, Name, Number, Object, ObjectIdentifier, Stream,
};
use hayro_interpret::hayro_syntax::page::{Page, Resources};
use hayro_interpret::Stop;
use kurbo::Affine;
use zlib_rs::{Inflate, InflateFlush, Status};

use crate::{
    MAX_CONTENT_STREAMS, MAX_CONTENT_STREAM_BYTES, MAX_FAX_PIXELS, MAX_FLATE_SCAN_SAMPLES,
    MAX_IMAGE_DECODED_BYTES, MAX_IMAGE_PIXELS, MAX_LARGE_SCAN_SIBLING_PIXELS, MAX_RESOURCE_DEPTH,
    MAX_RESOURCE_OBJECTS, MAX_STREAM_FILTERS, MAX_TILE_HEIGHT, MAX_TILE_PIXELS, MAX_TILE_WIDTH,
    MAX_TOTAL_DECODED_BYTES, MAX_TOTAL_IMAGE_DECODED_BYTES,
};

const MIN_ABS_DETERMINANT: f64 = 1e-18;
/// For a host that sets its own content limit.
const MAX_HOST_RESOURCE_OBJECTS: usize = 65_536;
/// Pictures are checked one at a time and cached within a budget, so this only
/// bounds the time to open a page, not memory.
const MAX_HOST_IMAGE_DECODED_BYTES: usize = 1024 * 1024 * 1024;
const INFLATE_SCRATCH_BYTES: usize = 64 * 1024;

pub(crate) fn invalid_request(message: impl Into<String>) -> NativeError {
    NativeError::new(NativeErrorCode::InvalidRequest, message)
}

pub(crate) fn too_large(message: impl Into<String>) -> NativeError {
    NativeError::new(NativeErrorCode::TooLarge, message)
}

/// Picture data with nothing readable in it.
pub(crate) fn damaged(message: impl Into<String>) -> NativeError {
    NativeError::new(NativeErrorCode::DamagedImage, message)
}

pub(crate) fn stopped() -> NativeError {
    NativeError::new(NativeErrorCode::Timeout, "Page render cancelled")
}

pub(crate) fn validate_dimensions(width: u32, height: u32) -> Result<(u16, u16), NativeError> {
    if width == 0 || height == 0 || width > MAX_TILE_WIDTH || height > MAX_TILE_HEIGHT {
        return Err(invalid_request(format!(
            "Invalid tile dimensions {width}x{height} (expected 1..={MAX_TILE_WIDTH} by 1..={MAX_TILE_HEIGHT})"
        )));
    }

    let pixels = u64::from(width) * u64::from(height);
    if pixels > u64::from(MAX_TILE_PIXELS) {
        return Err(too_large(format!(
            "Tile {width}x{height} ({pixels} px) exceeds the {MAX_TILE_PIXELS} px ceiling"
        )));
    }

    Ok((width as u16, height as u16))
}

pub(crate) fn validate_matrix(matrix: [f64; 6]) -> Result<Affine, NativeError> {
    if !matrix.iter().all(|value| value.is_finite()) {
        return Err(invalid_request(
            "PDF-to-target affine matrix contains non-finite values",
        ));
    }

    let det = matrix[0] * matrix[3] - matrix[1] * matrix[2];
    if !det.is_finite() {
        return Err(invalid_request(
            "PDF-to-target affine matrix determinant is non-finite",
        ));
    }
    if det.abs() < MIN_ABS_DETERMINANT {
        return Err(invalid_request("PDF-to-target affine matrix is singular"));
    }

    Ok(Affine::new(matrix))
}

struct ResourceBudget {
    bands: crate::bands::Bands,
    device_overrides: bool,
    visited_streams: HashSet<ObjectIdentifier>,
    visited_dicts: HashSet<usize>,
    visited_nodes: usize,
    total_decoded_bytes: usize,
    total_image_decoded_bytes: usize,
    max_image_pixels: u64,
    image_pixels: u64,
    /// Decoded instructions of the page and its forms and patterns.
    content_bytes: usize,
    content_limit: usize,
    decoded_limit: usize,
    object_limit: usize,
    image_decoded_limit: usize,
    large_scan: Option<ObjectIdentifier>,
    /// What that scan takes if it has to be decoded whole.
    large_scan_bytes: u64,
    large_scan_size: (u32, u32),
    /// What the large pictures that are decoded whole take.
    whole_bytes: u64,
    sets_transfer_functions: bool,
    inflater: Inflater,
}

/// SIMD raw-deflate decompressor and scratch buffer, reused across the Flate
/// streams of one page.
#[derive(Default)]
pub(crate) struct Inflater {
    inflate: Option<Inflate>,
    scratch: Vec<u8>,
    /// Whether the last stream was read to an end that its writer put there.
    ended: bool,
    /// Ends the reading early, see [`crate::bands::cancelled`].
    stop: Stop,
}

impl Inflater {
    pub(crate) fn new(stop: Stop) -> Self {
        Self {
            stop,
            ..Self::default()
        }
    }
}

impl ResourceBudget {
    fn new(images: crate::ImageBudget, slice_len: usize) -> Self {
        let mut content_limit = images.content_bytes.max(MAX_CONTENT_STREAM_BYTES);
        // A newly admitted slice may itself be one uncompressed page program.
        if slice_len > crate::MAX_PDF_BYTES {
            content_limit = content_limit.max(slice_len);
        }
        let stop = images.stop.clone();
        let (object_limit, image_decoded_limit) = if content_limit > MAX_CONTENT_STREAM_BYTES {
            (MAX_HOST_RESOURCE_OBJECTS, MAX_HOST_IMAGE_DECODED_BYTES)
        } else {
            (MAX_RESOURCE_OBJECTS, MAX_TOTAL_IMAGE_DECODED_BYTES)
        };
        Self {
            image_pixels: 0,
            content_bytes: 0,
            content_limit,
            decoded_limit: MAX_TOTAL_DECODED_BYTES + (content_limit - MAX_CONTENT_STREAM_BYTES),
            object_limit,
            image_decoded_limit,
            bands: crate::bands::Bands::new(images),
            device_overrides: false,
            visited_streams: HashSet::new(),
            visited_dicts: HashSet::new(),
            visited_nodes: 0,
            total_decoded_bytes: 0,
            total_image_decoded_bytes: 0,
            max_image_pixels: 0,
            sets_transfer_functions: false,
            large_scan: None,
            large_scan_bytes: 0,
            large_scan_size: (0, 0),
            whole_bytes: 0,
            inflater: Inflater::new(stop),
        }
    }

    /// Admit a picture beyond the fixed limits to be decoded at once. A host
    /// that names its picture memory has no other limit for it.
    fn admit_whole(&mut self, bytes: u64) -> bool {
        let total = self.whole_bytes.saturating_add(bytes);
        let fits = total <= self.bands.budget.codec_bytes() as u64;
        if fits {
            self.whole_bytes = total;
        }
        fits
    }

    fn charge_large_scan(&mut self, dict: &Dict<'_>) {
        self.large_scan_bytes = self.large_scan_bytes.saturating_add(whole_bytes(dict));
        self.large_scan_size = image_dimensions(dict);
    }

    fn set_large_scan(&mut self, dict: &Dict<'_>) {
        self.large_scan = dict.obj_id();
        self.charge_large_scan(dict);
    }

    /// Refuses a picture that does not fit in the memory still left.
    fn over_memory(&self, size: (u32, u32), bytes: u64) -> NativeError {
        let left = (self.bands.budget.codec_bytes() as u64).saturating_sub(self.whole_bytes);
        over_picture_memory(size, bytes, left)
    }

    fn enter_depth(depth: u32) -> Result<(), NativeError> {
        if depth > MAX_RESOURCE_DEPTH {
            return Err(too_large(format!(
                "PDF page resource nesting exceeds the {MAX_RESOURCE_DEPTH}-level ceiling"
            )));
        }
        Ok(())
    }

    fn visit_node(&mut self) -> Result<(), NativeError> {
        self.bands.budget.check()?;
        self.visited_nodes = self.visited_nodes.saturating_add(1);
        if self.visited_nodes > self.object_limit {
            return Err(too_large(format!(
                "PDF page resource graph exceeds the {}-object ceiling",
                self.object_limit
            )));
        }
        Ok(())
    }

    fn enter_dict(&mut self, dict: &Dict<'_>) -> Result<bool, NativeError> {
        // Direct dictionaries inherit their enclosing object's ID. Their
        // distinct source slices live for the whole PDF and also identify
        // a repeated indirect dictionary when walking a cycle.
        if !self.visited_dicts.insert(dict.data().as_ptr().addr()) {
            return Ok(false);
        }
        self.visit_node()?;
        Ok(true)
    }

    fn enter_stream(&mut self, stream: &Stream<'_>) -> Result<bool, NativeError> {
        if let Some(id) = stream.dict().obj_id() {
            if !self.visited_streams.insert(id) {
                return Ok(false);
            }
        }
        self.visit_node()?;
        Ok(true)
    }

    fn charge_decoded(&mut self, bytes: usize) -> Result<(), NativeError> {
        let next = self
            .total_decoded_bytes
            .checked_add(bytes)
            .ok_or_else(|| too_large("Decoded PDF resource bytes overflowed"))?;
        if next > self.decoded_limit {
            return Err(too_large(format!(
                "Decoded PDF page resource streams exceed the {}-byte ceiling",
                self.decoded_limit
            )));
        }
        self.total_decoded_bytes = next;
        Ok(())
    }

    fn charge_content(&mut self, bytes: usize) -> Result<(), NativeError> {
        self.content_bytes = self.content_bytes.saturating_add(bytes);
        self.charge_decoded(bytes)
    }

    fn charge_image_decoded(&mut self, bytes: usize) -> Result<(), NativeError> {
        let next = self
            .total_image_decoded_bytes
            .checked_add(bytes)
            .ok_or_else(|| too_large("Decoded PDF image stream bytes overflowed"))?;
        if next > self.image_decoded_limit {
            return Err(too_large(format!(
                "Decoded PDF image streams exceed the {}-byte ceiling",
                self.image_decoded_limit
            )));
        }
        self.total_image_decoded_bytes = next;
        Ok(())
    }
}

/// What the renderer needs to know about a validated page.
pub(crate) struct PageResources {
    pub(crate) bands: crate::bands::Bands,
    pub(crate) drawing: Option<crate::drawing::Drawing>,
    /// The largest image area, to guide rasterizer scratch reuse.
    pub(crate) max_image_pixels: u64,
    /// The page's own instructions, which stay decoded while it is open.
    pub(crate) page_content_bytes: usize,
    /// What a thread decodes for itself before it can draw: fonts and pictures.
    pub(crate) prepared_bytes: usize,
    /// Whether any graphics state names a transfer function. Transfer
    /// functions apply to images per draw, which rules out reusing decoded images.
    pub(crate) sets_transfer_functions: bool,
    /// Decoded instructions of the page, unless compiled, and of its forms and
    /// patterns.
    pub(crate) instruction_bytes: usize,
    pub(crate) large_page_turn: Option<MutexGuard<'static, ()>>,
}

pub(crate) fn validate_page_resources(
    page: &Page<'_>,
    images: crate::ImageBudget,
    slice_len: usize,
) -> Result<PageResources, NativeError> {
    let mut budget = ResourceBudget::new(images, slice_len);
    budget.bands.page_partial = page.raw().get::<bool>(PARTIAL_SCAN) == Some(true);
    let streams = page_content_streams(page.raw(), budget.object_limit)?;
    // Page::page_stream concatenates every occurrence, including repeated
    // references. Count them all, even when an early one needs streaming.
    for _ in &streams {
        budget.visit_node()?;
    }
    validate_resources(page.resources(), 0, &mut budget)?;
    let mut large_page_turn = None;
    let measured = match measure_page_contents(&streams, MAX_CONTENT_STREAM_BYTES, &mut budget) {
        Err(error) if error.code == NativeErrorCode::TooLarge => {
            large_page_turn = budget.bands.budget.large_page_turn();
            match crate::drawing::Drawing::compile(
                page.resources(),
                &streams,
                &budget.bands.budget.stop,
            ) {
                Some(drawing) => Ok((drawing.program.len(), Some(drawing))),
                None if budget.content_limit > MAX_CONTENT_STREAM_BYTES => {
                    let limit = budget.content_limit;
                    measure_page_contents(&streams, limit, &mut budget).map(|len| (len, None))
                }
                None => Err(error),
            }
        }
        measured => measured.map(|len| (len, None)),
    };
    let (page_content_bytes, drawing) = measured?;
    budget.charge_content(page_content_bytes)?;
    let large_scan = budget.large_scan_bytes > 0;
    if large_page_turn.is_none()
        && (large_scan
            || budget.whole_bytes > 0
            || budget.content_bytes > MAX_CONTENT_STREAM_BYTES
            || budget.total_decoded_bytes > MAX_TOTAL_DECODED_BYTES
            || budget.total_image_decoded_bytes > MAX_TOTAL_IMAGE_DECODED_BYTES)
    {
        large_page_turn = budget.bands.budget.large_page_turn();
    }
    let instruction_bytes = if drawing.is_some() {
        budget.content_bytes - page_content_bytes
    } else {
        budget.content_bytes
    };
    let unbounded =
        large_scan && (drawing.is_some() || !bounded_scan_draws(page, budget.large_scan));
    let recolored = budget.device_overrides || budget.sets_transfer_functions;
    // Such a page would read the scan anew for each draw, or needs its colors
    // at once. Decode it whole then, where the host has the memory.
    let whole = (unbounded || recolored && large_scan)
        && !budget.bands.has_file_scan()
        && budget.admit_whole(budget.large_scan_bytes);
    if whole {
        budget.bands.decode_scan_whole();
    } else if unbounded && !budget.bands.has_file_scan() {
        return Err(budget.over_memory(budget.large_scan_size, budget.large_scan_bytes));
    } else if unbounded {
        return Err(too_large(
            "High-resolution scan requires one direct image draw on a bounded page",
        ));
    }
    budget.bands.check_file_scan()?;
    if !budget.bands.is_empty() && recolored {
        return Err(too_large(
            "Streamed images require unmodified device colors",
        ));
    }
    Ok(PageResources {
        bands: budget.bands,
        drawing,
        max_image_pixels: budget.max_image_pixels,
        page_content_bytes,
        // Four bytes for each pixel of a decoded picture.
        prepared_bytes: (budget.total_decoded_bytes - budget.content_bytes)
            .saturating_add(usize::try_from(budget.image_pixels * 4).unwrap_or(usize::MAX)),
        sets_transfer_functions: budget.sets_transfer_functions,
        instruction_bytes,
        large_page_turn,
    })
}

// Only simple graphics state can accompany a large scan. In particular,
// no state may run a transfer function, select a font, or paint a soft mask.
fn simple_scan_state(state: &Dict<'_>) -> bool {
    state.keys().all(|key| match key.as_ref() {
        b"Type" | b"LW" | b"LC" | b"LJ" | b"ML" | b"D" | b"RI" | b"FL" | b"SM" | b"SA" | b"BM"
        | b"CA" | b"ca" | b"OP" | b"op" | b"OPM" | b"AIS" | b"TK" => true,
        b"SMask" => state.get::<Name<'_>>(&key).as_deref() == Some(b"None"),
        b"TR" | b"TR2" => matches!(
            state.get::<Name<'_>>(&key).as_deref(),
            Some(b"Identity" | b"Default")
        ),
        _ => false,
    })
}

// Count a small sibling together with its mask on each draw. Leave images
// with separate codec-level bitmap dimensions (fax and JBIG2) out of this
// exception so their dictionary alone cannot understate the pixel cost.
fn sibling_pixels(dict: &Dict<'_>) -> Option<u64> {
    let pixels = |d: &Dict<'_>| {
        let (w, h) = image_dimensions(d);
        if w == 0
            || h == 0
            || w.max(h) > u32::from(u16::MAX)
            || d.get::<Name<'_>>(b"Subtype").as_deref() != Some(b"Image")
            || parse_stream_filters(d)
                .ok()?
                .iter()
                .any(|(f, _)| !matches!(f, StreamFilter::Dct | StreamFilter::Flate))
        {
            return None;
        }
        Some(u64::from(w) * u64::from(h))
    };
    let mut total = pixels(dict)?;
    for key in [b"Mask".as_slice(), b"SMask"] {
        if let Some(mask) = dict.get::<Stream<'_>>(key) {
            let d = mask.dict();
            if d.contains_key(b"Mask") || d.contains_key(b"SMask") {
                return None;
            }
            total += pixels(d)?;
        }
    }
    (total <= MAX_LARGE_SCAN_SIBLING_PIXELS).then_some(total)
}

// Bounds for vector annotation appearances drawn beside a streamed large scan.
// Every admitted Form pays at least `MIN_SCAN_APPEARANCE_BYTES` and 1 op/draw
// so empty or tiny Forms cannot be replayed without bound.
const MIN_SCAN_APPEARANCE_BYTES: usize = 64;
const MAX_SCAN_APPEARANCE_BYTES: usize = 1 << 20;
const MAX_SCAN_APPEARANCE_DRAWS: usize = 512;
const MAX_SCAN_APPEARANCE_OPS: usize = 16_384;
const MAX_SCAN_APPEARANCE_SEGMENTS: usize = 8_192;
const MAX_SCAN_APPEARANCE_STATE_DEPTH: u32 = 8;
const MAX_SCAN_APPEARANCE_FORM_DEPTH: u32 = 2;
const MAX_SCAN_APPEARANCE_COORD: f64 = 100_000.0;
const MAX_SCAN_APPEARANCE_SCALE: f64 = 1_000.0;
const MAX_SCAN_APPEARANCE_LINE_WIDTH: f64 = 1_000.0;

#[derive(Clone, Copy)]
struct AppearanceCost {
    bytes: usize,
    ops: usize,
    segments: usize,
    draws: usize,
}

impl AppearanceCost {
    fn checked_add(self, other: Self) -> Option<Self> {
        let bytes = self.bytes.checked_add(other.bytes)?;
        let ops = self.ops.checked_add(other.ops)?;
        let segments = self.segments.checked_add(other.segments)?;
        let draws = self.draws.checked_add(other.draws)?;
        (bytes <= MAX_SCAN_APPEARANCE_BYTES
            && ops <= MAX_SCAN_APPEARANCE_OPS
            && segments <= MAX_SCAN_APPEARANCE_SEGMENTS
            && draws <= MAX_SCAN_APPEARANCE_DRAWS)
            .then_some(Self {
                bytes,
                ops,
                segments,
                draws,
            })
    }

    fn checked_sub(self, other: Self) -> Option<Self> {
        Some(Self {
            bytes: self.bytes.checked_sub(other.bytes)?,
            ops: self.ops.checked_sub(other.ops)?,
            segments: self.segments.checked_sub(other.segments)?,
            draws: self.draws.checked_sub(other.draws)?,
        })
    }
}

// Appearance ExtGState admits only non-allocating compositing/opacity flags
// (no dash arrays, stroke props, fonts, soft masks, or transfer functions).
fn simple_appearance_state(state: &Dict<'_>) -> bool {
    state.keys().all(|key| match key.as_ref() {
        b"Type" => state.get::<Name<'_>>(&key).as_deref() == Some(b"ExtGState"),
        b"CA" | b"ca" => state
            .get::<Number>(&key)
            .is_some_and(|n| n.as_f32().is_finite() && (0.0..=1.0).contains(&n.as_f64())),
        b"BM" => match state.get::<Object<'_>>(&key) {
            Some(Object::Name(_)) => true,
            Some(Object::Array(arr)) => {
                let mut count = 0usize;
                arr.iter::<Object<'_>>().all(|item| {
                    count += 1;
                    count <= 8 && matches!(item, Object::Name(_))
                })
            }
            _ => false,
        },
        b"OP" | b"op" | b"AIS" | b"SA" | b"TK" => state.get::<bool>(&key).is_some(),
        b"OPM" => state.get::<i32>(&key).is_some(),
        b"RI" => state.get::<Name<'_>>(&key).is_some(),
        b"FL" => state
            .get::<Number>(&key)
            .is_some_and(|n| n.as_f32().is_finite() && (0.0..=100.0).contains(&n.as_f64())),
        b"SMask" => state.get::<Name<'_>>(&key).as_deref() == Some(b"None"),
        b"TR" | b"TR2" => matches!(
            state.get::<Name<'_>>(&key).as_deref(),
            Some(b"Identity" | b"Default")
        ),
        _ => false,
    })
}

fn no_operands<'a>(mut operands: impl Iterator<Item: Borrow<Object<'a>>>) -> bool {
    operands.next().is_none()
}

fn exact_numbers<'a, const N: usize>(
    mut operands: impl Iterator<Item: Borrow<Object<'a>>>,
) -> Option<[f64; N]> {
    let mut out = [0.0; N];
    for slot in &mut out {
        let item = operands.next()?;
        let Object::Number(n) = item.borrow() else {
            return None;
        };
        let v = n.as_f64();
        if !v.is_finite() || !n.as_f32().is_finite() {
            return None;
        }
        *slot = v;
    }
    operands.next().is_none().then_some(out)
}

fn dict_numbers<const N: usize>(dict: &Dict<'_>, key: &[u8]) -> Option<[f64; N]> {
    let array = dict.get::<Array<'_>>(key)?;
    exact_numbers::<N>(array.iter::<Object<'_>>())
}

fn bounded_coords<'a, const N: usize>(operands: impl Iterator<Item: Borrow<Object<'a>>>) -> bool {
    exact_numbers::<N>(operands)
        .is_some_and(|vals| vals.iter().all(|v| v.abs() <= MAX_SCAN_APPEARANCE_COORD))
}

fn bounded_matrix_vals(vals: [f64; 6]) -> bool {
    vals[..4]
        .iter()
        .all(|v| v.is_finite() && v.abs() <= MAX_SCAN_APPEARANCE_SCALE)
        && vals[4..]
            .iter()
            .all(|v| v.is_finite() && v.abs() <= MAX_SCAN_APPEARANCE_COORD)
}

fn bounded_color<'a, const N: usize>(operands: impl Iterator<Item: Borrow<Object<'a>>>) -> bool {
    exact_numbers::<N>(operands).is_some_and(|vals| vals.iter().all(|v| (0.0..=1.0).contains(v)))
}

// An annotation can paint simple markup paths over a scan, but it must not
// invoke the scan again, push clips, allocate dash arrays, grow deep graphics
// state stacks, or supply huge/non-finite geometry. Only plain unfiltered Form
// appearances qualify. `w`, `J`, `j`, and `S` are kept (bounded, zero heap
// allocation, no dashes/miter) for Underline, StrikeOut, and Squiggly marks.
fn scan_appearance(
    stream: &Stream<'_>,
    scan: Option<ObjectIdentifier>,
    parent_gs: Option<&Dict<'_>>,
    form_depth: u32,
    initial_state_depth: u32,
    parent_ctm: Affine,
    visiting: &mut HashSet<ObjectIdentifier>,
) -> Option<AppearanceCost> {
    if form_depth > MAX_SCAN_APPEARANCE_FORM_DEPTH
        || initial_state_depth > MAX_SCAN_APPEARANCE_STATE_DEPTH
    {
        return None;
    }
    let dict = stream.dict();
    if dict.get::<Name<'_>>(b"Subtype").as_deref() != Some(b"Form")
        || dict.contains_key(b"Group")
        || !stream.filters().is_empty()
    {
        return None;
    }
    let bbox = dict_numbers::<4>(dict, b"BBox")?;
    if bbox.iter().any(|v| v.abs() > MAX_SCAN_APPEARANCE_COORD)
        || (bbox[2] - bbox[0]).abs() > MAX_SCAN_APPEARANCE_COORD
        || (bbox[3] - bbox[1]).abs() > MAX_SCAN_APPEARANCE_COORD
    {
        return None;
    }
    let matrix = if dict.contains_key(b"Matrix") {
        let vals = dict_numbers::<6>(dict, b"Matrix")?;
        if !bounded_matrix_vals(vals) {
            return None;
        }
        Affine::new(vals)
    } else {
        Affine::IDENTITY
    };
    let initial_ctm = parent_ctm * matrix;
    if !bounded_matrix_vals(initial_ctm.as_coeffs()) {
        return None;
    }

    let own_resources = if dict.contains_key(b"Resources") {
        let resources = dict.get::<Dict<'_>>(b"Resources")?;
        if !resources
            .keys()
            .all(|key| matches!(key.as_ref(), b"ExtGState" | b"ProcSet" | b"XObject"))
        {
            return None;
        }
        let own_gs = if resources.contains_key(b"ExtGState") {
            let states = resources.get::<Dict<'_>>(b"ExtGState")?;
            for name in states.keys() {
                if !simple_appearance_state(&states.get::<Dict<'_>>(name)?) {
                    return None;
                }
            }
            Some(states)
        } else {
            None
        };
        let own_xobjects = if resources.contains_key(b"XObject") {
            let xobjects = resources.get::<Dict<'_>>(b"XObject")?;
            for name in xobjects.keys() {
                let child = xobjects.get::<Stream<'_>>(name)?;
                let child_dict = child.dict();
                let child_id = child_dict.obj_id()?;
                if scan == Some(child_id)
                    || child_dict.get::<Name<'_>>(b"Subtype").as_deref() != Some(b"Form")
                {
                    return None;
                }
            }
            Some(xobjects)
        } else {
            None
        };
        Some((own_gs, own_xobjects))
    } else {
        None
    };
    let effective_gs = match &own_resources {
        Some((own_gs, _)) => own_gs.as_ref(),
        None => parent_gs,
    };
    let own_xobjects = own_resources
        .as_ref()
        .and_then(|(_, xobjects)| xobjects.as_ref());

    let bytes = stream.raw_data();
    if bytes.len() > MAX_SCAN_APPEARANCE_BYTES {
        return None;
    }
    let mut cost = AppearanceCost {
        bytes: bytes.len().max(MIN_SCAN_APPEARANCE_BYTES),
        ops: 0,
        segments: 0,
        draws: 1,
    };
    let mut state_depth = initial_state_depth;
    let mut ctm_stack = vec![initial_ctm];
    let mut ops = UntypedIter::new(&bytes);
    while let Some(op) = ops.next() {
        cost.ops += 1;
        if cost.ops > MAX_SCAN_APPEARANCE_OPS {
            return None;
        }
        match &**op.operator {
            b"q" => {
                if !no_operands(op.operands()) {
                    return None;
                }
                state_depth += 1;
                if state_depth > MAX_SCAN_APPEARANCE_STATE_DEPTH {
                    return None;
                }
                ctm_stack.push(*ctm_stack.last()?);
            }
            b"Q" => {
                if !no_operands(op.operands()) || state_depth == initial_state_depth {
                    return None;
                }
                state_depth -= 1;
                ctm_stack.pop()?;
            }
            b"cm" => {
                let vals = exact_numbers::<6>(op.operands())?;
                if !bounded_matrix_vals(vals) {
                    return None;
                }
                let next = *ctm_stack.last()? * Affine::new(vals);
                if !bounded_matrix_vals(next.as_coeffs()) {
                    return None;
                }
                *ctm_stack.last_mut()? = next;
            }
            b"gs" => {
                let mut operands = op.operands();
                let (Some(Object::Name(name)), None) = (operands.next(), operands.next()) else {
                    return None;
                };
                let state = effective_gs?.get::<Dict<'_>>(name.as_ref())?;
                if !simple_appearance_state(&state) {
                    return None;
                }
            }
            b"G" | b"g" => {
                if !bounded_color::<1>(op.operands()) {
                    return None;
                }
            }
            b"RG" | b"rg" => {
                if !bounded_color::<3>(op.operands()) {
                    return None;
                }
            }
            b"K" | b"k" => {
                if !bounded_color::<4>(op.operands()) {
                    return None;
                }
            }
            b"w" => {
                let [width] = exact_numbers::<1>(op.operands())?;
                if !(0.0..=MAX_SCAN_APPEARANCE_LINE_WIDTH).contains(&width) {
                    return None;
                }
            }
            b"J" | b"j" => {
                let [value] = exact_numbers::<1>(op.operands())?;
                if value != 0.0 && value != 1.0 && value != 2.0 {
                    return None;
                }
            }
            b"m" | b"l" => {
                if !bounded_coords::<2>(op.operands()) {
                    return None;
                }
                cost.segments += 1;
            }
            b"c" => {
                if !bounded_coords::<6>(op.operands()) {
                    return None;
                }
                cost.segments += 1;
            }
            b"v" | b"y" => {
                if !bounded_coords::<4>(op.operands()) {
                    return None;
                }
                cost.segments += 1;
            }
            b"h" => {
                if !no_operands(op.operands()) {
                    return None;
                }
                cost.segments += 1;
            }
            b"re" => {
                if !bounded_coords::<4>(op.operands()) {
                    return None;
                }
                cost.segments += 4;
            }
            b"f" | b"F" | b"f*" | b"S" => {
                if !no_operands(op.operands()) {
                    return None;
                }
            }
            b"Do" => {
                if form_depth >= MAX_SCAN_APPEARANCE_FORM_DEPTH {
                    return None;
                }
                let mut operands = op.operands();
                let (Some(Object::Name(name)), None) = (operands.next(), operands.next()) else {
                    return None;
                };
                let child = own_xobjects?.get::<Stream<'_>>(name.as_ref())?;
                let child_id = child.dict().obj_id()?;
                if scan == Some(child_id) || !visiting.insert(child_id) {
                    return None;
                }
                let child_cost = scan_appearance(
                    &child,
                    scan,
                    effective_gs,
                    form_depth + 1,
                    state_depth + 1,
                    *ctm_stack.last()?,
                    visiting,
                );
                visiting.remove(&child_id);
                cost = cost.checked_add(child_cost?)?;
            }
            _ => return None,
        }
        if cost.segments > MAX_SCAN_APPEARANCE_SEGMENTS {
            return None;
        }
    }
    if state_depth != initial_state_depth {
        return None;
    }
    cost.ops = cost.ops.max(1);
    Some(cost)
}

// Parse one isolated annotation-appearance wrapper emitted at graphics-state
// depth 0 (pristine default CTM, stroke settings, and clip stack):
//   q <pn> cm <vb> re W n
//     (q [/<gs> gs] [<rot> cm] <rect> re W n <place> cm /<form> Do Q)+
//   Q
// The opening `q` has already been consumed by the caller.
fn parse_isolated_appearance_wrapper(
    ops: &mut UntypedIter<'_>,
    res: &Resources<'_>,
    scan: Option<ObjectIdentifier>,
    appearance_budget: &mut AppearanceCost,
) -> Option<usize> {
    let op = ops.next()?;
    if &**op.operator != b"cm" {
        return None;
    }
    let pn = exact_numbers::<6>(op.operands())?;
    if !bounded_matrix_vals(pn) {
        return None;
    }
    let wrapper_ctm = Affine::new(pn);

    let op = ops.next()?;
    if &**op.operator != b"re" || !bounded_coords::<4>(op.operands()) {
        return None;
    }
    let op = ops.next()?;
    if &**op.operator != b"W" || !no_operands(op.operands()) {
        return None;
    }
    let op = ops.next()?;
    if &**op.operator != b"n" || !no_operands(op.operands()) {
        return None;
    }

    let mut drawn = 0usize;
    loop {
        let op = ops.next()?;
        match &**op.operator {
            b"Q" => {
                return (no_operands(op.operands()) && drawn > 0).then_some(drawn);
            }
            b"q" => {
                if !no_operands(op.operands()) {
                    return None;
                }
                let mut frame_ctm = wrapper_ctm;
                let mut op = ops.next()?;
                if &**op.operator == b"gs" {
                    let mut operands = op.operands();
                    let (Some(Object::Name(name)), None) = (operands.next(), operands.next())
                    else {
                        return None;
                    };
                    let state = res.ext_g_states.get::<Dict<'_>>(name.as_ref())?;
                    if !simple_appearance_state(&state) {
                        return None;
                    }
                    op = ops.next()?;
                }
                if &**op.operator == b"cm" {
                    let rot = exact_numbers::<6>(op.operands())?;
                    if !bounded_matrix_vals(rot) {
                        return None;
                    }
                    frame_ctm *= Affine::new(rot);
                    if !bounded_matrix_vals(frame_ctm.as_coeffs()) {
                        return None;
                    }
                    op = ops.next()?;
                }
                if &**op.operator != b"re" || !bounded_coords::<4>(op.operands()) {
                    return None;
                }
                let op = ops.next()?;
                if &**op.operator != b"W" || !no_operands(op.operands()) {
                    return None;
                }
                let op = ops.next()?;
                if &**op.operator != b"n" || !no_operands(op.operands()) {
                    return None;
                }
                let op = ops.next()?;
                if &**op.operator != b"cm" {
                    return None;
                }
                let place = exact_numbers::<6>(op.operands())?;
                if !bounded_matrix_vals(place) {
                    return None;
                }
                let effective_ctm = frame_ctm * Affine::new(place);
                if !bounded_matrix_vals(effective_ctm.as_coeffs()) {
                    return None;
                }
                let op = ops.next()?;
                if &**op.operator != b"Do" {
                    return None;
                }
                let mut operands = op.operands();
                let (Some(Object::Name(name)), None) = (operands.next(), operands.next()) else {
                    return None;
                };
                let stream = res.x_objects.get::<Stream<'_>>(name.as_ref())?;
                let id = stream.dict().obj_id()?;
                if scan == Some(id) {
                    return None;
                }
                let mut visiting = HashSet::from([id]);
                let cost = scan_appearance(
                    &stream,
                    scan,
                    Some(&res.ext_g_states),
                    1,
                    2,
                    effective_ctm,
                    &mut visiting,
                )?;
                *appearance_budget = appearance_budget.checked_sub(cost)?;
                drawn += 1;
                let op = ops.next()?;
                if &**op.operator != b"Q" || !no_operands(op.operands()) {
                    return None;
                }
            }
            _ => return None,
        }
    }
}

// Large faxes remain standalone. Unmarked pages with no sibling Forms keep the
// 0.2.0 scan-and-small-image path untouched. When sibling Forms are present
// alongside a streamed scan, admit them only inside isolated annotation
// wrappers at depth 0 where the caller graphics state and placement matrix are
// known and bounded.
fn bounded_scan_draws(page: &Page<'_>, scan: Option<ObjectIdentifier>) -> bool {
    let res = page.resources();
    if !res.patterns.is_empty()
        || res.fonts.keys().any(|name| {
            !matches!(
                res.fonts
                    .get::<Dict<'_>>(name)
                    .and_then(|f| f.get::<Name<'_>>(b"Subtype"))
                    .as_deref(),
                Some(b"Type0" | b"Type1" | b"TrueType")
            )
        })
    {
        return false;
    }
    if scan.is_none()
        && (res.x_objects.len() != 1
            || !res.ext_g_states.is_empty()
            || res.color_spaces.contains_key(b"DefaultGray")
            || page.raw().get::<Stream<'_>>(b"Contents").is_none())
    {
        return false;
    }
    if !res.ext_g_states.keys().all(|name| {
        res.ext_g_states
            .get::<Dict<'_>>(name)
            .is_some_and(|s| simple_scan_state(&s))
    }) {
        return false;
    }
    let mut sibling_images = HashMap::new();
    let mut has_forms = false;
    for name in res.x_objects.keys() {
        let Some(stream) = res.x_objects.get::<Stream<'_>>(name) else {
            return false;
        };
        let dict = stream.dict();
        let Some(id) = dict.obj_id() else {
            return false;
        };
        if scan.is_some_and(|scan| scan != id) {
            if dict.get::<Name<'_>>(b"Subtype").as_deref() == Some(b"Form") {
                has_forms = true;
            } else if let std::collections::hash_map::Entry::Vacant(entry) =
                sibling_images.entry(id)
            {
                let Some(pixels) = sibling_pixels(dict) else {
                    return false;
                };
                entry.insert(pixels);
            }
        }
    }
    let mut painted = false;
    let mut remaining = MAX_LARGE_SCAN_SIBLING_PIXELS;
    let mut ops = page.operations();
    if !has_forms {
        while let Some(op) = ops.next() {
            match &**op.operator {
                b"BI" => return false,
                b"Do" => {
                    let mut operands = op.operands();
                    let (Some(Object::Name(name)), None) = (operands.next(), operands.next())
                    else {
                        return false;
                    };
                    let Some(stream) = res.x_objects.get::<Stream<'_>>(name.as_ref()) else {
                        return false;
                    };
                    let Some(id) = stream.dict().obj_id() else {
                        return false;
                    };
                    if let Some(&pixels) = sibling_images.get(&id) {
                        let Some(left) = remaining.checked_sub(pixels) else {
                            return false;
                        };
                        remaining = left;
                    } else if painted {
                        return false;
                    } else {
                        painted = true;
                    }
                }
                _ => {}
            }
        }
        return painted;
    }

    let mut form_draws = 0usize;
    let mut appearance_budget = AppearanceCost {
        bytes: MAX_SCAN_APPEARANCE_BYTES,
        ops: MAX_SCAN_APPEARANCE_OPS,
        segments: MAX_SCAN_APPEARANCE_SEGMENTS,
        draws: MAX_SCAN_APPEARANCE_DRAWS,
    };
    let mut depth = 0u32;
    while let Some(op) = ops.next() {
        if depth == 0 {
            if &**op.operator != b"q" || !no_operands(op.operands()) {
                return false;
            }
            if painted {
                let Some(drawn) =
                    parse_isolated_appearance_wrapper(&mut ops, res, scan, &mut appearance_budget)
                else {
                    return false;
                };
                form_draws += drawn;
                continue;
            }
            depth = 1;
            continue;
        }
        match &**op.operator {
            b"q" => {
                if !no_operands(op.operands()) || depth >= 1024 {
                    return false;
                }
                depth += 1;
            }
            b"Q" => {
                if !no_operands(op.operands()) {
                    return false;
                }
                depth -= 1;
            }
            b"BI" => return false,
            b"Do" => {
                let mut operands = op.operands();
                let (Some(Object::Name(name)), None) = (operands.next(), operands.next()) else {
                    return false;
                };
                let Some(stream) = res.x_objects.get::<Stream<'_>>(name.as_ref()) else {
                    return false;
                };
                let Some(id) = stream.dict().obj_id() else {
                    return false;
                };
                if let Some(&pixels) = sibling_images.get(&id) {
                    let Some(left) = remaining.checked_sub(pixels) else {
                        return false;
                    };
                    remaining = left;
                } else if scan == Some(id) && !painted {
                    painted = true;
                } else {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0 && painted && form_draws > 0
}

fn page_content_streams<'a>(
    page: &Dict<'a>,
    object_limit: usize,
) -> Result<Vec<Stream<'a>>, NativeError> {
    match page.get::<Object<'_>>(b"Contents") {
        Some(Object::Stream(stream)) => Ok(vec![stream]),
        Some(Object::Array(array)) => {
            let limit = MAX_CONTENT_STREAMS.max(object_limit / 8);
            let streams: Vec<_> = array.filter_iter::<Stream<'_>>().take(limit + 1).collect();
            if streams.len() > limit {
                return Err(too_large(format!(
                    "PDF page content stream array exceeds the {limit}-stream ceiling"
                )));
            }
            Ok(streams)
        }
        _ => Ok(Vec::new()),
    }
}

fn measure_page_contents(
    streams: &[Stream<'_>],
    limit: usize,
    budget: &mut ResourceBudget,
) -> Result<usize, NativeError> {
    let mut bytes = 0;
    for stream in streams {
        budget.inflater.ended = true;
        bytes += validate_stream_decompression(stream, limit - bytes, false, budget)?;
        // What was cut off is lost to every tile. The rest is still drawn.
        budget.bands.page_partial |= !budget.inflater.ended;
    }
    Ok(bytes)
}

fn validate_resources(
    resources: &Resources<'_>,
    depth: u32,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    scan_xobjects(
        &resources.x_objects,
        depth,
        Some(&resources.color_spaces),
        budget,
    )?;
    scan_patterns(&resources.patterns, depth, budget)?;
    scan_ext_g_states(&resources.ext_g_states, depth, budget)?;
    scan_fonts(&resources.fonts, depth, budget)?;
    scan_shadings(&resources.shadings, depth, budget)?;
    scan_color_spaces(&resources.color_spaces, depth, budget)?;
    Ok(())
}

fn validate_resources_dict(
    resources: &Dict<'_>,
    depth: u32,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    if !budget.enter_dict(resources)? {
        return Ok(());
    }
    if let Some(xobjects) = resources.get::<Dict<'_>>(b"XObject") {
        scan_xobjects(&xobjects, depth, None, budget)?;
    }
    if let Some(patterns) = resources.get::<Dict<'_>>(b"Pattern") {
        scan_patterns(&patterns, depth, budget)?;
    }
    if let Some(ext_g_states) = resources.get::<Dict<'_>>(b"ExtGState") {
        scan_ext_g_states(&ext_g_states, depth, budget)?;
    }
    if let Some(fonts) = resources.get::<Dict<'_>>(b"Font") {
        scan_fonts(&fonts, depth, budget)?;
    }
    if let Some(shadings) = resources.get::<Dict<'_>>(b"Shading") {
        scan_shadings(&shadings, depth, budget)?;
    }
    if let Some(color_spaces) = resources.get::<Dict<'_>>(b"ColorSpace") {
        scan_color_spaces(&color_spaces, depth, budget)?;
    }
    Ok(())
}

fn scan_xobjects(
    xobjects: &Dict<'_>,
    depth: u32,
    page_color_spaces: Option<&Dict<'_>>,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    for name in xobjects.keys() {
        if let Some(stream) = xobjects.get::<Stream<'_>>(name) {
            scan_xobject_stream(&stream, depth + 1, page_color_spaces, true, budget)?;
        }
    }
    Ok(())
}

fn scan_xobject_stream(
    stream: &Stream<'_>,
    depth: u32,
    page_colors: Option<&Dict<'_>>,
    xobject: bool,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    if !xobject && budget.bands.layout(stream).is_some() {
        return Err(too_large("Streamed image reused as a mask"));
    }
    if !budget.enter_stream(stream)? {
        return Ok(());
    }

    let dict = stream.dict();
    let subtype = dict.get::<Name<'_>>(b"Subtype");
    match subtype.as_deref() {
        Some(b"Image") => {
            // Preserve the renderer and sampling of scans it already accepts.
            // A larger direct scan must also pass the single-draw page check.
            let direct = depth == 1;
            if direct
                && xobject
                && budget.large_scan.is_none()
                && page_colors.is_some_and(|colors| {
                    !colors.contains_key(b"DefaultRGB") && !colors.contains_key(b"DefaultGray")
                })
                && budget.bands.admit_jpeg(stream)?
            {
                budget.set_large_scan(dict);
                if let Some(cs) = dict.get::<Object<'_>>(b"ColorSpace") {
                    scan_color_space_object(&cs, depth + 1, budget)?;
                }
                return Ok(());
            }
            let legacy =
                if direct && budget.large_scan.is_none() && !budget.bands.is_file_scan(dict) {
                    page_colors.and_then(|colors| flate_scan_bytes(dict, colors))
                } else {
                    None
                };
            let direct_allowed = !direct
                || budget.large_scan.is_none()
                    && page_colors.is_some_and(|colors| {
                        !colors.contains_key(b"DefaultCMYK")
                            || dict.get::<Name<'_>>(b"ColorSpace").as_deref() != Some(b"DeviceCMYK")
                    });
            if xobject
                && direct_allowed
                && legacy.is_none()
                && budget.bands.admit(stream, direct)?
            {
                if direct {
                    budget.set_large_scan(dict);
                }
                // Admission validated the mask itself. It still counts towards
                // the same resource and depth limits as any other image.
                if dict.contains_key(b"SMask") {
                    ResourceBudget::enter_depth(depth + 1)?;
                    budget.visit_node()?;
                }
                return Ok(());
            }
            let pixels = check_image_dict(stream, depth, budget)?;
            budget.image_pixels = budget.image_pixels.saturating_add(pixels);
            // The renderer takes the rows that a damaged scan still has, and
            // drops surplus ones. Bound the stream by the largest scan allowed,
            // not by its declared rows.
            let remaining = budget.image_decoded_limit - budget.total_image_decoded_bytes;
            let whole = budget.bands.budget.codec_bytes();
            let limit = legacy
                .filter(|len| *len <= remaining)
                .map_or(MAX_IMAGE_DECODED_BYTES.max(whole.min(remaining)), |_| {
                    remaining.min(MAX_FLATE_SCAN_SAMPLES as usize + usize::from(u16::MAX))
                });
            let decoded_len = validate_stream_decompression(stream, limit, true, budget)?;
            if decoded_len > MAX_IMAGE_DECODED_BYTES {
                if legacy.is_some() {
                    dict.obj_id()
                        .ok_or_else(|| too_large("Large scan has no object identity"))?;
                    budget.set_large_scan(dict);
                } else if pixels <= MAX_IMAGE_PIXELS {
                    let bytes = whole_bytes(dict).max(decoded_len as u64);
                    if !budget.admit_whole(bytes) {
                        return Err(budget.over_memory(image_dimensions(dict), bytes));
                    }
                }
            }
            if misses_rows(
                dict,
                |space| color_channels(space, page_colors),
                decoded_len,
            )? {
                budget.bands.mark_partial(dict);
            }
            budget.charge_image_decoded(decoded_len)?;
            if let Some(smask) = dict.get::<Stream<'_>>(b"SMask") {
                scan_xobject_stream(&smask, depth + 1, None, false, budget)?;
                if budget.bands.is_partial(smask.dict()) {
                    budget.bands.mark_partial(dict);
                }
            }
            if let Some(mask) = dict.get::<Stream<'_>>(b"Mask") {
                scan_xobject_stream(&mask, depth + 1, None, false, budget)?;
                if budget.bands.is_partial(mask.dict()) {
                    budget.bands.mark_partial(dict);
                }
            }
            if let Some(cs) = dict.get::<Object<'_>>(b"ColorSpace") {
                scan_color_space_object(&cs, depth + 1, budget)?;
            }
        }
        Some(b"Form") => {
            let decoded_len =
                validate_stream_decompression(stream, budget.content_limit, false, budget)?;
            budget.charge_content(decoded_len)?;
            if let Some(res) = dict.get::<Dict<'_>>(b"Resources") {
                validate_resources_dict(&res, depth + 1, budget)?;
            }
            if let Some(group) = dict.get::<Dict<'_>>(b"Group") {
                if let Some(res) = group.get::<Dict<'_>>(b"Resources") {
                    validate_resources_dict(&res, depth + 1, budget)?;
                }
                if let Some(cs) = group.get::<Object<'_>>(b"CS") {
                    scan_color_space_object(&cs, depth + 1, budget)?;
                }
            }
        }
        _ => {
            let decoded_len =
                validate_stream_decompression(stream, budget.content_limit, false, budget)?;
            budget.charge_decoded(decoded_len)?;
        }
    }

    Ok(())
}

fn scan_patterns(
    patterns: &Dict<'_>,
    depth: u32,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    for name in patterns.keys() {
        if let Some(object) = patterns.get::<Object<'_>>(name) {
            match object {
                Object::Stream(stream) => {
                    if !budget.enter_stream(&stream)? {
                        continue;
                    }
                    let decoded_len = validate_stream_decompression(
                        &stream,
                        budget.content_limit,
                        false,
                        budget,
                    )?;
                    budget.charge_content(decoded_len)?;
                    if let Some(res) = stream.dict().get::<Dict<'_>>(b"Resources") {
                        validate_resources_dict(&res, depth + 1, budget)?;
                    }
                }
                Object::Dict(dict) => {
                    if !budget.enter_dict(&dict)? {
                        continue;
                    }
                    if let Some(shading) = dict.get::<Object<'_>>(b"Shading") {
                        scan_shading_object(&shading, depth + 1, budget)?;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn scan_ext_g_states(
    ext_g_states: &Dict<'_>,
    depth: u32,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    for name in ext_g_states.keys() {
        if let Some(gs) = ext_g_states.get::<Dict<'_>>(name) {
            // As in hayro, TR2 wins over TR, and a name (`/Identity`, `/Default`) resets.
            let transfer = gs
                .get::<Object<'_>>(b"TR2")
                .or_else(|| gs.get::<Object<'_>>(b"TR"));
            budget.sets_transfer_functions |=
                transfer.is_some_and(|value| !matches!(value, Object::Name(_)));
            if !budget.enter_dict(&gs)? {
                continue;
            }
            if let Some(smask) = gs.get::<Dict<'_>>(b"SMask") {
                if let Some(group_form) = smask.get::<Stream<'_>>(b"G") {
                    scan_xobject_stream(&group_form, depth + 1, None, false, budget)?;
                }
            }
        }
    }
    Ok(())
}

fn scan_fonts(
    fonts: &Dict<'_>,
    depth: u32,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    for name in fonts.keys() {
        if let Some(font) = fonts.get::<Dict<'_>>(name) {
            scan_font_dict(&font, depth + 1, budget)?;
        }
    }
    Ok(())
}

fn scan_font_dict(
    font: &Dict<'_>,
    depth: u32,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    if !budget.enter_dict(font)? {
        return Ok(());
    }

    if let Some(to_unicode) = font.get::<Stream<'_>>(b"ToUnicode") {
        scan_non_image_stream(&to_unicode, budget.content_limit, budget)?;
    }
    if let Some(descriptor) = font.get::<Dict<'_>>(b"FontDescriptor") {
        if budget.enter_dict(&descriptor)? {
            for key in [
                b"FontFile".as_slice(),
                b"FontFile2".as_slice(),
                b"FontFile3".as_slice(),
            ] {
                if let Some(font_stream) = descriptor.get::<Stream<'_>>(key) {
                    scan_non_image_stream(&font_stream, budget.content_limit, budget)?;
                }
            }
        }
    }
    if let Some(descendants) = font.get::<Array<'_>>(b"DescendantFonts") {
        for descendant in descendants.filter_iter::<Dict<'_>>() {
            scan_font_dict(&descendant, depth + 1, budget)?;
        }
    }
    if let Some(char_procs) = font.get::<Dict<'_>>(b"CharProcs") {
        if budget.enter_dict(&char_procs)? {
            for glyph_name in char_procs.keys() {
                if let Some(glyph_stream) = char_procs.get::<Stream<'_>>(glyph_name) {
                    scan_non_image_stream(&glyph_stream, budget.content_limit, budget)?;
                }
            }
        }
    }
    if let Some(res) = font.get::<Dict<'_>>(b"Resources") {
        validate_resources_dict(&res, depth + 1, budget)?;
    }

    Ok(())
}

fn scan_shadings(
    shadings: &Dict<'_>,
    depth: u32,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    for name in shadings.keys() {
        if let Some(shading) = shadings.get::<Object<'_>>(name) {
            scan_shading_object(&shading, depth + 1, budget)?;
        }
    }
    Ok(())
}

fn scan_shading_object(
    shading: &Object<'_>,
    depth: u32,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    match shading {
        Object::Stream(stream) => {
            scan_non_image_stream(stream, budget.content_limit, budget)?;
            if let Some(cs) = stream.dict().get::<Object<'_>>(b"ColorSpace") {
                scan_color_space_object(&cs, depth + 1, budget)?;
            }
        }
        Object::Dict(dict) => {
            if !budget.enter_dict(dict)? {
                return Ok(());
            }
            if let Some(cs) = dict.get::<Object<'_>>(b"ColorSpace") {
                scan_color_space_object(&cs, depth + 1, budget)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn scan_color_spaces(
    color_spaces: &Dict<'_>,
    depth: u32,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    budget.device_overrides |=
        color_spaces.contains_key(b"DefaultRGB") || color_spaces.contains_key(b"DefaultGray");
    for name in color_spaces.keys() {
        if let Some(cs) = color_spaces.get::<Object<'_>>(name) {
            scan_color_space_object(&cs, depth + 1, budget)?;
        }
    }
    Ok(())
}

fn scan_color_space_object(
    cs: &Object<'_>,
    depth: u32,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    ResourceBudget::enter_depth(depth)?;
    let Object::Array(array) = cs else {
        return Ok(());
    };
    let mut iter = array.iter::<Object<'_>>();
    let Some(Object::Name(kind)) = iter.next() else {
        return Ok(());
    };
    match kind.as_ref() {
        b"ICCBased" => {
            if let Some(Object::Stream(profile)) = iter.next() {
                scan_non_image_stream(&profile, budget.content_limit, budget)?;
            }
        }
        b"Indexed" | b"I" => {
            if let Some(base) = iter.next() {
                scan_color_space_object(&base, depth + 1, budget)?;
            }
        }
        b"Separation" | b"DeviceN" => {
            let _name_or_names = iter.next();
            if let Some(alternate) = iter.next() {
                scan_color_space_object(&alternate, depth + 1, budget)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn scan_non_image_stream(
    stream: &Stream<'_>,
    max_bytes: usize,
    budget: &mut ResourceBudget,
) -> Result<(), NativeError> {
    if !budget.enter_stream(stream)? {
        return Ok(());
    }
    let decoded_len = validate_stream_decompression(stream, max_bytes, false, budget)?;
    budget.charge_decoded(decoded_len)
}

/// Set by the reader on the tiles of a scan that it had to cut short, and on a
/// page of which it had to leave something out.
const PARTIAL_SCAN: &[u8] = b"EVBPartial";

/// Whether an image stream of `decoded` bytes ends before the picture's last
/// row. Only the length of plain samples tells. A codec such as JPEG finds
/// its own end, and a color space nobody knows has no row length.
pub(crate) fn misses_rows(
    dict: &Dict<'_>,
    channels: impl FnOnce(&Object<'_>) -> Option<u32>,
    decoded: usize,
) -> Result<bool, NativeError> {
    if dict.get::<bool>(PARTIAL_SCAN) == Some(true) {
        return Ok(true);
    }
    let filters = parse_stream_filters(dict)?;
    if !filters.last().is_none_or(|(filter, _)| {
        matches!(
            filter,
            StreamFilter::Flate
                | StreamFilter::Lzw
                | StreamFilter::RunLength
                | StreamFilter::AsciiHex
                | StreamFilter::Ascii85
        )
    }) {
        return Ok(false);
    }
    let (width, height) = image_dimensions(dict);
    let get = |long: &[u8], short: &[u8]| {
        dict.get::<Object<'_>>(long)
            .or_else(|| dict.get::<Object<'_>>(short))
    };
    let stencil = matches!(get(b"ImageMask", b"IM"), Some(Object::Boolean(true)));
    let bits = if stencil {
        1
    } else {
        dict.get::<u32>(b"BitsPerComponent")
            .or_else(|| dict.get::<u32>(b"BPC"))
            .unwrap_or(8)
    };
    let channels = match get(b"ColorSpace", b"CS") {
        _ if stencil => Some(1),
        None => Some(1),
        Some(space) => channels(&space),
    };
    let Some(channels) = channels else {
        return Ok(false);
    };
    let row_bytes = |width: u32, channels: u32, bits: u32| {
        u64::from(width)
            .saturating_mul(u64::from(channels))
            .saturating_mul(u64::from(bits))
            .div_ceil(8)
    };
    let row = row_bytes(width, channels, bits);
    let mut samples = decoded as u64;
    let expander = filters
        .iter()
        .rfind(|(filter, _)| matches!(filter, StreamFilter::Flate | StreamFilter::Lzw));
    if let Some((_, params)) = expander {
        let param = |key: &[u8], default| params.get::<u32>(key).unwrap_or(default);
        if param(b"Predictor", 1) >= 10 {
            let line = row_bytes(
                param(b"Columns", 1),
                param(b"Colors", 1),
                param(b"BitsPerComponent", 8),
            )
            .saturating_add(1);
            samples -= samples.div_ceil(line);
        }
    }
    Ok(samples < row.saturating_mul(u64::from(height)))
}

fn color_channels(space: &Object<'_>, colors: Option<&Dict<'_>>) -> Option<u32> {
    let array = match space {
        Object::Name(name) => match name.as_ref() {
            b"DeviceGray" | b"G" | b"CalGray" => return Some(1),
            b"DeviceRGB" | b"RGB" | b"CalRGB" => return Some(3),
            b"DeviceCMYK" | b"CMYK" => return Some(4),
            other => &colors?.get::<Array<'_>>(other)?,
        },
        Object::Array(array) => array,
        _ => return None,
    };
    let mut items = array.iter::<Object<'_>>();
    let Some(Object::Name(kind)) = items.next() else {
        return None;
    };
    match kind.as_ref() {
        b"DeviceGray" | b"G" | b"CalGray" | b"Indexed" | b"I" | b"Separation" => Some(1),
        b"DeviceRGB" | b"RGB" | b"CalRGB" | b"Lab" => Some(3),
        b"DeviceCMYK" | b"CMYK" => Some(4),
        b"ICCBased" => match items.next() {
            Some(Object::Stream(profile)) => profile.dict().get::<u32>(b"N"),
            _ => None,
        },
        b"DeviceN" => match items.next() {
            Some(Object::Array(names)) => u32::try_from(names.iter::<Object<'_>>().count()).ok(),
            _ => None,
        },
        _ => None,
    }
}

pub(crate) fn image_dimensions(dict: &Dict<'_>) -> (u32, u32) {
    let width = dict
        .get::<u32>(b"Width")
        .or_else(|| dict.get::<u32>(b"W"))
        .unwrap_or(0);
    let height = dict
        .get::<u32>(b"Height")
        .or_else(|| dict.get::<u32>(b"H"))
        .unwrap_or(0);
    (width, height)
}

fn check_image_dict(
    stream: &Stream<'_>,
    depth: u32,
    budget: &mut ResourceBudget,
) -> Result<u64, NativeError> {
    let dict = stream.dict();
    let (width, height) = image_dimensions(dict);
    let pixels = u64::from(width) * u64::from(height);
    budget.max_image_pixels = budget.max_image_pixels.max(pixels);
    if pixels <= MAX_IMAGE_PIXELS {
        return Ok(pixels);
    }
    let direct = depth == 1 && width.max(height) <= u32::from(u16::MAX);
    if direct && pixels <= MAX_FAX_PIXELS && is_grayscale_fax(dict) {
        budget.charge_large_scan(dict);
        return Ok(pixels);
    }
    #[cfg(not(target_family = "wasm"))]
    if direct && budget.large_scan.is_none() {
        if let Some((id, w, h)) = jpx_level(stream, &budget.bands.budget, (width, height)) {
            budget.bands.jpx = Some((id, w, h));
            budget.set_large_scan(dict);
            return Ok(pixels);
        }
    }
    let bytes = whole_bytes(dict);
    if width.max(height) <= u32::from(u16::MAX) && budget.admit_whole(bytes) {
        return Ok(pixels);
    }
    Err(budget.over_memory((width, height), bytes))
}

/// What decoding a picture and fitting it to a tile takes at once.
fn whole_bytes(dict: &Dict<'_>) -> u64 {
    let (width, height) = image_dimensions(dict);
    let jpx = parse_stream_filters(dict).is_ok_and(|filters| {
        filters
            .iter()
            .any(|(filter, _)| *filter == StreamFilter::Jpx)
    });
    let bytes = if jpx {
        // See `jpx_level`, for three components.
        25
    } else if dict.get::<bool>(b"ImageMask") == Some(true)
        || dict.get::<u32>(b"BitsPerComponent") == Some(1)
    {
        2
    } else if dict.get::<Name<'_>>(b"ColorSpace").as_deref() == Some(b"DeviceGray") {
        3
    } else {
        // Measured: 3 for a JPEG, 5.3 with a color profile.
        6
    };
    bytes * u64::from(width) * u64::from(height)
}

/// Names the picture and how many of its pixels `memory` could take.
pub(crate) fn over_picture_memory(
    (width, height): (u32, u32),
    bytes: u64,
    memory: u64,
) -> NativeError {
    let pixels = u64::from(width) * u64::from(height);
    let mut limit = memory.saturating_mul(pixels) / bytes.max(1);
    if pixels > MAX_IMAGE_PIXELS {
        limit = limit.max(MAX_IMAGE_PIXELS);
    }
    too_large(format!(
        "Embedded image resource {width}x{height} ({pixels} px) exceeds the {limit} px ceiling"
    ))
}

#[cfg(not(target_family = "wasm"))]
fn jpx_level(
    stream: &Stream<'_>,
    budget: &crate::ImageBudget,
    size: (u32, u32),
) -> Option<(ObjectIdentifier, u32, u32)> {
    let (w, h, components) = crate::render::image_cache::parse_jpx_codestream_dims(stream)?;
    let dict = stream.dict();
    if (w, h) != size
        || components > 4
        || DISALLOWED_SCAN_KEYS
            .iter()
            .any(|key| dict.contains_key(key))
    {
        return None;
    }
    // f32 samples and packed output per component, plus wavelet coefficients,
    // reconstruction and scratch. Leave magnification to the ordinary sampler.
    let limit = budget.codec_bytes() / (5 * components + 10);
    let mut step = 1u32;
    while w.div_ceil(step) as usize * h.div_ceil(step) as usize > limit {
        if !budget.takes_smaller_jpx() {
            return None;
        }
        step = step.checked_mul(2)?;
    }
    let target = ((w / step).max(1), (h / step).max(1));
    let stop = budget.stop.clone();
    let settings = hayro_jpeg2000::DecodeSettings {
        resolve_palette_indices: false,
        target_resolution: Some(target),
        cancel: Some(hayro_jpeg2000::CancelHandle::new(move || stop.wanted())),
        strict: false,
    };
    // Not every stream offers the requested level (e.g. palettes).
    let raw = stream.raw_data();
    let image = hayro_jpeg2000::Image::new(&raw, &settings).ok()?;
    (u64::from(image.width()) * u64::from(image.height()) <= limit as u64).then_some((
        dict.obj_id()?,
        target.0,
        target.1,
    ))
}

const DISALLOWED_SCAN_KEYS: &[&[u8]] = &[
    b"ImageMask",
    b"SMask",
    b"Mask",
    b"SMaskInData",
    b"F",
    b"IM",
    b"CS",
    b"D",
    b"BPC",
    b"DP",
    b"W",
    b"H",
];

pub(crate) fn has_unit_pairs(
    dict: &Dict<'_>,
    key: &[u8],
    channels: usize,
    allow_inverted: bool,
) -> bool {
    let Some(obj) = dict.get::<Object<'_>>(key) else {
        return !dict.contains_key(key);
    };
    let Object::Array(array) = obj else {
        return false;
    };
    let mut vals = array.iter::<Object<'_>>();
    let mut first = None;
    for _ in 0..channels {
        let (Some(Object::Number(a)), Some(Object::Number(b))) = (vals.next(), vals.next()) else {
            return false;
        };
        let pair = (a.as_f32(), b.as_f32());
        let ok = pair == (0.0, 1.0) || (allow_inverted && pair == (1.0, 0.0));
        if !ok || *first.get_or_insert(pair) != pair {
            return false;
        }
    }
    vals.next().is_none()
}

fn is_grayscale_fax(dict: &Dict<'_>) -> bool {
    dict.get::<Name<'_>>(b"Filter").as_deref() == Some(b"CCITTFaxDecode")
        && dict.get::<Name<'_>>(b"ColorSpace").as_deref() == Some(b"DeviceGray")
        && dict.get::<u32>(b"BitsPerComponent") == Some(1)
        && !DISALLOWED_SCAN_KEYS
            .iter()
            .any(|key| dict.contains_key(key))
        && has_unit_pairs(dict, b"Decode", 1, true)
}

fn single_item<'a>(array: &Array<'a>) -> Option<Object<'a>> {
    let mut iter = array.iter::<Object<'a>>();
    iter.next().filter(|_| iter.next().is_none())
}

fn scan_channels(dict: &Dict<'_>, colors: &Dict<'_>) -> Option<u32> {
    let array = match dict.get::<Object<'_>>(b"ColorSpace")? {
        Object::Name(name) => match name.as_ref() {
            b"DeviceRGB" => return (!colors.contains_key(b"DefaultRGB")).then_some(3),
            b"DeviceCMYK" => return (!colors.contains_key(b"DefaultCMYK")).then_some(4),
            b"DeviceGray" | b"RGB" | b"CMYK" | b"G" | b"Pattern" => return None,
            other => colors.get::<Array<'_>>(other)?,
        },
        Object::Array(array) => array,
        _ => return None,
    };
    let mut iter = array.iter::<Object<'_>>();
    let (Some(Object::Name(kind)), Some(Object::Stream(profile)), None) =
        (iter.next(), iter.next(), iter.next())
    else {
        return None;
    };
    if kind.as_ref() != b"ICCBased" {
        return None;
    }
    let profile = profile.dict();
    let n = profile.get::<u32>(b"N")?;
    let alt: &[u8] = match n {
        3 => b"DeviceRGB",
        4 => b"DeviceCMYK",
        _ => return None,
    };
    if profile.contains_key(b"Alternate")
        && profile.get::<Name<'_>>(b"Alternate").as_deref() != Some(alt)
    {
        return None;
    }
    has_unit_pairs(profile, b"Range", n as usize, false).then_some(n)
}

// Only a single Flate filter with unambiguous parameter pairing can exceed
// the general stream limit. Count the predictor byte on every PNG row.
fn flate_scan_bytes(dict: &Dict<'_>, colors: &Dict<'_>) -> Option<usize> {
    let (w, h) = image_dimensions(dict);
    let pixels = u64::from(w) * u64::from(h);
    if w.max(h) > u32::from(u16::MAX) || pixels * 4 + u64::from(h) <= MAX_IMAGE_DECODED_BYTES as u64
    {
        return None;
    }
    let ch = scan_channels(dict, colors)?;
    let channels = u64::from(ch);
    if pixels * channels > MAX_FLATE_SCAN_SAMPLES
        || dict.get::<u32>(b"BitsPerComponent") != Some(8)
        || DISALLOWED_SCAN_KEYS
            .iter()
            .any(|key| dict.contains_key(key))
        || !has_unit_pairs(dict, b"Decode", ch as usize, true)
    {
        return None;
    }
    let predictor = flate_predictor(dict, w, ch, 8)?;
    let row_bytes = match predictor {
        1 | 2 => u64::from(w) * channels,
        10..=15 => u64::from(w) * channels + 1,
        _ => return None,
    };
    let expected = usize::try_from(u64::from(h) * row_bytes).ok()?;
    (expected > MAX_IMAGE_DECODED_BYTES).then_some(expected)
}

/// A single Flate stream, including the array spelling, with parameters
/// describing exactly the rows the image dictionary declares.
pub(crate) fn flate_predictor(dict: &Dict<'_>, w: u32, ch: u32, bits: u32) -> Option<u32> {
    let filter = dict.get::<Object<'_>>(b"Filter")?;
    let params = if dict.contains_key(b"DecodeParms") {
        Some(dict.get::<Object<'_>>(b"DecodeParms")?)
    } else {
        None
    };
    let params = match filter {
        Object::Name(name) if name.as_ref() == b"FlateDecode" => params,
        Object::Array(array) if matches!(single_item(&array), Some(Object::Name(name)) if name.as_ref() == b"FlateDecode") => {
            match params {
                Some(Object::Array(items)) => Some(single_item(&items)?),
                None | Some(Object::Null(_)) => None,
                _ => return None,
            }
        }
        _ => return None,
    };
    let params = match params {
        Some(Object::Dict(dict)) => dict,
        None | Some(Object::Null(_)) => Dict::default(),
        _ => return None,
    };
    let param = |k: &[u8], def| {
        if params.contains_key(k) {
            params.get::<u32>(k)
        } else {
            Some(def)
        }
    };
    let predictor = param(b"Predictor", 1)?;
    let (def_c, def_cols) = if predictor == 1 { (ch, w) } else { (1, 1) };
    if param(b"Colors", def_c)? != ch
        || param(b"BitsPerComponent", if predictor == 1 { bits } else { 8 })? != bits
        || param(b"Columns", def_cols)? != w
    {
        return None;
    }
    Some(predictor)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StreamFilter {
    AsciiHex,
    Ascii85,
    Lzw,
    Flate,
    RunLength,
    CcittFax,
    Jbig2,
    Dct,
    Jpx,
    Crypt,
}

impl StreamFilter {
    fn from_name(name: &[u8]) -> Option<Self> {
        match name {
            b"ASCIIHexDecode" | b"AHx" => Some(Self::AsciiHex),
            b"ASCII85Decode" | b"A85" => Some(Self::Ascii85),
            b"LZWDecode" | b"LZW" => Some(Self::Lzw),
            b"FlateDecode" | b"Fl" => Some(Self::Flate),
            b"RunLengthDecode" | b"RL" => Some(Self::RunLength),
            b"CCITTFaxDecode" | b"CCF" => Some(Self::CcittFax),
            b"JBIG2Decode" => Some(Self::Jbig2),
            b"DCTDecode" | b"DCT" => Some(Self::Dct),
            b"JPXDecode" => Some(Self::Jpx),
            b"Crypt" => Some(Self::Crypt),
            _ => None,
        }
    }
}

// Use the same parameter pairing as hayro: a single name takes a dictionary,
// while each filter array slot takes the dictionary at that exact index.
pub(crate) fn parse_stream_filters<'a>(
    dict: &Dict<'a>,
) -> Result<Vec<(StreamFilter, Dict<'a>)>, NativeError> {
    let mut filters = Vec::new();
    if let Some(name) = dict
        .get::<Name<'_>>(b"F")
        .or_else(|| dict.get::<Name<'_>>(b"Filter"))
    {
        if let Some(filter) = StreamFilter::from_name(name.as_ref()) {
            let params = dict
                .get::<Dict<'_>>(b"DP")
                .or_else(|| dict.get::<Dict<'_>>(b"DecodeParms"));
            filters.push((filter, params.unwrap_or_default()));
        }
    } else if let Some(array) = dict
        .get::<Array<'_>>(b"F")
        .or_else(|| dict.get::<Array<'_>>(b"Filter"))
    {
        let mut params = dict
            .get::<Array<'_>>(b"DP")
            .or_else(|| dict.get::<Array<'_>>(b"DecodeParms"))
            .map(|array| array.iter::<Object<'_>>());
        for (index, name) in array.iter::<Name<'_>>().enumerate() {
            if index >= MAX_STREAM_FILTERS {
                return Err(too_large(format!(
                    "PDF stream filter chain exceeds the {MAX_STREAM_FILTERS}-filter ceiling"
                )));
            }
            let param = params
                .as_mut()
                .and_then(|p| p.next())
                .and_then(Object::into_dict);
            if let Some(filter) = StreamFilter::from_name(name.as_ref()) {
                filters.push((filter, param.unwrap_or_default()));
            }
        }
    }
    Ok(filters)
}

fn validate_stream_decompression(
    stream: &Stream<'_>,
    max_decoded_bytes: usize,
    is_image: bool,
    budget: &mut ResourceBudget,
) -> Result<usize, NativeError> {
    let dict = stream.dict();
    if matches!(
        dict.get::<Object<'_>>(b"F"),
        Some(Object::String(_) | Object::Dict(_))
    ) {
        return Err(invalid_request(
            "External PDF stream resources are not allowed",
        ));
    }

    let filters = parse_stream_filters(dict)?;
    let expands = |filter: StreamFilter| {
        matches!(
            filter,
            StreamFilter::Flate | StreamFilter::Lzw | StreamFilter::RunLength
        )
    };
    let last_expander = filters.iter().rposition(|(filter, _)| expands(*filter));
    for (index, (filter, params)) in filters.iter().enumerate() {
        match filter {
            // Another expander can only follow plain Flate, whose output is
            // read here within the same limit.
            filter if expands(*filter) && Some(index) != last_expander => {
                if *filter != StreamFilter::Flate
                    || params.get::<u32>(b"Predictor").unwrap_or(1) > 1
                {
                    return Err(too_large(
                        "Chained expanding PDF stream filters are not allowed",
                    ));
                }
            }
            StreamFilter::CcittFax if is_image => check_ccitt_params(dict, params)?,
            _ => {}
        }
    }

    let raw = stream.raw_data();
    let mut data: Cow<'_, [u8]> = raw;

    for (index, (filter, params)) in filters.into_iter().enumerate() {
        budget.bands.budget.check()?;
        if index == 0 && filter == StreamFilter::Crypt {
            continue;
        }
        match filter {
            StreamFilter::AsciiHex => {
                data = Cow::Owned(decode_ascii_hex(&data));
            }
            StreamFilter::Ascii85 => {
                data = Cow::Owned(decode_ascii85(&data, max_decoded_bytes)?);
            }
            StreamFilter::Flate if Some(index) != last_expander => {
                let mut decoded = Vec::new();
                let len = inflate(
                    &data,
                    max_decoded_bytes,
                    &mut budget.inflater,
                    &mut |part| decoded.extend_from_slice(part),
                )?;
                if is_image {
                    budget.charge_image_decoded(len)?;
                } else {
                    budget.charge_decoded(len)?;
                }
                data = Cow::Owned(decoded);
            }
            StreamFilter::Flate => {
                return inflate(&data, max_decoded_bytes, &mut budget.inflater, &mut |_| ());
            }
            StreamFilter::RunLength => {
                return measure_run_length_bounded(
                    &data,
                    max_decoded_bytes,
                    &budget.bands.budget.stop,
                );
            }
            StreamFilter::Lzw => {
                let early_change = params.get::<u8>(b"EarlyChange") != Some(0);
                return measure_lzw_bounded(
                    &data,
                    early_change,
                    max_decoded_bytes,
                    &budget.bands.budget.stop,
                );
            }
            StreamFilter::Jbig2 => {
                if is_image {
                    if let Some(globals) = params.get::<Stream<'_>>(b"JBIG2Globals") {
                        scan_non_image_stream(&globals, budget.content_limit, budget)?;
                    }
                    // The codec allocates its bitmap from PageInformation (and
                    // EndOfStripe for unknown heights), independently of the
                    // XObject dictionary. Parsing this header needs no symbol
                    // decoding or page-sized allocation.
                    if let Ok(page) =
                        hayro_jbig2::Page::new_embedded(&data, None, &Default::default())
                    {
                        let pixels = u64::from(page.width()) * u64::from(page.height());
                        let (width, height) = image_dimensions(dict);
                        // The declared size was admitted before.
                        if pixels > MAX_IMAGE_PIXELS.max(u64::from(width) * u64::from(height)) {
                            return Err(too_large("JBIG2 bitmap exceeds the image pixel budget"));
                        }
                        budget.max_image_pixels = budget.max_image_pixels.max(pixels);
                    }
                }
                return Ok(0);
            }
            StreamFilter::Dct => {
                let (width, height) = image_dimensions(dict);
                if is_image
                    && hayro_interpret::jpeg::jpeg_headers(&data).is_some_and(|frame| {
                        frame.resolve_height(&mut data, width, height).is_none()
                    })
                {
                    return Err(invalid_request(
                        "JPEG with deferred height does not match the PDF image dimensions",
                    ));
                }
                return Ok(0);
            }
            StreamFilter::Jpx | StreamFilter::CcittFax | StreamFilter::Crypt => {
                return Ok(0);
            }
        }
    }

    if data.len() > max_decoded_bytes {
        return Err(too_large(format!(
            "PDF stream ({} bytes) exceeds the {max_decoded_bytes}-byte ceiling",
            data.len()
        )));
    }
    Ok(data.len())
}

fn check_ccitt_params(dict: &Dict<'_>, params: &Dict<'_>) -> Result<(), NativeError> {
    let (width, height) = image_dimensions(dict);
    let pixels = u64::from(width) * u64::from(height);
    let large = pixels > MAX_IMAGE_PIXELS;
    let limit = if large {
        // The declared size was admitted before.
        MAX_FAX_PIXELS.max(pixels)
    } else {
        MAX_IMAGE_PIXELS
    };
    let columns = params.get::<u32>(b"Columns").unwrap_or(1728);
    // Hayro uses the image height even when Rows is missing or smaller.
    let rows = height.max(params.get::<u32>(b"Rows").unwrap_or(0));
    if (large && columns != width) || u64::from(columns) * u64::from(rows) > limit {
        return Err(too_large(format!(
            "CCITT image parameters {columns}x{rows} exceed the image budget"
        )));
    }
    Ok(())
}

fn zlib_body(data: &[u8]) -> Option<&[u8]> {
    let [cmf, flg, body @ ..] = data else {
        return None;
    };
    let is_deflate = (cmf & 0x0f) == 0x08;
    let check_ok = ((u16::from(*cmf) << 8) | u16::from(*flg)) % 31 == 0;
    let no_dict = (flg & 0x20) == 0;
    if is_deflate && check_ok && no_dict {
        Some(body)
    } else {
        None
    }
}

/// Inflates at most `max_bytes`, in parts, and returns how many there were.
pub(crate) fn inflate(
    data: &[u8],
    max_bytes: usize,
    inflater: &mut Inflater,
    each: &mut dyn FnMut(&[u8]),
) -> Result<usize, NativeError> {
    let mut input = zlib_body(data).unwrap_or(data);
    let Inflater {
        inflate,
        scratch,
        ended,
        stop,
    } = inflater;
    if stop.wanted() {
        return Err(crate::bands::cancelled());
    }
    // Some writers flush the compressor and never close it.
    *ended = data.is_empty() || data.trim_ascii_end().ends_with(&[0, 0, 0xff, 0xff]);
    let inflater = match inflate {
        Some(inflater) => {
            inflater.reset(false);
            inflater
        }
        None => inflate.insert(Inflate::new(false, 15)),
    };
    scratch.resize(INFLATE_SCRATCH_BYTES, 0);
    let mut total_out = 0usize;

    loop {
        if stop.wanted() {
            return Err(crate::bands::cancelled());
        }
        let before_in = inflater.total_in();
        let before_out = inflater.total_out();
        let res = inflater.decompress(input, scratch, InflateFlush::NoFlush);
        let consumed = (inflater.total_in() - before_in) as usize;
        let produced = (inflater.total_out() - before_out) as usize;
        total_out = total_out.saturating_add(produced);
        if total_out > max_bytes {
            return Err(too_large(format!(
                "FlateDecode stream exceeds the {max_bytes}-byte decompression ceiling"
            )));
        }
        each(&scratch[..produced]);
        input = input.get(consumed..).unwrap_or_default();

        match res {
            Ok(Status::StreamEnd) => {
                *ended = true;
                break;
            }
            Ok(Status::Ok) => {
                if consumed == 0 && produced == 0 {
                    break;
                }
            }
            Ok(Status::BufError) => {
                if produced == 0 {
                    break;
                }
            }
            Err(_) => {
                *ended = false;
                break;
            }
        }
    }

    Ok(total_out)
}

pub(crate) fn measure_run_length_bounded(
    data: &[u8],
    max_bytes: usize,
    stop: &hayro_interpret::Stop,
) -> Result<usize, NativeError> {
    let mut idx = 0usize;
    let mut total_out = 0usize;
    let mut next_poll = INFLATE_SCRATCH_BYTES;

    while idx < data.len() {
        if total_out >= next_poll {
            if stop.wanted() {
                return Err(stopped());
            }
            next_poll = total_out.saturating_add(INFLATE_SCRATCH_BYTES);
        }
        let ctrl = data[idx];
        idx += 1;
        if ctrl == 128 {
            break;
        } else if ctrl < 128 {
            let count = usize::from(ctrl) + 1;
            let avail = data.len().saturating_sub(idx);
            let emitted = count.min(avail);
            total_out = total_out.saturating_add(emitted);
            idx = idx.saturating_add(emitted);
        } else {
            if idx >= data.len() {
                break;
            }
            let count = 257 - usize::from(ctrl);
            total_out = total_out.saturating_add(count);
            idx += 1;
        }
        if total_out > max_bytes {
            return Err(too_large(format!(
                "RunLengthDecode stream exceeds the {max_bytes}-byte decompression ceiling"
            )));
        }
    }

    Ok(total_out)
}

pub(crate) fn measure_lzw_bounded(
    data: &[u8],
    early_change: bool,
    max_bytes: usize,
    stop: &hayro_interpret::Stop,
) -> Result<usize, NativeError> {
    const CLEAR_TABLE: usize = 256;
    const EOD: usize = 257;
    const MAX_ENTRIES: usize = 4096;

    let mut lengths = [0u32; MAX_ENTRIES];
    for entry in lengths.iter_mut().take(256) {
        *entry = 1;
    }
    let mut next_code: usize = 258;
    let mut prev_len: u32 = 0;
    let mut total_out = 0usize;
    let mut next_poll = INFLATE_SCRATCH_BYTES;

    // MSB-first bit reader refilled a byte at a time: codes are at most 12 bits,
    // so the accumulator never holds more than 19 bits.
    let mut bytes = data.iter();
    let mut bit_buf: u32 = 0;
    let mut bits_in_buf: u32 = 0;
    let adjust = usize::from(early_change);

    loop {
        if total_out >= next_poll {
            if stop.wanted() {
                return Err(stopped());
            }
            next_poll = total_out.saturating_add(INFLATE_SCRATCH_BYTES);
        }
        let code_bits: u32 = if next_code + adjust < 512 {
            9
        } else if next_code + adjust < 1024 {
            10
        } else if next_code + adjust < 2048 {
            11
        } else {
            12
        };

        while bits_in_buf < code_bits {
            let Some(&byte) = bytes.next() else {
                break;
            };
            bit_buf = (bit_buf << 8) | u32::from(byte);
            bits_in_buf += 8;
        }
        if bits_in_buf < code_bits {
            break;
        }
        bits_in_buf -= code_bits;
        let code = ((bit_buf >> bits_in_buf) & ((1 << code_bits) - 1)) as usize;
        bit_buf &= (1 << bits_in_buf) - 1;

        if code == EOD {
            break;
        }
        if code == CLEAR_TABLE {
            next_code = 258;
            prev_len = 0;
            continue;
        }

        let emitted = if code < next_code {
            lengths[code]
        } else if code == next_code && prev_len > 0 {
            prev_len.saturating_add(1)
        } else {
            break;
        };

        total_out = total_out.saturating_add(emitted as usize);
        if total_out > max_bytes {
            return Err(too_large(format!(
                "LzwDecode stream exceeds the {max_bytes}-byte decompression ceiling"
            )));
        }

        if prev_len > 0 && next_code < MAX_ENTRIES {
            lengths[next_code] = prev_len.saturating_add(1);
            next_code += 1;
        }
        prev_len = emitted;
    }

    Ok(total_out)
}

pub(crate) fn decode_ascii_hex(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2 + 1);
    let mut high: Option<u8> = None;
    for &byte in data {
        if byte == b'>' {
            break;
        }
        let digit = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            _ => continue,
        };
        if let Some(hi) = high.take() {
            out.push((hi << 4) | digit);
        } else {
            high = Some(digit);
        }
    }
    if let Some(hi) = high {
        out.push(hi << 4);
    }
    out
}

pub(crate) fn decode_ascii85(data: &[u8], max_bytes: usize) -> Result<Vec<u8>, NativeError> {
    let mut out = Vec::with_capacity(data.len().min(max_bytes));
    let mut tuple = [0u32; 5];
    let mut count = 0usize;
    let mut idx = 0usize;

    while idx < data.len() {
        let byte = data[idx];
        idx += 1;
        if byte.is_ascii_whitespace() {
            continue;
        }
        if byte == b'~' {
            break;
        }
        if byte == b'z' && count == 0 {
            if out.len().saturating_add(4) > max_bytes {
                return Err(too_large(format!(
                    "ASCII85Decode stream exceeds the {max_bytes}-byte decompression ceiling"
                )));
            }
            out.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        if !(b'!'..=b'u').contains(&byte) {
            continue;
        }
        tuple[count] = u32::from(byte - b'!');
        count += 1;
        if count == 5 {
            if out.len().saturating_add(4) > max_bytes {
                return Err(too_large(format!(
                    "ASCII85Decode stream exceeds the {max_bytes}-byte decompression ceiling"
                )));
            }
            let value = tuple.iter().fold(0u64, |acc, &d| acc * 85 + u64::from(d));
            if value <= u64::from(u32::MAX) {
                out.extend_from_slice(&(value as u32).to_be_bytes());
            }
            count = 0;
        }
    }

    if count > 1 {
        let tail_len = count - 1;
        if out.len().saturating_add(tail_len) > max_bytes {
            return Err(too_large(format!(
                "ASCII85Decode stream exceeds the {max_bytes}-byte decompression ceiling"
            )));
        }
        for slot in tuple.iter_mut().skip(count) {
            *slot = 84;
        }
        let value = tuple.iter().fold(0u64, |acc, &d| acc * 85 + u64::from(d));
        let bytes = (value.min(u64::from(u32::MAX)) as u32).to_be_bytes();
        out.extend_from_slice(&bytes[..tail_len]);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use hayro_interpret::hayro_syntax::object::{ObjectIdentifier, Stream};
    use hayro_interpret::hayro_syntax::Pdf;

    use super::measure_lzw_bounded;

    /// PDF `LZWDecode` encoder: MSB-first codes, 9 to 12 bits, `ClearTable` when full.
    fn lzw_encode(data: &[u8], early_change: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let mut acc: u64 = 0;
        let mut bits = 0u32;
        let mut emit = |code: usize, width: u32, out: &mut Vec<u8>| {
            acc = (acc << width) | code as u64;
            bits += width;
            while bits >= 8 {
                bits -= 8;
                out.push((acc >> bits) as u8);
            }
        };
        // The decoder adds each entry one code later than the encoder.
        let width = |next: usize| {
            let decoder_next = next - 1 + usize::from(early_change);
            match decoder_next {
                0..=511 => 9,
                512..=1023 => 10,
                1024..=2047 => 11,
                _ => 12,
            }
        };
        let mut table = std::collections::HashMap::<Vec<u8>, usize>::new();
        let mut next = 258;
        emit(256, 9, &mut out);
        let mut current: Vec<u8> = Vec::new();
        for &byte in data {
            let mut candidate = current.clone();
            candidate.push(byte);
            if candidate.len() == 1 || table.contains_key(&candidate) {
                current = candidate;
                continue;
            }
            let code = if current.len() == 1 {
                usize::from(current[0])
            } else {
                table[&current]
            };
            emit(code, width(next), &mut out);
            table.insert(candidate, next);
            next += 1;
            if next >= 4093 {
                emit(256, width(next), &mut out);
                table.clear();
                next = 258;
            }
            current = vec![byte];
        }
        let code = if current.len() == 1 {
            usize::from(current[0])
        } else {
            table[&current]
        };
        emit(code, width(next), &mut out);
        emit(257, width(next + 1), &mut out);
        if bits > 0 {
            out.push((acc << (8 - bits)) as u8);
        }
        out
    }

    /// Decode through hayro, the decoder the renderer uses, to check the test encoder.
    fn hayro_lzw_decode(encoded: &[u8], early_change: bool) -> Vec<u8> {
        let mut pdf = format!(
            "%PDF-1.7\n1 0 obj\n<< /Length {} /Filter /LZWDecode /DecodeParms << /EarlyChange {} >> >>\nstream\n",
            encoded.len(),
            u8::from(early_change)
        )
        .into_bytes();
        pdf.extend_from_slice(encoded);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
        let catalog = pdf.len();
        pdf.extend_from_slice(b"2 0 obj\n<< /Type /Catalog /Pages 3 0 R >>\nendobj\n");
        let pages = pdf.len();
        pdf.extend_from_slice(b"3 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!(
                "xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n{catalog:010} 00000 n \n\
                 {pages:010} 00000 n \ntrailer\n<< /Size 4 /Root 2 0 R >>\nstartxref\n{xref}\n%%EOF\n"
            )
            .as_bytes(),
        );
        let pdf = Pdf::new(pdf).unwrap();
        let stream = pdf
            .xref()
            .get::<Stream<'_>>(ObjectIdentifier::new(1, 0))
            .unwrap();
        stream.decoded().unwrap().into_owned()
    }

    #[test]
    fn lzw_measurement_counts_every_decoded_byte_across_code_widths_and_clears() {
        // Enough varied data to grow codes from 9 to 12 bits and clear the table several times.
        let mut seed = 0x9e37_79b9u32;
        let data: Vec<u8> = (0..300_000u32)
            .map(|i| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                ((i / 97) as u8).wrapping_add((seed & 3) as u8)
            })
            .collect();
        for early_change in [true, false] {
            let encoded = lzw_encode(&data, early_change);
            assert_eq!(
                hayro_lzw_decode(&encoded, early_change),
                data,
                "test encoder"
            );
            let no_stop = hayro_interpret::Stop::default();
            assert_eq!(
                measure_lzw_bounded(&encoded, early_change, usize::MAX, &no_stop).unwrap(),
                data.len(),
                "EarlyChange {early_change}"
            );
            assert!(measure_lzw_bounded(&encoded, early_change, data.len() - 1, &no_stop).is_err());
        }
    }
}
