//! In the disposable viewer slice, split a single large bilevel scan into
//! ordinary images in a unit-square Form. The renderer can skip images
//! outside the current tile before expanding any packed samples.

use super::{
    decoded_stream, entry_bool, entry_name, read_stream_raw, resolved_entry, MAX_SCAN_BYTES,
};
use crate::content_parse::collect_direct_image_names;
use crate::pdf_source::ByteSource;
use crate::types::{domain_error, PdfObjectSource, Result};
use evb_pdf_wasm_support::NativeErrorCode;
use lopdf::filters::png::{decode_row, FilterType};
use lopdf::{dictionary, Dictionary, Document, Object, ObjectId, Stream};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use zlib_rs::{Inflate, InflateFlush, Status};

const MAX_DIRECT_IMAGE_PIXELS: u64 = 64_000_000;
const MAX_PACKED_SCAN_PIXELS: u64 = 120_000_000;
// Memory follows the packed rows: 1200 dpi A4 needs about 17 MiB, the largest
// page 61 MiB. Keep a separate bound on the row-padded output as well as the
// number of codec pixels.
const MAX_DESKTOP_PACKED_BYTES: u64 = 64 << 20;
const MAX_DESKTOP_PACKED_PIXELS: u64 = 512_000_000;
/// The tile renderer streams a direct DeviceGray Flate scan up to this size.
const MAX_STREAMED_PIXELS: u64 = 160_000_000;
const TILE_SIZE: u32 = 1024; // Divisible by 32 for word-aligned JBIG2 rows.
const MAX_PACKED_TILES: usize = 2_048;
const MAX_JBIG2_GLOBALS_BYTES: usize = 16 * 1024 * 1024;
const MAX_JBIG2_DECODE_MEMORY_BYTES: usize = 64 * 1024 * 1024;
// Room for the largest desktop page bitmap and one region of the same size.
const MAX_DESKTOP_JBIG2_DECODE_MEMORY_BYTES: usize = 160 * 1024 * 1024;

#[derive(Clone, Copy)]
enum ScanCodec {
    Ccitt,
    Jbig2,
    Flate,
}

struct CandidateScan {
    img_id: ObjectId,
    name: Vec<u8>,
    width: u32,
    height: u32,
    codec: ScanCodec,
    extended: bool,
    parms: Dictionary,
    color_space: Object,
    decode: Option<Object>,
    interpolate: bool,
    intent: Option<Object>,
    oc: Option<Object>,
}

struct FormTileBuilder<'a> {
    scan: &'a CandidateScan,
    xobjects: Vec<(String, Stream)>,
    rows: u32,
    band: Vec<u8>,
    ops: String,
    solid: [bool; 2],
    tile_idx: usize,
}

impl<'a> FormTileBuilder<'a> {
    fn new(scan: &'a CandidateScan) -> Self {
        let mut ops = String::with_capacity(512);
        let iw = 1.0 / f64::from(scan.width);
        let ih = 1.0 / f64::from(scan.height);
        let _ = writeln!(ops, "{iw:.16} 0 0 {ih:.16} 0 0 cm");
        Self {
            scan,
            xobjects: Vec::new(),
            rows: 0,
            band: Vec::new(),
            ops,
            solid: [false; 2],
            tile_idx: 0,
        }
    }

    fn img_dict(&self, tw: u32, th: u32) -> Dictionary {
        let mut d = dictionary! {
            "Type" => "XObject", "Subtype" => "Image",
            "Width" => i64::from(tw), "Height" => i64::from(th),
            "ColorSpace" => self.scan.color_space.clone(), "BitsPerComponent" => 1_i64,
        };
        if let Some(ref dec) = self.scan.decode {
            d.set("Decode", dec.clone());
        }
        if let Some(intent) = &self.scan.intent {
            d.set("Intent", intent.clone());
        }
        if self.scan.interpolate {
            d.set("Interpolate", true);
        }
        d
    }

    /// A codec writes a single packed row. Keep at most one strip besides
    /// the final tile payloads, and commit no PDF objects on decode failure.
    fn row(&mut self, fill: impl FnOnce(&mut [u8])) {
        if self.rows >= self.scan.height {
            return;
        }
        let stride = self.scan.width.div_ceil(8) as usize;
        let offset = self.band.len();
        self.band.resize(offset + stride, 0);
        fill(&mut self.band[offset..]);
        self.rows += 1;
        if self.rows.is_multiple_of(TILE_SIZE) || self.rows == self.scan.height {
            self.flush();
        }
    }

    fn flush(&mut self) {
        let stride = self.scan.width.div_ceil(8) as usize;
        let height = (self.band.len() / stride) as u32;
        for x in (0..self.scan.width).step_by(TILE_SIZE as usize) {
            let width = (self.scan.width - x).min(TILE_SIZE);
            let start = x as usize / 8;
            let len = width.div_ceil(8) as usize;
            let mut tile = Vec::with_capacity(len * height as usize);
            for row in self.band.chunks_exact(stride) {
                tile.extend_from_slice(&row[start..start + len]);
                // JBIG2 leaves the unused tail bits unspecified.
                *tile.last_mut().unwrap() &= tail_mask(width as usize);
            }
            self.push(x, self.rows - height, width, height, tile);
        }
        self.band.clear();
    }

    fn push(&mut self, tx: u32, ty: u32, tw: u32, th: u32, buf: Vec<u8>) {
        let stride = (tw as usize).div_ceil(8);
        let mask = tail_mask(tw as usize);
        let solid_bit = if buf.iter().all(|&b| b == 0) {
            Some(0usize)
        } else if buf
            .chunks_exact(stride)
            .all(|r| r[..stride - 1].iter().all(|&b| b == 0xFF) && r[stride - 1] == mask)
        {
            Some(1usize)
        } else {
            None
        };
        let name = if let Some(bit) = solid_bit {
            let n = if bit == 0 { "S0" } else { "S1" };
            if !self.solid[bit] {
                let image = Stream::new(self.img_dict(1, 1), vec![if bit == 0 { 0 } else { 0x80 }]);
                self.xobjects.push((n.to_owned(), image));
                self.solid[bit] = true;
            }
            n.to_string()
        } else {
            let n = format!("T{}", self.tile_idx);
            self.tile_idx += 1;
            let image = Stream::new(self.img_dict(tw, th), buf);
            self.xobjects.push((n.clone(), image));
            n
        };
        let pdf_y = self.scan.height - ty - th;
        let _ = writeln!(self.ops, "q {tw} 0 0 {th} {tx} {pdf_y} cm /{name} Do Q");
    }

    fn finish(self, doc: &mut Document, streams: &mut HashMap<ObjectId, (u64, u64)>) {
        let mut xobjects = Dictionary::new();
        for (name, mut image) in self.xobjects {
            // The renderer only sees the rows that are there.
            if self.rows < self.scan.height {
                image.dict.set("EVBPartial", true);
            }
            xobjects.set(name, doc.add_object(image));
        }
        let mut dict = dictionary! {
            "Type" => "XObject", "Subtype" => "Form", "FormType" => 1_i64,
            "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()],
            "Resources" => dictionary! { "XObject" => xobjects },
        };
        if let Some(ref oc) = self.scan.oc {
            dict.set("OC", oc.clone());
        }
        streams.remove(&self.scan.img_id);
        doc.objects.insert(
            self.scan.img_id,
            Object::Stream(Stream::new(dict, self.ops.into_bytes())),
        );
    }
}

pub(super) fn tile_oversized_bilevel_scan<S: ByteSource>(
    source: &S,
    doc: &mut Document,
    page_id: ObjectId,
    output_streams: &mut HashMap<ObjectId, (u64, u64)>,
    max_bytes: usize,
    desktop: bool,
    streams_flate: bool,
) -> Result<()> {
    let Some(scan) = find_candidate_scan(doc, page_id, desktop)? else {
        return Ok(());
    };
    if streams_flate
        && matches!(scan.codec, ScanCodec::Flate)
        && matches!(&scan.color_space, Object::Name(_))
        && u64::from(scan.width) * u64::from(scan.height) <= MAX_STREAMED_PIXELS
    {
        return Ok(());
    }
    let page = doc.get_dictionary(page_id)?;
    let content = match resolved_entry(doc, page, b"Contents") {
        Some(Object::Array(entries)) if entries.len() == 1 => &entries[0],
        Some(Object::Stream(_)) => page.get(b"Contents")?,
        _ => return Ok(()),
    };
    let Ok(content_id) = content.as_reference() else {
        return Ok(());
    };
    let Some(mut program) = decoded_stream(source, doc, output_streams, content_id, MAX_SCAN_BYTES)
    else {
        return Ok(());
    };
    program.push(b'\n');
    let mut names = HashSet::new();
    if collect_direct_image_names(&program, false, &mut names) != Some(1)
        || !names.contains(&scan.name)
    {
        return Ok(());
    }

    let raw = read_stream_raw(source, doc, output_streams, scan.img_id, max_bytes)?;
    let mut builder = FormTileBuilder::new(&scan);
    let decoded = match scan.codec {
        ScanCodec::Ccitt => decode_ccitt(&raw, &scan, doc, &mut builder),
        ScanCodec::Jbig2 => decode_jbig2(&raw, &scan, source, doc, output_streams, &mut builder)?,
        ScanCodec::Flate => decode_flate(&raw, &scan, doc, &mut builder)?,
    };
    let partial = matches!(scan.codec, ScanCodec::Flate);
    if decoded.is_none() || (builder.rows != scan.height && !partial) {
        return Ok(());
    }
    builder.finish(doc, output_streams);
    Ok(())
}

fn find_candidate_scan(
    doc: &Document,
    page_id: ObjectId,
    desktop: bool,
) -> Result<Option<CandidateScan>> {
    let page = doc.get_dictionary(page_id)?;
    let Some(Object::Dictionary(res)) = resolved_entry(doc, page, b"Resources") else {
        return Ok(None);
    };
    let has_dict =
        |k| matches!(resolved_entry(doc, res, k), Some(Object::Dictionary(d)) if !d.is_empty());
    let has_def_gray = matches!(resolved_entry(doc, res, b"ColorSpace"), Some(Object::Dictionary(d)) if d.has(b"DefaultGray"));
    if has_dict(b"ExtGState") || has_dict(b"Pattern") || has_def_gray {
        return Ok(None);
    }
    if let Some(Object::Dictionary(fonts)) = resolved_entry(doc, res, b"Font") {
        let bad = fonts.iter().any(|(_, f)| {
            let sub = doc
                .resolved(f)
                .ok()
                .and_then(|v| v.as_dict().ok())
                .and_then(|d| entry_name(doc, d, b"Subtype"));
            !matches!(sub, Some(b"Type0" | b"Type1" | b"TrueType"))
        });
        if bad {
            return Ok(None);
        }
    }
    let Some(Object::Dictionary(xobjs)) = resolved_entry(doc, res, b"XObject") else {
        return Ok(None);
    };
    if xobjs.len() != 1 {
        return Ok(None);
    }
    let Some((name, &Object::Reference(img_id))) = xobjs.iter().next() else {
        return Ok(None);
    };
    let Ok(Object::Stream(stream)) = doc.get_object(img_id) else {
        return Ok(None);
    };
    let dict = &stream.dict;
    let banned = [
        b"SMask".as_slice(),
        b"Mask",
        b"SMaskInData",
        b"IM",
        b"F",
        b"BPC",
        b"CS",
        b"D",
        b"DP",
        b"W",
        b"H",
    ];
    if entry_name(doc, dict, b"Subtype") != Some(b"Image")
        || di64(doc, dict, b"BitsPerComponent") != Some(1)
        || entry_bool(doc, dict, b"ImageMask") == Some(true)
        || banned.iter().any(|k| dict.has(k))
    {
        return Ok(None);
    }
    let (Some(width), Some(height)) = (du32(doc, dict, b"Width"), du32(doc, dict, b"Height"))
    else {
        return Ok(None);
    };
    let pixels = u64::from(width) * u64::from(height);
    let tiles =
        (width.div_ceil(TILE_SIZE) as usize).saturating_mul(height.div_ceil(TILE_SIZE) as usize);
    let extended = pixels > MAX_PACKED_SCAN_PIXELS;
    if extended
        && (!desktop
            || width.max(height) > u32::from(u16::MAX)
            || pixels > MAX_DESKTOP_PACKED_PIXELS
            || u64::from(width.div_ceil(8)) * u64::from(height) > MAX_DESKTOP_PACKED_BYTES)
    {
        return Ok(None);
    }
    if width == 0 || height == 0 || pixels <= MAX_DIRECT_IMAGE_PIXELS || tiles > MAX_PACKED_TILES {
        return Ok(None);
    }
    let Ok(raw_cs) = dict.get(b"ColorSpace") else {
        return Ok(None);
    };
    let cs_ok = match doc.resolved(raw_cs) {
        Ok(Object::Name(n)) => n == b"DeviceGray",
        Ok(Object::Array(a)) if a.len() == 2 => {
            matches!(doc.resolved(&a[0]), Ok(Object::Name(n)) if n == b"CalGray")
        }
        _ => false,
    };
    if !cs_ok {
        return Ok(None);
    }
    let decode = match dict.get(b"Decode") {
        Err(_) => None,
        Ok(val) => {
            let Ok(Object::Array(a)) = doc.resolved(val) else {
                return Ok(None);
            };
            let num = |o| match doc.resolved(o) {
                Ok(Object::Integer(v)) => Some(*v as f64),
                Ok(Object::Real(v)) => Some(f64::from(*v)),
                _ => None,
            };
            if a.len() != 2
                || !matches!(
                    (num(&a[0]), num(&a[1])),
                    (Some(0.0), Some(1.0)) | (Some(1.0), Some(0.0))
                )
            {
                return Ok(None);
            }
            Some(val.clone())
        }
    };
    let Some((codec, parms)) = parse_bilevel_filter(doc, dict) else {
        return Ok(None);
    };
    Ok(Some(CandidateScan {
        img_id,
        name: name.clone(),
        width,
        height,
        codec,
        extended,
        parms,
        color_space: raw_cs.clone(),
        decode,
        interpolate: entry_bool(doc, dict, b"Interpolate").unwrap_or(false),
        intent: dict.get(b"Intent").ok().cloned(),
        oc: dict.get(b"OC").ok().cloned(),
    }))
}

fn parse_bilevel_filter(doc: &Document, dict: &Dictionary) -> Option<(ScanCodec, Dictionary)> {
    let codec_of = |n: &[u8]| match n {
        b"CCITTFaxDecode" | b"CCF" => Some(ScanCodec::Ccitt),
        b"JBIG2Decode" => Some(ScanCodec::Jbig2),
        b"FlateDecode" => Some(ScanCodec::Flate),
        _ => None,
    };
    let (codec, is_arr) = match resolved_entry(doc, dict, b"Filter")? {
        Object::Name(n) => (codec_of(n)?, false),
        Object::Array(a) if a.len() == 1 => {
            (codec_of(doc.resolved(&a[0]).ok()?.as_name().ok()?)?, true)
        }
        _ => return None,
    };
    let parms = match resolved_entry(doc, dict, b"DecodeParms") {
        None | Some(Object::Null) => Dictionary::new(),
        Some(Object::Dictionary(d)) if !is_arr => d.clone(),
        Some(Object::Array(a)) if is_arr && a.len() == 1 => match doc.resolved(&a[0]).ok()? {
            Object::Null => Dictionary::new(),
            Object::Dictionary(d) => d.clone(),
            _ => return None,
        },
        _ => return None,
    };
    Some((codec, parms))
}

fn decode_ccitt(
    raw: &[u8],
    scan: &CandidateScan,
    doc: &Document,
    builder: &mut FormTileBuilder<'_>,
) -> Option<()> {
    let p = &scan.parms;
    let k = di64(doc, p, b"K").unwrap_or(0);
    let cols = du32(doc, p, b"Columns").unwrap_or(1728);
    let rows = du32(doc, p, b"Rows").unwrap_or(0);
    if cols != scan.width
        || if scan.extended {
            rows != 0 && rows != scan.height
        } else {
            u64::from(cols) * u64::from(scan.height.max(rows)) > MAX_PACKED_SCAN_PIXELS
        }
    {
        return None;
    }
    let settings = hayro_ccitt::DecodeSettings {
        columns: cols,
        rows: scan.height,
        end_of_block: entry_bool(doc, p, b"EndOfBlock").unwrap_or(true),
        end_of_line: entry_bool(doc, p, b"EndOfLine").unwrap_or(false),
        rows_are_byte_aligned: entry_bool(doc, p, b"EncodedByteAlign").unwrap_or(false),
        encoding: match k.cmp(&0) {
            std::cmp::Ordering::Less => hayro_ccitt::EncodingMode::Group4,
            std::cmp::Ordering::Equal => hayro_ccitt::EncodingMode::Group3_1D,
            std::cmp::Ordering::Greater => hayro_ccitt::EncodingMode::Group3_2D,
        },
        strict: scan.extended,
        cancel: None,
    };
    struct FaxRows<'a, 'b> {
        tiles: &'a mut FormTileBuilder<'b>,
        invert: bool,
    }
    impl hayro_ccitt::Decoder for FaxRows<'_, '_> {
        fn push_row(&mut self, changes: &[u32]) {
            let width = self.tiles.scan.width;
            self.tiles.row(|row| {
                fill_black_runs(row, changes, width);
                if self.invert {
                    for byte in row {
                        *byte = !*byte;
                    }
                }
            });
        }
    }
    let mut decoder = FaxRows {
        tiles: builder,
        invert: !entry_bool(doc, p, b"BlackIs1").unwrap_or(false),
    };
    hayro_ccitt::decode(raw, &mut decoder, &settings).ok()?;
    Some(())
}

/// Keeps the rows before any damage, like the renderer does for other scans.
fn decode_flate(
    raw: &[u8],
    scan: &CandidateScan,
    doc: &Document,
    builder: &mut FormTileBuilder<'_>,
) -> Result<Option<()>> {
    let parm = |key: &[u8], default| match scan.parms.get(key) {
        Ok(_) => du32(doc, &scan.parms, key),
        Err(_) => Some(default),
    };
    let png = match parm(b"Predictor", 1) {
        Some(1) => false,
        Some(10..=15) => true,
        _ => return Ok(None),
    };
    if png
        && (parm(b"Colors", 1) != Some(1)
            || parm(b"BitsPerComponent", 8) != Some(1)
            || parm(b"Columns", 1) != Some(scan.width))
    {
        return Ok(None);
    }
    let mut inflater = Inflate::new(true, 15);
    let mut line = vec![0; scan.width.div_ceil(8) as usize + usize::from(png)];
    let mut previous = vec![0; line.len()];
    while builder.rows < scan.height && inflate_row(&mut inflater, raw, &mut line) {
        if png {
            let Ok(filter) = FilterType::try_from(line[0]) else {
                break;
            };
            decode_row(filter, 1, &previous[1..], &mut line[1..]);
            previous.copy_from_slice(&line);
        }
        builder.row(|out| out.copy_from_slice(&line[usize::from(png)..]));
    }
    if builder.rows == 0 {
        return Err(domain_error(
            NativeErrorCode::DamagedImage,
            "The Flate picture has no readable rows",
        ));
    }
    if !builder.band.is_empty() {
        builder.flush();
    }
    Ok(Some(()))
}

fn inflate_row(inflater: &mut Inflate, raw: &[u8], mut row: &mut [u8]) -> bool {
    while !row.is_empty() {
        let (read, written) = (inflater.total_in(), inflater.total_out());
        let input = &raw[read as usize..];
        let result = inflater.decompress(input, row, InflateFlush::NoFlush);
        let filled = (inflater.total_out() - written) as usize;
        row = &mut row[filled..];
        let stalled = filled == 0 && inflater.total_in() == read;
        if stalled || !matches!(result, Ok(Status::Ok | Status::BufError)) {
            return row.is_empty();
        }
    }
    true
}

fn decode_jbig2<S: ByteSource>(
    raw: &[u8],
    scan: &CandidateScan,
    source: &S,
    doc: &Document,
    streams: &HashMap<ObjectId, (u64, u64)>,
    builder: &mut FormTileBuilder<'_>,
) -> Result<Option<()>> {
    let settings = hayro_jbig2::DecodeSettings {
        strict: scan.extended,
        memory_limit: Some(if scan.extended {
            MAX_DESKTOP_JBIG2_DECODE_MEMORY_BYTES
        } else {
            MAX_JBIG2_DECODE_MEMORY_BYTES
        }),
        cancel: None,
    };
    let globals = match scan.parms.get(b"JBIG2Globals") {
        Err(_) => None,
        Ok(Object::Reference(gid)) => {
            let Some(gbytes) = decoded_stream(source, doc, streams, *gid, MAX_JBIG2_GLOBALS_BYTES)
            else {
                return Ok(None);
            };
            let Some(g) = jbig2_opt(hayro_jbig2::Globals::new(&gbytes, &settings))? else {
                return Ok(None);
            };
            Some(g)
        }
        Ok(_) => return Ok(None),
    };
    let Some(page) = jbig2_opt(hayro_jbig2::Page::new_embedded(
        raw,
        globals.as_ref(),
        &settings,
    ))?
    else {
        return Ok(None);
    };
    if u64::from(page.width()) * u64::from(page.height())
        > if scan.extended {
            MAX_DESKTOP_PACKED_PIXELS
        } else {
            MAX_PACKED_SCAN_PIXELS
        }
    {
        return Err(domain_error(
            NativeErrorCode::TooLarge,
            "JBIG2 bitmap exceeds pixel budget",
        ));
    }
    if page.width() != scan.width || page.height() != scan.height {
        return Ok(None);
    }
    let Some(bitmap) = jbig2_opt(page.decode())? else {
        return Ok(None);
    };
    if bitmap.width() != scan.width || bitmap.height() != scan.height {
        return Ok(None);
    }
    for row in bitmap.rows() {
        builder.row(|out| {
            for (dest, word) in out.chunks_mut(4).zip(row) {
                // The codec stores black as one, PDF DeviceGray as zero.
                dest.copy_from_slice(&(!word).to_be_bytes()[..dest.len()]);
            }
        });
    }
    Ok(Some(()))
}

fn jbig2_opt<T>(res: hayro_jbig2::Result<T>) -> Result<Option<T>> {
    match res {
        Ok(v) => Ok(Some(v)),
        Err(hayro_jbig2::DecodeError::MemoryLimitExceeded) => Err(domain_error(
            NativeErrorCode::TooLarge,
            "JBIG2 decode exceeded memory limit",
        )),
        Err(_) => Ok(None),
    }
}

#[inline]
fn fill_bit_span(row: &mut [u8], start: usize, end: usize) {
    debug_assert!(start < end);
    let start_byte = start >> 3;
    let end_minus_one = end - 1;
    let end_byte = end_minus_one >> 3;
    let head_mask = 0xFFu8 >> (start & 7);
    let tail_mask = 0xFFu8 << (7 - (end_minus_one & 7));
    if start_byte == end_byte {
        row[start_byte] |= head_mask & tail_mask;
    } else {
        row[start_byte] |= head_mask;
        row[start_byte + 1..end_byte].fill(0xFF);
        row[end_byte] |= tail_mask;
    }
}

/// Sets the bits of the black runs that `changes` describe. Changes
/// alternate between turning the row black and white, starting white.
/// The destination must have room for `width` bits and be zero-initialized.
pub fn fill_black_runs(row: &mut [u8], changes: &[u32], width: u32) {
    let width_usize = width as usize;
    for run in changes.chunks(2) {
        let start = (run[0] as usize).min(width_usize);
        let end = run
            .get(1)
            .map_or(width_usize, |&end| (end as usize).min(width_usize));
        if start < end {
            fill_bit_span(row, start, end);
        }
    }
}

fn tail_mask(width: usize) -> u8 {
    !0u8 << ((8 - (width % 8)) % 8)
}

fn di64(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<i64> {
    resolved_entry(doc, dict, key)?.as_i64().ok()
}
fn du32(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<u32> {
    u32::try_from(di64(doc, dict, key)?).ok()
}
