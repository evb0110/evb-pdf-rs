//! EVB: cancellable image filter adapters matching `hayro-syntax` 0.10.0
//! byte-for-bit, so cooperative `Stop` reaches the underlying decoders and
//! outer wrapper filters. Everything else is left to `hayro-syntax`.

use super::PART_PIXELS;
use crate::Stop;
use hayro_ccitt::{
    CancelHandle as CcittCancel, DecodeSettings as CcittSettings, Decoder as CcittDecoder,
    EncodingMode,
};
use hayro_jpeg2000::{CancelHandle, ColorSpace as JpxSpace, DecodeSettings as JpxSettings};
use hayro_syntax::Filter;
use hayro_syntax::bit_reader::BitWriter;
use hayro_syntax::object::dict::keys::*;
use hayro_syntax::object::stream::{FilterResult, ImageColorSpace, ImageData, ImageDecodeParams};
use hayro_syntax::object::{Array, Dict, Name, Object, Stream};
use std::borrow::Cow;
use std::num::NonZeroU32;
use zlib_rs::{Inflate, InflateFlush, Status};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

/// Chunk size (1 MiB) between cooperative stop polls during Flate inflation
/// and outer stream filter decoding. Large enough to amortize `zlib-rs` 32 KiB
/// sliding-window transitions while still stopping within a few milliseconds.
const INFLATE_PART: usize = 1024 * 1024;
const ZLIB_WINDOW_SIZE: usize = 32 * 1024;
const MAX_INITIAL_RESERVE: usize = 32 * 1024 * 1024;

pub(super) fn decode<'a>(
    stream: &Stream<'a>,
    params: &ImageDecodeParams,
    stop: &Stop,
) -> Option<FilterResult<'a>> {
    if stop.wanted() {
        return None;
    }
    let filters = stream.filters();
    let Some((&last_filter, outer_filters)) = filters.split_last() else {
        return stream.decoded_image(params).ok();
    };
    if !matches!(
        last_filter,
        Filter::DctDecode
            | Filter::JpxDecode
            | Filter::Jbig2Decode
            | Filter::CcittFaxDecode
            | Filter::FlateDecode
    ) {
        return stream.decoded_image(params).ok();
    }
    let Some(param_dicts) = filter_param_dicts(stream.dict(), filters.len()) else {
        return stream.decoded_image(params).ok();
    };
    let (last_params, outer_params) = param_dicts.split_last()?;

    let raw = stream.raw_data();
    let stage_data: Cow<'_, [u8]> = if outer_filters.is_empty() {
        raw
    } else {
        match apply_outer_filters(&raw, outer_filters, outer_params, stop) {
            OuterResult::Decoded(buf) => buf,
            OuterResult::Stopped => return None,
            OuterResult::Failed => return None,
            OuterResult::Unsupported => {
                if stop.wanted() {
                    return None;
                }
                return stream.decoded_image(params).ok();
            }
        }
    };
    if stop.wanted() {
        return None;
    }

    match last_filter {
        Filter::DctDecode => jpeg(&stage_data, last_params, params, stop),
        Filter::JpxDecode => jpx(&stage_data, params, stop),
        Filter::Jbig2Decode => jbig2(&stage_data, last_params, params, stop),
        Filter::CcittFaxDecode => ccitt(&stage_data, last_params, params, stop),
        Filter::FlateDecode => {
            flate_decode(&stage_data, last_params, stop).map(|buf| FilterResult {
                data: Cow::Owned(buf),
                image_data: None,
            })
        }
        _ => unreachable!(),
    }
}

enum OuterResult<'a> {
    Decoded(Cow<'a, [u8]>),
    Stopped,
    Failed,
    Unsupported,
}

/// Apply outer filters before a final image codec, polling `stop` between
/// stages and inside bounded chunks.
fn apply_outer_filters<'a>(
    raw: &'a [u8],
    filters: &[Filter],
    params: &[Dict<'_>],
    stop: &Stop,
) -> OuterResult<'a> {
    let mut data: Cow<'a, [u8]> = Cow::Borrowed(raw);
    for (idx, (&filter, dict)) in filters.iter().zip(params.iter()).enumerate() {
        if stop.wanted() {
            return OuterResult::Stopped;
        }
        match filter {
            Filter::Crypt if idx == 0 => {}
            Filter::FlateDecode => match flate_decode(&data, dict, stop) {
                Some(buf) => data = Cow::Owned(buf),
                None if stop.happened() || stop.wanted() => return OuterResult::Stopped,
                None => return OuterResult::Failed,
            },
            Filter::AsciiHexDecode => match decode_ascii_hex(&data, stop) {
                Some(buf) => data = Cow::Owned(buf),
                None => return OuterResult::Stopped,
            },
            Filter::Ascii85Decode => match decode_ascii85(&data, stop) {
                Some(buf) => data = Cow::Owned(buf),
                None if stop.happened() || stop.wanted() => return OuterResult::Stopped,
                None => return OuterResult::Failed,
            },
            Filter::RunLengthDecode => match decode_run_length(&data, stop) {
                Some(buf) => data = Cow::Owned(buf),
                None => return OuterResult::Stopped,
            },
            _ => return OuterResult::Unsupported,
        }
    }
    OuterResult::Decoded(data)
}

/// Extract per-filter `DecodeParms` dictionaries matching `hayro-syntax`.
/// Returns `None` if external stream references are present or counts disagree.
fn filter_param_dicts<'a>(dict: &Dict<'a>, filter_count: usize) -> Option<Vec<Dict<'a>>> {
    match dict.get::<Object<'_>>(F) {
        Some(Object::String(_) | Object::Dict(_)) => return None,
        _ => {}
    }
    if [F, FILTER]
        .iter()
        .any(|key| dict.get::<Name<'_>>(key).is_some())
    {
        if filter_count != 1 {
            return None;
        }
        let params = dict
            .get::<Dict<'_>>(DP)
            .or_else(|| dict.get::<Dict<'_>>(DECODE_PARMS))
            .unwrap_or_default();
        return Some(vec![params]);
    }
    let filter_arr = dict
        .get::<Array<'_>>(F)
        .or_else(|| dict.get::<Array<'_>>(FILTER))?;
    if filter_arr.iter::<Object<'_>>().count() != filter_count {
        return None;
    }
    let mut out = Vec::with_capacity(filter_count);
    if let Some(dp_arr) = dict
        .get::<Array<'_>>(DP)
        .or_else(|| dict.get::<Array<'_>>(DECODE_PARMS))
    {
        for obj in dp_arr.iter::<Object<'_>>() {
            out.push(obj.into_dict().unwrap_or_default());
        }
    } else if filter_count == 1
        && let Some(dp_dict) = dict
            .get::<Dict<'_>>(DP)
            .or_else(|| dict.get::<Dict<'_>>(DECODE_PARMS))
    {
        out.push(dp_dict);
    }
    out.resize_with(filter_count, Dict::default);
    out.truncate(filter_count);
    Some(out)
}

fn zlib_body(data: &[u8]) -> Option<&[u8]> {
    let [cmf, flg, body @ ..] = data else {
        return None;
    };
    ((cmf & 0x0f) == 0x08
        && ((u16::from(*cmf) << 8) | u16::from(*flg)).is_multiple_of(31)
        && (flg & 0x20) == 0)
        .then_some(body)
}

fn inflate_chunked(mut data: &[u8], zero_window: bool, stop: &Stop) -> Result<Vec<u8>, Vec<u8>> {
    static ZEROS: [u8; ZLIB_WINDOW_SIZE] = [0; ZLIB_WINDOW_SIZE];

    if stop.wanted() {
        return Err(Vec::new());
    }
    let mut inflate = Inflate::new(false, 15);
    if zero_window {
        inflate.set_dictionary(&ZEROS).ok();
    }
    let initial = if data.len() >= INFLATE_PART {
        data.len()
            .saturating_add(data.len() / 8)
            .min(MAX_INITIAL_RESERVE)
    } else {
        data.len().clamp(512, ZLIB_WINDOW_SIZE)
    };
    let mut out = vec![0_u8; initial];
    let mut written = 0_usize;

    loop {
        if stop.wanted() {
            return Err(Vec::new());
        }
        if written == out.len() {
            let next = out.len().checked_mul(2).ok_or_else(Vec::new)?;
            out.resize(next, 0);
        }
        let limit = written.saturating_add(INFLATE_PART).min(out.len());

        let (total_in, total_out) = (inflate.total_in(), inflate.total_out());
        let result = inflate.decompress(data, &mut out[written..limit], InflateFlush::NoFlush);
        let consumed = (inflate.total_in() - total_in) as usize;
        let produced = (inflate.total_out() - total_out) as usize;
        written += produced;
        data = data.get(consumed..).unwrap_or_default();

        match result {
            Ok(Status::StreamEnd) => {
                out.truncate(written);
                return Ok(out);
            }
            Ok(Status::Ok | Status::BufError) if consumed != 0 || produced != 0 => {}
            Ok(_) => {
                out.truncate(written);
                return Ok(out);
            }
            Err(_) => {
                out.truncate(written);
                return Err(out);
            }
        }
    }
}

fn flate_decode(data: &[u8], params: &Dict<'_>, stop: &Stop) -> Option<Vec<u8>> {
    if stop.wanted() {
        return None;
    }
    let body = zlib_body(data).unwrap_or(data);
    let decoded = match inflate_chunked(body, false, stop) {
        Ok(buf) => buf,
        Err(partial) => {
            if stop.happened() || stop.wanted() {
                return None;
            }
            match inflate_chunked(body, true, stop) {
                Ok(buf) => buf,
                Err(_) if stop.happened() || stop.wanted() => return None,
                Err(_) => partial,
            }
        }
    };
    if stop.wanted() {
        return None;
    }
    unfilter_predictor(decoded, params, stop)
}

fn unfilter_predictor(mut data: Vec<u8>, params: &Dict<'_>, stop: &Stop) -> Option<Vec<u8>> {
    let predictor = params.get::<u32>(PREDICTOR).unwrap_or(1);
    if predictor == 1 {
        return Some(data);
    }

    let colors = params.get::<usize>(COLORS).unwrap_or(1);
    let bits_per_component = params.get::<usize>(BITS_PER_COMPONENT).unwrap_or(8);
    let columns = params.get::<usize>(COLUMNS).unwrap_or(1);

    if !matches!(bits_per_component, 1 | 2 | 4 | 8 | 16) {
        return None;
    }

    let bits_per_pixel = colors.checked_mul(bits_per_component)?;
    let row_len = columns.checked_mul(bits_per_pixel)?.div_ceil(8);
    if row_len == 0 {
        return None;
    }

    match predictor {
        2 => {
            let mut processed = 0_usize;
            for row in data.chunks_mut(row_len) {
                if processed >= PART_PIXELS {
                    processed = 0;
                    if stop.wanted() {
                        return None;
                    }
                }
                match bits_per_component {
                    8 => unfilter_png_row(1, colors, &[], row),
                    16 => {
                        let distance = 2 * colors;
                        for i in (distance..row.len().saturating_sub(1)).step_by(2) {
                            let left =
                                u16::from_be_bytes([row[i - distance], row[i - distance + 1]]);
                            let value = u16::from_be_bytes([row[i], row[i + 1]]).wrapping_add(left);
                            row[i..i + 2].copy_from_slice(&value.to_be_bytes());
                        }
                    }
                    _ => {
                        let per_byte = 8 / bits_per_component;
                        let mask = (1_u8 << bits_per_component) - 1;
                        let shift = |k: usize| 8 - bits_per_component * (k % per_byte + 1);
                        let num_components = (columns * colors).min(row.len() * per_byte);
                        for k in colors..num_components {
                            let left = row[(k - colors) / per_byte] >> shift(k - colors);
                            let byte = &mut row[k / per_byte];
                            let value = (*byte >> shift(k)).wrapping_add(left) & mask;
                            *byte = (*byte & !(mask << shift(k))) | (value << shift(k));
                        }
                    }
                }
                processed += row.len();
            }
            Some(data)
        }
        10..=15 => {
            let bpp = bits_per_pixel.div_ceil(8);
            let mut src = 0_usize;
            let mut dst = 0_usize;
            let mut processed = 0_usize;
            while src < data.len() {
                if processed >= PART_PIXELS {
                    processed = 0;
                    if stop.wanted() {
                        return None;
                    }
                }
                let filter = data[src];
                let len = row_len.min(data.len() - src - 1);
                data.copy_within(src + 1..src + 1 + len, dst);
                let (done, rest) = data.split_at_mut(dst);
                let previous = &done[done.len().saturating_sub(row_len)..];
                unfilter_png_row(filter, bpp, previous, &mut rest[..len]);
                src += row_len + 1;
                dst += len;
                processed += len;
            }
            data.truncate(dst);
            Some(data)
        }
        _ => None,
    }
}

fn unfilter_png_row(mut filter: u8, bpp: usize, previous: &[u8], current: &mut [u8]) {
    if previous.is_empty() {
        if filter == 4 {
            filter = 1;
        } else if filter == 2 {
            filter = 0;
        }
    }
    let mut aligned = if matches!(bpp, 1 | 2 | 3 | 4 | 6 | 8) {
        current.len() - current.len() % bpp
    } else {
        0
    };
    if !previous.is_empty() && previous.len() < aligned {
        aligned = previous.len() - previous.len() % bpp;
    }
    let head_cur = &mut current[..aligned];
    let head_prev = previous.get(..aligned).unwrap_or(previous);

    macro_rules! dispatch_bpp {
        ($fn_name:ident, $($arg:expr),*) => {
            match bpp {
                1 => $fn_name::<1>($($arg),*),
                2 => $fn_name::<2>($($arg),*),
                3 => $fn_name::<3>($($arg),*),
                4 => $fn_name::<4>($($arg),*),
                6 => $fn_name::<6>($($arg),*),
                8 => $fn_name::<8>($($arg),*),
                _ => {}
            }
        };
    }

    match filter {
        0 => {}
        1 => dispatch_bpp!(unfilter_sub, head_cur),
        2 => {
            for (c, &p) in head_cur.iter_mut().zip(head_prev.iter()) {
                *c = c.wrapping_add(p);
            }
        }
        3 if head_prev.is_empty() => dispatch_bpp!(unfilter_avg_first, head_cur),
        3 => dispatch_bpp!(unfilter_avg, head_prev, head_cur),
        4 => dispatch_bpp!(unfilter_paeth, head_prev, head_cur),
        _ => return,
    }

    for i in aligned..current.len() {
        let left = i.checked_sub(bpp).map_or(0, |j| current[j]);
        let above = previous.get(i).copied().unwrap_or(0);
        let above_left = i
            .checked_sub(bpp)
            .and_then(|j| previous.get(j))
            .copied()
            .unwrap_or(0);
        let pred = match filter {
            0 => 0,
            1 => left,
            2 => above,
            3 => ((u16::from(left) + u16::from(above)) / 2) as u8,
            4 => paeth(i16::from(left), i16::from(above), i16::from(above_left)),
            _ => 0,
        };
        current[i] = current[i].wrapping_add(pred);
    }
}

fn unfilter_sub<const BPP: usize>(current: &mut [u8]) {
    let mut prev = [0_u8; BPP];
    for chunk in current.as_chunks_mut::<BPP>().0 {
        for i in 0..BPP {
            chunk[i] = chunk[i].wrapping_add(prev[i]);
        }
        prev = *chunk;
    }
}

fn unfilter_avg_first<const BPP: usize>(current: &mut [u8]) {
    let mut prev = [0_u8; BPP];
    for chunk in current.as_chunks_mut::<BPP>().0 {
        for i in 0..BPP {
            chunk[i] = chunk[i].wrapping_add(prev[i] / 2);
        }
        prev = *chunk;
    }
}

fn unfilter_avg<const BPP: usize>(previous: &[u8], current: &mut [u8]) {
    let mut prev = [0_u8; BPP];
    for (chunk, above) in current
        .as_chunks_mut::<BPP>()
        .0
        .iter_mut()
        .zip(previous.as_chunks::<BPP>().0)
    {
        for i in 0..BPP {
            chunk[i] =
                chunk[i].wrapping_add(((u16::from(above[i]) + u16::from(prev[i])) / 2) as u8);
        }
        prev = *chunk;
    }
}

fn unfilter_paeth<const BPP: usize>(previous: &[u8], current: &mut [u8]) {
    let mut a_bpp = [0_i16; BPP];
    let mut c_bpp = [0_i16; BPP];
    for (c, p) in current
        .as_chunks_mut::<BPP>()
        .0
        .iter_mut()
        .zip(previous.as_chunks::<BPP>().0)
    {
        for i in 0..BPP {
            let b = i16::from(p[i]);
            c[i] = c[i].wrapping_add(paeth(a_bpp[i], b, c_bpp[i]));
            a_bpp[i] = i16::from(c[i]);
            c_bpp[i] = b;
        }
    }
}

#[inline]
fn paeth(a: i16, b: i16, c: i16) -> u8 {
    let thresh = c * 3 - (a + b);
    let lo = a.min(b);
    let hi = a.max(b);
    let t0 = if hi <= thresh { lo } else { c };
    let t1 = if thresh <= lo { hi } else { t0 };
    t1 as u8
}

fn decode_ascii_hex(data: &[u8], stop: &Stop) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() / 2);
    let mut hi: Option<u8> = None;
    for chunk in data.chunks(INFLATE_PART) {
        if stop.wanted() {
            return None;
        }
        for &byte in chunk {
            if byte == b'>' {
                if let Some(h) = hi {
                    out.push(h << 4);
                }
                return Some(out);
            }
            let nibble = match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10,
                _ => continue,
            };
            if let Some(h) = hi.take() {
                out.push((h << 4) | nibble);
            } else {
                hi = Some(nibble);
            }
        }
    }
    if let Some(h) = hi {
        out.push(h << 4);
    }
    Some(out)
}

fn decode_ascii85(data: &[u8], stop: &Stop) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((data.len() * 4) / 5);
    let mut tuple = [0_u8; 5];
    let mut count = 0_usize;

    let flush_group = |tuple: &[u8; 5], count: &mut usize, out: &mut Vec<u8>| -> Option<()> {
        if *count == 0 {
            return Some(());
        }
        if *count == 1 {
            return None;
        }
        let mut padded = *tuple;
        for slot in &mut padded[*count..] {
            *slot = 84;
        }
        let mut val = 0_u64;
        for &digit in &padded {
            val = val * 85 + u64::from(digit);
        }
        let word = u32::try_from(val).ok()?;
        out.extend_from_slice(&word.to_be_bytes()[..*count - 1]);
        *count = 0;
        Some(())
    };

    'outer: for chunk in data.chunks(INFLATE_PART) {
        if stop.wanted() {
            return None;
        }
        for &byte in chunk {
            match byte {
                b' ' | b'\t' | b'\r' | b'\n' | b'\x0c' | b'\0' => continue,
                b'~' => break 'outer,
                b'z' => {
                    flush_group(&tuple, &mut count, &mut out)?;
                    out.extend_from_slice(&[0; 4]);
                }
                b'!'..=b'u' => {
                    tuple[count] = byte - b'!';
                    count += 1;
                    if count == 5 {
                        let mut val = 0_u64;
                        for &digit in &tuple {
                            val = val * 85 + u64::from(digit);
                        }
                        let word = u32::try_from(val).ok()?;
                        out.extend_from_slice(&word.to_be_bytes());
                        count = 0;
                    }
                }
                _ => return None,
            }
        }
    }

    flush_group(&tuple, &mut count, &mut out)?;
    Some(out)
}

fn decode_run_length(data: &[u8], stop: &Stop) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0_usize;
    let mut emitted_since_poll = 0_usize;
    while i < data.len() {
        if emitted_since_poll >= INFLATE_PART {
            emitted_since_poll = 0;
            if stop.wanted() {
                return None;
            }
        }
        let ctrl = data[i];
        i += 1;
        if ctrl == 128 {
            break;
        } else if ctrl < 128 {
            let count = usize::from(ctrl) + 1;
            let end = (i + count).min(data.len());
            out.extend_from_slice(&data[i..end]);
            emitted_since_poll += end - i;
            i = end;
        } else {
            let count = 257 - usize::from(ctrl);
            let Some(&byte) = data.get(i) else {
                break;
            };
            i += 1;
            out.resize(out.len() + count, byte);
            emitted_since_poll += count;
        }
    }
    Some(out)
}

fn jpeg(
    data: &[u8],
    params: &Dict<'_>,
    image_params: &ImageDecodeParams,
    stop: &Stop,
) -> Option<FilterResult<'static>> {
    if image_params.width > u16::MAX as u32 || image_params.height > u16::MAX as u32 {
        return None;
    }

    // Some JPEGs have bogus oversized dimensions, so patch them from the image dictionary.
    let data = maybe_patch_jpeg_dimensions(data, image_params)?;

    let options = DecoderOptions::default()
        .set_max_width(u16::MAX as usize)
        .set_max_height(u16::MAX as usize);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&*data), options);
    if stop.is_possible() {
        let cancel = stop.clone();
        decoder.set_cancel(move || cancel.wanted());
    }
    decoder.decode_headers().ok()?;

    let color_transform = params.get::<u8>(COLOR_TRANSFORM);
    let input_color_space = decoder.input_colorspace().unwrap();

    let mut out_colorspace = if let Some(num_components) = image_params.num_components
        && !matches!(num_components, 1 | 3 | 4)
    {
        ColorSpace::MultiBand(NonZeroU32::new(num_components as u32)?)
    } else {
        match input_color_space {
            ColorSpace::YCbCr => {
                if color_transform.is_none_or(|c| c == 1) {
                    ColorSpace::RGB
                } else {
                    ColorSpace::YCbCr
                }
            }
            ColorSpace::RGB | ColorSpace::RGBA => ColorSpace::RGB,
            ColorSpace::Luma | ColorSpace::LumaA => ColorSpace::Luma,
            ColorSpace::CMYK => ColorSpace::CMYK,
            ColorSpace::YCCK => ColorSpace::YCCK,
            _ => ColorSpace::RGB,
        }
    };

    // In case image had APP14 marker, we might have to override the colorspace.
    if input_color_space == ColorSpace::CMYK && decoder.info().unwrap().components == 3 {
        out_colorspace = ColorSpace::RGB;
    }

    decoder.set_options(options.jpeg_set_out_colorspace(out_colorspace));
    let mut decoded = decoder.decode().ok()?;
    if stop.wanted() {
        return None;
    }

    if out_colorspace == ColorSpace::YCCK {
        // See <https://github.com/mozilla/pdf.js/blob/69595a29192b7704733404a42a2ebb537601117b/src/core/jpg.js#L1331>
        for chunk in decoded.chunks_mut(PART_PIXELS * 4) {
            if stop.wanted() {
                return None;
            }
            for c in chunk.chunks_mut(4) {
                let y = c[0] as f32;
                let cb = c[1] as f32;
                let cr = c[2] as f32;
                c[0] = (434.456 - y - 1.402 * cr) as u8;
                c[1] = (119.541 - y + 0.344 * cb + 0.714 * cr) as u8;
                c[2] = (481.816 - y - 1.772 * cb) as u8;
            }
        }
    }

    let width = decoder.dimensions().unwrap().0 as u32;
    let height = decoder.dimensions().unwrap().1 as u32;

    let image_data = ImageData {
        alpha: None,
        color_space: match out_colorspace {
            ColorSpace::RGB | ColorSpace::YCbCr => Some(ImageColorSpace::Rgb),
            ColorSpace::Luma => Some(ImageColorSpace::Gray),
            ColorSpace::YCCK | ColorSpace::CMYK => Some(ImageColorSpace::Cmyk),
            ColorSpace::MultiBand(_) => None,
            _ => None,
        },
        bits_per_component: 8,
        width,
        height,
    };

    Some(FilterResult {
        data: Cow::Owned(decoded),
        image_data: Some(image_data),
    })
}

fn jpx(data: &[u8], params: &ImageDecodeParams, stop: &Stop) -> Option<FilterResult<'static>> {
    let settings = JpxSettings {
        resolve_palette_indices: false,
        strict: false,
        target_resolution: params.target_dimension,
        cancel: stop.is_possible().then(|| {
            let cancel = stop.clone();
            CancelHandle::new(move || cancel.wanted())
        }),
    };

    let image = if let Some(channels) = params.num_components.filter(|_| !params.is_indexed) {
        match hayro_jpeg2000::Image::from_codestream(data, channels, &settings) {
            Ok(img) => img,
            Err(_) if stop.happened() || stop.wanted() => return None,
            Err(_) => hayro_jpeg2000::Image::new(data, &settings).ok()?,
        }
    } else {
        hayro_jpeg2000::Image::new(data, &settings).ok()?
    };
    if stop.wanted() {
        return None;
    }

    let width = image.width();
    let height = image.height();
    let bpc = if params.is_indexed {
        image.original_bit_depth()
    } else {
        8
    };
    let cs = match image.color_space() {
        JpxSpace::Gray => ImageColorSpace::Gray,
        JpxSpace::RGB => ImageColorSpace::Rgb,
        JpxSpace::CMYK => ImageColorSpace::Cmyk,
        JpxSpace::Unknown { num_channels } => ImageColorSpace::Unknown(*num_channels),
        JpxSpace::Icc {
            num_channels: num_components,
            ..
        } => match num_components {
            1 => ImageColorSpace::Gray,
            3 => ImageColorSpace::Rgb,
            4 => ImageColorSpace::Cmyk,
            _ => return None,
        },
    };
    let has_alpha = image.has_alpha();
    let mut decoder_context = hayro_jpeg2000::DecoderContext::default();
    let bitmap = image.decode(&mut decoder_context).ok()?.data_u8().ok()?;
    if stop.wanted() {
        return None;
    }

    let (mut data, mut alpha) = if !has_alpha {
        (bitmap, None)
    } else {
        let total_channels = usize::from(components(cs)) + 1;
        let pixel_count = bitmap.len() / total_channels;
        let mut color_channels = Vec::with_capacity(pixel_count * usize::from(components(cs)));
        let mut alpha_channel = Vec::with_capacity(pixel_count);

        for chunk in bitmap.chunks(PART_PIXELS * total_channels) {
            if stop.wanted() {
                return None;
            }
            for sample in chunk.chunks_exact(total_channels) {
                let (alpha_sample, color) = sample.split_last()?;
                alpha_channel.push(*alpha_sample);
                color_channels.extend_from_slice(color);
            }
        }

        (color_channels, Some(alpha_channel))
    };

    // The decoder always outputs 8 bits.
    if bpc != 8 {
        data = scale_jpx(&data, bpc, components(cs), width, height, stop)?;
        if stop.wanted() {
            return None;
        }
        alpha = alpha.and_then(|a| scale_jpx(&a, bpc, components(cs), width, height, stop));
        if stop.wanted() {
            return None;
        }
    }

    Some(FilterResult {
        data: Cow::Owned(data),
        image_data: Some(ImageData {
            alpha,
            color_space: Some(cs),
            bits_per_component: bpc,
            width,
            height,
        }),
    })
}

fn scale_jpx(
    data: &[u8],
    bit_per_component: u8,
    num_components: u8,
    width: u32,
    height: u32,
    stop: &Stop,
) -> Option<Vec<u8>> {
    if bit_per_component == 0 || bit_per_component > 32 {
        return None;
    }

    let div_factor = ((1_u32 << 8) - 1) as f32;
    let mul_factor = ((1_u32 << bit_per_component) - 1) as f32;

    let bits_per_row = (width as usize)
        .checked_mul(usize::from(num_components))?
        .checked_mul(usize::from(bit_per_component))?;
    let input_len = bits_per_row.div_ceil(8).checked_mul(height as usize)?;
    let mut input = vec![0; input_len];
    let mut writer = BitWriter::new(&mut input, bit_per_component)?;
    let components_per_row = usize::from(num_components).checked_mul(width as usize)?;
    let mut processed = 0_usize;

    for bytes in data.chunks_exact(components_per_row) {
        if processed >= PART_PIXELS {
            processed = 0;
            if stop.wanted() {
                return None;
            }
        }
        for byte in bytes {
            let scaled = (f32::from(*byte) / div_factor * mul_factor + 0.5) as u32;
            writer.write(scaled)?;
        }

        writer.align();
        processed += width as usize;
    }

    let final_pos = writer.cur_pos();
    input.truncate(final_pos);

    Some(input)
}

fn components(space: ImageColorSpace) -> u8 {
    match space {
        ImageColorSpace::Gray => 1,
        ImageColorSpace::Rgb => 3,
        ImageColorSpace::Cmyk => 4,
        ImageColorSpace::Unknown(num) => num,
    }
}

fn decode_stream_bytes<'a>(stream: &Stream<'a>, stop: &Stop) -> Option<Cow<'a, [u8]>> {
    if stop.wanted() {
        return None;
    }
    let filters = stream.filters();
    if filters.is_empty() {
        return Some(stream.raw_data());
    }
    let Some(param_dicts) = filter_param_dicts(stream.dict(), filters.len()) else {
        return stream.decoded_data().ok();
    };
    let raw = stream.raw_data();
    match apply_outer_filters(&raw, &filters, &param_dicts, stop) {
        OuterResult::Decoded(buf) => Some(Cow::Owned(buf.into_owned())),
        OuterResult::Stopped | OuterResult::Failed => None,
        OuterResult::Unsupported => {
            if stop.wanted() {
                return None;
            }
            stream.decoded_data().ok()
        }
    }
}

fn jbig2(
    data: &[u8],
    params: &Dict<'_>,
    image_params: &ImageDecodeParams,
    stop: &Stop,
) -> Option<FilterResult<'static>> {
    if stop.wanted() {
        return None;
    }
    let globals = match params.get::<Stream<'_>>(JBIG2_GLOBALS) {
        Some(stream) => {
            let decoded = decode_stream_bytes(&stream, stop);
            if stop.happened() || stop.wanted() {
                return None;
            }
            decoded
        }
        None => None,
    };

    let mut settings = hayro_jbig2::DecodeSettings::default();
    if stop.is_possible() {
        let cancel = stop.clone();
        settings.cancel = Some(hayro_jbig2::CancelHandle::new(move || cancel.wanted()));
    }
    let globals = globals
        .as_deref()
        .map(|g| hayro_jbig2::Globals::new(g, &settings))
        .transpose()
        .ok()?;
    if stop.wanted() {
        return None;
    }
    let page = hayro_jbig2::Page::new_embedded(data, globals.as_ref(), &settings).ok()?;
    if stop.wanted() {
        return None;
    }
    let bitmap = page.decode().ok()?;
    if stop.wanted() {
        return None;
    }

    // Expand to 8 bpc unless indexed, for easier RGBA8 conversion.
    // JBIG2 uses 1 for black, PDF uses 0.
    let (decoded, bpc) = if image_params.is_indexed {
        let width = bitmap.width() as usize;
        let row_bytes = width.div_ceil(8);
        let mut packed = Vec::with_capacity(row_bytes * bitmap.height() as usize);
        let padding_mask = !0_u8 << ((8 - width % 8) % 8);

        for (row_idx, row) in bitmap.rows().enumerate() {
            if (row_idx & 63) == 0 && stop.wanted() {
                return None;
            }
            let bytes = row.iter().flat_map(|word| word.to_be_bytes());
            packed.extend(bytes.take(row_bytes).map(|byte| !byte));

            if let Some(last) = packed.last_mut() {
                *last &= padding_mask;
            }
        }
        if stop.wanted() {
            return None;
        }

        (packed, 1)
    } else {
        let out = bitmap.data_u8().ok()?;
        if stop.wanted() {
            return None;
        }
        (out, 8)
    };

    Some(FilterResult {
        data: Cow::Owned(decoded),
        image_data: Some(ImageData {
            alpha: None,
            color_space: Some(ImageColorSpace::Gray),
            bits_per_component: bpc,
            width: bitmap.width(),
            height: bitmap.height(),
        }),
    })
}

fn ccitt(
    data: &[u8],
    params: &Dict<'_>,
    image_params: &ImageDecodeParams,
    stop: &Stop,
) -> Option<FilterResult<'static>> {
    if stop.wanted() {
        return None;
    }
    let k = params.get::<i32>(K).unwrap_or(0);
    let columns = params.get::<usize>(COLUMNS).unwrap_or(1728) as u32;
    let rows = if image_params.height > 0 {
        image_params.height
    } else {
        params.get::<u32>(ROWS).unwrap_or(0)
    };
    let output_len = (columns as usize).checked_mul(rows as usize)?;

    let settings = CcittSettings {
        columns,
        rows,
        end_of_block: params.get::<bool>(END_OF_BLOCK).unwrap_or(true),
        end_of_line: params.get::<bool>(END_OF_LINE).unwrap_or(false),
        rows_are_byte_aligned: params.get::<bool>(ENCODED_BYTE_ALIGN).unwrap_or(false),
        encoding: if k < 0 {
            EncodingMode::Group4
        } else if k == 0 {
            EncodingMode::Group3_1D
        } else {
            EncodingMode::Group3_2D
        },
        strict: false,
        cancel: stop.is_possible().then(|| {
            let cancel = stop.clone();
            CcittCancel::new(move || cancel.wanted())
        }),
    };
    let white: u8 = if params.get::<bool>(BLACK_IS_1).unwrap_or(false) {
        0x00
    } else {
        0xFF
    };

    let (decoded, bpc, decoded_rows) = if image_params.is_indexed {
        struct BitPackDecoder {
            output: Vec<u8>,
            columns: u32,
            stride: usize,
            white: u8,
            last_byte_mask: u8,
            decoded_rows: u32,
        }

        impl CcittDecoder for BitPackDecoder {
            fn push_row(&mut self, changes: &[u32]) {
                let start = self.decoded_rows as usize * self.stride;
                let end = start + self.stride;
                if self.output.len() < end {
                    self.output.resize(end, self.white);
                }
                let row = &mut self.output[start..end];
                for (span_start, span_end) in ccitt_black_spans(changes, self.columns) {
                    let (first, last) = (span_start / 8, (span_end - 1) / 8);
                    let first_mask = 0xFF_u8 >> (span_start % 8);
                    let last_mask = 0xFF_u8 << (7 - (span_end - 1) % 8);
                    if first == last {
                        row[first] ^= first_mask & last_mask;
                    } else {
                        row[first] ^= first_mask;
                        row[first + 1..last].fill(!self.white);
                        row[last] ^= last_mask;
                    }
                }
                if let Some(last) = row.last_mut() {
                    *last &= self.last_byte_mask;
                }
                self.decoded_rows += 1;
            }
        }

        let stride = (columns as usize).div_ceil(8);
        let mut decoder = BitPackDecoder {
            output: vec![white; stride.checked_mul(rows as usize)?],
            columns,
            stride,
            white,
            last_byte_mask: 0xFF_u8 << ((8 - columns % 8) % 8),
            decoded_rows: 0,
        };
        let result = hayro_ccitt::decode(data, &mut decoder, &settings);
        if stop.happened() || stop.wanted() {
            return None;
        }
        if result.is_err() && decoder.decoded_rows == 0 {
            return None;
        }
        decoder
            .output
            .truncate(decoder.decoded_rows as usize * stride);
        (decoder.output, 1, decoder.decoded_rows)
    } else {
        struct Luma8Decoder {
            output: Vec<u8>,
            columns: u32,
            white: u8,
            decoded_rows: u32,
        }

        impl CcittDecoder for Luma8Decoder {
            fn push_row(&mut self, changes: &[u32]) {
                let start = self.decoded_rows as usize * self.columns as usize;
                let end = start + self.columns as usize;
                if self.output.len() < end {
                    self.output.resize(end, self.white);
                }
                let row = &mut self.output[start..end];
                for (span_start, span_end) in ccitt_black_spans(changes, self.columns) {
                    row[span_start..span_end].fill(!self.white);
                }
                self.decoded_rows += 1;
            }
        }

        let mut decoder = Luma8Decoder {
            output: vec![white; output_len],
            columns,
            white,
            decoded_rows: 0,
        };
        let result = hayro_ccitt::decode(data, &mut decoder, &settings);
        if stop.happened() || stop.wanted() {
            return None;
        }
        if result.is_err() && decoder.decoded_rows == 0 {
            return None;
        }
        if result.is_err() || rows == 0 {
            decoder
                .output
                .truncate(decoder.decoded_rows as usize * columns as usize);
        }
        (decoder.output, 8, decoder.decoded_rows)
    };

    Some(FilterResult {
        data: Cow::Owned(decoded),
        image_data: Some(ImageData {
            alpha: None,
            color_space: Some(ImageColorSpace::Gray),
            bits_per_component: bpc,
            width: columns,
            height: if rows == 0 { decoded_rows } else { rows },
        }),
    })
}

fn ccitt_black_spans(changes: &[u32], columns: u32) -> impl Iterator<Item = (usize, usize)> + '_ {
    let limit = columns as usize;
    changes.chunks(2).filter_map(move |span| {
        let start = (span[0] as usize).min(limit);
        let end = span.get(1).map_or(limit, |&v| (v as usize).min(limit));
        (start < end).then_some((start, end))
    })
}

fn maybe_patch_jpeg_dimensions<'a>(
    data: &'a [u8],
    image_params: &ImageDecodeParams,
) -> Option<Cow<'a, [u8]>> {
    let sof_offset = find_sof_marker(data)?;

    let height_offset = sof_offset.checked_add(5)?;
    let width_offset = sof_offset.checked_add(7)?;

    let jpeg_height = u16::from_be_bytes([
        *data.get(height_offset)?,
        *data.get(height_offset.checked_add(1)?)?,
    ]);
    let jpeg_width = u16::from_be_bytes([
        *data.get(width_offset)?,
        *data.get(width_offset.checked_add(1)?)?,
    ]);

    let jpeg_area = (jpeg_width as usize).checked_mul(jpeg_height as usize)?;
    let image_area = (image_params.width as usize).checked_mul(image_params.height as usize)?;
    let need_patch = jpeg_area > image_area;

    if !need_patch {
        return Some(Cow::Borrowed(data));
    }

    let target_w = (image_params.width as u16).to_be_bytes();
    let target_h = (image_params.height as u16).to_be_bytes();

    let mut patched = data.to_vec();
    patched[height_offset..height_offset.checked_add(2)?].copy_from_slice(&target_h);
    patched[width_offset..width_offset.checked_add(2)?].copy_from_slice(&target_w);

    Some(Cow::Owned(patched))
}

fn find_sof_marker(data: &[u8]) -> Option<usize> {
    let mut i = 0_usize;

    while i.checked_add(1).is_some_and(|next| next < data.len()) {
        if data[i] != 0xFF {
            i += 1;
            continue;
        }

        let marker = data[i + 1];

        match marker {
            // SOF0–SOF15, excluding DHT, JPG and DAC.
            0xC0..=0xCF if marker != 0xC4 && marker != 0xC8 && marker != 0xCC => {
                return Some(i);
            }
            0xFF => {
                i += 1;

                continue;
            }
            0xD8 | 0xD9 | 0x01 | 0x00 => {
                i += 2;

                continue;
            }
            _ => {
                let len_start = i.checked_add(2)?;
                let len_end = i.checked_add(3)?;
                let seg_len =
                    u16::from_be_bytes([*data.get(len_start)?, *data.get(len_end)?]) as usize;

                i = i.checked_add(2)?.checked_add(seg_len)?;
            }
        }
    }

    None
}
