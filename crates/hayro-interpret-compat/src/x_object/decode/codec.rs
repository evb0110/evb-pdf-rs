//! EVB: cancellable image filter adapters matching `hayro-syntax` 0.10.0
//! byte-for-bit, so cooperative `Stop` reaches the underlying decoders and
//! outer wrapper filters. Everything else is left to `hayro-syntax`.

use super::PART_PIXELS;
use crate::Stop;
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

/// Chunk size (256 KiB) between cooperative stop polls during Flate inflation
/// and outer stream filter decoding.
const INFLATE_PART: usize = 256 * 1024;
const ZLIB_WINDOW_SIZE: usize = 32 * 1024;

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
        Filter::DctDecode | Filter::JpxDecode | Filter::Jbig2Decode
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

    let mut inflate = Inflate::new(false, 15);
    if zero_window {
        inflate.set_dictionary(&ZEROS).ok();
    }
    let mut out = Vec::new();
    let mut written = 0_usize;
    let initial = data.len().clamp(512, ZLIB_WINDOW_SIZE);

    loop {
        if stop.wanted() {
            return Err(Vec::new());
        }
        let chunk = if written == 0 {
            initial
        } else {
            written.clamp(initial, INFLATE_PART)
        };
        let limit = written.checked_add(chunk).ok_or_else(Vec::new)?;
        if out.len() < limit {
            out.resize(limit, 0);
        }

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
                            let left = u16::from_be_bytes([row[i - distance], row[i - distance + 1]]);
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

fn unfilter_png_row(filter: u8, bpp: usize, previous: &[u8], current: &mut [u8]) {
    match filter {
        0 => {}
        1 => {
            for i in bpp..current.len() {
                current[i] = current[i].wrapping_add(current[i - bpp]);
            }
        }
        2 => {
            for (c, &p) in current.iter_mut().zip(previous.iter()) {
                *c = c.wrapping_add(p);
            }
        }
        3 => {
            if previous.is_empty() {
                for i in bpp..current.len() {
                    current[i] = current[i].wrapping_add(current[i - bpp] / 2);
                }
            } else {
                let head = bpp.min(current.len()).min(previous.len());
                for i in 0..head {
                    current[i] = current[i].wrapping_add(previous[i] / 2);
                }
                for i in head..current.len().min(previous.len()) {
                    let avg = ((u16::from(current[i - bpp]) + u16::from(previous[i])) / 2) as u8;
                    current[i] = current[i].wrapping_add(avg);
                }
            }
        }
        4 => {
            let len = current.len();
            if previous.is_empty() {
                for i in bpp..len {
                    current[i] = current[i].wrapping_add(current[i - bpp]);
                }
            } else {
                let head = bpp.min(len).min(previous.len());
                for i in 0..head {
                    current[i] = current[i].wrapping_add(previous[i]);
                }
                for i in head..len.min(previous.len()) {
                    let a = current[i - bpp];
                    let b = previous[i];
                    let c = previous[i - bpp];
                    current[i] = current[i].wrapping_add(paeth(a, b, c));
                }
            }
        }
        _ => {}
    }
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (i16::from(a), i16::from(b), i16::from(c));
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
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
    let mut saw_tilde = false;

    'outer: for chunk in data.chunks(INFLATE_PART) {
        if stop.wanted() {
            return None;
        }
        for &byte in chunk {
            if saw_tilde {
                if byte == b'>' {
                    break 'outer;
                }
                return None;
            }
            match byte {
                b' ' | b'\t' | b'\r' | b'\n' | b'\x0c' | b'\0' => continue,
                b'~' => {
                    saw_tilde = true;
                }
                b'z' if count == 0 => {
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

    if count == 1 {
        return None;
    }
    if count > 1 {
        for slot in &mut tuple[count..] {
            *slot = 84;
        }
        let mut val = 0_u64;
        for &digit in &tuple {
            val = val * 85 + u64::from(digit);
        }
        let word = u32::try_from(val).ok()?;
        out.extend_from_slice(&word.to_be_bytes()[..count - 1]);
    }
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
