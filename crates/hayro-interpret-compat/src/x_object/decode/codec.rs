//! EVB: cancellable image filter adapters matching `hayro-syntax` 0.10.0
//! byte-for-bit, so cooperative `Stop` reaches JPEG, JPEG 2000, JBIG2, CCITT,
//! single-filter Flate (with predictors), and Flate-wrapped JPEG. Everything
//! else is left to `hayro-syntax`.

use super::PART_PIXELS;
use crate::Stop;
use hayro_ccitt::{
    CancelHandle as CcittCancel, DecodeSettings as CcittSettings, Decoder as CcittDecoder,
    EncodingMode,
};
use hayro_jpeg2000::{CancelHandle as JpxCancel, ColorSpace as JpxSpace, DecodeSettings as JpxSettings};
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

/// Chunk size (1 MiB) between cooperative stop polls during Flate inflation.
const INFLATE_PART: usize = 1024 * 1024;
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
    let supported = matches!(
        filters.as_slice(),
        [Filter::DctDecode
            | Filter::JpxDecode
            | Filter::Jbig2Decode
            | Filter::CcittFaxDecode
            | Filter::FlateDecode]
            | [Filter::FlateDecode, Filter::DctDecode]
    );
    if !supported {
        return stream.decoded_image(params).ok();
    }
    let Some(param_dicts) = filter_params(stream.dict(), &filters) else {
        return stream.decoded_image(params).ok();
    };
    let raw = stream.raw_data();
    match filters.as_slice() {
        [Filter::DctDecode] => jpeg(&raw, &param_dicts[0], params, stop),
        [Filter::FlateDecode, Filter::DctDecode] => {
            let inflated = flate_decode(&raw, &param_dicts[0], stop)?;
            if stop.wanted() {
                return None;
            }
            jpeg(&inflated, &param_dicts[1], params, stop)
        }
        [Filter::JpxDecode] => jpx(&raw, params, stop),
        [Filter::Jbig2Decode] => jbig2(&raw, &param_dicts[0], params, stop),
        [Filter::CcittFaxDecode] => ccitt(&raw, &param_dicts[0], params, stop),
        [Filter::FlateDecode] => flate_decode(&raw, &param_dicts[0], stop).map(|buf| FilterResult {
            data: Cow::Owned(buf),
            image_data: None,
        }),
        _ => unreachable!(),
    }
}

const SUPPORTED_SINGLE_FILTERS: &[&[u8]] = &[
    DCT_DECODE,
    DCT_DECODE_ABBREVIATION,
    JPX_DECODE,
    JBIG2_DECODE,
    CCITTFAX_DECODE,
    CCITTFAX_DECODE_ABBREVIATION,
    FLATE_DECODE,
    FLATE_DECODE_ABBREVIATION,
];

/// Extract `DecodeParms` dictionaries matching `hayro-syntax` `Stream::filters_and_params`.
/// Returns `None` for external stream specs or array filter lists with unknown entries.
fn filter_params<'a>(dict: &Dict<'a>, filters: &[Filter]) -> Option<[Dict<'a>; 2]> {
    if matches!(dict.get::<Object<'_>>(F), Some(Object::String(_) | Object::Dict(_))) {
        return None;
    }
    let mut out = [Dict::default(), Dict::default()];
    if dict
        .get::<Name<'_>>(F)
        .or_else(|| dict.get::<Name<'_>>(FILTER))
        .is_some_and(|name| SUPPORTED_SINGLE_FILTERS.contains(&name.as_ref()))
    {
        if filters.len() != 1 {
            return None;
        }
        out[0] = dict
            .get::<Dict<'_>>(DP)
            .or_else(|| dict.get::<Dict<'_>>(DECODE_PARMS))
            .unwrap_or_default();
        return Some(out);
    }
    let arr = dict.get::<Array<'_>>(F).or_else(|| dict.get::<Array<'_>>(FILTER))?;
    if arr.iter::<Object<'_>>().count() != filters.len() {
        return None;
    }
    if let Some(dp) = dict.get::<Array<'_>>(DP).or_else(|| dict.get::<Array<'_>>(DECODE_PARMS)) {
        for (slot, obj) in out.iter_mut().zip(dp.iter::<Object<'_>>()) {
            if let Some(d) = obj.into_dict() {
                *slot = d;
            }
        }
    }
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
    let mut out = vec![0_u8; data.len().clamp(512, ZLIB_WINDOW_SIZE)];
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
        Err(_) if stop.happened() || stop.wanted() => return None,
        Err(_) => match inflate_chunked(body, true, stop) {
            Ok(buf) => buf,
            Err(_) if stop.happened() || stop.wanted() => return None,
            Err(partial) => partial,
        },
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
    let bpc = params.get::<usize>(BITS_PER_COMPONENT).unwrap_or(8);
    let columns = params.get::<usize>(COLUMNS).unwrap_or(1);
    if !matches!(bpc, 1 | 2 | 4 | 8 | 16) {
        return None;
    }
    let bits_per_pixel = colors.checked_mul(bpc)?;
    let row_len = columns.checked_mul(bits_per_pixel)?.div_ceil(8);
    if row_len == 0 {
        return None;
    }

    let mut processed = 0_usize;
    match predictor {
        2 => {
            for row in data.chunks_mut(row_len) {
                if processed >= PART_PIXELS {
                    processed = 0;
                    if stop.wanted() {
                        return None;
                    }
                }
                match bpc {
                    8 => unfilter_png_row(1, colors, &[], row),
                    16 => {
                        let dist = 2 * colors;
                        for i in (dist..row.len().saturating_sub(1)).step_by(2) {
                            let left = u16::from_be_bytes([row[i - dist], row[i - dist + 1]]);
                            let val = u16::from_be_bytes([row[i], row[i + 1]]).wrapping_add(left);
                            row[i..i + 2].copy_from_slice(&val.to_be_bytes());
                        }
                    }
                    _ => {
                        let per_byte = 8 / bpc;
                        let mask = (1_u8 << bpc) - 1;
                        let shift = |k: usize| 8 - bpc * (k % per_byte + 1);
                        let n = (columns * colors).min(row.len() * per_byte);
                        for k in colors..n {
                            let left = row[(k - colors) / per_byte] >> shift(k - colors);
                            let byte = &mut row[k / per_byte];
                            let val = (*byte >> shift(k)).wrapping_add(left) & mask;
                            *byte = (*byte & !(mask << shift(k))) | (val << shift(k));
                        }
                    }
                }
                processed += row.len();
            }
            Some(data)
        }
        10..=15 => {
            let bpp = bits_per_pixel.div_ceil(8);
            let (mut src, mut dst) = (0_usize, 0_usize);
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
        filter = match filter {
            2 => 0,
            4 => 1,
            other => other,
        };
    }
    if filter == 0 || filter > 4 {
        return;
    }
    if filter == 2 {
        for (c, &p) in current.iter_mut().zip(previous) {
            *c = c.wrapping_add(p);
        }
        return;
    }

    let aligned = if matches!(bpp, 1 | 2 | 3 | 4 | 6 | 8) && !(filter == 3 && previous.is_empty()) {
        let cap = if previous.is_empty() { current.len() } else { current.len().min(previous.len()) };
        cap - cap % bpp
    } else {
        0
    };
    let head_cur = &mut current[..aligned];
    let head_prev = previous.get(..aligned).unwrap_or(previous);
    match bpp {
        1 => unfilter_bpp::<1>(filter, head_prev, head_cur),
        2 => unfilter_bpp::<2>(filter, head_prev, head_cur),
        3 => unfilter_bpp::<3>(filter, head_prev, head_cur),
        4 => unfilter_bpp::<4>(filter, head_prev, head_cur),
        6 => unfilter_bpp::<6>(filter, head_prev, head_cur),
        8 => unfilter_bpp::<8>(filter, head_prev, head_cur),
        _ => {}
    }

    for i in aligned..current.len() {
        let left = i.checked_sub(bpp).map_or(0, |j| current[j]);
        let above = previous.get(i).copied().unwrap_or(0);
        let above_left = i.checked_sub(bpp).and_then(|j| previous.get(j)).copied().unwrap_or(0);
        let pred = match filter {
            1 => left,
            3 => ((u16::from(left) + u16::from(above)) / 2) as u8,
            4 => paeth(i16::from(left), i16::from(above), i16::from(above_left)),
            _ => 0,
        };
        current[i] = current[i].wrapping_add(pred);
    }
}

fn unfilter_bpp<const BPP: usize>(filter: u8, previous: &[u8], current: &mut [u8]) {
    match filter {
        1 => {
            let mut prev = [0_u8; BPP];
            for c in current.as_chunks_mut::<BPP>().0 {
                for i in 0..BPP {
                    c[i] = c[i].wrapping_add(prev[i]);
                }
                prev = *c;
            }
        }
        3 => {
            let mut prev = [0_u8; BPP];
            for (c, p) in current.as_chunks_mut::<BPP>().0.iter_mut().zip(previous.as_chunks::<BPP>().0) {
                for i in 0..BPP {
                    c[i] = c[i].wrapping_add(((u16::from(p[i]) + u16::from(prev[i])) / 2) as u8);
                }
                prev = *c;
            }
        }
        4 => {
            let (mut a, mut c) = ([0_i16; BPP], [0_i16; BPP]);
            for (cur, prev) in current.as_chunks_mut::<BPP>().0.iter_mut().zip(previous.as_chunks::<BPP>().0) {
                for i in 0..BPP {
                    let b = i16::from(prev[i]);
                    cur[i] = cur[i].wrapping_add(paeth(a[i], b, c[i]));
                    a[i] = i16::from(cur[i]);
                    c[i] = b;
                }
            }
        }
        _ => {}
    }
}

#[inline]
fn paeth(a: i16, b: i16, c: i16) -> u8 {
    let thresh = c * 3 - (a + b);
    let (lo, hi) = (a.min(b), a.max(b));
    let t0 = if hi <= thresh { lo } else { c };
    (if thresh <= lo { hi } else { t0 }) as u8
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

    decoder.set_options(DecoderOptions::default().jpeg_set_out_colorspace(out_colorspace));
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
            JpxCancel::new(move || cancel.wanted())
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

    let (width, height) = (image.width(), image.height());
    let bpc = if params.is_indexed { image.original_bit_depth() } else { 8 };
    let (cs, num_comp) = match image.color_space() {
        JpxSpace::Gray | JpxSpace::Icc { num_channels: 1, .. } => (ImageColorSpace::Gray, 1),
        JpxSpace::RGB | JpxSpace::Icc { num_channels: 3, .. } => (ImageColorSpace::Rgb, 3),
        JpxSpace::CMYK | JpxSpace::Icc { num_channels: 4, .. } => (ImageColorSpace::Cmyk, 4),
        JpxSpace::Unknown { num_channels } => (ImageColorSpace::Unknown(*num_channels), *num_channels),
        JpxSpace::Icc { .. } => return None,
    };
    let has_alpha = image.has_alpha();
    let bitmap = image
        .decode(&mut hayro_jpeg2000::DecoderContext::default())
        .ok()?
        .data_u8()
        .ok()?;
    if stop.wanted() {
        return None;
    }

    let (mut data, mut alpha) = if !has_alpha {
        (bitmap, None)
    } else {
        let total = usize::from(num_comp) + 1;
        let pixels = bitmap.len() / total;
        let mut color_out = Vec::with_capacity(pixels * usize::from(num_comp));
        let mut alpha_out = Vec::with_capacity(pixels);
        for chunk in bitmap.chunks(PART_PIXELS * total) {
            if stop.wanted() {
                return None;
            }
            for sample in chunk.chunks_exact(total) {
                let (a, color) = sample.split_last()?;
                alpha_out.push(*a);
                color_out.extend_from_slice(color);
            }
        }
        (color_out, Some(alpha_out))
    };

    if bpc != 8 {
        data = scale_jpx(&data, bpc, num_comp, width, height, stop)?;
        alpha = alpha.and_then(|a| scale_jpx(&a, bpc, num_comp, width, height, stop));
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
    bpc: u8,
    num_comp: u8,
    width: u32,
    height: u32,
    stop: &Stop,
) -> Option<Vec<u8>> {
    if bpc == 0 || bpc > 32 {
        return None;
    }
    let div = ((1_u32 << 8) - 1) as f32;
    let mul = ((1_u32 << bpc) - 1) as f32;
    let bits_per_row = (width as usize).checked_mul(usize::from(num_comp))?.checked_mul(usize::from(bpc))?;
    let mut input = vec![0; bits_per_row.div_ceil(8).checked_mul(height as usize)?];
    let mut writer = BitWriter::new(&mut input, bpc)?;
    let per_row = usize::from(num_comp).checked_mul(width as usize)?;
    let mut processed = 0_usize;

    for bytes in data.chunks_exact(per_row) {
        if processed >= PART_PIXELS {
            processed = 0;
            if stop.wanted() {
                return None;
            }
        }
        for &byte in bytes {
            writer.write((f32::from(byte) / div * mul + 0.5) as u32)?;
        }
        writer.align();
        processed += width as usize;
    }
    input.truncate(writer.cur_pos());
    Some(input)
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
    let globals_bytes = params
        .get::<Stream<'_>>(JBIG2_GLOBALS)
        .and_then(|g| g.decoded_data().ok());
    let mut settings = hayro_jbig2::DecodeSettings::default();
    if stop.is_possible() {
        let cancel = stop.clone();
        settings.cancel = Some(hayro_jbig2::CancelHandle::new(move || cancel.wanted()));
    }
    let globals = globals_bytes
        .as_deref()
        .map(|g| hayro_jbig2::Globals::new(g, &settings))
        .transpose()
        .ok()?;
    let page = hayro_jbig2::Page::new_embedded(data, globals.as_ref(), &settings).ok()?;
    let bitmap = page.decode().ok()?;
    if stop.wanted() {
        return None;
    }

    let (decoded, bpc) = if image_params.is_indexed {
        let width = bitmap.width() as usize;
        let row_bytes = width.div_ceil(8);
        let mut packed = Vec::with_capacity(row_bytes * bitmap.height() as usize);
        let pad_mask = !0_u8 << ((8 - width % 8) % 8);
        for (row_idx, row) in bitmap.rows().enumerate() {
            if (row_idx & 63) == 0 && stop.wanted() {
                return None;
            }
            packed.extend(row.iter().flat_map(|w| w.to_be_bytes()).take(row_bytes).map(|b| !b));
            if let Some(last) = packed.last_mut() {
                *last &= pad_mask;
            }
        }
        (packed, 1)
    } else {
        (bitmap.data_u8().ok()?, 8)
    };
    if stop.wanted() {
        return None;
    }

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
        encoding: match k {
            ..0 => EncodingMode::Group4,
            0 => EncodingMode::Group3_1D,
            1.. => EncodingMode::Group3_2D,
        },
        strict: false,
        cancel: stop.is_possible().then(|| {
            let cancel = stop.clone();
            CcittCancel::new(move || cancel.wanted())
        }),
    };
    let white: u8 = if params.get::<bool>(BLACK_IS_1).unwrap_or(false) { 0x00 } else { 0xFF };

    struct Sink {
        output: Vec<u8>,
        columns: u32,
        stride: usize,
        white: u8,
        packed: bool,
        last_mask: u8,
        decoded_rows: u32,
    }
    impl CcittDecoder for Sink {
        fn push_row(&mut self, changes: &[u32]) {
            let start = self.decoded_rows as usize * self.stride;
            let end = start + self.stride;
            if self.output.len() < end {
                self.output.resize(end, self.white);
            }
            let row = &mut self.output[start..end];
            let limit = self.columns as usize;
            for span in changes.chunks(2) {
                let s = (span[0] as usize).min(limit);
                let e = span.get(1).map_or(limit, |&v| (v as usize).min(limit));
                if s >= e {
                    continue;
                }
                if self.packed {
                    let (first, last) = (s / 8, (e - 1) / 8);
                    let fm = 0xFF_u8 >> (s % 8);
                    let lm = 0xFF_u8 << (7 - (e - 1) % 8);
                    if first == last {
                        row[first] ^= fm & lm;
                    } else {
                        row[first] ^= fm;
                        row[first + 1..last].fill(!self.white);
                        row[last] ^= lm;
                    }
                } else {
                    row[s..e].fill(!self.white);
                }
            }
            if self.packed
                && let Some(last) = row.last_mut()
            {
                *last &= self.last_mask;
            }
            self.decoded_rows += 1;
        }
    }

    let packed = image_params.is_indexed;
    let stride = if packed { (columns as usize).div_ceil(8) } else { columns as usize };
    let mut sink = Sink {
        output: vec![white; if packed { stride.checked_mul(rows as usize)? } else { output_len }],
        columns,
        stride,
        white,
        packed,
        last_mask: 0xFF_u8 << ((8 - columns % 8) % 8),
        decoded_rows: 0,
    };
    let result = hayro_ccitt::decode(data, &mut sink, &settings);
    if stop.happened() || stop.wanted() || (result.is_err() && sink.decoded_rows == 0) {
        return None;
    }
    if packed || result.is_err() || rows == 0 {
        sink.output.truncate(sink.decoded_rows as usize * stride);
    }
    Some(FilterResult {
        data: Cow::Owned(sink.output),
        image_data: Some(ImageData {
            alpha: None,
            color_space: Some(ImageColorSpace::Gray),
            bits_per_component: if packed { 1 } else { 8 },
            width: columns,
            height: if rows == 0 { sink.decoded_rows } else { rows },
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

#[cfg(test)]
mod codec_diff_tests;
