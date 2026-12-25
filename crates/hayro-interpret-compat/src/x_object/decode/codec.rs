//! EVB: `filter/dct.rs`, `filter/jbig2.rs` and `filter/jpx.rs` of `hayro-syntax` 0.10.0, which
//! pass no cancellation to their codecs, for a picture with that one filter.
//! Everything else is left to `hayro-syntax`. The pixels must stay the same.

use crate::Stop;
use hayro_jpeg2000::{CancelHandle, ColorSpace as JpxSpace, DecodeSettings};
use hayro_syntax::Filter;
use hayro_syntax::bit_reader::BitWriter;
use hayro_syntax::object::dict::keys::*;
use hayro_syntax::object::stream::{FilterResult, ImageColorSpace, ImageData, ImageDecodeParams};
use hayro_syntax::object::{Array, Dict, Name, Object, Stream};
use std::borrow::Cow;
use std::num::NonZeroU32;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

pub(super) fn decode<'a>(
    stream: &Stream<'a>,
    params: &ImageDecodeParams,
    stop: &Stop,
) -> Option<FilterResult<'a>> {
    // A faster decoder may have been stopped already.
    if stop.wanted() {
        return None;
    }
    match (stream.filters().as_slice(), filter_params(stream.dict())) {
        ([Filter::DctDecode], Some(filter)) => jpeg(&stream.raw_data(), &filter, params, stop),
        ([Filter::Jbig2Decode], Some(filter)) => jbig2(&stream.raw_data(), &filter, params, stop),
        ([Filter::JpxDecode], Some(_)) => jpx(&stream.raw_data(), params, stop),
        _ => stream.decoded_image(params).ok(),
    }
}

/// The parameters of the only filter. `None` if there may be another one, or
/// if the data is not in this file.
fn filter_params<'a>(dict: &Dict<'a>) -> Option<Dict<'a>> {
    match dict.get::<Object<'_>>(F) {
        Some(Object::String(_) | Object::Dict(_)) => return None,
        _ => {}
    }
    if [F, FILTER]
        .iter()
        .any(|key| dict.get::<Name<'_>>(key).is_some())
    {
        let params = dict.get::<Dict<'_>>(DP);
        return Some(
            params
                .or_else(|| dict.get::<Dict<'_>>(DECODE_PARMS))
                .unwrap_or_default(),
        );
    }
    let array = |short, long| {
        dict.get::<Array<'_>>(short)
            .or_else(|| dict.get::<Array<'_>>(long))
    };
    if array(F, FILTER)?.iter::<Object<'_>>().count() != 1 {
        return None;
    }
    let first = array(DP, DECODE_PARMS).and_then(|params| params.iter::<Object<'_>>().next());
    Some(first.and_then(Object::into_dict).unwrap_or_default())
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
    let stop = stop.clone();
    decoder.set_cancel(move || stop.wanted());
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
            // TODO: Find test case with color transform on cmyk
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

    if out_colorspace == ColorSpace::YCCK {
        // See <https://github.com/mozilla/pdf.js/blob/69595a29192b7704733404a42a2ebb537601117b/src/core/jpg.js#L1331>
        for c in decoded.chunks_mut(4) {
            let y = c[0] as f32;
            let cb = c[1] as f32;
            let cr = c[2] as f32;
            c[0] = (434.456 - y - 1.402 * cr) as u8;
            c[1] = (119.541 - y + 0.344 * cb + 0.714 * cr) as u8;
            c[2] = (481.816 - y - 1.772 * cb) as u8;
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

fn jbig2(
    data: &[u8],
    params: &Dict<'_>,
    image_params: &ImageDecodeParams,
    stop: &Stop,
) -> Option<FilterResult<'static>> {
    let globals = params
        .get::<Stream<'_>>(JBIG2_GLOBALS)
        .and_then(|g| g.decoded_data().ok());

    let mut settings = hayro_jbig2::DecodeSettings::default();
    let stop = stop.clone();
    settings.cancel = Some(hayro_jbig2::CancelHandle::new(move || stop.wanted()));
    let globals = globals
        .map(|globals| hayro_jbig2::Globals::new(&globals, &settings))
        .transpose()
        .ok()?;
    let page = hayro_jbig2::Page::new_embedded(data, globals.as_ref(), &settings).ok()?;
    let bitmap = page.decode().ok()?;

    // Expand to 8 bpc unless indexed, for easier RGBA8 conversion.
    // JBIG2 uses 1 for black, PDF uses 0.
    let (decoded, bpc) = if image_params.is_indexed {
        let width = bitmap.width() as usize;
        let row_bytes = width.div_ceil(8);
        let mut packed = Vec::with_capacity(row_bytes * bitmap.height() as usize);
        let padding_mask = !0_u8 << ((8 - width % 8) % 8);

        for row in bitmap.rows() {
            let bytes = row.iter().flat_map(|word| word.to_be_bytes());
            packed.extend(bytes.take(row_bytes).map(|byte| !byte));

            if let Some(last) = packed.last_mut() {
                *last &= padding_mask;
            }
        }

        (packed, 1)
    } else {
        (bitmap.data_u8().ok()?, 8)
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

fn jpx(data: &[u8], params: &ImageDecodeParams, stop: &Stop) -> Option<FilterResult<'static>> {
    let stop = stop.clone();
    let settings = DecodeSettings {
        resolve_palette_indices: false,
        strict: false,
        target_resolution: params.target_dimension,
        cancel: Some(CancelHandle::new(move || stop.wanted())),
    };

    let image = params
        .num_components
        .filter(|_| !params.is_indexed)
        .and_then(|channels| hayro_jpeg2000::Image::from_codestream(data, channels, &settings).ok())
        .or_else(|| hayro_jpeg2000::Image::new(data, &settings).ok())?;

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

    let (mut data, mut alpha) = if !has_alpha {
        (bitmap, None)
    } else {
        let total_channels = components(cs) + 1;
        let mut color_channels =
            Vec::with_capacity((bitmap.len() / total_channels as usize) * components(cs) as usize);
        let mut alpha_channel = Vec::with_capacity(bitmap.len() / total_channels as usize);

        for sample in bitmap.chunks_exact(total_channels as usize) {
            let (alpha, color) = sample.split_last()?;
            alpha_channel.push(*alpha);
            color_channels.extend_from_slice(color);
        }

        (color_channels, Some(alpha_channel))
    };

    // The decoder always outputs 8 bits.
    if bpc != 8 {
        data = scale(&data, bpc, components(cs), width, height)?;
        alpha = alpha.and_then(|alpha| scale(&alpha, bpc, components(cs), width, height));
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

fn scale(
    data: &[u8],
    bit_per_component: u8,
    num_components: u8,
    width: u32,
    height: u32,
) -> Option<Vec<u8>> {
    if bit_per_component == 0 || bit_per_component > 32 {
        return None;
    }

    let div_factor = ((1 << 8) - 1) as f32;
    let mul_factor = ((1_u32 << bit_per_component) - 1) as f32;

    let bits_per_row = (width as usize)
        .checked_mul(num_components as usize)?
        .checked_mul(bit_per_component as usize)?;
    let input_len = bits_per_row.div_ceil(8).checked_mul(height as usize)?;
    let mut input = vec![0; input_len];
    let mut writer = BitWriter::new(&mut input, bit_per_component)?;
    let components_per_row = (num_components as usize).checked_mul(width as usize)?;

    for bytes in data.chunks_exact(components_per_row) {
        for byte in bytes {
            let scaled = ((*byte as f32 / div_factor) * mul_factor + 0.5) as u32;
            writer.write(scaled)?;
        }

        writer.align();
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
