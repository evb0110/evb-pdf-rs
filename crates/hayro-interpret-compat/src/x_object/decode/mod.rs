#[cfg(not(target_family = "wasm"))]
mod codec;
#[cfg(not(target_family = "wasm"))]
pub(crate) use codec::decode as decode_stream;
mod image;
#[cfg(not(target_family = "wasm"))]
mod jpeg_rows;
mod mask;

pub(crate) use image::{DecodedImage, decode_image};
pub(crate) use mask::{DecodedMask, decode_mask};

use crate::color::ColorSpace;
use crate::function::interpolate;
use crate::x_object::image::{ImageKind, ImageXObject};
use crate::{InterpreterWarning, Stop};
use hayro_syntax::bit_reader::BitReader;
use hayro_syntax::object::Array;
use hayro_syntax::object::dict::keys::*;
use hayro_syntax::object::stream::{FilterResult, ImageColorSpace, ImageDecodeParams};
use smallvec::SmallVec;
use std::iter;
use std::ops::Range;

/// Pixel chunk size between cooperative stop checks in post-decode passes.
pub(super) const PART_PIXELS: usize = 1 << 16;

/// The rows of a picture to decode, counted in its stated height. Afterwards
/// the decoded rows, and how many the whole decoded picture has.
pub(crate) struct Part {
    pub(crate) rows: Range<u32>,
    pub(crate) height: u32,
}

struct DecodeContext<'a> {
    decoded: FilterResult<'a>,
    width: u32,
    height: u32,
    scale_factors: (f32, f32),
    color_space: ColorSpace,
    bits_per_component: u8,
    decode_arr: SmallVec<[(f32, f32); 4]>,
    part: Option<Part>,
}

fn decode_context<'a>(
    obj: &ImageXObject<'a>,
    target_dimension: Option<(u32, u32)>,
    rows: Option<Range<u32>>,
) -> Option<DecodeContext<'a>> {
    // A decoder that does not know parts leaves the height at 0.
    let mut part = rows.map(|rows| Part { rows, height: 0 });
    let dict = obj.stream.dict();
    let dict_bpc = dict
        .get::<u8>(BPC)
        .or_else(|| dict.get::<u8>(BITS_PER_COMPONENT));
    let color_space = obj.color_space.clone();
    let is_indexed = obj.color_space.as_ref().is_some_and(|cs| cs.is_indexed());

    let decode_params = ImageDecodeParams {
        is_indexed,
        bpc: dict_bpc,
        num_components: color_space.as_ref().map(|c| c.num_components()),
        target_dimension,
        width: obj.width(),
        height: obj.height(),
    };

    // A smaller picture is decoded before the threads have started.
    #[cfg(not(target_family = "wasm"))]
    let cores = if u64::from(obj.width()) * u64::from(obj.height()) < 1_000_000 {
        1
    } else {
        obj.cores
    };
    #[cfg(not(target_family = "wasm"))]
    let decoded =
        codec::decode(&obj.stream, &decode_params, &obj.stop, cores, &mut part).or_else(|| {
            if !obj.stop.happened() && !obj.stop.wanted() {
                (obj.warning_sink)(InterpreterWarning::ImageDecodeFailure);
            }
            None
        })?;
    #[cfg(target_family = "wasm")]
    let decoded = obj
        .stream
        .decoded_image(&decode_params)
        .map_err(|_| (obj.warning_sink)(InterpreterWarning::ImageDecodeFailure))
        .ok()?;
    if obj.stop.wanted() {
        return None;
    }

    part = part.filter(|part| part.height != 0);
    let (mut scale_x, mut scale_y) = (1.0, 1.0);

    let (width, height) = decoded
        .image_data
        .as_ref()
        .map(|d| {
            scale_x = obj.width() as f32 / d.width as f32;
            let whole = part.as_ref().map_or(d.height, |part| part.height);
            scale_y = obj.height() as f32 / whole as f32;

            (d.width, d.height)
        })
        .unwrap_or((obj.width(), obj.height()));

    let color_space = color_space
        .or_else(|| {
            decoded
                .image_data
                .as_ref()
                .map(|i| i.color_space)
                .and_then(|c| {
                    c.and_then(|c| match c {
                        ImageColorSpace::Gray => Some(ColorSpace::device_gray()),
                        ImageColorSpace::Rgb => Some(ColorSpace::device_rgb()),
                        ImageColorSpace::Cmyk => Some(ColorSpace::device_cmyk()),
                        ImageColorSpace::Unknown(_) => None,
                    })
                })
        })
        .unwrap_or(ColorSpace::device_gray());

    let fallback_bpc = if obj.kind == ImageKind::StencilMask {
        1
    } else {
        8
    };

    let bits_per_component = decoded
        .image_data
        .as_ref()
        .map(|i| i.bits_per_component)
        .or(dict_bpc)
        .unwrap_or(fallback_bpc);

    let mut decode_arr = color_space.default_decode_arr(bits_per_component as f32);
    let given = dict
        .get::<Array<'_>>(D)
        .or_else(|| dict.get::<Array<'_>>(DECODE));
    // An array that lacks a component is no reason to lose the picture.
    for (range, given) in decode_arr
        .iter_mut()
        .zip(given.iter().flat_map(|array| array.iter::<(f32, f32)>()))
    {
        *range = given;
    }

    Some(DecodeContext {
        decoded,
        width,
        height,
        scale_factors: (scale_x, scale_y),
        color_space,
        bits_per_component,
        decode_arr,
        part,
    })
}

#[must_use]
fn fix_image_length<T: Copy>(
    image: &mut Vec<T>,
    width: u32,
    height: &mut u32,
    filler: T,
    num_components: usize,
) -> Option<()> {
    let row_len = width as usize * num_components;

    if (row_len * *height as usize) <= image.len() {
        image.truncate(row_len * *height as usize);
    } else {
        *height = image.len().div_ceil(row_len) as u32;

        if !image.len().is_multiple_of(row_len) {
            image.extend(iter::repeat_n(filler, row_len - (image.len() % row_len)));
        }
    }

    if width == 0 || *height == 0 {
        None
    } else {
        Some(())
    }
}

fn decode_u8_samples(
    data: &[u8],
    width: u32,
    height: u32,
    color_space: &ColorSpace,
    bits_per_component: u8,
    decode: &[(f32, f32)],
    stop: &Stop,
) -> Option<Vec<u8>> {
    let source_max = 2.0_f32.powi(bits_per_component as i32) - 1.0;
    let num_components = color_space.num_components() as usize;
    let capacity = width as usize * height as usize * num_components;
    let ranges = color_space.component_ranges();
    let indexed_hival = color_space.indexed_hival();

    if num_components == 0 {
        return Some(Vec::new());
    }

    let decode_component = |value: u32, component_index: usize| {
        let (decode_min, decode_max) = *decode.get(component_index)?;
        let decoded = interpolate(value as f32, 0.0, source_max, decode_min, decode_max);

        if let Some(hival) = indexed_hival {
            Some((decoded + 0.5).clamp(0.0, hival as f32) as u8)
        } else {
            let (range_min, range_max) = *ranges.get(component_index)?;
            let normalized = if range_min == range_max {
                0.0
            } else {
                (decoded - range_min) / (range_max - range_min)
            };
            Some((normalized * 255.0 + 0.5) as u8)
        }
    };

    match bits_per_component {
        1 | 2 | 4 | 8 => {
            let num_values = 1_usize << bits_per_component;
            let lut = (0..num_components)
                .flat_map(|component| {
                    (0..num_values).map(move |value| decode_component(value as u32, component))
                })
                .collect::<Option<Vec<_>>>()?;

            if bits_per_component == 8 {
                decode_8bit_samples(data, num_components, &lut, stop)
            } else {
                decode_packed_samples(
                    data,
                    width,
                    height,
                    num_components,
                    bits_per_component,
                    &lut,
                    stop,
                )
            }
        }
        1..16 => {
            let mut buf = Vec::with_capacity(capacity);
            for_each_sample(
                data,
                width,
                height,
                num_components,
                bits_per_component,
                stop,
                |value, index| {
                    buf.push(decode_component(value, index % num_components)?);
                    Some(())
                },
            )?;

            Some(buf)
        }
        16 => {
            let mut buf = Vec::with_capacity(capacity);
            let mut index = 0_usize;
            for chunk in data.as_chunks::<2>().0.chunks(PART_PIXELS * num_components) {
                if stop.wanted() {
                    return None;
                }
                for value in chunk {
                    buf.push(decode_component(
                        u16::from_be_bytes([value[0], value[1]]) as u32,
                        index % num_components,
                    )?);
                    index += 1;
                }
            }
            Some(buf)
        }
        _ => None,
    }
}

fn decode_8bit_samples(
    data: &[u8],
    num_components: usize,
    lut: &[u8],
    stop: &Stop,
) -> Option<Vec<u8>> {
    let mut decoded = Vec::with_capacity(data.len());
    for chunk in data.chunks(PART_PIXELS * num_components) {
        if stop.wanted() {
            return None;
        }
        if num_components == 1 {
            decoded.extend(chunk.iter().map(|v| lut[*v as usize]));
        } else {
            for pixel in chunk.chunks(num_components) {
                for (c, v) in pixel.iter().enumerate() {
                    decoded.push(lut[c * 256 + *v as usize]);
                }
            }
        }
    }
    Some(decoded)
}

fn decode_packed_samples(
    data: &[u8],
    width: u32,
    height: u32,
    num_components: usize,
    bits_per_component: u8,
    lut: &[u8],
    stop: &Stop,
) -> Option<Vec<u8>> {
    let bpc = bits_per_component as usize;
    let samples_per_byte = 8 / bpc;
    let num_values = 1 << bpc;
    let mask = num_values as u8 - 1;
    let row_samples = width as usize * num_components;
    let row_bytes = (row_samples * bpc).div_ceil(8);
    let row_data = |row: usize| data.get(row * row_bytes..).unwrap_or_default();

    if row_samples == 0 {
        return Some(Vec::new());
    }

    if num_components == 1 {
        let mut expanded = [[0_u8; 8]; 256];
        for (byte, samples) in expanded.iter_mut().enumerate() {
            for (i, sample) in samples.iter_mut().take(samples_per_byte).enumerate() {
                let value = (byte >> (8 - bpc * (i + 1))) as u8 & mask;
                *sample = lut[value as usize];
            }
        }

        let mut buf = vec![0; row_samples * height as usize];
        for (index, out) in buf.chunks_exact_mut(row_samples).enumerate() {
            if (index & 63) == 0 && stop.wanted() {
                return None;
            }
            let row = row_data(index);
            match samples_per_byte {
                8 => expand_row::<8>(row, out, &expanded),
                4 => expand_row::<4>(row, out, &expanded),
                _ => expand_row::<2>(row, out, &expanded),
            }
        }

        return Some(buf);
    }

    let mut buf = Vec::with_capacity(row_samples * height as usize);
    for row in 0..height as usize {
        if (row & 63) == 0 && stop.wanted() {
            return None;
        }
        let row = row_data(row);
        let mut component = 0;
        for sample in 0..row_samples {
            let bit = sample * bpc;
            let byte = row.get(bit / 8).copied().unwrap_or(0);
            let value = (byte >> (8 - bpc - bit % 8)) & mask;
            buf.push(lut[component * num_values + value as usize]);
            component += 1;
            if component == num_components {
                component = 0;
            }
        }
    }

    Some(buf)
}

fn expand_row<const N: usize>(row: &[u8], out: &mut [u8], expanded: &[[u8; 8]; 256]) {
    let (chunks, remainder) = out.as_chunks_mut::<N>();
    let available = chunks.len().min(row.len());

    for (chunk, byte) in chunks[..available].iter_mut().zip(row) {
        chunk.copy_from_slice(&expanded[*byte as usize][..N]);
    }
    for chunk in &mut chunks[available..] {
        chunk.copy_from_slice(&expanded[0][..N]);
    }

    if !remainder.is_empty() {
        let byte = row.get(chunks.len()).copied().unwrap_or(0);
        remainder.copy_from_slice(&expanded[byte as usize][..remainder.len()]);
    }
}

fn unpack_samples(
    data: &[u8],
    width: u32,
    height: u32,
    num_components: usize,
    bits_per_component: u8,
    stop: &Stop,
) -> Option<Vec<u16>> {
    let capacity = width as usize * height as usize * num_components;

    match bits_per_component {
        1..8 | 9..16 => {
            let mut buf = Vec::with_capacity(capacity);
            for_each_sample(
                data,
                width,
                height,
                num_components,
                bits_per_component,
                stop,
                |value, _| {
                    buf.push(value as u16);
                    Some(())
                },
            )?;

            Some(buf)
        }
        8 => {
            let mut buf = Vec::with_capacity(data.len());
            for chunk in data.chunks(PART_PIXELS * num_components.max(1)) {
                if stop.wanted() {
                    return None;
                }
                buf.extend(chunk.iter().map(|value| u16::from(*value)));
            }
            Some(buf)
        }
        16 => {
            let mut buf = Vec::with_capacity(data.len() / 2);
            for chunk in data
                .as_chunks::<2>()
                .0
                .chunks(PART_PIXELS * num_components.max(1))
            {
                if stop.wanted() {
                    return None;
                }
                buf.extend(
                    chunk
                        .iter()
                        .map(|value| u16::from_be_bytes([value[0], value[1]])),
                );
            }
            Some(buf)
        }
        _ => None,
    }
}

fn for_each_sample(
    data: &[u8],
    width: u32,
    height: u32,
    num_components: usize,
    bits_per_component: u8,
    stop: &Stop,
    mut visit: impl FnMut(u32, usize) -> Option<()>,
) -> Option<()> {
    let mut reader = BitReader::new(data);
    let mut index = 0;

    for row in 0..height {
        if (row & 63) == 0 && stop.wanted() {
            return None;
        }
        for _ in 0..width {
            for _ in 0..num_components {
                // Some images lack data, pad with zeros.
                visit(reader.read(bits_per_component).unwrap_or(0), index)?;
                index += 1;
            }
        }

        reader.align();
    }

    Some(())
}
