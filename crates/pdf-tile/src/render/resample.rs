//! EVB: L1-streaming SIMD planar Hermite resampler and compact 1-bit CCITT decoder.
//!
//! `pic-scale` 0.7.16 has no `wasm32` SIMD dispatch for 1-channel (`Luma`)
//! horizontal resampling, so grayscale/bilevel/stencil/alpha downscales fell
//! back to scalar loops and allocated a full `dst_w * src_h` intermediate
//! buffer. This module reproduces `pic-scale`'s exact Hermite fixed-point
//! weights (`PRECISION = 15`, `ROUNDING_CONST = 1 << 14`) while streaming
//! horizontal + vertical passes through a tiny L1-resident ring buffer,
//! decoding 1-bit CCITT streams directly into packed 1-bit rows (8x smaller
//! than `Luma8`), and evaluating horizontal Hermite taps directly from packed
//! bits with zero multiplications.

use std::cell::RefCell;
use std::sync::Arc;

use fearless_simd::{u32x4, u8x16, Level, Simd, SimdBase};
use hayro_ccitt::{DecodeSettings, Decoder, EncodingMode};
use hayro_interpret::hayro_syntax::object::dict::keys::{
    BITS_PER_COMPONENT, BLACK_IS_1, BPC, COLORSPACE, COLUMNS, CS, D, DECODE, DECODE_PARMS, DP,
    ENCODED_BYTE_ALIGN, END_OF_BLOCK, END_OF_LINE, JBIG2_GLOBALS, K, MASK, PREDICTOR, ROWS, SMASK,
};
use hayro_interpret::hayro_syntax::object::{Array, Dict, Object, Stream};
use hayro_interpret::hayro_syntax::Filter;
use hayro_interpret::{ImageData, LumaData, RgbData};
use zlib_rs::{Inflate, InflateFlush, Status};

const PRECISION: i32 = 15;
const ROUNDING_CONST: i32 = 1 << (PRECISION - 1);

/// A 1-bit packed bilevel plane (MSB first, `stride = width.div_ceil(8)` bytes/row).
///
/// Bit `1` maps to byte `255` and bit `0` maps to byte `0`.
pub(crate) struct PackedBilevel {
    pub(crate) data: Vec<u8>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride: usize,
    pub(crate) interpolate: bool,
    pub(crate) scale_factors: (f32, f32),
}

/// Classification of a packed 1-bit row computed in one cheap pass.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RowKind {
    AllZero,
    AllOne,
    SparseOnes,
    SparseZeros,
}

impl PackedBilevel {
    pub(crate) fn byte_len(&self) -> usize {
        self.data.capacity()
    }

    #[inline]
    fn classify_row(&self, y: usize) -> RowKind {
        let row = &self.data[y * self.stride..(y + 1) * self.stride];
        let w = self.width as usize;
        let full_bytes = w / 8;
        if full_bytes == 0 {
            return RowKind::SparseOnes;
        }
        let tail_bits = w % 8;
        let tail_mask = if tail_bits == 0 {
            0xFFu8
        } else {
            0xFFu8 << (8 - tail_bits)
        };
        let mut zeros = 0usize;
        let mut ones = 0usize;
        for &b in &row[..full_bytes] {
            if b == 0x00 {
                zeros += 1;
            } else if b == 0xFF {
                ones += 1;
            }
        }
        if zeros == full_bytes && (tail_bits == 0 || (row[full_bytes] & tail_mask) == 0) {
            return RowKind::AllZero;
        }
        if ones == full_bytes && (tail_bits == 0 || (row[full_bytes] & tail_mask) == tail_mask) {
            return RowKind::AllOne;
        }
        if ones > zeros {
            RowKind::SparseZeros
        } else {
            RowKind::SparseOnes
        }
    }

    /// Returns `Some(0)` if the whole row is all-zero bits, `Some(255)` if all-one bits.
    #[inline]
    pub(crate) fn row_uniform(&self, y: usize) -> Option<u8> {
        match self.classify_row(y) {
            RowKind::AllZero => Some(0),
            RowKind::AllOne => Some(255),
            RowKind::SparseOnes | RowKind::SparseZeros => None,
        }
    }

    /// Expand a sub-rectangle `x0..x1, y0..y1` directly into premultiplied RGBA8
    /// without allocating an intermediate 8-bit luma plane.
    ///
    /// When `solid_color` is `Some([r, g, b])`, bit `0` expands to `[0, 0, 0, 0]`
    /// and bit `1` expands to `[r, g, b, 255]` (stencil mask semantics).
    /// When `solid_color` is `None`, bit `0` expands to `[0, 0, 0, 255]` and bit
    /// `1` expands to `[255, 255, 255, 255]` (opaque grayscale semantics).
    pub(crate) fn expand_rgba_region(
        &self,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
        solid_color: Option<[u8; 3]>,
    ) -> Vec<u8> {
        let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
        let region_w = x1 - x0;
        let region_h = y1 - y0;
        let zero_px: [u8; 4] = match solid_color {
            Some(_) => [0, 0, 0, 0],
            None => [0, 0, 0, 255],
        };
        let one_px: [u8; 4] = match solid_color {
            Some([r, g, b]) => [r, g, b, 255],
            None => [255, 255, 255, 255],
        };
        let mut out = vec![0u8; region_w * region_h * 4];
        let out_px = out.as_chunks_mut::<4>().0;
        for (dy, y) in (y0..y1).enumerate() {
            let dst_row = &mut out_px[dy * region_w..(dy + 1) * region_w];
            if let Some(solid) = self.row_uniform(y) {
                let px = if solid != 0 { one_px } else { zero_px };
                if px != [0, 0, 0, 0] {
                    dst_row.fill(px);
                }
                continue;
            }
            let row = &self.data[y * self.stride..(y + 1) * self.stride];
            let mut dst_x = 0usize;
            let mut src_x = x0;
            // Leading unaligned bits.
            while src_x < x1 && (src_x & 7) != 0 {
                let bit = (row[src_x >> 3] >> (7 - (src_x & 7))) & 1;
                dst_row[dst_x] = if bit != 0 { one_px } else { zero_px };
                src_x = src_x.wrapping_add(1);
                dst_x = dst_x.wrapping_add(1);
            }
            // Byte-at-a-time 8-pixel expansion with uniform-byte fast paths.
            while src_x + 8 <= x1 {
                let byte = row[src_x >> 3];
                let slot = &mut dst_row[dst_x..dst_x + 8];
                if byte == 0x00 {
                    slot.fill(zero_px);
                } else if byte == 0xFF {
                    slot.fill(one_px);
                } else {
                    for (bit_idx, px_slot) in slot.iter_mut().enumerate() {
                        *px_slot = if ((byte >> (7 - bit_idx)) & 1) != 0 {
                            one_px
                        } else {
                            zero_px
                        };
                    }
                }
                src_x = src_x.wrapping_add(8);
                dst_x = dst_x.wrapping_add(8);
            }
            // Trailing bits.
            while src_x < x1 {
                let bit = (row[src_x >> 3] >> (7 - (src_x & 7))) & 1;
                dst_row[dst_x] = if bit != 0 { one_px } else { zero_px };
                src_x = src_x.wrapping_add(1);
                dst_x = dst_x.wrapping_add(1);
            }
        }
        out
    }
}

/// Try to decode a single-filter CCITT `ImageMask` stencil stream directly into
/// a compact 1-bit packed bitmap, matching `hayro_syntax` + `hayro_interpret`
/// `decode_mask` polarity bit-for-bit.
pub(crate) fn try_decode_ccitt_stencil_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
) -> Option<PackedBilevel> {
    try_decode_ccitt_bilevel_packed(stream, width, height, interpolate, true)
}

/// Try to decode a single-filter 1-bit CCITT `DeviceGray` raster image (with no
/// `/Mask` or `/SMask`) directly into a compact 1-bit packed bitmap, matching
/// `hayro_syntax` + `hayro_interpret` `decode_image` polarity bit-for-bit.
pub(crate) fn try_decode_ccitt_raster_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
) -> Option<PackedBilevel> {
    let dict = stream.dict();
    if dict.contains_key(SMASK) || dict.contains_key(MASK) {
        return None;
    }
    if let Some(bpc) = dict
        .get::<u32>(BITS_PER_COMPONENT)
        .or_else(|| dict.get::<u32>(BPC))
    {
        if bpc != 1 {
            return None;
        }
    }
    if let Some(cs) = dict
        .get::<Object<'_>>(CS)
        .or_else(|| dict.get::<Object<'_>>(COLORSPACE))
    {
        match cs {
            Object::Name(name) if matches!(name.as_ref(), b"DeviceGray" | b"G") => {}
            _ => return None,
        }
    }
    try_decode_ccitt_bilevel_packed(stream, width, height, interpolate, false)
}

fn try_decode_ccitt_bilevel_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
    invert_mask: bool,
) -> Option<PackedBilevel> {
    if width == 0 || height == 0 {
        return None;
    }
    let filters = stream.filters();
    if filters.len() != 1 || filters[0] != Filter::CcittFaxDecode {
        return None;
    }
    let dict = stream.dict();
    let invert_decode = match dict
        .get::<Array<'_>>(DECODE)
        .or_else(|| dict.get::<Array<'_>>(D))
    {
        None => false,
        Some(arr) => {
            let mut vals = arr.iter::<f32>();
            let d0 = vals.next()?;
            let d1 = vals.next()?;
            if vals.next().is_some() {
                return None;
            }
            if d0 == 0.0 && d1 == 1.0 {
                false
            } else if d0 == 1.0 && d1 == 0.0 {
                true
            } else {
                return None;
            }
        }
    };

    let params = dict
        .get::<Dict<'_>>(DECODE_PARMS)
        .or_else(|| dict.get::<Dict<'_>>(DP))
        .or_else(|| {
            dict.get::<Array<'_>>(DECODE_PARMS)
                .or_else(|| dict.get::<Array<'_>>(DP))
                .and_then(|a| a.iter::<Dict<'_>>().next())
        });

    if let Some(ref p) = params {
        if p.contains_key(COLUMNS) && p.get::<u32>(COLUMNS).is_none() {
            return None;
        }
    }
    let k = params.as_ref().and_then(|p| p.get::<i32>(K)).unwrap_or(0);
    let columns = params
        .as_ref()
        .and_then(|p| p.get::<u32>(COLUMNS))
        .unwrap_or(1728);
    if columns != width {
        return None;
    }
    let param_rows = params
        .as_ref()
        .and_then(|p| p.get::<u32>(ROWS))
        .unwrap_or(0);
    let rows = if height > 0 { height } else { param_rows };
    let settings = DecodeSettings {
        columns,
        rows,
        end_of_block: params
            .as_ref()
            .and_then(|p| p.get::<bool>(END_OF_BLOCK))
            .unwrap_or(true),
        end_of_line: params
            .as_ref()
            .and_then(|p| p.get::<bool>(END_OF_LINE))
            .unwrap_or(false),
        rows_are_byte_aligned: params
            .as_ref()
            .and_then(|p| p.get::<bool>(ENCODED_BYTE_ALIGN))
            .unwrap_or(false),
        encoding: if k < 0 {
            EncodingMode::Group4
        } else if k == 0 {
            EncodingMode::Group3_1D
        } else {
            EncodingMode::Group3_2D
        },
        strict: false,
        cancel: None,
    };

    // In hayro-syntax CCITT:
    //   black_is_1 = false -> white pixel = 255, black pixel = 0
    //   black_is_1 = true  -> white pixel = 0,   black pixel = 255
    // Stencil masks invert once more (invert_mask = true); Decode [1 0] flips polarity.
    let black_is_1 = params
        .as_ref()
        .and_then(|p| p.get::<bool>(BLACK_IS_1))
        .unwrap_or(false);
    let invert_final = black_is_1 ^ invert_decode ^ invert_mask;
    let white_byte: u8 = if invert_final { 0x00 } else { 0xFF };

    let raw = stream.raw_data();
    let stride = (columns as usize).div_ceil(8);
    let total_bytes = stride.checked_mul(rows as usize)?;

    struct BitPackDecoder {
        output: Vec<u8>,
        columns: u32,
        stride: usize,
        white: u8,
        last_byte_mask: u8,
        decoded_rows: u32,
    }

    impl Decoder for BitPackDecoder {
        fn push_row(&mut self, changes: &[u32]) {
            let start = self.decoded_rows as usize * self.stride;
            let end = start + self.stride;
            if self.output.len() < end {
                self.output.resize(end, self.white);
            }
            let row = &mut self.output[start..end];
            let mut idx = 0usize;
            while idx < changes.len() {
                let run_start = (changes[idx] as usize).min(self.columns as usize);
                let run_end = changes.get(idx + 1).map_or(self.columns as usize, |&v| {
                    (v as usize).min(self.columns as usize)
                });
                idx += 2;
                if run_start >= run_end {
                    continue;
                }
                let first = run_start / 8;
                let last = (run_end - 1) / 8;
                let first_mask = 0xFFu8 >> (run_start % 8);
                let last_mask = 0xFFu8 << (7 - (run_end - 1) % 8);
                if first == last {
                    row[first] ^= first_mask & last_mask;
                } else {
                    row[first] ^= first_mask;
                    let fill = !self.white;
                    for b in &mut row[first + 1..last] {
                        *b = fill;
                    }
                    row[last] ^= last_mask;
                }
            }
            if let Some(last) = row.last_mut() {
                *last &= self.last_byte_mask;
            }
            self.decoded_rows += 1;
        }
    }

    let mut decoder = BitPackDecoder {
        output: vec![white_byte; total_bytes],
        columns,
        stride,
        white: white_byte,
        last_byte_mask: 0xFFu8 << ((8 - columns % 8) % 8),
        decoded_rows: 0,
    };
    let result = hayro_ccitt::decode(&raw, &mut decoder, &settings);
    if result.is_err() || decoder.decoded_rows != rows {
        return None;
    }

    Some(PackedBilevel {
        data: decoder.output,
        width,
        height,
        stride,
        interpolate,
        scale_factors: (1.0, 1.0),
    })
}

#[derive(Clone, Copy)]
struct TapBounds {
    start: usize,
    size: usize,
}

/// Fixed-point 1D Hermite filter weights matching `pic-scale` 0.7.16 bit-for-bit.
pub(crate) struct HermiteWeights {
    weights: Vec<i16>,
    /// Pre-multiplied by 255 (`i32::from(w) * 255`) for zero-multiply 1-bit horizontal passes.
    weights_255: Vec<i32>,
    bounds: Vec<TapBounds>,
    kernel_size: usize,
    all_non_negative: bool,
}

const MAX_HERMITE_CACHE_ENTRIES: usize = 8;

/// Small bounded LRU cache of 1D Hermite filter tables shared across pan tiles
/// at the same zoom within one `SinglePageSlice`.
#[derive(Default)]
pub(crate) struct HermiteWeightsCache {
    entries: Vec<((usize, usize, bool), Arc<HermiteWeights>)>,
}

impl HermiteWeightsCache {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn get_or_build(
        &mut self,
        in_size: usize,
        out_size: usize,
        with_255: bool,
    ) -> Option<Arc<HermiteWeights>> {
        let key = (in_size, out_size, with_255);
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            let entry = self.entries.remove(pos);
            let value = entry.1.clone();
            self.entries.push(entry);
            return Some(value);
        }
        // A table built with `with_255 = true` also satisfies `with_255 = false`.
        if !with_255 {
            let alt = (in_size, out_size, true);
            if let Some(pos) = self.entries.iter().position(|(k, _)| *k == alt) {
                let entry = self.entries.remove(pos);
                let value = entry.1.clone();
                self.entries.push(entry);
                return Some(value);
            }
        }
        let built = Arc::new(HermiteWeights::new(in_size, out_size, with_255)?);
        if self.entries.len() >= MAX_HERMITE_CACHE_ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push((key, built.clone()));
        Some(built)
    }
}

impl HermiteWeights {
    /// Generates exact `pic-scale` 0.7.16 `ResamplingFunction::Hermite` i16 weights
    /// (`PRECISION = 15`, `min_kernel_size = 1.0`, `bc_spline(x, 0, 0)`).
    pub(crate) fn new(in_size: usize, out_size: usize, with_255: bool) -> Option<Self> {
        if in_size == 0 || out_size == 0 {
            return None;
        }
        let precise_scale = in_size as f64 / out_size as f64;
        let filter_scale_cutoff = precise_scale.max(1.0);
        let radius = filter_scale_cutoff; // min_kernel_size = 1.0
        let support_span = if in_size > out_size {
            in_size
        } else {
            out_size
        };
        let support = 2.0 * support_span as f64;
        let filter_scale: f32 = filter_scale_cutoff.recip() as f32;
        let kernel_size = ((2.0 * radius).ceil() as usize).min(in_size).max(1);

        const MAX_EXACT_POSITION: i64 = 1 << 52;
        let denominator = i64::try_from(out_size).ok()?.checked_mul(2).filter(|d| {
            i64::try_from(in_size)
                .is_ok_and(|n| d.checked_mul(n).is_some_and(|p| p <= MAX_EXACT_POSITION))
        })?;
        let denominator_f = denominator as f64;

        let mut f_weights = vec![0f32; kernel_size * out_size];
        let mut bounds = vec![TapBounds { start: 0, size: 0 }; out_size];
        let mut local_filters = vec![0f32; kernel_size];

        let replay_phase =
            kernel_size >= 8 && in_size <= (1 << 22) && in_size.is_multiple_of(out_size);
        let mut previous_phase: Option<(i64, usize)> = None;
        let mut repeated_phase: Option<std::ops::Range<usize>> = None;
        let mut filter_position = 0usize;

        for (i, bound) in bounds.iter_mut().enumerate() {
            let center_num = (2 * i as i64 + 1) * in_size as i64 - out_size as i64;
            let tap_num = |k: usize| k as i64 * denominator - center_num;
            let tap_dx = |k: usize| tap_num(k) as f64 / denominator_f;
            let in_support = |k: usize| (tap_num(k).unsigned_abs() as f64) < support;

            let center = center_num as f64 / denominator_f;
            let mut start = ((center - radius).floor() + 1.0).clamp(0.0, in_size as f64) as usize;
            while start > 0 && in_support(start - 1) {
                start -= 1;
            }
            while start < in_size && !in_support(start) {
                start += 1;
            }
            let mut end = ((center + radius).ceil().max(0.0) as usize).clamp(start, in_size);
            while end > start && !in_support(end - 1) {
                end -= 1;
            }
            while end < in_size && in_support(end) {
                end += 1;
            }
            let end = end.min(start + kernel_size);
            let size = end - start;
            *bound = TapBounds { start, size };

            if replay_phase {
                let phase = (start as i64 * denominator - center_num, size);
                if previous_phase == Some(phase) {
                    f_weights.copy_within(
                        filter_position - kernel_size..filter_position,
                        filter_position,
                    );
                    filter_position += kernel_size;
                    match &mut repeated_phase {
                        Some(span) if span.end == i => span.end += 1,
                        None => repeated_phase = Some(i - 1..i + 1),
                        _ => {}
                    }
                    continue;
                }
                previous_phase = Some(phase);
            }

            let mut weights_sum = 0f64;
            for (k, slot) in (start..end).zip(local_filters.iter_mut()) {
                let dx = tap_dx(k) as f32;
                let w = hermite_spline(dx * filter_scale);
                *slot = w;
                weights_sum += f64::from(w);
            }

            let dst_slice = &mut f_weights[filter_position..filter_position + size];
            if weights_sum != 0.0 {
                let inv = 1.0 / weights_sum;
                for (dst, &src) in dst_slice.iter_mut().zip(local_filters[..size].iter()) {
                    *dst = (f64::from(src) * inv) as f32;
                }
            } else {
                dst_slice.fill(0.0);
            }
            filter_position += kernel_size;
        }

        // Quantize to i16 at PRECISION = 15, matching `pic-scale`'s `quantize_kernel`.
        let precision_scale = (1i64 << PRECISION) as f64;
        let lower_bound = f64::from(i16::MIN);
        let upper_bound = f64::from(i16::MAX);
        let mut weights = vec![0i16; out_size * kernel_size];
        let mut scratch = vec![0f64; kernel_size];
        let mut order: Vec<usize> = Vec::with_capacity(kernel_size);

        let mut convert = |chunk: &[f32], out_chunk: &mut [i16], bound: TapBounds| {
            let taps = bound.size.min(kernel_size);
            let mut sum = 0f64;
            for (i, (&w, dst)) in chunk.iter().zip(scratch.iter_mut()).enumerate() {
                let q = (f64::from(w) * precision_scale)
                    .round()
                    .clamp(lower_bound, upper_bound);
                *dst = q;
                if i < taps {
                    sum += q;
                }
            }
            let mut residual = precision_scale - sum;
            if residual != 0.0 && taps > 0 {
                order.clear();
                order.extend(0..taps);
                order.sort_unstable_by(|&a, &b| {
                    scratch[b]
                        .abs()
                        .partial_cmp(&scratch[a].abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                for &idx in &order {
                    let delta = if residual > 0.0 {
                        residual.min(upper_bound - scratch[idx])
                    } else {
                        residual.max(lower_bound - scratch[idx])
                    };
                    scratch[idx] += delta;
                    residual -= delta;
                    if residual == 0.0 {
                        break;
                    }
                }
            }
            for (dst, &val) in out_chunk.iter_mut().zip(scratch.iter()) {
                *dst = val as i16;
            }
        };

        let mut rows = f_weights
            .chunks_exact(kernel_size)
            .zip(weights.chunks_exact_mut(kernel_size))
            .zip(bounds.iter());
        if let Some(phase) = repeated_phase {
            for ((chunk, out_chunk), &bound) in rows.by_ref().take(phase.start) {
                convert(chunk, out_chunk, bound);
            }
            if let Some(((chunk, reference), &bound)) = rows.next() {
                convert(chunk, reference, bound);
                for ((_, out_chunk), _) in rows.by_ref().take(phase.len() - 1) {
                    out_chunk.copy_from_slice(reference);
                }
            }
        }
        for ((chunk, out_chunk), &bound) in rows {
            convert(chunk, out_chunk, bound);
        }

        let weights_255 = if with_255 {
            weights.iter().map(|&w| i32::from(w) * 255).collect()
        } else {
            Vec::new()
        };

        let all_non_negative = weights.iter().all(|&w| w >= 0);

        Some(Self {
            weights,
            weights_255,
            bounds,
            kernel_size,
            all_non_negative,
        })
    }
}

#[inline(always)]
fn hermite_spline(d: f32) -> f32 {
    let x = d.abs();
    if x < 1.0 {
        let dp = x * x;
        let tp = dp * x;
        // bc_spline(x, 0, 0) = (12*x^3 - 18*x^2 + 6) / 6
        (12.0 * tp - 18.0 * dp + 6.0) * (1.0 / 6.0)
    } else {
        0.0
    }
}

/// Read up to 25 MSB-first bits starting at `bit_start` into the top bits of a `u32`.
#[inline(always)]
fn load_msb_bits(row: &[u8], bit_start: usize) -> u32 {
    let byte_idx = bit_start >> 3;
    let bit_off = bit_start & 7;
    let b0 = u32::from(*row.get(byte_idx).unwrap_or(&0));
    let b1 = u32::from(*row.get(byte_idx + 1).unwrap_or(&0));
    let b2 = u32::from(*row.get(byte_idx + 2).unwrap_or(&0));
    let b3 = u32::from(*row.get(byte_idx + 3).unwrap_or(&0));
    let word = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3;
    word << bit_off
}

/// Zero-multiply horizontal Hermite pass directly from a 1-bit packed row.
///
/// Solid 0-bit and 1-bit neighborhoods (70–85% of a scanned text page) exit in
/// two instructions without touching filter weights.
#[inline]
fn convolve_horiz_packed_row(packed_row: &[u8], dst: &mut [u8], h: &HermiteWeights) {
    let ks = h.kernel_size;
    let w255 = &h.weights_255;

    if ks <= 24 {
        for (x, (out, bound)) in dst.iter_mut().zip(h.bounds.iter()).enumerate() {
            let size = bound.size;
            let mask = !0u32 << (32 - size);
            let mut bits = load_msb_bits(packed_row, bound.start) & mask;
            if bits == 0 {
                *out = 0;
                continue;
            }
            if bits == mask {
                *out = 255;
                continue;
            }
            let w_slice = &w255[x * ks..x * ks + size];
            let mut acc = ROUNDING_CONST;
            while bits != 0 {
                let j = bits.leading_zeros() as usize;
                acc = acc.wrapping_add(w_slice[j]);
                bits ^= 0x8000_0000u32 >> j;
            }
            *out = (acc >> PRECISION).clamp(0, 255) as u8;
        }
    } else {
        // Wide kernel (e.g., thumbnail downscale): process in 24-bit chunks.
        for (x, (out, bound)) in dst.iter_mut().zip(h.bounds.iter()).enumerate() {
            let size = bound.size;
            let w_slice = &w255[x * ks..x * ks + size];
            let mut acc = ROUNDING_CONST;
            let mut offset = 0usize;
            while offset < size {
                let chunk = (size - offset).min(24);
                let mask = !0u32 << (32 - chunk);
                let mut bits = load_msb_bits(packed_row, bound.start + offset) & mask;
                while bits != 0 {
                    let j = bits.leading_zeros() as usize;
                    acc = acc.wrapping_add(w_slice[offset + j]);
                    bits ^= 0x8000_0000u32 >> j;
                }
                offset = offset.wrapping_add(chunk);
            }
            *out = (acc >> PRECISION).clamp(0, 255) as u8;
        }
    }
}

/// Horizontal Hermite pass on a sub-range `x0..x1` of an 8-bit planar `u8` row.
#[inline]
fn convolve_horiz_u8_row_range(
    src: &[u8],
    dst: &mut [u8],
    h: &HermiteWeights,
    x0: usize,
    x1: usize,
) {
    let ks = h.kernel_size;
    let weights = &h.weights[x0 * ks..x1 * ks];
    for ((out, bound), w_row) in dst
        .iter_mut()
        .zip(&h.bounds[x0..x1])
        .zip(weights.chunks_exact(ks))
    {
        let size = bound.size;
        let s_slice = &src[bound.start..bound.start + size];
        let w_slice = &w_row[..size];
        let mut acc = ROUNDING_CONST;
        let s_chunks = s_slice.chunks_exact(4);
        let w_chunks = w_slice.chunks_exact(4);
        for (sc, wc) in s_chunks.clone().zip(w_chunks.clone()) {
            acc = acc
                .wrapping_add(i32::from(sc[0]).wrapping_mul(i32::from(wc[0])))
                .wrapping_add(i32::from(sc[1]).wrapping_mul(i32::from(wc[1])))
                .wrapping_add(i32::from(sc[2]).wrapping_mul(i32::from(wc[2])))
                .wrapping_add(i32::from(sc[3]).wrapping_mul(i32::from(wc[3])));
        }
        for (&s, &w) in s_chunks.remainder().iter().zip(w_chunks.remainder()) {
            acc = acc.wrapping_add(i32::from(s).wrapping_mul(i32::from(w)));
        }
        *out = (acc >> PRECISION).clamp(0, 255) as u8;
    }
}

#[inline(always)]
fn vert_simd_row<S: Simd>(
    simd: S,
    src: &[u8],
    src_stride: usize,
    byte_lo: usize,
    start_row: usize,
    w_slice: &[i16],
    dst: &mut [u8],
) {
    let simd_len = dst.len();
    let rnd = u32x4::splat(simd, ROUNDING_CONST as u32);
    let max_u8 = u32x4::splat(simd, 255);

    if w_slice.len() <= 16 {
        let mut tap_offs = [0usize; 16];
        let mut tap_w_raw = [0i16; 16];
        let mut n = 0usize;
        for (j, &w) in w_slice.iter().enumerate() {
            if w != 0 {
                tap_offs[n] = (start_row + j) * src_stride + byte_lo;
                tap_w_raw[n] = w;
                n += 1;
            }
        }
        match n {
            0 => {
                dst.fill(0);
                return;
            }
            1 if tap_w_raw[0] == i16::MAX => {
                let off = tap_offs[0];
                dst.copy_from_slice(&src[off..off + simd_len]);
                return;
            }
            2 => {
                let r0 = src[tap_offs[0]..tap_offs[0] + simd_len].as_chunks::<16>().0;
                let r1 = src[tap_offs[1]..tap_offs[1] + simd_len].as_chunks::<16>().0;
                let w0 = u32x4::splat(simd, tap_w_raw[0] as u32);
                let w1 = u32x4::splat(simd, tap_w_raw[1] as u32);
                for ((c0, c1), dst_chunk) in r0
                    .iter()
                    .zip(r1)
                    .zip(dst.as_chunks_mut::<16>().0.iter_mut())
                {
                    let (lo0, hi0) = simd.widen_u8x16(u8x16::from_slice(simd, c0));
                    let (v00, v01) = simd.widen_u16x8(lo0);
                    let (v02, v03) = simd.widen_u16x8(hi0);
                    let (lo1, hi1) = simd.widen_u8x16(u8x16::from_slice(simd, c1));
                    let (v10, v11) = simd.widen_u16x8(lo1);
                    let (v12, v13) = simd.widen_u16x8(hi1);
                    let a0 = rnd + v00 * w0 + v10 * w1;
                    let a1 = rnd + v01 * w0 + v11 * w1;
                    let a2 = rnd + v02 * w0 + v12 * w1;
                    let a3 = rnd + v03 * w0 + v13 * w1;
                    let q0 = (a0 >> (PRECISION as u32)).min(max_u8);
                    let q1 = (a1 >> (PRECISION as u32)).min(max_u8);
                    let q2 = (a2 >> (PRECISION as u32)).min(max_u8);
                    let q3 = (a3 >> (PRECISION as u32)).min(max_u8);
                    let lo16 = simd.narrow_u32x4(q0, q1);
                    let hi16 = simd.narrow_u32x4(q2, q3);
                    simd.narrow_u16x8(lo16, hi16).store_slice(dst_chunk);
                }
                return;
            }
            3 => {
                let r0 = src[tap_offs[0]..tap_offs[0] + simd_len].as_chunks::<16>().0;
                let r1 = src[tap_offs[1]..tap_offs[1] + simd_len].as_chunks::<16>().0;
                let r2 = src[tap_offs[2]..tap_offs[2] + simd_len].as_chunks::<16>().0;
                let w0 = u32x4::splat(simd, tap_w_raw[0] as u32);
                let w1 = u32x4::splat(simd, tap_w_raw[1] as u32);
                let w2 = u32x4::splat(simd, tap_w_raw[2] as u32);
                for (((c0, c1), c2), dst_chunk) in r0
                    .iter()
                    .zip(r1)
                    .zip(r2)
                    .zip(dst.as_chunks_mut::<16>().0.iter_mut())
                {
                    let (lo0, hi0) = simd.widen_u8x16(u8x16::from_slice(simd, c0));
                    let (v00, v01) = simd.widen_u16x8(lo0);
                    let (v02, v03) = simd.widen_u16x8(hi0);
                    let (lo1, hi1) = simd.widen_u8x16(u8x16::from_slice(simd, c1));
                    let (v10, v11) = simd.widen_u16x8(lo1);
                    let (v12, v13) = simd.widen_u16x8(hi1);
                    let (lo2, hi2) = simd.widen_u8x16(u8x16::from_slice(simd, c2));
                    let (v20, v21) = simd.widen_u16x8(lo2);
                    let (v22, v23) = simd.widen_u16x8(hi2);
                    let a0 = rnd + v00 * w0 + v10 * w1 + v20 * w2;
                    let a1 = rnd + v01 * w0 + v11 * w1 + v21 * w2;
                    let a2 = rnd + v02 * w0 + v12 * w1 + v22 * w2;
                    let a3 = rnd + v03 * w0 + v13 * w1 + v23 * w2;
                    let q0 = (a0 >> (PRECISION as u32)).min(max_u8);
                    let q1 = (a1 >> (PRECISION as u32)).min(max_u8);
                    let q2 = (a2 >> (PRECISION as u32)).min(max_u8);
                    let q3 = (a3 >> (PRECISION as u32)).min(max_u8);
                    let lo16 = simd.narrow_u32x4(q0, q1);
                    let hi16 = simd.narrow_u32x4(q2, q3);
                    simd.narrow_u16x8(lo16, hi16).store_slice(dst_chunk);
                }
                return;
            }
            4 => {
                let r0 = src[tap_offs[0]..tap_offs[0] + simd_len].as_chunks::<16>().0;
                let r1 = src[tap_offs[1]..tap_offs[1] + simd_len].as_chunks::<16>().0;
                let r2 = src[tap_offs[2]..tap_offs[2] + simd_len].as_chunks::<16>().0;
                let r3 = src[tap_offs[3]..tap_offs[3] + simd_len].as_chunks::<16>().0;
                let w0 = u32x4::splat(simd, tap_w_raw[0] as u32);
                let w1 = u32x4::splat(simd, tap_w_raw[1] as u32);
                let w2 = u32x4::splat(simd, tap_w_raw[2] as u32);
                let w3 = u32x4::splat(simd, tap_w_raw[3] as u32);
                for ((((c0, c1), c2), c3), dst_chunk) in r0
                    .iter()
                    .zip(r1)
                    .zip(r2)
                    .zip(r3)
                    .zip(dst.as_chunks_mut::<16>().0.iter_mut())
                {
                    let (lo0, hi0) = simd.widen_u8x16(u8x16::from_slice(simd, c0));
                    let (v00, v01) = simd.widen_u16x8(lo0);
                    let (v02, v03) = simd.widen_u16x8(hi0);
                    let (lo1, hi1) = simd.widen_u8x16(u8x16::from_slice(simd, c1));
                    let (v10, v11) = simd.widen_u16x8(lo1);
                    let (v12, v13) = simd.widen_u16x8(hi1);
                    let (lo2, hi2) = simd.widen_u8x16(u8x16::from_slice(simd, c2));
                    let (v20, v21) = simd.widen_u16x8(lo2);
                    let (v22, v23) = simd.widen_u16x8(hi2);
                    let (lo3, hi3) = simd.widen_u8x16(u8x16::from_slice(simd, c3));
                    let (v30, v31) = simd.widen_u16x8(lo3);
                    let (v32, v33) = simd.widen_u16x8(hi3);
                    let a0 = rnd + v00 * w0 + v10 * w1 + v20 * w2 + v30 * w3;
                    let a1 = rnd + v01 * w0 + v11 * w1 + v21 * w2 + v31 * w3;
                    let a2 = rnd + v02 * w0 + v12 * w1 + v22 * w2 + v32 * w3;
                    let a3 = rnd + v03 * w0 + v13 * w1 + v23 * w2 + v33 * w3;
                    let q0 = (a0 >> (PRECISION as u32)).min(max_u8);
                    let q1 = (a1 >> (PRECISION as u32)).min(max_u8);
                    let q2 = (a2 >> (PRECISION as u32)).min(max_u8);
                    let q3 = (a3 >> (PRECISION as u32)).min(max_u8);
                    let lo16 = simd.narrow_u32x4(q0, q1);
                    let hi16 = simd.narrow_u32x4(q2, q3);
                    simd.narrow_u16x8(lo16, hi16).store_slice(dst_chunk);
                }
                return;
            }
            _ => {}
        }
        let mut tap_rows: [&[[u8; 16]]; 16] = [&[]; 16];
        let mut tap_ws: [u32x4<S>; 16] = [rnd; 16];
        for i in 0..n {
            let row_off = tap_offs[i];
            tap_rows[i] = src[row_off..row_off + simd_len].as_chunks::<16>().0;
            tap_ws[i] = u32x4::splat(simd, tap_w_raw[i] as u32);
        }
        let rows = &tap_rows[..n];
        let ws = &tap_ws[..n];
        for (chunk_idx, dst_chunk) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let mut a0 = rnd;
            let mut a1 = rnd;
            let mut a2 = rnd;
            let mut a3 = rnd;
            for (&row, &wv) in rows.iter().zip(ws) {
                let bytes = u8x16::from_slice(simd, &row[chunk_idx]);
                let (lo16, hi16) = simd.widen_u8x16(bytes);
                let (v0, v1) = simd.widen_u16x8(lo16);
                let (v2, v3) = simd.widen_u16x8(hi16);
                a0 += v0 * wv;
                a1 += v1 * wv;
                a2 += v2 * wv;
                a3 += v3 * wv;
            }
            let q0 = (a0 >> (PRECISION as u32)).min(max_u8);
            let q1 = (a1 >> (PRECISION as u32)).min(max_u8);
            let q2 = (a2 >> (PRECISION as u32)).min(max_u8);
            let q3 = (a3 >> (PRECISION as u32)).min(max_u8);
            let lo16 = simd.narrow_u32x4(q0, q1);
            let hi16 = simd.narrow_u32x4(q2, q3);
            simd.narrow_u16x8(lo16, hi16).store_slice(dst_chunk);
        }
        return;
    }

    for (chunk_idx, dst_chunk) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let col_off = byte_lo + chunk_idx * 16;
        let mut a0 = rnd;
        let mut a1 = rnd;
        let mut a2 = rnd;
        let mut a3 = rnd;
        for (j, &w) in w_slice.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let wv = u32x4::splat(simd, w as u32);
            let row_off = (start_row + j) * src_stride + col_off;
            let bytes = u8x16::from_slice(simd, &src[row_off..row_off + 16]);
            let (lo16, hi16) = simd.widen_u8x16(bytes);
            let (v0, v1) = simd.widen_u16x8(lo16);
            let (v2, v3) = simd.widen_u16x8(hi16);
            a0 += v0 * wv;
            a1 += v1 * wv;
            a2 += v2 * wv;
            a3 += v3 * wv;
        }
        let q0 = (a0 >> (PRECISION as u32)).min(max_u8);
        let q1 = (a1 >> (PRECISION as u32)).min(max_u8);
        let q2 = (a2 >> (PRECISION as u32)).min(max_u8);
        let q3 = (a3 >> (PRECISION as u32)).min(max_u8);
        let lo16 = simd.narrow_u32x4(q0, q1);
        let hi16 = simd.narrow_u32x4(q2, q3);
        simd.narrow_u16x8(lo16, hi16).store_slice(dst_chunk);
    }
}

/// Safe portable SIMD vertical Hermite pass over a contiguous byte span
/// `byte_lo..byte_hi` of `src` (shared by both `Luma8` and interleaved `Rgb8`).
///
/// Accumulates all vertical taps in SIMD registers (`4 x u32x4` = 16 bytes)
/// with zero heap allocation and bit-exact `i32` / `u32` fixed-point rounding.
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_vert_span_simd(
    level: Level,
    src: &[u8],
    src_stride: usize,
    byte_lo: usize,
    byte_span: usize,
    vw: &HermiteWeights,
    dy: usize,
    dst: &mut [u8],
) {
    let vb = vw.bounds[dy];
    let w_slice = &vw.weights[dy * vw.kernel_size..dy * vw.kernel_size + vb.size];
    if !vw.all_non_negative || byte_span < 16 {
        compute_vert_span_scalar(src, src_stride, byte_lo, byte_span, vb.start, w_slice, dst);
        return;
    }

    let simd_len = byte_span & !15;
    fearless_simd::dispatch!(
        level,
        simd => vert_simd_row(simd, src, src_stride, byte_lo, vb.start, w_slice, &mut dst[..simd_len])
    );
    if simd_len < byte_span {
        compute_vert_span_scalar(
            src,
            src_stride,
            byte_lo + simd_len,
            byte_span - simd_len,
            vb.start,
            w_slice,
            &mut dst[simd_len..byte_span],
        );
    }
}

/// Batched 4-row vertical SIMD pass: dispatches once for four output rows.
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_vert_4rows_simd(
    level: Level,
    src: &[u8],
    src_stride: usize,
    byte_lo: usize,
    byte_span: usize,
    vw: &HermiteWeights,
    dy0: usize,
    v0: &mut [u8],
    v1: &mut [u8],
    v2: &mut [u8],
    v3: &mut [u8],
) {
    if !vw.all_non_negative || byte_span < 16 {
        let rows = [v0, v1, v2, v3];
        for (r, dst) in rows.into_iter().enumerate() {
            let dy = dy0 + r;
            let vb = vw.bounds[dy];
            let w_slice = &vw.weights[dy * vw.kernel_size..dy * vw.kernel_size + vb.size];
            compute_vert_span_scalar(src, src_stride, byte_lo, byte_span, vb.start, w_slice, dst);
        }
        return;
    }

    let simd_len = byte_span & !15;
    let ks = vw.kernel_size;
    let b0 = vw.bounds[dy0];
    let b1 = vw.bounds[dy0 + 1];
    let b2 = vw.bounds[dy0 + 2];
    let b3 = vw.bounds[dy0 + 3];
    let w0 = &vw.weights[dy0 * ks..dy0 * ks + b0.size];
    let w1 = &vw.weights[(dy0 + 1) * ks..(dy0 + 1) * ks + b1.size];
    let w2 = &vw.weights[(dy0 + 2) * ks..(dy0 + 2) * ks + b2.size];
    let w3 = &vw.weights[(dy0 + 3) * ks..(dy0 + 3) * ks + b3.size];

    fearless_simd::dispatch!(
        level,
        simd => {
            vert_simd_row(simd, src, src_stride, byte_lo, b0.start, w0, &mut v0[..simd_len]);
            vert_simd_row(simd, src, src_stride, byte_lo, b1.start, w1, &mut v1[..simd_len]);
            vert_simd_row(simd, src, src_stride, byte_lo, b2.start, w2, &mut v2[..simd_len]);
            vert_simd_row(simd, src, src_stride, byte_lo, b3.start, w3, &mut v3[..simd_len]);
        }
    );

    if simd_len < byte_span {
        let tail_lo = byte_lo + simd_len;
        let tail_span = byte_span - simd_len;
        compute_vert_span_scalar(
            src,
            src_stride,
            tail_lo,
            tail_span,
            b0.start,
            w0,
            &mut v0[simd_len..byte_span],
        );
        compute_vert_span_scalar(
            src,
            src_stride,
            tail_lo,
            tail_span,
            b1.start,
            w1,
            &mut v1[simd_len..byte_span],
        );
        compute_vert_span_scalar(
            src,
            src_stride,
            tail_lo,
            tail_span,
            b2.start,
            w2,
            &mut v2[simd_len..byte_span],
        );
        compute_vert_span_scalar(
            src,
            src_stride,
            tail_lo,
            tail_span,
            b3.start,
            w3,
            &mut v3[simd_len..byte_span],
        );
    }
}

#[inline]
fn compute_vert_span_scalar(
    src: &[u8],
    src_stride: usize,
    byte_lo: usize,
    byte_span: usize,
    start_row: usize,
    w_slice: &[i16],
    dst: &mut [u8],
) {
    for (col, out) in dst[..byte_span].iter_mut().enumerate() {
        let mut acc = ROUNDING_CONST;
        let col_off = byte_lo + col;
        for (j, &w) in w_slice.iter().enumerate() {
            let p = src[(start_row + j) * src_stride + col_off];
            acc = acc.wrapping_add(i32::from(p).wrapping_mul(i32::from(w)));
        }
        *out = (acc >> PRECISION).clamp(0, 255) as u8;
    }
}

/// 4-row-simultaneous horizontal Hermite pass on `x0..x1`: amortizes
/// bound/weight loads 4x across four adjacent L1-resident vertical rows in
/// integer GPR accumulators with unrolled narrow-kernel fast paths (`ks <= 4`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn convolve_horiz_u8_4rows_range(
    src0: &[u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    dst0: &mut [u8],
    dst1: &mut [u8],
    dst2: &mut [u8],
    dst3: &mut [u8],
    h: &HermiteWeights,
    x0: usize,
    x1: usize,
    sx_lo: usize,
) {
    let ks = h.kernel_size;
    let weights = &h.weights[x0 * ks..x1 * ks];
    let bounds = &h.bounds[x0..x1];
    let row_len = src0.len().min(src1.len()).min(src2.len()).min(src3.len());

    let tail_start = match ks {
        2 => {
            let safe_end = bounds.partition_point(|b| (b.start - sx_lo) + 2 <= row_len);
            for (x, (bound, w_row)) in bounds[..safe_end]
                .iter()
                .zip(weights.chunks_exact(2))
                .enumerate()
            {
                let s = bound.start - sx_lo;
                let w0 = i32::from(w_row[0]);
                let w1 = i32::from(w_row[1]);
                let p0 = &src0[s..s + 2];
                let p1 = &src1[s..s + 2];
                let p2 = &src2[s..s + 2];
                let p3 = &src3[s..s + 2];
                let a0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1]).wrapping_mul(w1));
                let a1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1]).wrapping_mul(w1));
                let a2 = ROUNDING_CONST
                    .wrapping_add(i32::from(p2[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p2[1]).wrapping_mul(w1));
                let a3 = ROUNDING_CONST
                    .wrapping_add(i32::from(p3[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p3[1]).wrapping_mul(w1));
                dst0[x] = (a0 >> PRECISION).clamp(0, 255) as u8;
                dst1[x] = (a1 >> PRECISION).clamp(0, 255) as u8;
                dst2[x] = (a2 >> PRECISION).clamp(0, 255) as u8;
                dst3[x] = (a3 >> PRECISION).clamp(0, 255) as u8;
            }
            safe_end
        }
        3 => {
            let safe_end = bounds.partition_point(|b| (b.start - sx_lo) + 3 <= row_len);
            for (x, (bound, w_row)) in bounds[..safe_end]
                .iter()
                .zip(weights.chunks_exact(3))
                .enumerate()
            {
                let s = bound.start - sx_lo;
                let w0 = i32::from(w_row[0]);
                let w1 = i32::from(w_row[1]);
                let w2 = i32::from(w_row[2]);
                let p0 = &src0[s..s + 3];
                let p1 = &src1[s..s + 3];
                let p2 = &src2[s..s + 3];
                let p3 = &src3[s..s + 3];
                let a0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p0[2]).wrapping_mul(w2));
                let a1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p1[2]).wrapping_mul(w2));
                let a2 = ROUNDING_CONST
                    .wrapping_add(i32::from(p2[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p2[1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p2[2]).wrapping_mul(w2));
                let a3 = ROUNDING_CONST
                    .wrapping_add(i32::from(p3[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p3[1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p3[2]).wrapping_mul(w2));
                dst0[x] = (a0 >> PRECISION).clamp(0, 255) as u8;
                dst1[x] = (a1 >> PRECISION).clamp(0, 255) as u8;
                dst2[x] = (a2 >> PRECISION).clamp(0, 255) as u8;
                dst3[x] = (a3 >> PRECISION).clamp(0, 255) as u8;
            }
            safe_end
        }
        4 => {
            let safe_end = bounds.partition_point(|b| (b.start - sx_lo) + 4 <= row_len);
            for (x, (bound, w_row)) in bounds[..safe_end]
                .iter()
                .zip(weights.chunks_exact(4))
                .enumerate()
            {
                let s = bound.start - sx_lo;
                let w0 = i32::from(w_row[0]);
                let w1 = i32::from(w_row[1]);
                let w2 = i32::from(w_row[2]);
                let w3 = i32::from(w_row[3]);
                let p0 = &src0[s..s + 4];
                let p1 = &src1[s..s + 4];
                let p2 = &src2[s..s + 4];
                let p3 = &src3[s..s + 4];
                let a0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p0[2]).wrapping_mul(w2))
                    .wrapping_add(i32::from(p0[3]).wrapping_mul(w3));
                let a1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p1[2]).wrapping_mul(w2))
                    .wrapping_add(i32::from(p1[3]).wrapping_mul(w3));
                let a2 = ROUNDING_CONST
                    .wrapping_add(i32::from(p2[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p2[1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p2[2]).wrapping_mul(w2))
                    .wrapping_add(i32::from(p2[3]).wrapping_mul(w3));
                let a3 = ROUNDING_CONST
                    .wrapping_add(i32::from(p3[0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p3[1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p3[2]).wrapping_mul(w2))
                    .wrapping_add(i32::from(p3[3]).wrapping_mul(w3));
                dst0[x] = (a0 >> PRECISION).clamp(0, 255) as u8;
                dst1[x] = (a1 >> PRECISION).clamp(0, 255) as u8;
                dst2[x] = (a2 >> PRECISION).clamp(0, 255) as u8;
                dst3[x] = (a3 >> PRECISION).clamp(0, 255) as u8;
            }
            safe_end
        }
        _ => 0,
    };

    for (offset, (bound, w_row)) in bounds[tail_start..]
        .iter()
        .zip(weights[tail_start * ks..].chunks_exact(ks))
        .enumerate()
    {
        let x = tail_start + offset;
        let start = bound.start - sx_lo;
        let end = start + bound.size;
        let w_slice = &w_row[..bound.size];
        let mut a0 = ROUNDING_CONST;
        let mut a1 = ROUNDING_CONST;
        let mut a2 = ROUNDING_CONST;
        let mut a3 = ROUNDING_CONST;
        for (((&p0, &p1), (&p2, &p3)), &w) in src0[start..end]
            .iter()
            .zip(&src1[start..end])
            .zip(src2[start..end].iter().zip(&src3[start..end]))
            .zip(w_slice)
        {
            let wi = i32::from(w);
            a0 = a0.wrapping_add(i32::from(p0).wrapping_mul(wi));
            a1 = a1.wrapping_add(i32::from(p1).wrapping_mul(wi));
            a2 = a2.wrapping_add(i32::from(p2).wrapping_mul(wi));
            a3 = a3.wrapping_add(i32::from(p3).wrapping_mul(wi));
        }
        dst0[x] = (a0 >> PRECISION).clamp(0, 255) as u8;
        dst1[x] = (a1 >> PRECISION).clamp(0, 255) as u8;
        dst2[x] = (a2 >> PRECISION).clamp(0, 255) as u8;
        dst3[x] = (a3 >> PRECISION).clamp(0, 255) as u8;
    }
}

/// Resample a compact 1-bit packed bitmap (or a cropped destination rectangle
/// `crop = Some((x0, y0, x1, y1))`) into an 8-bit `Luma` output, vertical-first
/// then horizontal in L1 cache to match `pic-scale` 0.7.16 bit-for-bit.
///
/// Automatically chooses sparse-ones (`+w` on `1` bits) or sparse-zeros
/// (`base += w`, `-w` on `0` bits) per source row so both black-on-white and
/// white-on-black text scans only touch ~10–15% of pixels.
pub(crate) fn resample_packed_bilevel_hermite_region(
    weights_cache: &RefCell<HermiteWeightsCache>,
    packed: &PackedBilevel,
    dst_w: u32,
    dst_h: u32,
    crop: Option<(u32, u32, u32, u32)>,
) -> Option<Vec<u8>> {
    let src_w = packed.width as usize;
    let src_h = packed.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let (x0, y0, x1, y1) = match crop {
        Some((rx0, ry0, rx1, ry1)) => (rx0 as usize, ry0 as usize, rx1 as usize, ry1 as usize),
        None => (0, 0, dw, dh),
    };
    let out_w = x1 - x0;
    let out_h = y1 - y0;

    let h_weights = if src_w != dw {
        Some(
            weights_cache
                .borrow_mut()
                .get_or_build(src_w, dw, src_h == dh && crop.is_none())?,
        )
    } else {
        None
    };
    let v_weights = if src_h != dh {
        Some(weights_cache.borrow_mut().get_or_build(src_h, dh, true)?)
    } else {
        None
    };

    let mut out = vec![0u8; out_w * out_h];

    // Fast path: horizontal-only resize directly from packed bits.
    if v_weights.is_none() {
        let Some(ref hw) = h_weights else {
            for (oy, y) in (y0..y1).enumerate() {
                let dst_row = &mut out[oy * out_w..(oy + 1) * out_w];
                if let Some(solid) = packed.row_uniform(y) {
                    if solid != 0 {
                        dst_row.fill(solid);
                    }
                    continue;
                }
                let row = &packed.data[y * packed.stride..(y + 1) * packed.stride];
                for (ox, slot) in dst_row.iter_mut().enumerate() {
                    let sx = x0 + ox;
                    if ((row[sx >> 3] >> (7 - (sx & 7))) & 1) != 0 {
                        *slot = 255;
                    }
                }
            }
            return Some(out);
        };
        if crop.is_none() {
            for y in 0..dh {
                let dst_row = &mut out[y * dw..(y + 1) * dw];
                if let Some(solid) = packed.row_uniform(y) {
                    if solid != 0 {
                        dst_row.fill(solid);
                    }
                } else {
                    let packed_row = &packed.data[y * packed.stride..(y + 1) * packed.stride];
                    convolve_horiz_packed_row(packed_row, dst_row, hw);
                }
            }
            return Some(out);
        }
        let mut tmp_row = vec![0u8; src_w];
        for (oy, y) in (y0..y1).enumerate() {
            let dst_row = &mut out[oy * out_w..(oy + 1) * out_w];
            if let Some(solid) = packed.row_uniform(y) {
                if solid != 0 {
                    dst_row.fill(solid);
                }
                continue;
            }
            let row = &packed.data[y * packed.stride..(y + 1) * packed.stride];
            for (sx, slot) in tmp_row.iter_mut().enumerate() {
                *slot = if ((row[sx >> 3] >> (7 - (sx & 7))) & 1) != 0 {
                    255
                } else {
                    0
                };
            }
            convolve_horiz_u8_row_range(&tmp_row, dst_row, hw, x0, x1);
        }
        return Some(out);
    }

    let vw_plan = v_weights.as_ref().expect("checked above");
    // Only classify the source rows actually referenced by `y0..y1`.
    let sy_min = vw_plan.bounds[y0].start;
    let sy_max = (vw_plan.bounds[y1 - 1].start + vw_plan.bounds[y1 - 1].size).min(src_h);
    let mut row_kinds = vec![RowKind::AllZero; sy_max - sy_min];
    for (slot, sy) in row_kinds.iter_mut().zip(sy_min..sy_max) {
        *slot = packed.classify_row(sy);
    }

    // Determine the exact source X byte range needed for `x0..x1` so cropped
    // zoomed-in tiles skip untouched columns in the vertical pass too!
    let (sx_lo, sx_hi) = if let Some(ref hw) = h_weights {
        let first = hw.bounds[x0];
        let last = hw.bounds[x1 - 1];
        (first.start, (last.start + last.size).min(src_w))
    } else {
        (x0, x1)
    };
    let byte_lo = sx_lo / 8;
    let byte_hi = sx_hi.div_ceil(8).min(packed.stride);
    let active_x_start = byte_lo * 8;
    let active_x_end = (byte_hi * 8).min(src_w);
    let active_full_bytes = (active_x_end - active_x_start) / 8;
    let active_tail_start = active_x_start + active_full_bytes * 8;
    let active_words = active_full_bytes / 8;
    let active_word_bytes_end = byte_lo + active_words * 8;

    let mut acc = vec![0i32; src_w];

    let compute_vert_row = |dy: usize, acc: &mut [i32], dst_luma: &mut [u8]| -> Option<u8> {
        let vb = vw_plan.bounds[dy];
        let vw255 =
            &vw_plan.weights_255[dy * vw_plan.kernel_size..dy * vw_plan.kernel_size + vb.size];

        let first_kind = row_kinds[vb.start - sy_min];
        if matches!(first_kind, RowKind::AllZero | RowKind::AllOne) {
            let mut all_same = true;
            for j in 1..vb.size {
                if row_kinds[vb.start + j - sy_min] != first_kind {
                    all_same = false;
                    break;
                }
            }
            if all_same {
                return Some(if first_kind == RowKind::AllOne {
                    255
                } else {
                    0
                });
            }
        }

        // Fold AllOne AND SparseZeros rows into the accumulator base value so
        // white-on-black text pages (85–95% 1-bits) only touch the sparse 0-bits!
        let mut base = ROUNDING_CONST;
        for (j, &w) in vw255.iter().enumerate() {
            match row_kinds[vb.start + j - sy_min] {
                RowKind::AllOne | RowKind::SparseZeros => base = base.wrapping_add(w),
                RowKind::AllZero | RowKind::SparseOnes => {}
            }
        }
        acc[active_x_start..active_x_end].fill(base);

        for (j, &w) in vw255.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let sy = vb.start + j;
            let kind = row_kinds[sy - sy_min];
            let sparse_zeros = match kind {
                RowKind::AllZero | RowKind::AllOne => continue,
                RowKind::SparseOnes => false,
                RowKind::SparseZeros => true,
            };
            let delta = if sparse_zeros { w.wrapping_neg() } else { w };
            let invert_u64 = if sparse_zeros { u64::MAX } else { 0u64 };
            let invert_u8 = if sparse_zeros { 0xFFu8 } else { 0u8 };
            let packed_row = &packed.data[sy * packed.stride..(sy + 1) * packed.stride];

            for (word_bytes, acc64) in packed_row[byte_lo..active_word_bytes_end]
                .chunks_exact(8)
                .zip(acc[active_x_start..].chunks_exact_mut(64))
            {
                let mut word = u64::from_be_bytes([
                    word_bytes[0],
                    word_bytes[1],
                    word_bytes[2],
                    word_bytes[3],
                    word_bytes[4],
                    word_bytes[5],
                    word_bytes[6],
                    word_bytes[7],
                ]) ^ invert_u64;
                if word == 0 {
                    continue;
                }
                if word == u64::MAX {
                    for slot in acc64.iter_mut() {
                        *slot = slot.wrapping_add(delta);
                    }
                    continue;
                }
                while word != 0 {
                    let bit = word.leading_zeros() as usize;
                    acc64[bit] = acc64[bit].wrapping_add(delta);
                    word ^= 0x8000_0000_0000_0000u64 >> bit;
                }
            }
            let rem_x_start = active_x_start + active_words * 64;
            for (&raw_byte, acc8) in packed_row[active_word_bytes_end..byte_lo + active_full_bytes]
                .iter()
                .zip(acc[rem_x_start..].chunks_exact_mut(8))
            {
                let byte = raw_byte ^ invert_u8;
                if byte == 0xFF {
                    for slot in acc8.iter_mut() {
                        *slot = slot.wrapping_add(delta);
                    }
                } else if byte != 0x00 {
                    let mut b = byte;
                    while b != 0 {
                        let bit = b.leading_zeros() as usize;
                        acc8[bit] = acc8[bit].wrapping_add(delta);
                        b ^= 0x80u8 >> bit;
                    }
                }
            }
            if active_tail_start < active_x_end {
                let tail_byte = packed_row[byte_lo + active_full_bytes] ^ invert_u8;
                if tail_byte != 0 {
                    for (offset, slot) in
                        acc[active_tail_start..active_x_end].iter_mut().enumerate()
                    {
                        if ((tail_byte >> (7 - offset)) & 1) != 0 {
                            *slot = slot.wrapping_add(delta);
                        }
                    }
                }
            }
        }
        if h_weights.is_some() {
            for (dst, &v) in dst_luma[active_x_start..active_x_end]
                .iter_mut()
                .zip(&acc[active_x_start..active_x_end])
            {
                *dst = (v >> PRECISION).clamp(0, 255) as u8;
            }
        } else {
            for (dst, &v) in dst_luma.iter_mut().zip(&acc[x0..x1]) {
                *dst = (v >> PRECISION).clamp(0, 255) as u8;
            }
        }
        None
    };

    if let Some(ref hw) = h_weights {
        let mut vert_batch = vec![0u8; src_w * 4];
        let mut pending_oy = [0usize; 4];
        let mut pending_count = 0usize;

        for (oy, dy) in (y0..y1).enumerate() {
            let slot = &mut vert_batch[pending_count * src_w..(pending_count + 1) * src_w];
            if let Some(solid) = compute_vert_row(dy, &mut acc, slot) {
                if solid != 0 {
                    out[oy * out_w..(oy + 1) * out_w].fill(solid);
                }
                continue;
            }
            pending_oy[pending_count] = oy;
            pending_count += 1;
            if pending_count == 4 {
                let (v0, rest) = vert_batch.split_at(src_w);
                let (v1, rest) = rest.split_at(src_w);
                let (v2, v3) = rest.split_at(src_w);
                let (p0, p1, p2, p3) = (pending_oy[0], pending_oy[1], pending_oy[2], pending_oy[3]);
                let (s0, rest) = out.split_at_mut(p1 * out_w);
                let (s1, rest) = rest.split_at_mut((p2 - p1) * out_w);
                let (s2, s3) = rest.split_at_mut((p3 - p2) * out_w);
                convolve_horiz_u8_4rows_range(
                    v0,
                    v1,
                    v2,
                    v3,
                    &mut s0[p0 * out_w..(p0 + 1) * out_w],
                    &mut s1[..out_w],
                    &mut s2[..out_w],
                    &mut s3[..out_w],
                    hw,
                    x0,
                    x1,
                    0,
                );
                pending_count = 0;
            }
        }
        for (idx, &oy) in pending_oy.iter().take(pending_count).enumerate() {
            let v_row = &vert_batch[idx * src_w..(idx + 1) * src_w];
            convolve_horiz_u8_row_range(v_row, &mut out[oy * out_w..(oy + 1) * out_w], hw, x0, x1);
        }
    } else {
        for (oy, dy) in (y0..y1).enumerate() {
            let dst_row = &mut out[oy * out_w..(oy + 1) * out_w];
            if let Some(solid) = compute_vert_row(dy, &mut acc, dst_row) {
                if solid != 0 {
                    dst_row.fill(solid);
                }
            }
        }
    }

    Some(out)
}

/// Try to decode a single-filter JBIG2 `ImageMask` stencil stream directly into
/// a compact 1-bit packed bitmap, matching `hayro_syntax` + `hayro_interpret`
/// `decode_mask` polarity bit-for-bit.
pub(crate) fn try_decode_jbig2_stencil_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
) -> Option<PackedBilevel> {
    try_decode_jbig2_bilevel_packed(stream, width, height, interpolate, true)
}

/// Try to decode a single-filter 1-bit JBIG2 `DeviceGray` raster image (with no
/// `/Mask` or `/SMask`) directly into a compact 1-bit packed bitmap, matching
/// `hayro_syntax` + `hayro_interpret` `decode_image` polarity bit-for-bit.
pub(crate) fn try_decode_jbig2_raster_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
) -> Option<PackedBilevel> {
    let dict = stream.dict();
    if dict.contains_key(SMASK) || dict.contains_key(MASK) {
        return None;
    }
    if let Some(bpc) = dict
        .get::<u32>(BITS_PER_COMPONENT)
        .or_else(|| dict.get::<u32>(BPC))
    {
        if bpc != 1 {
            return None;
        }
    }
    if let Some(cs) = dict
        .get::<Object<'_>>(CS)
        .or_else(|| dict.get::<Object<'_>>(COLORSPACE))
    {
        match cs {
            Object::Name(name) if matches!(name.as_ref(), b"DeviceGray" | b"G") => {}
            _ => return None,
        }
    }
    try_decode_jbig2_bilevel_packed(stream, width, height, interpolate, false)
}

fn try_decode_jbig2_bilevel_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
    invert_mask: bool,
) -> Option<PackedBilevel> {
    if width == 0 || height == 0 {
        return None;
    }
    let filters = stream.filters();
    if filters.len() != 1 || filters[0] != Filter::Jbig2Decode {
        return None;
    }
    let dict = stream.dict();
    let invert_decode = match dict
        .get::<Array<'_>>(DECODE)
        .or_else(|| dict.get::<Array<'_>>(D))
    {
        None => false,
        Some(arr) => {
            let mut vals = arr.iter::<f32>();
            let d0 = vals.next()?;
            let d1 = vals.next()?;
            if vals.next().is_some() {
                return None;
            }
            if d0 == 0.0 && d1 == 1.0 {
                false
            } else if d0 == 1.0 && d1 == 0.0 {
                true
            } else {
                return None;
            }
        }
    };

    let params = dict
        .get::<Dict<'_>>(DECODE_PARMS)
        .or_else(|| dict.get::<Dict<'_>>(DP))
        .or_else(|| {
            dict.get::<Array<'_>>(DECODE_PARMS)
                .or_else(|| dict.get::<Array<'_>>(DP))
                .and_then(|a| a.iter::<Dict<'_>>().next())
        });

    let globals_bytes = params
        .as_ref()
        .and_then(|p| p.get::<Stream<'_>>(JBIG2_GLOBALS))
        .and_then(|g| g.decoded_data().ok());
    let settings = hayro_jbig2::DecodeSettings::default();
    let globals = globals_bytes
        .as_deref()
        .map(|g| hayro_jbig2::Globals::new(g, &settings))
        .transpose()
        .ok()?;

    let raw = stream.raw_data();
    let page = hayro_jbig2::Page::new_embedded(&raw, globals.as_ref(), &settings).ok()?;
    let bitmap = page.decode().ok()?;
    if bitmap.width() != width || bitmap.height() != height {
        return None;
    }

    let stride = (width as usize).div_ceil(8);
    let total_bytes = stride.checked_mul(height as usize)?;
    let mut data = Vec::with_capacity(total_bytes);
    // JBIG2 uses bit 1 = black, bit 0 = white; PackedBilevel uses 1 = 255, 0 = 0.
    // Raster default Decode [0 1] maps black->0, white->255 (invert = 0xFF).
    // Stencil default Decode [0 1] paints black->255, white->0 (keep = 0x00).
    let xor_mask: u8 = if invert_decode ^ invert_mask {
        0x00
    } else {
        0xFF
    };
    let padding_mask: u8 = !0u8 << ((8 - (width as usize % 8)) % 8);

    for row in bitmap.rows() {
        let mut rem = stride;
        for &word in row {
            let bytes = word.to_be_bytes();
            let take = rem.min(4);
            for &b in &bytes[..take] {
                data.push(b ^ xor_mask);
            }
            rem -= take;
            if rem == 0 {
                break;
            }
        }
        if let Some(last) = data.last_mut() {
            *last &= padding_mask;
        }
    }
    if data.len() != total_bytes {
        return None;
    }

    Some(PackedBilevel {
        data,
        width,
        height,
        stride,
        interpolate,
        scale_factors: (1.0, 1.0),
    })
}

fn flate_zlib_body(data: &[u8]) -> Option<&[u8]> {
    let [cmf, flg, body @ ..] = data else {
        return None;
    };
    let is_deflate = (cmf & 0x0f) == 0x08;
    let check_ok = ((u16::from(*cmf) << 8) | u16::from(*flg)).is_multiple_of(31);
    let no_dict = (flg & 0x20) == 0;
    (is_deflate && check_ok && no_dict).then_some(body)
}

fn has_no_flate_predictor(dict: &Dict<'_>) -> bool {
    let params = dict
        .get::<Dict<'_>>(DECODE_PARMS)
        .or_else(|| dict.get::<Dict<'_>>(DP))
        .or_else(|| {
            dict.get::<Array<'_>>(DECODE_PARMS)
                .or_else(|| dict.get::<Array<'_>>(DP))
                .and_then(|a| a.iter::<Dict<'_>>().next())
        });
    match params {
        None => true,
        Some(p) => p.get::<u32>(PREDICTOR).is_none_or(|pred| pred == 1),
    }
}

fn inflate_exact_flate(raw: &[u8], expected_len: usize) -> Option<Vec<u8>> {
    let mut input = flate_zlib_body(raw).unwrap_or(raw);
    let mut out = vec![0u8; expected_len];
    let mut inflater = Inflate::new(false, 15);
    let mut written = 0usize;
    loop {
        let before_in = inflater.total_in();
        let before_out = inflater.total_out();
        let res = inflater.decompress(input, &mut out[written..], InflateFlush::NoFlush);
        let consumed = (inflater.total_in() - before_in) as usize;
        let produced = (inflater.total_out() - before_out) as usize;
        written += produced;
        input = input.get(consumed..).unwrap_or_default();
        match res {
            Ok(Status::StreamEnd) => {
                if written < expected_len {
                    return None;
                }
                return Some(out);
            }
            Ok(Status::Ok | Status::BufError) => {
                if written == expected_len {
                    // Exact image payload already decoded (some encoders trail extra bytes).
                    return Some(out);
                }
                if consumed == 0 && produced == 0 {
                    return None;
                }
            }
            Err(_) => return None,
        }
    }
}

/// Try to decode a single-filter `FlateDecode` 1-bit `ImageMask` stencil stream
/// (without predictor) directly into a compact 1-bit `PackedBilevel` bitmap
/// using SIMD `zlib-rs` (8x smaller than `Luma8`).
pub(crate) fn try_decode_flate_stencil_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
) -> Option<PackedBilevel> {
    try_decode_flate_bilevel_packed(stream, width, height, interpolate, true)
}

/// Try to decode a single-filter `FlateDecode` 1-bit `DeviceGray` raster image
/// (without predictor, `/Mask`, or `/SMask`) directly into a compact 1-bit
/// `PackedBilevel` bitmap using SIMD `zlib-rs` (8x smaller than `Luma8`).
pub(crate) fn try_decode_flate_raster_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
) -> Option<PackedBilevel> {
    let dict = stream.dict();
    if dict.contains_key(SMASK) || dict.contains_key(MASK) {
        return None;
    }
    let bpc = dict
        .get::<u32>(BITS_PER_COMPONENT)
        .or_else(|| dict.get::<u32>(BPC))?;
    if bpc != 1 {
        return None;
    }
    let cs = dict
        .get::<Object<'_>>(CS)
        .or_else(|| dict.get::<Object<'_>>(COLORSPACE))?;
    match cs {
        Object::Name(name) if matches!(name.as_ref(), b"DeviceGray" | b"G") => {}
        _ => return None,
    }
    try_decode_flate_bilevel_packed(stream, width, height, interpolate, false)
}

fn try_decode_flate_bilevel_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
    invert_mask: bool,
) -> Option<PackedBilevel> {
    if width == 0 || height == 0 {
        return None;
    }
    let filters = stream.filters();
    if filters.len() != 1 || filters[0] != Filter::FlateDecode {
        return None;
    }
    let dict = stream.dict();
    if !has_no_flate_predictor(dict) {
        return None;
    }
    let invert_decode = match dict
        .get::<Array<'_>>(DECODE)
        .or_else(|| dict.get::<Array<'_>>(D))
    {
        None => false,
        Some(arr) => {
            let mut vals = arr.iter::<f32>();
            let d0 = vals.next()?;
            let d1 = vals.next()?;
            if vals.next().is_some() {
                return None;
            }
            if d0 == 0.0 && d1 == 1.0 {
                false
            } else if d0 == 1.0 && d1 == 0.0 {
                true
            } else {
                return None;
            }
        }
    };

    let stride = (width as usize).div_ceil(8);
    let total_bytes = stride.checked_mul(height as usize)?;
    let raw = stream.raw_data();
    let mut data = inflate_exact_flate(&raw, total_bytes)?;

    let xor_mask: u8 = if invert_decode ^ invert_mask {
        0xFF
    } else {
        0x00
    };
    let tail_bits = width as usize % 8;
    let padding_mask: u8 = if tail_bits == 0 {
        0xFF
    } else {
        !0u8 << (8 - tail_bits)
    };
    if xor_mask != 0 {
        for b in &mut data {
            *b ^= xor_mask;
        }
    }
    if padding_mask != 0xFF {
        for row in data.chunks_exact_mut(stride) {
            row[stride - 1] &= padding_mask;
        }
    }

    Some(PackedBilevel {
        data,
        width,
        height,
        stride,
        interpolate,
        scale_factors: (1.0, 1.0),
    })
}

/// Try to decode a single-filter 8-bit `FlateDecode` `DeviceGray` or `DeviceRGB`
/// raster image (without predictor, `/Mask`, or `/SMask`) directly into an
/// exact-sized buffer using SIMD `zlib-rs` without doubling reallocations.
pub(crate) fn try_decode_flate_u8_raster(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
) -> Option<ImageData> {
    if width == 0 || height == 0 {
        return None;
    }
    let filters = stream.filters();
    if filters.len() != 1 || filters[0] != Filter::FlateDecode {
        return None;
    }
    let dict = stream.dict();
    if dict.contains_key(SMASK) || dict.contains_key(MASK) || !has_no_flate_predictor(dict) {
        return None;
    }
    let bpc = dict
        .get::<u32>(BITS_PER_COMPONENT)
        .or_else(|| dict.get::<u32>(BPC))?;
    if bpc != 8 {
        return None;
    }
    let cs = dict
        .get::<Object<'_>>(CS)
        .or_else(|| dict.get::<Object<'_>>(COLORSPACE))?;
    let channels = match cs {
        Object::Name(name) if matches!(name.as_ref(), b"DeviceGray" | b"G") => 1usize,
        Object::Name(name) if matches!(name.as_ref(), b"DeviceRGB" | b"RGB") => 3usize,
        _ => return None,
    };
    let invert_decode = match dict
        .get::<Array<'_>>(DECODE)
        .or_else(|| dict.get::<Array<'_>>(D))
    {
        None => false,
        Some(arr) => {
            let mut vals = arr.iter::<f32>();
            let mut first = None;
            for _ in 0..channels {
                let d0 = vals.next()?;
                let d1 = vals.next()?;
                let inv = if d0 == 0.0 && d1 == 1.0 {
                    false
                } else if d0 == 1.0 && d1 == 0.0 {
                    true
                } else {
                    return None;
                };
                if *first.get_or_insert(inv) != inv {
                    return None;
                }
            }
            if vals.next().is_some() {
                return None;
            }
            first.unwrap_or(false)
        }
    };

    let total_bytes = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(channels)?;
    let raw = stream.raw_data();
    let mut data = inflate_exact_flate(&raw, total_bytes)?;
    if invert_decode {
        for b in &mut data {
            *b = 255 - *b;
        }
    }
    if channels == 1 {
        Some(ImageData::Luma(LumaData {
            data,
            width,
            height,
            interpolate,
            scale_factors: (1.0, 1.0),
        }))
    } else {
        Some(ImageData::Rgb(RgbData {
            data,
            width,
            height,
            interpolate,
            scale_factors: (1.0, 1.0),
        }))
    }
}

/// Resample a cropped destination rectangle `(x0, y0, x1, y1)` of an 8-bit `Luma`
/// image using exact `pic-scale` 0.7.16 Hermite weights (vertical-first, then
/// horizontal), touching only the source columns and rows that contribute to the crop.
pub(crate) fn resample_luma_hermite_region(
    level: Level,
    weights_cache: &RefCell<HermiteWeightsCache>,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    crop: (u32, u32, u32, u32),
) -> Option<Vec<u8>> {
    let (sw, sh, dw, dh) = (
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
    );
    let (x0, y0, x1, y1) = (
        crop.0 as usize,
        crop.1 as usize,
        crop.2 as usize,
        crop.3 as usize,
    );
    if x0 >= x1 || y0 >= y1 || x1 > dw || y1 > dh || src.len() < sw.checked_mul(sh)? {
        return None;
    }
    let out_w = x1 - x0;
    let out_h = y1 - y0;

    let h_weights = if sw != dw {
        Some(weights_cache.borrow_mut().get_or_build(sw, dw, false)?)
    } else {
        None
    };
    let v_weights = if sh != dh {
        Some(weights_cache.borrow_mut().get_or_build(sh, dh, false)?)
    } else {
        None
    };

    let mut out = vec![0u8; out_w * out_h];

    let Some(ref vw) = v_weights else {
        let Some(ref hw) = h_weights else {
            for (oy, y) in (y0..y1).enumerate() {
                out[oy * out_w..(oy + 1) * out_w].copy_from_slice(&src[y * sw + x0..y * sw + x1]);
            }
            return Some(out);
        };
        let mut y_idx = y0;
        let mut oy = 0usize;
        while y_idx + 4 <= y1 {
            let (d0, rest) = out[oy * out_w..(oy + 4) * out_w].split_at_mut(out_w);
            let (d1, rest) = rest.split_at_mut(out_w);
            let (d2, d3) = rest.split_at_mut(out_w);
            convolve_horiz_u8_4rows_range(
                &src[y_idx * sw..(y_idx + 1) * sw],
                &src[(y_idx + 1) * sw..(y_idx + 2) * sw],
                &src[(y_idx + 2) * sw..(y_idx + 3) * sw],
                &src[(y_idx + 3) * sw..(y_idx + 4) * sw],
                d0,
                d1,
                d2,
                d3,
                hw,
                x0,
                x1,
                0,
            );
            y_idx += 4;
            oy += 4;
        }
        while y_idx < y1 {
            let src_row = &src[y_idx * sw..(y_idx + 1) * sw];
            convolve_horiz_u8_row_range(
                src_row,
                &mut out[oy * out_w..(oy + 1) * out_w],
                hw,
                x0,
                x1,
            );
            y_idx += 1;
            oy += 1;
        }
        return Some(out);
    };

    let (sx_lo, sx_hi) = if let Some(ref hw) = h_weights {
        let first = hw.bounds[x0];
        let last = hw.bounds[x1 - 1];
        (first.start, (last.start + last.size).min(sw))
    } else {
        (x0, x1)
    };
    let sx_span = sx_hi - sx_lo;

    if let Some(ref hw) = h_weights {
        let ks = hw.kernel_size;
        let h_slice = &hw.weights[x0 * ks..x1 * ks];
        let mut vert_batch = vec![0u8; sx_span * 4];
        let mut y_idx = y0;
        let mut oy = 0usize;
        while y_idx + 4 <= y1 {
            let (v0, rest) = vert_batch.split_at_mut(sx_span);
            let (v1, rest) = rest.split_at_mut(sx_span);
            let (v2, v3) = rest.split_at_mut(sx_span);
            compute_vert_4rows_simd(level, src, sw, sx_lo, sx_span, vw, y_idx, v0, v1, v2, v3);
            let (d0, rest) = out[oy * out_w..(oy + 4) * out_w].split_at_mut(out_w);
            let (d1, rest) = rest.split_at_mut(out_w);
            let (d2, d3) = rest.split_at_mut(out_w);
            convolve_horiz_u8_4rows_range(v0, v1, v2, v3, d0, d1, d2, d3, hw, x0, x1, sx_lo);
            y_idx += 4;
            oy += 4;
        }
        while y_idx < y1 {
            let v0 = &mut vert_batch[..sx_span];
            compute_vert_span_simd(level, src, sw, sx_lo, sx_span, vw, y_idx, v0);
            let dst_row = &mut out[oy * out_w..(oy + 1) * out_w];
            for ((dst, bound), w_row) in dst_row
                .iter_mut()
                .zip(&hw.bounds[x0..x1])
                .zip(h_slice.chunks_exact(ks))
            {
                let start = bound.start - sx_lo;
                let end = start + bound.size;
                let mut a = ROUNDING_CONST;
                for (&p, &w) in v0[start..end].iter().zip(&w_row[..bound.size]) {
                    a = a.wrapping_add(i32::from(p).wrapping_mul(i32::from(w)));
                }
                *dst = (a >> PRECISION).clamp(0, 255) as u8;
            }
            y_idx += 1;
            oy += 1;
        }
    } else {
        for (oy, dy) in (y0..y1).enumerate() {
            compute_vert_span_simd(
                level,
                src,
                sw,
                sx_lo,
                sx_span,
                vw,
                dy,
                &mut out[oy * out_w..(oy + 1) * out_w],
            );
        }
    }

    Some(out)
}

/// 2-row-simultaneous horizontal Hermite pass on `x0..x1` of interleaved `Rgb8`
/// rows with unrolled narrow-kernel fast paths (`ks <= 4`) that avoid GPR spills.
#[inline]
#[allow(clippy::too_many_arguments)]
fn convolve_horiz_rgb_2rows_range(
    src0: &[u8],
    src1: &[u8],
    dst0: &mut [u8],
    dst1: &mut [u8],
    h: &HermiteWeights,
    x0: usize,
    x1: usize,
    sx_lo: usize,
) {
    let ks = h.kernel_size;
    let weights = &h.weights[x0 * ks..x1 * ks];
    let bounds = &h.bounds[x0..x1];
    let d0 = dst0.as_chunks_mut::<3>().0;
    let d1 = dst1.as_chunks_mut::<3>().0;
    let s0 = src0.as_chunks::<3>().0;
    let s1 = src1.as_chunks::<3>().0;
    let row_len = s0.len().min(s1.len());

    let tail_start = match ks {
        2 => {
            let safe_end = bounds.partition_point(|b| (b.start - sx_lo) + 2 <= row_len);
            for (ox, (bound, w_row)) in bounds[..safe_end]
                .iter()
                .zip(weights.chunks_exact(2))
                .enumerate()
            {
                let s = bound.start - sx_lo;
                let w0 = i32::from(w_row[0]);
                let w1 = i32::from(w_row[1]);
                let p0 = &s0[s..s + 2];
                let p1 = &s1[s..s + 2];
                let r0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0][0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1][0]).wrapping_mul(w1));
                let g0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0][1]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1][1]).wrapping_mul(w1));
                let b0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0][2]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1][2]).wrapping_mul(w1));
                let r1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0][0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1][0]).wrapping_mul(w1));
                let g1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0][1]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1][1]).wrapping_mul(w1));
                let b1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0][2]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1][2]).wrapping_mul(w1));
                d0[ox] = [
                    (r0 >> PRECISION).clamp(0, 255) as u8,
                    (g0 >> PRECISION).clamp(0, 255) as u8,
                    (b0 >> PRECISION).clamp(0, 255) as u8,
                ];
                d1[ox] = [
                    (r1 >> PRECISION).clamp(0, 255) as u8,
                    (g1 >> PRECISION).clamp(0, 255) as u8,
                    (b1 >> PRECISION).clamp(0, 255) as u8,
                ];
            }
            safe_end
        }
        3 => {
            let safe_end = bounds.partition_point(|b| (b.start - sx_lo) + 3 <= row_len);
            for (ox, (bound, w_row)) in bounds[..safe_end]
                .iter()
                .zip(weights.chunks_exact(3))
                .enumerate()
            {
                let s = bound.start - sx_lo;
                let w0 = i32::from(w_row[0]);
                let w1 = i32::from(w_row[1]);
                let w2 = i32::from(w_row[2]);
                let p0 = &s0[s..s + 3];
                let p1 = &s1[s..s + 3];
                let r0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0][0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1][0]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p0[2][0]).wrapping_mul(w2));
                let g0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0][1]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1][1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p0[2][1]).wrapping_mul(w2));
                let b0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0][2]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1][2]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p0[2][2]).wrapping_mul(w2));
                let r1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0][0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1][0]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p1[2][0]).wrapping_mul(w2));
                let g1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0][1]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1][1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p1[2][1]).wrapping_mul(w2));
                let b1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0][2]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1][2]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p1[2][2]).wrapping_mul(w2));
                d0[ox] = [
                    (r0 >> PRECISION).clamp(0, 255) as u8,
                    (g0 >> PRECISION).clamp(0, 255) as u8,
                    (b0 >> PRECISION).clamp(0, 255) as u8,
                ];
                d1[ox] = [
                    (r1 >> PRECISION).clamp(0, 255) as u8,
                    (g1 >> PRECISION).clamp(0, 255) as u8,
                    (b1 >> PRECISION).clamp(0, 255) as u8,
                ];
            }
            safe_end
        }
        4 => {
            let safe_end = bounds.partition_point(|b| (b.start - sx_lo) + 4 <= row_len);
            for (ox, (bound, w_row)) in bounds[..safe_end]
                .iter()
                .zip(weights.chunks_exact(4))
                .enumerate()
            {
                let s = bound.start - sx_lo;
                let w0 = i32::from(w_row[0]);
                let w1 = i32::from(w_row[1]);
                let w2 = i32::from(w_row[2]);
                let w3 = i32::from(w_row[3]);
                let p0 = &s0[s..s + 4];
                let p1 = &s1[s..s + 4];
                let r0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0][0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1][0]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p0[2][0]).wrapping_mul(w2))
                    .wrapping_add(i32::from(p0[3][0]).wrapping_mul(w3));
                let g0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0][1]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1][1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p0[2][1]).wrapping_mul(w2))
                    .wrapping_add(i32::from(p0[3][1]).wrapping_mul(w3));
                let b0 = ROUNDING_CONST
                    .wrapping_add(i32::from(p0[0][2]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p0[1][2]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p0[2][2]).wrapping_mul(w2))
                    .wrapping_add(i32::from(p0[3][2]).wrapping_mul(w3));
                let r1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0][0]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1][0]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p1[2][0]).wrapping_mul(w2))
                    .wrapping_add(i32::from(p1[3][0]).wrapping_mul(w3));
                let g1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0][1]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1][1]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p1[2][1]).wrapping_mul(w2))
                    .wrapping_add(i32::from(p1[3][1]).wrapping_mul(w3));
                let b1 = ROUNDING_CONST
                    .wrapping_add(i32::from(p1[0][2]).wrapping_mul(w0))
                    .wrapping_add(i32::from(p1[1][2]).wrapping_mul(w1))
                    .wrapping_add(i32::from(p1[2][2]).wrapping_mul(w2))
                    .wrapping_add(i32::from(p1[3][2]).wrapping_mul(w3));
                d0[ox] = [
                    (r0 >> PRECISION).clamp(0, 255) as u8,
                    (g0 >> PRECISION).clamp(0, 255) as u8,
                    (b0 >> PRECISION).clamp(0, 255) as u8,
                ];
                d1[ox] = [
                    (r1 >> PRECISION).clamp(0, 255) as u8,
                    (g1 >> PRECISION).clamp(0, 255) as u8,
                    (b1 >> PRECISION).clamp(0, 255) as u8,
                ];
            }
            safe_end
        }
        _ => 0,
    };

    for (offset, (bound, w_row)) in bounds[tail_start..]
        .iter()
        .zip(weights[tail_start * ks..].chunks_exact(ks))
        .enumerate()
    {
        let ox = tail_start + offset;
        let start = bound.start - sx_lo;
        let end = start + bound.size;
        let mut r0 = ROUNDING_CONST;
        let mut g0 = ROUNDING_CONST;
        let mut b0 = ROUNDING_CONST;
        let mut r1 = ROUNDING_CONST;
        let mut g1 = ROUNDING_CONST;
        let mut b1 = ROUNDING_CONST;
        for ((p0, p1), &w) in s0[start..end]
            .iter()
            .zip(&s1[start..end])
            .zip(&w_row[..bound.size])
        {
            let wi = i32::from(w);
            r0 = r0.wrapping_add(i32::from(p0[0]).wrapping_mul(wi));
            g0 = g0.wrapping_add(i32::from(p0[1]).wrapping_mul(wi));
            b0 = b0.wrapping_add(i32::from(p0[2]).wrapping_mul(wi));
            r1 = r1.wrapping_add(i32::from(p1[0]).wrapping_mul(wi));
            g1 = g1.wrapping_add(i32::from(p1[1]).wrapping_mul(wi));
            b1 = b1.wrapping_add(i32::from(p1[2]).wrapping_mul(wi));
        }
        d0[ox] = [
            (r0 >> PRECISION).clamp(0, 255) as u8,
            (g0 >> PRECISION).clamp(0, 255) as u8,
            (b0 >> PRECISION).clamp(0, 255) as u8,
        ];
        d1[ox] = [
            (r1 >> PRECISION).clamp(0, 255) as u8,
            (g1 >> PRECISION).clamp(0, 255) as u8,
            (b1 >> PRECISION).clamp(0, 255) as u8,
        ];
    }
}

/// 4-row-simultaneous horizontal Hermite pass on `x0..x1` of interleaved `Rgb8`
/// rows whose pixel 0 corresponds to source column `sx_lo`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn convolve_horiz_rgb_4rows_range(
    src0: &[u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    dst0: &mut [u8],
    dst1: &mut [u8],
    dst2: &mut [u8],
    dst3: &mut [u8],
    h: &HermiteWeights,
    x0: usize,
    x1: usize,
    sx_lo: usize,
) {
    convolve_horiz_rgb_2rows_range(src0, src1, dst0, dst1, h, x0, x1, sx_lo);
    convolve_horiz_rgb_2rows_range(src2, src3, dst2, dst3, h, x0, x1, sx_lo);
}

/// Horizontal Hermite pass on a sub-range `x0..x1` of an interleaved `Rgb8` row
/// whose pixel 0 corresponds to source column `sx_lo`.
#[inline]
fn convolve_horiz_rgb_row_range(
    src_rgb: &[u8],
    dst_rgb: &mut [u8],
    h: &HermiteWeights,
    x0: usize,
    x1: usize,
    sx_lo: usize,
) {
    let ks = h.kernel_size;
    let weights = &h.weights[x0 * ks..x1 * ks];
    for ((dst_px, bound), w_row) in dst_rgb
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(&h.bounds[x0..x1])
        .zip(weights.chunks_exact(ks))
    {
        let start = (bound.start - sx_lo) * 3;
        let end = start + bound.size * 3;
        let mut r = ROUNDING_CONST;
        let mut g = ROUNDING_CONST;
        let mut b = ROUNDING_CONST;
        for (px, &w) in src_rgb[start..end]
            .as_chunks::<3>()
            .0
            .iter()
            .zip(&w_row[..bound.size])
        {
            let wi = i32::from(w);
            r = r.wrapping_add(i32::from(px[0]).wrapping_mul(wi));
            g = g.wrapping_add(i32::from(px[1]).wrapping_mul(wi));
            b = b.wrapping_add(i32::from(px[2]).wrapping_mul(wi));
        }
        dst_px[0] = (r >> PRECISION).clamp(0, 255) as u8;
        dst_px[1] = (g >> PRECISION).clamp(0, 255) as u8;
        dst_px[2] = (b >> PRECISION).clamp(0, 255) as u8;
    }
}

/// Resample a cropped destination rectangle `(x0, y0, x1, y1)` of an 8-bit `Rgb`
/// image using exact `pic-scale` 0.7.16 Hermite weights (vertical-first, then
/// horizontal), touching only the source columns and rows that contribute to the crop.
pub(crate) fn resample_rgb_hermite_region(
    level: Level,
    weights_cache: &RefCell<HermiteWeightsCache>,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    crop: (u32, u32, u32, u32),
) -> Option<Vec<u8>> {
    let (sw, sh, dw, dh) = (
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
    );
    let (x0, y0, x1, y1) = (
        crop.0 as usize,
        crop.1 as usize,
        crop.2 as usize,
        crop.3 as usize,
    );
    let src_stride = sw.checked_mul(3)?;
    if x0 >= x1 || y0 >= y1 || x1 > dw || y1 > dh || src.len() < src_stride.checked_mul(sh)? {
        return None;
    }
    let out_w = x1 - x0;
    let out_h = y1 - y0;
    let out_stride = out_w * 3;

    let h_weights = if sw != dw {
        Some(weights_cache.borrow_mut().get_or_build(sw, dw, false)?)
    } else {
        None
    };
    let v_weights = if sh != dh {
        Some(weights_cache.borrow_mut().get_or_build(sh, dh, false)?)
    } else {
        None
    };

    let mut out = vec![0u8; out_stride * out_h];

    let Some(ref vw) = v_weights else {
        let Some(ref hw) = h_weights else {
            for (oy, y) in (y0..y1).enumerate() {
                out[oy * out_stride..(oy + 1) * out_stride]
                    .copy_from_slice(&src[y * src_stride + x0 * 3..y * src_stride + x1 * 3]);
            }
            return Some(out);
        };
        let mut y_idx = y0;
        let mut oy = 0usize;
        while y_idx + 4 <= y1 {
            let (d0, rest) = out[oy * out_stride..(oy + 4) * out_stride].split_at_mut(out_stride);
            let (d1, rest) = rest.split_at_mut(out_stride);
            let (d2, d3) = rest.split_at_mut(out_stride);
            convolve_horiz_rgb_4rows_range(
                &src[y_idx * src_stride..(y_idx + 1) * src_stride],
                &src[(y_idx + 1) * src_stride..(y_idx + 2) * src_stride],
                &src[(y_idx + 2) * src_stride..(y_idx + 3) * src_stride],
                &src[(y_idx + 3) * src_stride..(y_idx + 4) * src_stride],
                d0,
                d1,
                d2,
                d3,
                hw,
                x0,
                x1,
                0,
            );
            y_idx += 4;
            oy += 4;
        }
        while y_idx < y1 {
            let src_row = &src[y_idx * src_stride..(y_idx + 1) * src_stride];
            convolve_horiz_rgb_row_range(
                src_row,
                &mut out[oy * out_stride..(oy + 1) * out_stride],
                hw,
                x0,
                x1,
                0,
            );
            y_idx += 1;
            oy += 1;
        }
        return Some(out);
    };

    let (sx_lo, sx_hi) = if let Some(ref hw) = h_weights {
        let first = hw.bounds[x0];
        let last = hw.bounds[x1 - 1];
        (first.start, (last.start + last.size).min(sw))
    } else {
        (x0, x1)
    };
    let byte_lo = sx_lo * 3;
    let byte_hi = sx_hi * 3;
    let byte_span = byte_hi - byte_lo;

    if let Some(ref hw) = h_weights {
        let mut vert_batch = vec![0u8; byte_span * 4];
        let mut y_idx = y0;
        let mut oy = 0usize;
        while y_idx + 4 <= y1 {
            let (v0, rest) = vert_batch.split_at_mut(byte_span);
            let (v1, rest) = rest.split_at_mut(byte_span);
            let (v2, v3) = rest.split_at_mut(byte_span);
            compute_vert_4rows_simd(
                level, src, src_stride, byte_lo, byte_span, vw, y_idx, v0, v1, v2, v3,
            );
            let (d0, rest) = out[oy * out_stride..(oy + 4) * out_stride].split_at_mut(out_stride);
            let (d1, rest) = rest.split_at_mut(out_stride);
            let (d2, d3) = rest.split_at_mut(out_stride);
            convolve_horiz_rgb_4rows_range(v0, v1, v2, v3, d0, d1, d2, d3, hw, x0, x1, sx_lo);
            y_idx += 4;
            oy += 4;
        }
        while y_idx < y1 {
            let v0 = &mut vert_batch[..byte_span];
            compute_vert_span_simd(level, src, src_stride, byte_lo, byte_span, vw, y_idx, v0);
            convolve_horiz_rgb_row_range(
                v0,
                &mut out[oy * out_stride..(oy + 1) * out_stride],
                hw,
                x0,
                x1,
                sx_lo,
            );
            y_idx += 1;
            oy += 1;
        }
    } else {
        for (oy, dy) in (y0..y1).enumerate() {
            compute_vert_span_simd(
                level,
                src,
                src_stride,
                byte_lo,
                byte_span,
                vw,
                dy,
                &mut out[oy * out_stride..(oy + 1) * out_stride],
            );
        }
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pic_scale::{ImageSize, ImageStore, ImageStoreMut, ResamplingFunction, Scaler};

    #[test]
    fn roi_luma_and_rgb_hermite_match_pic_scale_bit_for_bit() {
        let scaler = Scaler::new(ResamplingFunction::Hermite);
        let mut seed = 0x51a7_3c1du32;
        let mut next_u8 = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed & 0xFF) as u8
        };

        for (sw, sh, dw, dh, crop) in [
            (
                257u32,
                311u32,
                173u32,
                209u32,
                (13u32, 17u32, 91u32, 113u32),
            ),
            (180, 120, 180, 61, (0, 10, 180, 55)),
            (180, 120, 77, 120, (5, 0, 70, 120)),
            (64, 64, 64, 64, (4, 8, 60, 56)),
        ] {
            let luma: Vec<u8> = (0..(sw * sh) as usize).map(|_| next_u8()).collect();
            let mut expected_luma = vec![0u8; (dw * dh) as usize];
            let plan = scaler
                .plan_planar_resampling(
                    ImageSize::new(sw as usize, sh as usize),
                    ImageSize::new(dw as usize, dh as usize),
                )
                .unwrap();
            plan.resample(
                &ImageStore::<u8, 1>::from_slice(&luma, sw as usize, sh as usize).unwrap(),
                &mut ImageStoreMut::<u8, 1>::from_slice(
                    &mut expected_luma,
                    dw as usize,
                    dh as usize,
                )
                .unwrap(),
            )
            .unwrap();
            let level = Level::new();
            let cache = RefCell::new(HermiteWeightsCache::default());
            let got_luma =
                resample_luma_hermite_region(level, &cache, &luma, sw, sh, dw, dh, crop).unwrap();
            let (x0, y0, x1, y1) = (
                crop.0 as usize,
                crop.1 as usize,
                crop.2 as usize,
                crop.3 as usize,
            );
            let cw = x1 - x0;
            for (oy, y) in (y0..y1).enumerate() {
                assert_eq!(
                    &got_luma[oy * cw..(oy + 1) * cw],
                    &expected_luma[y * dw as usize + x0..y * dw as usize + x1],
                    "luma ROI mismatch ({sw}x{sh}->{dw}x{dh}) row {y}"
                );
            }

            let rgb: Vec<u8> = (0..(sw * sh * 3) as usize).map(|_| next_u8()).collect();
            let mut expected_rgb = vec![0u8; (dw * dh * 3) as usize];
            let plan = scaler
                .plan_rgb_resampling(
                    ImageSize::new(sw as usize, sh as usize),
                    ImageSize::new(dw as usize, dh as usize),
                )
                .unwrap();
            plan.resample(
                &ImageStore::<u8, 3>::from_slice(&rgb, sw as usize, sh as usize).unwrap(),
                &mut ImageStoreMut::<u8, 3>::from_slice(
                    &mut expected_rgb,
                    dw as usize,
                    dh as usize,
                )
                .unwrap(),
            )
            .unwrap();
            let got_rgb =
                resample_rgb_hermite_region(level, &cache, &rgb, sw, sh, dw, dh, crop).unwrap();
            for (oy, y) in (y0..y1).enumerate() {
                assert_eq!(
                    &got_rgb[oy * cw * 3..(oy + 1) * cw * 3],
                    &expected_rgb[(y * dw as usize + x0) * 3..(y * dw as usize + x1) * 3],
                    "rgb ROI mismatch ({sw}x{sh}->{dw}x{dh}) row {y}"
                );
            }
        }
    }
}
