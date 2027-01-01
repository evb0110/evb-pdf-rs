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

pub(super) mod bands;

use std::cell::RefCell;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[cfg(test)]
pub(crate) static FAST_CCITT_HITS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static FAST_CCITT_FALLBACKS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static FAST_JBIG2_HITS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static FAST_JBIG2_FALLBACKS: AtomicUsize = AtomicUsize::new(0);

use super::ccitt_fast::try_decode_group4_packed;
use super::jbig2_fast::try_decode_jbig2_generic_packed;
use crate::codec_cut;
use crate::codec_cut::FaxRows;
use fearless_simd::{u16x8, u32x4, u8x16, Bytes, Level, Simd, SimdBase};
use hayro_ccitt::{DecodeSettings, EncodingMode};
use hayro_interpret::hayro_syntax::object::dict::keys::{
    BITS_PER_COMPONENT, BLACK_IS_1, BPC, COLORSPACE, COLUMNS, CS, D, DECODE, DECODE_PARMS, DP,
    ENCODED_BYTE_ALIGN, END_OF_BLOCK, END_OF_LINE, JBIG2_GLOBALS, K, MASK, PREDICTOR, ROWS, SMASK,
};
use hayro_interpret::hayro_syntax::object::{Array, Dict, Object, Stream};
use hayro_interpret::hayro_syntax::Filter;
use hayro_interpret::{fill_rows, ImageData, LumaData, RgbData, Stop};
use zlib_rs::{Inflate, InflateFlush, Status};

const PRECISION: i32 = 15;
const ROUNDING_CONST: i32 = 1 << (PRECISION - 1);

/// A 1-bit packed bilevel plane (MSB first, `stride = width.div_ceil(8)` bytes/row).
///
/// Bit `1` maps to byte `255` and bit `0` maps to byte `0`.
#[derive(Clone)]
pub(crate) struct PackedBilevel {
    pub(crate) data: Vec<u8>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride: usize,
    pub(crate) interpolate: bool,
    pub(crate) scale_factors: (f32, f32),
}

/// Classification of a packed 1-bit row computed in one `u64` pass.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RowKind {
    AllZero,
    AllOne,
    Mixed,
}

/// 4 KiB L1-resident bit-to-`u16x8` mask table (MSB first: bit `7 - k` -> lane `k`).
const BYTE_TO_U16X8_MASK: [[u16; 8]; 256] = {
    let mut table = [[0u16; 8]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut k = 0usize;
        while k < 8 {
            table[b][k] = if ((b >> (7 - k)) & 1) != 0 {
                0xFFFF
            } else {
                0x0000
            };
            k += 1;
        }
        b += 1;
    }
    table
};

impl PackedBilevel {
    pub(crate) fn byte_len(&self) -> usize {
        self.data.capacity()
    }

    #[inline]
    fn classify_span(&self, y: usize, byte_lo: usize, byte_hi: usize) -> RowKind {
        let row =
            &self.data[y.wrapping_mul(self.stride)..y.wrapping_add(1).wrapping_mul(self.stride)];
        let w = self.width as usize;
        let full_bytes = w >> 3;
        let tail_bits = w & 7;
        let full_end = byte_hi.min(full_bytes);
        let mut or_acc = 0u64;
        let mut and_acc = u64::MAX;
        if byte_lo < full_end {
            let (chunks, rem) = row[byte_lo..full_end].as_chunks::<8>();
            for c in chunks {
                let word = u64::from_ne_bytes(*c);
                or_acc |= word;
                and_acc &= word;
            }
            let mut or_tail = 0u8;
            let mut and_tail = 0xFFu8;
            for &b in rem {
                or_tail |= b;
                and_tail &= b;
            }
            if or_tail != 0 {
                or_acc |= 1;
            }
            if and_tail != 0xFF {
                and_acc &= !1u64;
            }
        }
        let check_tail = tail_bits != 0 && byte_hi > full_bytes;
        let tail_mask = if tail_bits == 0 {
            0xFFu8
        } else {
            0xFFu8.wrapping_shl(8u32.wrapping_sub(tail_bits as u32))
        };
        let tail_ok_zero = !check_tail || (row[full_bytes] & tail_mask) == 0;
        let tail_ok_one = !check_tail || (row[full_bytes] & tail_mask) == tail_mask;
        if or_acc == 0 && tail_ok_zero {
            RowKind::AllZero
        } else if and_acc == u64::MAX && tail_ok_one {
            RowKind::AllOne
        } else {
            RowKind::Mixed
        }
    }

    #[inline]
    fn classify_row(&self, y: usize) -> RowKind {
        self.classify_span(y, 0, self.stride)
    }

    /// Returns `Some(0)` if the whole row is all-zero bits, `Some(255)` if all-one bits.
    #[inline]
    pub(crate) fn row_uniform(&self, y: usize) -> Option<u8> {
        match self.classify_row(y) {
            RowKind::AllZero => Some(0),
            RowKind::AllOne => Some(255),
            RowKind::Mixed => None,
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
    stop: &Stop,
) -> Option<PackedBilevel> {
    try_decode_ccitt_bilevel_packed(stream, width, height, interpolate, true, stop)
}

/// Try to decode a single-filter 1-bit CCITT `DeviceGray` raster image (with no
/// `/Mask` or `/SMask`) directly into a compact 1-bit packed bitmap, matching
/// `hayro_syntax` + `hayro_interpret` `decode_image` polarity bit-for-bit.
pub(crate) fn try_decode_ccitt_raster_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
    stop: &Stop,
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
    try_decode_ccitt_bilevel_packed(stream, width, height, interpolate, false, stop)
}

fn try_decode_ccitt_bilevel_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
    invert_mask: bool,
    stop: &Stop,
) -> Option<PackedBilevel> {
    if stop.wanted() || width == 0 || height == 0 {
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
        cancel: codec_cut::fax_cancel(stop),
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

    if settings.encoding == EncodingMode::Group4 {
        if let Some(output) = try_decode_group4_packed(
            &raw,
            columns,
            rows,
            settings.rows_are_byte_aligned,
            white_byte,
            stop,
        ) {
            #[cfg(test)]
            FAST_CCITT_HITS.fetch_add(1, Ordering::Relaxed);
            return Some(PackedBilevel {
                data: output,
                width,
                height,
                stride,
                interpolate,
                scale_factors: (1.0, 1.0),
            });
        }
        if stop.wanted() {
            return None;
        }
        #[cfg(test)]
        FAST_CCITT_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    } else {
        #[cfg(test)]
        FAST_CCITT_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    }

    struct BitPackDecoder {
        output: Vec<u8>,
        columns: u32,
        stride: usize,
        white: u8,
        last_byte_mask: u8,
        decoded_rows: u32,
    }

    impl BitPackDecoder {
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
    if stop.wanted() {
        return None;
    }
    let mut rows_of = FaxRows(&mut |changes| decoder.push_row(changes));
    let result = hayro_ccitt::decode(&raw, &mut rows_of, &settings);
    if stop.happened() || stop.wanted() || result.is_err() || decoder.decoded_rows != rows {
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

/// Image origin relative to the first assigned pixel edge, and true device length.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Axis {
    pub start: f64,
    pub length: f64,
}

impl Axis {
    // Adjacent strips must agree even if they compute a half-pixel edge a few ulps apart.
    pub(super) fn edge(x: f64) -> f64 {
        ((x * 1024.).round_ties_even() / 1024. + 0.5).floor()
    }

    pub(super) fn pixels(self) -> u32 {
        Self::edge(self.start + self.length) as u32
    }
}

impl From<u32> for Axis {
    fn from(n: u32) -> Self {
        Self {
            start: 0.,
            length: n.into(),
        }
    }
}

/// Fixed-point 1D Hermite filter weights matching `pic-scale` 0.7.16 bit-for-bit.
pub(crate) struct HermiteWeights {
    weights: Vec<i16>,
    /// Pre-multiplied by 255 (`i32::from(w) * 255`) for zero-multiply 1-bit horizontal passes.
    weights_255: Vec<i32>,
    bounds: Vec<TapBounds>,
    kernel_size: usize,
    all_non_negative: bool,
    /// True when every filter row preserves constant bytes and `bounds.start` is
    /// monotonically non-decreasing, enabling bit-exact uniform-span shortcuts.
    uniform_span_exact: bool,
}

const MAX_HERMITE_CACHE_ENTRIES: usize = 8;

/// Small bounded LRU cache of 1D Hermite filter tables shared across pan tiles
/// at the same zoom within one `SinglePageSlice`.
#[derive(Default)]
pub(crate) struct HermiteWeightsCache {
    entries: Vec<((usize, Axis, bool), Arc<HermiteWeights>)>,
}

impl HermiteWeightsCache {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn get_or_build(
        &mut self,
        in_size: usize,
        extent: Axis,
        with_255: bool,
    ) -> Option<Arc<HermiteWeights>> {
        let key = (in_size, extent, with_255);
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            let entry = self.entries.remove(pos);
            let value = entry.1.clone();
            self.entries.push(entry);
            return Some(value);
        }
        // A table built with `with_255 = true` also satisfies `with_255 = false`.
        if !with_255 {
            let alt = (in_size, extent, true);
            if let Some(pos) = self.entries.iter().position(|(k, _)| *k == alt) {
                let entry = self.entries.remove(pos);
                let value = entry.1.clone();
                self.entries.push(entry);
                return Some(value);
            }
        }
        let built = Arc::new(HermiteWeights::new(in_size, extent, with_255)?);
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
    pub(crate) fn new(in_size: usize, extent: Axis, with_255: bool) -> Option<Self> {
        let out_size = extent.pixels() as usize;
        let Axis {
            start: offset,
            length: extent,
        } = extent;
        if in_size == 0 || out_size == 0 {
            return None;
        }
        let precise_scale = in_size as f64 / extent;
        let filter_scale_cutoff = precise_scale.max(1.0);
        let radius = filter_scale_cutoff; // min_kernel_size = 1.0
        let support = 2.0 * (in_size as f64).max(extent);
        let filter_scale: f32 = filter_scale_cutoff.recip() as f32;
        let kernel_size = ((2.0 * radius).ceil() as usize).min(in_size).max(1);

        const MAX_EXACT_POSITION: i64 = 1 << 52;
        i64::try_from(out_size).ok()?.checked_mul(2).filter(|d| {
            i64::try_from(in_size)
                .is_ok_and(|n| d.checked_mul(n).is_some_and(|p| p <= MAX_EXACT_POSITION))
        })?;
        let denominator = 2. * extent;

        let mut f_weights = vec![0f32; kernel_size * out_size];
        let mut bounds = vec![TapBounds { start: 0, size: 0 }; out_size];
        let mut local_filters = vec![0f32; kernel_size];

        let replay_phase = offset == 0.
            && extent == out_size as f64
            && kernel_size >= 8
            && in_size <= (1 << 22)
            && in_size.is_multiple_of(out_size);
        let mut previous_phase: Option<(i64, usize)> = None;
        let mut repeated_phase: Option<std::ops::Range<usize>> = None;
        let mut filter_position = 0usize;

        for (i, bound) in bounds.iter_mut().enumerate() {
            let center_num = (2. * (i as f64 - offset) + 1.) * in_size as f64 - extent;
            let tap_num = |k: usize| k as f64 * denominator - center_num;
            let tap_dx = |k: usize| tap_num(k) / denominator;
            let in_support = |k: usize| tap_num(k).abs() < support;

            let center = center_num / denominator;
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
                let phase = (tap_num(start) as i64, size);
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
        let uniform_span_exact = all_non_negative
            && bounds.windows(2).all(|w| w[0].start <= w[1].start)
            && weights.chunks_exact(kernel_size).all(|row| {
                // One tap caps at 32767. For every byte v, (v * 32767 + 16384) >> 15 is still v.
                let sum = row.iter().map(|&w| i32::from(w)).sum::<i32>();
                matches!(sum, 32767 | 32768)
            });

        Some(Self {
            weights,
            weights_255,
            bounds,
            kernel_size,
            all_non_negative,
            uniform_span_exact,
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

/// Transpose 4 L1-resident horizontal rows `src0..src3` (`len == span`) into
/// `[span + pad][4]` byte-interleaved layout (`interleaved[x * 4 + r] = src_r[x]`),
/// zeroing the trailing `pad * 4` bytes so fixed-width SIMD multi-tap loads never
/// cross bounds or read uninitialized lanes.
#[inline(always)]
fn interleave_4rows_simd<S: Simd>(
    simd: S,
    src0: &[u8],
    src1: &[u8],
    src2: &[u8],
    src3: &[u8],
    span: usize,
    pad: usize,
    interleaved: &mut Vec<u8>,
) {
    let total = (span + pad) * 4;
    if interleaved.len() < total {
        interleaved.resize(total, 0);
    }
    let dst = &mut interleaved[..total];
    let simd_cols = span & !15;
    let c0 = src0[..simd_cols].as_chunks::<16>().0;
    let c1 = src1[..simd_cols].as_chunks::<16>().0;
    let c2 = src2[..simd_cols].as_chunks::<16>().0;
    let c3 = src3[..simd_cols].as_chunks::<16>().0;
    let dst_blocks = dst[..simd_cols * 4].as_chunks_mut::<64>().0;
    for ((((b0, b1), b2), b3), out64) in
        c0.iter().zip(c1).zip(c2).zip(c3).zip(dst_blocks.iter_mut())
    {
        let r0 = u8x16::from_slice(simd, b0);
        let r1 = u8x16::from_slice(simd, b1);
        let r2 = u8x16::from_slice(simd, b2);
        let r3 = u8x16::from_slice(simd, b3);
        let z01_lo = simd.zip_low_u8x16(r0, r1).bitcast::<u16x8<S>>();
        let z01_hi = simd.zip_high_u8x16(r0, r1).bitcast::<u16x8<S>>();
        let z23_lo = simd.zip_low_u8x16(r2, r3).bitcast::<u16x8<S>>();
        let z23_hi = simd.zip_high_u8x16(r2, r3).bitcast::<u16x8<S>>();
        simd.zip_low_u16x8(z01_lo, z23_lo)
            .to_bytes()
            .store_slice(&mut out64[0..16]);
        simd.zip_high_u16x8(z01_lo, z23_lo)
            .to_bytes()
            .store_slice(&mut out64[16..32]);
        simd.zip_low_u16x8(z01_hi, z23_hi)
            .to_bytes()
            .store_slice(&mut out64[32..48]);
        simd.zip_high_u16x8(z01_hi, z23_hi)
            .to_bytes()
            .store_slice(&mut out64[48..64]);
    }
    for col in simd_cols..span {
        let base = col * 4;
        dst[base] = src0[col];
        dst[base + 1] = src1[col];
        dst[base + 2] = src2[col];
        dst[base + 3] = src3[col];
    }
    dst[span * 4..].fill(0);
}

#[inline(always)]
fn store_4x4_transposed<S: Simd>(
    simd: S,
    q0: u32x4<S>,
    q1: u32x4<S>,
    q2: u32x4<S>,
    q3: u32x4<S>,
    dst0: &mut [u8],
    dst1: &mut [u8],
    dst2: &mut [u8],
    dst3: &mut [u8],
) {
    let p01 = simd.narrow_u32x4(q0, q1);
    let p23 = simd.narrow_u32x4(q2, q3);
    let packed = simd.narrow_u16x8(p01, p23);
    let u0 = simd.unzip_low_u8x16(packed, packed);
    let u1 = simd.unzip_high_u8x16(packed, packed);
    let mut tmp01 = [0u8; 16];
    let mut tmp23 = [0u8; 16];
    simd.unzip_low_u8x16(u0, u1).store_slice(&mut tmp01);
    simd.unzip_high_u8x16(u0, u1).store_slice(&mut tmp23);
    dst0.copy_from_slice(&tmp01[0..4]);
    dst1.copy_from_slice(&tmp01[8..12]);
    dst2.copy_from_slice(&tmp23[0..4]);
    dst3.copy_from_slice(&tmp23[8..12]);
}

#[inline(always)]
fn eval_horiz_4rows_ks<const KS: usize, S: Simd>(
    simd: S,
    interleaved: &[u8],
    s: usize,
    w_row: &[i16],
    rnd: u32x4<S>,
    max_u8: u32x4<S>,
) -> u32x4<S> {
    let base = s << 2;
    let acc = match KS {
        2 => {
            let v = u8x16::from_slice(simd, &interleaved[base..base.wrapping_add(16)]);
            let (t01, _) = simd.widen_u8x16(v);
            let (t0, t1) = simd.widen_u16x8(t01);
            rnd + t0 * u32x4::splat(simd, w_row[0] as u32)
                + t1 * u32x4::splat(simd, w_row[1] as u32)
        }
        3 => {
            let v = u8x16::from_slice(simd, &interleaved[base..base.wrapping_add(16)]);
            let (t01, t23) = simd.widen_u8x16(v);
            let (t0, t1) = simd.widen_u16x8(t01);
            let (t2, _) = simd.widen_u16x8(t23);
            rnd + t0 * u32x4::splat(simd, w_row[0] as u32)
                + t1 * u32x4::splat(simd, w_row[1] as u32)
                + t2 * u32x4::splat(simd, w_row[2] as u32)
        }
        4 => {
            let v = u8x16::from_slice(simd, &interleaved[base..base.wrapping_add(16)]);
            let (t01, t23) = simd.widen_u8x16(v);
            let (t0, t1) = simd.widen_u16x8(t01);
            let (t2, t3) = simd.widen_u16x8(t23);
            rnd + t0 * u32x4::splat(simd, w_row[0] as u32)
                + t1 * u32x4::splat(simd, w_row[1] as u32)
                + t2 * u32x4::splat(simd, w_row[2] as u32)
                + t3 * u32x4::splat(simd, w_row[3] as u32)
        }
        5 => {
            let v0 = u8x16::from_slice(simd, &interleaved[base..base.wrapping_add(16)]);
            let v1 = u8x16::from_slice(
                simd,
                &interleaved[base.wrapping_add(16)..base.wrapping_add(32)],
            );
            let (t01, t23) = simd.widen_u8x16(v0);
            let (t0, t1) = simd.widen_u16x8(t01);
            let (t2, t3) = simd.widen_u16x8(t23);
            let (t45, _) = simd.widen_u8x16(v1);
            let (t4, _) = simd.widen_u16x8(t45);
            rnd + t0 * u32x4::splat(simd, w_row[0] as u32)
                + t1 * u32x4::splat(simd, w_row[1] as u32)
                + t2 * u32x4::splat(simd, w_row[2] as u32)
                + t3 * u32x4::splat(simd, w_row[3] as u32)
                + t4 * u32x4::splat(simd, w_row[4] as u32)
        }
        _ => {
            // KS == 6
            let v0 = u8x16::from_slice(simd, &interleaved[base..base.wrapping_add(16)]);
            let v1 = u8x16::from_slice(
                simd,
                &interleaved[base.wrapping_add(16)..base.wrapping_add(32)],
            );
            let (t01, t23) = simd.widen_u8x16(v0);
            let (t0, t1) = simd.widen_u16x8(t01);
            let (t2, t3) = simd.widen_u16x8(t23);
            let (t45, _) = simd.widen_u8x16(v1);
            let (t4, t5) = simd.widen_u16x8(t45);
            rnd + t0 * u32x4::splat(simd, w_row[0] as u32)
                + t1 * u32x4::splat(simd, w_row[1] as u32)
                + t2 * u32x4::splat(simd, w_row[2] as u32)
                + t3 * u32x4::splat(simd, w_row[3] as u32)
                + t4 * u32x4::splat(simd, w_row[4] as u32)
                + t5 * u32x4::splat(simd, w_row[5] as u32)
        }
    };
    (acc >> (PRECISION as u32)).min(max_u8)
}

#[inline(always)]
fn eval_horiz_4rows_general<S: Simd>(
    simd: S,
    interleaved: &[u8],
    s: usize,
    w_row: &[i16],
    ks: usize,
    rnd: u32x4<S>,
    max_u8: u32x4<S>,
) -> u32x4<S> {
    let base = s << 2;
    let mut acc = rnd;
    let mut k = 0usize;
    while k.wrapping_add(4) <= ks {
        let off = base.wrapping_add(k << 2);
        let v = u8x16::from_slice(simd, &interleaved[off..off.wrapping_add(16)]);
        let (t01, t23) = simd.widen_u8x16(v);
        let (t0, t1) = simd.widen_u16x8(t01);
        let (t2, t3) = simd.widen_u16x8(t23);
        acc += t0 * u32x4::splat(simd, w_row[k] as u32)
            + t1 * u32x4::splat(simd, w_row[k.wrapping_add(1)] as u32)
            + t2 * u32x4::splat(simd, w_row[k.wrapping_add(2)] as u32)
            + t3 * u32x4::splat(simd, w_row[k.wrapping_add(3)] as u32);
        k = k.wrapping_add(4);
    }
    if k < ks {
        let off = base.wrapping_add(k << 2);
        let v = u8x16::from_slice(simd, &interleaved[off..off.wrapping_add(16)]);
        let (t01, t23) = simd.widen_u8x16(v);
        let (t0, t1) = simd.widen_u16x8(t01);
        acc += t0 * u32x4::splat(simd, w_row[k] as u32);
        if k.wrapping_add(1) < ks {
            acc += t1 * u32x4::splat(simd, w_row[k.wrapping_add(1)] as u32);
        }
        if k.wrapping_add(2) < ks {
            let (t2, _) = simd.widen_u16x8(t23);
            acc += t2 * u32x4::splat(simd, w_row[k.wrapping_add(2)] as u32);
        }
    }
    (acc >> (PRECISION as u32)).min(max_u8)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_horiz_4rows_ks<const KS: usize, S: Simd>(
    simd: S,
    src_i: &[u8],
    dst0: &mut [u8],
    dst1: &mut [u8],
    dst2: &mut [u8],
    dst3: &mut [u8],
    bounds: &[TapBounds],
    weights: &[i16],
    sx_lo: usize,
    uniform_span_exact: bool,
) {
    let out_w = bounds.len();
    let rnd = u32x4::splat(simd, ROUNDING_CONST as u32);
    let max_u8 = u32x4::splat(simd, 255);
    let src_quads = src_i.as_chunks::<4>().0;
    let quads = out_w >> 2;
    let mut w_off = 0usize;
    let w_step = KS << 2;

    for q in 0..quads {
        let x = q << 2;
        let s0 = bounds[x].start.wrapping_sub(sx_lo);
        let s3 = bounds[x.wrapping_add(3)].start.wrapping_sub(sx_lo);
        if uniform_span_exact {
            let s_end = s3.wrapping_add(KS);
            let span = s_end.wrapping_sub(s0);
            if span <= 16 {
                let first = u32::from_ne_bytes(src_quads[s0]);
                let last_idx = s_end.wrapping_sub(1);
                if first == u32::from_ne_bytes(src_quads[s0.wrapping_add(1)])
                    && first == u32::from_ne_bytes(src_quads[last_idx])
                {
                    let mut diff = 0u32;
                    for col in &src_quads[s0.wrapping_add(2)..last_idx] {
                        diff |= u32::from_ne_bytes(*col) ^ first;
                    }
                    if diff == 0 {
                        let [r0, r1, r2, r3] = first.to_ne_bytes();
                        let x4 = x.wrapping_add(4);
                        dst0[x..x4].fill(r0);
                        dst1[x..x4].fill(r1);
                        dst2[x..x4].fill(r2);
                        dst3[x..x4].fill(r3);
                        w_off = w_off.wrapping_add(w_step);
                        continue;
                    }
                }
            }
        }
        let s1 = bounds[x.wrapping_add(1)].start.wrapping_sub(sx_lo);
        let s2 = bounds[x.wrapping_add(2)].start.wrapping_sub(sx_lo);
        let q0 = eval_horiz_4rows_ks::<KS, S>(
            simd,
            src_i,
            s0,
            &weights[w_off..w_off.wrapping_add(KS)],
            rnd,
            max_u8,
        );
        let q1 = eval_horiz_4rows_ks::<KS, S>(
            simd,
            src_i,
            s1,
            &weights[w_off.wrapping_add(KS)..w_off.wrapping_add(KS.wrapping_mul(2))],
            rnd,
            max_u8,
        );
        let q2 = eval_horiz_4rows_ks::<KS, S>(
            simd,
            src_i,
            s2,
            &weights
                [w_off.wrapping_add(KS.wrapping_mul(2))..w_off.wrapping_add(KS.wrapping_mul(3))],
            rnd,
            max_u8,
        );
        let q3 = eval_horiz_4rows_ks::<KS, S>(
            simd,
            src_i,
            s3,
            &weights[w_off.wrapping_add(KS.wrapping_mul(3))..w_off.wrapping_add(w_step)],
            rnd,
            max_u8,
        );
        let x4 = x.wrapping_add(4);
        store_4x4_transposed(
            simd,
            q0,
            q1,
            q2,
            q3,
            &mut dst0[x..x4],
            &mut dst1[x..x4],
            &mut dst2[x..x4],
            &mut dst3[x..x4],
        );
        w_off = w_off.wrapping_add(w_step);
    }

    for x in (quads << 2)..out_w {
        let s = bounds[x].start.wrapping_sub(sx_lo);
        let q = eval_horiz_4rows_ks::<KS, S>(
            simd,
            src_i,
            s,
            &weights[w_off..w_off.wrapping_add(KS)],
            rnd,
            max_u8,
        );
        let lanes: [u32; 4] = q.into();
        dst0[x] = lanes[0] as u8;
        dst1[x] = lanes[1] as u8;
        dst2[x] = lanes[2] as u8;
        dst3[x] = lanes[3] as u8;
        w_off = w_off.wrapping_add(KS);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn convolve_horiz_u8_4rows_simd<S: Simd>(
    simd: S,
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
    interleaved: &mut Vec<u8>,
) {
    let ks = h.kernel_size;
    let out_w = x1 - x0;
    let row_len = src0.len().min(src1.len()).min(src2.len()).min(src3.len());
    let pad = ks.div_ceil(4) * 4 + 4;
    interleave_4rows_simd(simd, src0, src1, src2, src3, row_len, pad, interleaved);
    let src_i = &interleaved[..(row_len + pad) * 4];
    let bounds = &h.bounds[x0..x1];
    let weights = &h.weights[x0 * ks..x1 * ks];
    let uniform_span_exact = h.uniform_span_exact;

    match ks {
        2 => run_horiz_4rows_ks::<2, S>(
            simd,
            src_i,
            dst0,
            dst1,
            dst2,
            dst3,
            bounds,
            weights,
            sx_lo,
            uniform_span_exact,
        ),
        3 => run_horiz_4rows_ks::<3, S>(
            simd,
            src_i,
            dst0,
            dst1,
            dst2,
            dst3,
            bounds,
            weights,
            sx_lo,
            uniform_span_exact,
        ),
        4 => run_horiz_4rows_ks::<4, S>(
            simd,
            src_i,
            dst0,
            dst1,
            dst2,
            dst3,
            bounds,
            weights,
            sx_lo,
            uniform_span_exact,
        ),
        5 => run_horiz_4rows_ks::<5, S>(
            simd,
            src_i,
            dst0,
            dst1,
            dst2,
            dst3,
            bounds,
            weights,
            sx_lo,
            uniform_span_exact,
        ),
        6 => run_horiz_4rows_ks::<6, S>(
            simd,
            src_i,
            dst0,
            dst1,
            dst2,
            dst3,
            bounds,
            weights,
            sx_lo,
            uniform_span_exact,
        ),
        _ => {
            let rnd = u32x4::splat(simd, ROUNDING_CONST as u32);
            let max_u8 = u32x4::splat(simd, 255);
            let src_quads = src_i.as_chunks::<4>().0;
            let quads = out_w >> 2;
            let mut w_off = 0usize;
            let w_step = ks.wrapping_mul(4);
            for q in 0..quads {
                let x = q << 2;
                let s0 = bounds[x].start.wrapping_sub(sx_lo);
                let s3 = bounds[x.wrapping_add(3)].start.wrapping_sub(sx_lo);
                if uniform_span_exact {
                    let s_end = s3.wrapping_add(ks);
                    if s_end <= src_quads.len() && s0.wrapping_add(1) < s_end {
                        let first = u32::from_ne_bytes(src_quads[s0]);
                        let last_idx = s_end.wrapping_sub(1);
                        if first == u32::from_ne_bytes(src_quads[s0.wrapping_add(1)])
                            && first == u32::from_ne_bytes(src_quads[last_idx])
                        {
                            let mut diff = 0u32;
                            for col in &src_quads[s0.wrapping_add(2)..last_idx] {
                                diff |= u32::from_ne_bytes(*col) ^ first;
                            }
                            if diff == 0 {
                                let [r0, r1, r2, r3] = first.to_ne_bytes();
                                let x4 = x.wrapping_add(4);
                                dst0[x..x4].fill(r0);
                                dst1[x..x4].fill(r1);
                                dst2[x..x4].fill(r2);
                                dst3[x..x4].fill(r3);
                                w_off = w_off.wrapping_add(w_step);
                                continue;
                            }
                        }
                    }
                }
                let q0 = eval_horiz_4rows_general(
                    simd,
                    src_i,
                    s0,
                    &weights[w_off..w_off.wrapping_add(ks)],
                    ks,
                    rnd,
                    max_u8,
                );
                let q1 = eval_horiz_4rows_general(
                    simd,
                    src_i,
                    bounds[x.wrapping_add(1)].start.wrapping_sub(sx_lo),
                    &weights[w_off.wrapping_add(ks)..w_off.wrapping_add(ks.wrapping_mul(2))],
                    ks,
                    rnd,
                    max_u8,
                );
                let q2 = eval_horiz_4rows_general(
                    simd,
                    src_i,
                    bounds[x.wrapping_add(2)].start.wrapping_sub(sx_lo),
                    &weights[w_off.wrapping_add(ks.wrapping_mul(2))
                        ..w_off.wrapping_add(ks.wrapping_mul(3))],
                    ks,
                    rnd,
                    max_u8,
                );
                let q3 = eval_horiz_4rows_general(
                    simd,
                    src_i,
                    s3,
                    &weights[w_off.wrapping_add(ks.wrapping_mul(3))..w_off.wrapping_add(w_step)],
                    ks,
                    rnd,
                    max_u8,
                );
                let x4 = x.wrapping_add(4);
                store_4x4_transposed(
                    simd,
                    q0,
                    q1,
                    q2,
                    q3,
                    &mut dst0[x..x4],
                    &mut dst1[x..x4],
                    &mut dst2[x..x4],
                    &mut dst3[x..x4],
                );
                w_off = w_off.wrapping_add(w_step);
            }
            for x in (quads << 2)..out_w {
                let q = eval_horiz_4rows_general(
                    simd,
                    src_i,
                    bounds[x].start.wrapping_sub(sx_lo),
                    &weights[w_off..w_off.wrapping_add(ks)],
                    ks,
                    rnd,
                    max_u8,
                );
                let lanes: [u32; 4] = q.into();
                dst0[x] = lanes[0] as u8;
                dst1[x] = lanes[1] as u8;
                dst2[x] = lanes[2] as u8;
                dst3[x] = lanes[3] as u8;
                w_off = w_off.wrapping_add(ks);
            }
        }
    }
}

/// 4-row-simultaneous horizontal Hermite pass on `x0..x1`: transposes 4 L1-resident
/// rows into `[span][4]` and evaluates up to 4 taps per `u8x16` SIMD load.
#[inline]
#[allow(clippy::too_many_arguments)]
fn convolve_horiz_u8_4rows_range(
    level: Level,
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
    interleaved: &mut Vec<u8>,
) {
    if h.all_non_negative && h.kernel_size >= 2 {
        fearless_simd::dispatch!(
            level,
            simd => convolve_horiz_u8_4rows_simd(
                simd,
                src0,
                src1,
                src2,
                src3,
                dst0,
                dst1,
                dst2,
                dst3,
                h,
                x0,
                x1,
                sx_lo,
                interleaved,
            )
        );
        return;
    }

    let ks = h.kernel_size;
    let weights = &h.weights[x0 * ks..x1 * ks];
    let bounds = &h.bounds[x0..x1];
    for (x, (bound, w_row)) in bounds.iter().zip(weights.chunks_exact(ks)).enumerate() {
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

#[inline]
fn convolve_horiz_u8_row_range_offset(
    src: &[u8],
    dst: &mut [u8],
    h: &HermiteWeights,
    x0: usize,
    x1: usize,
    sx_lo: usize,
) {
    let ks = h.kernel_size;
    let weights = &h.weights[x0 * ks..x1 * ks];
    for ((out, bound), w_row) in dst
        .iter_mut()
        .zip(&h.bounds[x0..x1])
        .zip(weights.chunks_exact(ks))
    {
        let start = bound.start - sx_lo;
        let size = bound.size;
        let s_slice = &src[start..start + size];
        let w_slice = &w_row[..size];
        let mut acc = ROUNDING_CONST;
        for (&s, &w) in s_slice.iter().zip(w_slice) {
            acc = acc.wrapping_add(i32::from(s).wrapping_mul(i32::from(w)));
        }
        *out = (acc >> PRECISION).clamp(0, 255) as u8;
    }
}

/// Branchless SIMD vertical pass for 1-bit packed bilevel rows with non-negative
/// Hermite weights (`sum w_j == 32768`, so `sum(bit_j * w_j) <= 32768` fits in
/// `u16` and distributes identically across `* 255`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compute_bilevel_vert_row_simd<S: Simd>(
    simd: S,
    packed: &PackedBilevel,
    byte_lo: usize,
    active_bytes: usize,
    vb_start: usize,
    w_slice: &[i16],
    row_kinds: &[RowKind],
    sy_min: usize,
    dst: &mut [u8],
) -> Option<u8> {
    let mut base_w: u16 = 0;
    let mut active_rows: [&[u8]; 16] = [&[]; 16];
    let mut active_ws: [u16; 16] = [0; 16];
    let mut n = 0usize;
    let mut overflow_taps = false;

    for (j, &w) in w_slice.iter().enumerate() {
        if w == 0 {
            continue;
        }
        let sy = vb_start + j;
        match row_kinds[sy - sy_min] {
            RowKind::AllZero => continue,
            RowKind::AllOne => {
                base_w = base_w.wrapping_add(w as u16);
                continue;
            }
            RowKind::Mixed => {
                if n < 16 {
                    let row_start = sy * packed.stride + byte_lo;
                    active_rows[n] = &packed.data[row_start..row_start + active_bytes];
                    active_ws[n] = w as u16;
                    n += 1;
                } else {
                    overflow_taps = true;
                    break;
                }
            }
        }
    }

    if !overflow_taps && n == 0 {
        return Some(
            ((u32::from(base_w) * 255 + ROUNDING_CONST as u32) >> PRECISION).min(255) as u8,
        );
    }

    let base = u16x8::splat(simd, base_w);
    let c255 = u32x4::splat(simd, 255);
    let rnd = u32x4::splat(simd, ROUNDING_CONST as u32);
    let max_u8 = u32x4::splat(simd, 255);

    #[inline(always)]
    fn finalize_16<S: Simd>(
        simd: S,
        s0: u16x8<S>,
        s1: u16x8<S>,
        c255: u32x4<S>,
        rnd: u32x4<S>,
        max_u8: u32x4<S>,
        dst_chunk: &mut [u8; 16],
    ) {
        let (a0, a1) = simd.widen_u16x8(s0);
        let (a2, a3) = simd.widen_u16x8(s1);
        let q0 = ((a0 * c255 + rnd) >> (PRECISION as u32)).min(max_u8);
        let q1 = ((a1 * c255 + rnd) >> (PRECISION as u32)).min(max_u8);
        let q2 = ((a2 * c255 + rnd) >> (PRECISION as u32)).min(max_u8);
        let q3 = ((a3 * c255 + rnd) >> (PRECISION as u32)).min(max_u8);
        let lo16 = simd.narrow_u32x4(q0, q1);
        let hi16 = simd.narrow_u32x4(q2, q3);
        simd.narrow_u16x8(lo16, hi16).store_slice(dst_chunk);
    }

    #[inline(always)]
    fn finalize_8<S: Simd>(
        simd: S,
        s0: u16x8<S>,
        c255: u32x4<S>,
        rnd: u32x4<S>,
        max_u8: u32x4<S>,
        dst8: &mut [u8],
    ) {
        let (a0, a1) = simd.widen_u16x8(s0);
        let q0 = ((a0 * c255 + rnd) >> (PRECISION as u32)).min(max_u8);
        let q1 = ((a1 * c255 + rnd) >> (PRECISION as u32)).min(max_u8);
        let lo16 = simd.narrow_u32x4(q0, q1);
        let mut tmp = [0u8; 16];
        simd.narrow_u16x8(lo16, lo16).store_slice(&mut tmp);
        dst8[..8].copy_from_slice(&tmp[..8]);
    }

    let pairs = active_bytes / 2;
    let dst_pairs = dst[..pairs * 16].as_chunks_mut::<16>().0;

    if !overflow_taps {
        macro_rules! run_unrolled {
            ($($idx:tt),+) => {{
                let w_vecs = [$(u16x8::splat(simd, active_ws[$idx])),+];
                let rows = [$(active_rows[$idx]),+];
                for (pair_idx, dst_chunk) in dst_pairs.iter_mut().enumerate() {
                    let b = pair_idx << 1;
                    let b1 = b.wrapping_add(1);
                    let mut s0 = base;
                    let mut s1 = base;
                    $(
                        let wv = w_vecs[$idx];
                        let row = rows[$idx];
                        s0 += u16x8::from_slice(simd, &BYTE_TO_U16X8_MASK[usize::from(row[b])]) & wv;
                        s1 += u16x8::from_slice(simd, &BYTE_TO_U16X8_MASK[usize::from(row[b1])]) & wv;
                    )+
                    finalize_16(simd, s0, s1, c255, rnd, max_u8, dst_chunk);
                }
                if (active_bytes & 1) != 0 {
                    let b = active_bytes.wrapping_sub(1);
                    let mut s0 = base;
                    $(
                        let wv = w_vecs[$idx];
                        let row = rows[$idx];
                        s0 += u16x8::from_slice(simd, &BYTE_TO_U16X8_MASK[usize::from(row[b])]) & wv;
                    )+
                    finalize_8(simd, s0, c255, rnd, max_u8, &mut dst[pairs << 4..]);
                }
                return None;
            }};
        }

        match n {
            1 => run_unrolled!(0),
            2 => run_unrolled!(0, 1),
            3 => run_unrolled!(0, 1, 2),
            4 => run_unrolled!(0, 1, 2, 3),
            5 => run_unrolled!(0, 1, 2, 3, 4),
            6 => run_unrolled!(0, 1, 2, 3, 4, 5),
            _ => {
                let mut w_vecs = [base; 16];
                for i in 0..n {
                    w_vecs[i] = u16x8::splat(simd, active_ws[i]);
                }
                let rows = &active_rows[..n];
                let ws = &w_vecs[..n];
                for (pair_idx, dst_chunk) in dst_pairs.iter_mut().enumerate() {
                    let b = pair_idx * 2;
                    let mut s0 = base;
                    let mut s1 = base;
                    for (&row, &wv) in rows.iter().zip(ws) {
                        s0 +=
                            u16x8::from_slice(simd, &BYTE_TO_U16X8_MASK[usize::from(row[b])]) & wv;
                        s1 += u16x8::from_slice(simd, &BYTE_TO_U16X8_MASK[usize::from(row[b + 1])])
                            & wv;
                    }
                    finalize_16(simd, s0, s1, c255, rnd, max_u8, dst_chunk);
                }
                if (active_bytes & 1) != 0 {
                    let b = active_bytes - 1;
                    let mut s0 = base;
                    for (&row, &wv) in rows.iter().zip(ws) {
                        s0 +=
                            u16x8::from_slice(simd, &BYTE_TO_U16X8_MASK[usize::from(row[b])]) & wv;
                    }
                    finalize_8(simd, s0, c255, rnd, max_u8, &mut dst[pairs * 16..]);
                }
                return None;
            }
        }
    }

    // Wide vertical kernel (> 16 mixed rows, e.g. tiny thumbnails).
    for (pair_idx, dst_chunk) in dst_pairs.iter_mut().enumerate() {
        let b = pair_idx * 2;
        let mut s0 = u16x8::splat(simd, 0);
        let mut s1 = u16x8::splat(simd, 0);
        for (j, &w) in w_slice.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let sy = vb_start + j;
            let wv = u16x8::splat(simd, w as u16);
            match row_kinds[sy - sy_min] {
                RowKind::AllZero => {}
                RowKind::AllOne => {
                    s0 += wv;
                    s1 += wv;
                }
                RowKind::Mixed => {
                    let row_off = sy * packed.stride + byte_lo + b;
                    s0 += u16x8::from_slice(
                        simd,
                        &BYTE_TO_U16X8_MASK[usize::from(packed.data[row_off])],
                    ) & wv;
                    s1 += u16x8::from_slice(
                        simd,
                        &BYTE_TO_U16X8_MASK[usize::from(packed.data[row_off + 1])],
                    ) & wv;
                }
            }
        }
        finalize_16(simd, s0, s1, c255, rnd, max_u8, dst_chunk);
    }
    if (active_bytes & 1) != 0 {
        let b = active_bytes - 1;
        let mut s0 = u16x8::splat(simd, 0);
        for (j, &w) in w_slice.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let sy = vb_start + j;
            let wv = u16x8::splat(simd, w as u16);
            match row_kinds[sy - sy_min] {
                RowKind::AllZero => {}
                RowKind::AllOne => s0 += wv,
                RowKind::Mixed => {
                    let row_off = sy * packed.stride + byte_lo + b;
                    s0 += u16x8::from_slice(
                        simd,
                        &BYTE_TO_U16X8_MASK[usize::from(packed.data[row_off])],
                    ) & wv;
                }
            }
        }
        finalize_8(simd, s0, c255, rnd, max_u8, &mut dst[pairs * 16..]);
    }
    None
}

/// Resample a compact 1-bit packed bitmap (or a cropped destination rectangle
/// `crop = Some((x0, y0, x1, y1))`) into an 8-bit `Luma` output, vertical-first
/// then horizontal in L1 cache to match `pic-scale` 0.7.16 bit-for-bit.
pub(crate) fn resample_packed_bilevel_hermite_region(
    level: Level,
    weights_cache: &RefCell<HermiteWeightsCache>,
    packed: &PackedBilevel,
    extent: (Axis, Axis),
    crop: Option<(u32, u32, u32, u32)>,
    stop: &Stop,
) -> Option<Vec<u8>> {
    let src_w = packed.width as usize;
    let src_h = packed.height as usize;
    let dw = extent.0.pixels() as usize;
    let dh = extent.1.pixels() as usize;
    let (x0, y0, x1, y1) = match crop {
        Some((rx0, ry0, rx1, ry1)) => (rx0 as usize, ry0 as usize, rx1 as usize, ry1 as usize),
        None => (0, 0, dw, dh),
    };
    let out_w = x1 - x0;
    let out_h = y1 - y0;

    let h_weights = if Axis::from(src_w as u32) != extent.0 {
        Some(weights_cache.borrow_mut().get_or_build(
            src_w,
            extent.0,
            Axis::from(src_h as u32) == extent.1 && crop.is_none(),
        )?)
    } else {
        None
    };
    let v_weights = if Axis::from(src_h as u32) != extent.1 {
        Some(
            weights_cache
                .borrow_mut()
                .get_or_build(src_h, extent.1, false)?,
        )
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
    if !vw_plan.all_non_negative {
        return None;
    }

    // Determine the exact source X byte range needed for `x0..x1` so cropped
    // zoomed-in tiles skip untouched columns in both row classification and
    // vertical resampling (and white side-margin tiles become `RowKind::AllOne`).
    let (sx_lo, sx_hi) = if let Some(ref hw) = h_weights {
        let first = hw.bounds[x0];
        let last = hw.bounds[x1 - 1];
        (first.start, (last.start + last.size).min(src_w))
    } else {
        (x0, x1)
    };
    let byte_lo = sx_lo / 8;
    let byte_hi = sx_hi.div_ceil(8).min(packed.stride);
    let active_bytes = byte_hi - byte_lo;
    let active_x_start = byte_lo * 8;
    let active_span = active_bytes * 8;

    // Only classify the source rows and horizontal byte span referenced by this ROI.
    let sy_min = vw_plan.bounds[y0].start;
    let sy_max = (vw_plan.bounds[y1 - 1].start + vw_plan.bounds[y1 - 1].size).min(src_h);
    let mut row_kinds = vec![RowKind::AllZero; sy_max - sy_min];
    for (slot, sy) in row_kinds.iter_mut().zip(sy_min..sy_max) {
        *slot = packed.classify_span(sy, byte_lo, byte_hi);
    }

    let compute_vert_row = |dy: usize, dst_luma: &mut [u8]| -> Option<u8> {
        let vb = vw_plan.bounds[dy];
        let w_slice =
            &vw_plan.weights[dy * vw_plan.kernel_size..dy * vw_plan.kernel_size + vb.size];
        fearless_simd::dispatch!(
            level,
            simd => compute_bilevel_vert_row_simd(
                simd,
                packed,
                byte_lo,
                active_bytes,
                vb.start,
                w_slice,
                &row_kinds,
                sy_min,
                dst_luma,
            )
        )
    };

    if let Some(ref hw) = h_weights {
        let mut vert_batch = vec![0u8; active_span * 4];
        let mut horiz_interleaved = Vec::new();
        let mut pending_oy = [0usize; 4];
        let mut pending_count = 0usize;

        for (oy, dy) in (y0..y1).enumerate() {
            if stop.wanted() {
                return Some(out);
            }
            let slot =
                &mut vert_batch[pending_count * active_span..(pending_count + 1) * active_span];
            if let Some(solid) = compute_vert_row(dy, slot) {
                if solid != 0 {
                    out[oy * out_w..(oy + 1) * out_w].fill(solid);
                }
                continue;
            }
            pending_oy[pending_count] = oy;
            pending_count += 1;
            if pending_count == 4 {
                let (v0, rest) = vert_batch.split_at(active_span);
                let (v1, rest) = rest.split_at(active_span);
                let (v2, v3) = rest.split_at(active_span);
                let (p0, p1, p2, p3) = (pending_oy[0], pending_oy[1], pending_oy[2], pending_oy[3]);
                let (s0, rest) = out.split_at_mut(p1 * out_w);
                let (s1, rest) = rest.split_at_mut((p2 - p1) * out_w);
                let (s2, s3) = rest.split_at_mut((p3 - p2) * out_w);
                convolve_horiz_u8_4rows_range(
                    level,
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
                    active_x_start,
                    &mut horiz_interleaved,
                );
                pending_count = 0;
            }
        }
        for (idx, &oy) in pending_oy.iter().take(pending_count).enumerate() {
            let v_row = &vert_batch[idx * active_span..(idx + 1) * active_span];
            convolve_horiz_u8_row_range_offset(
                v_row,
                &mut out[oy * out_w..(oy + 1) * out_w],
                hw,
                x0,
                x1,
                active_x_start,
            );
        }
    } else {
        let mut tmp_vert = vec![0u8; active_span];
        let copy_lo = x0 - active_x_start;
        let copy_hi = x1 - active_x_start;
        for (oy, dy) in (y0..y1).enumerate() {
            if stop.wanted() {
                return Some(out);
            }
            let dst_row = &mut out[oy * out_w..(oy + 1) * out_w];
            if copy_lo == 0 && copy_hi == active_span {
                if let Some(solid) = compute_vert_row(dy, dst_row) {
                    if solid != 0 {
                        dst_row.fill(solid);
                    }
                }
            } else if let Some(solid) = compute_vert_row(dy, &mut tmp_vert) {
                if solid != 0 {
                    dst_row.fill(solid);
                }
            } else {
                dst_row.copy_from_slice(&tmp_vert[copy_lo..copy_hi]);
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
    stop: &Stop,
) -> Option<PackedBilevel> {
    try_decode_jbig2_bilevel_packed(stream, width, height, interpolate, true, stop)
}

/// Try to decode a single-filter 1-bit JBIG2 `DeviceGray` raster image (with no
/// `/Mask` or `/SMask`) directly into a compact 1-bit packed bitmap, matching
/// `hayro_syntax` + `hayro_interpret` `decode_image` polarity bit-for-bit.
pub(crate) fn try_decode_jbig2_raster_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
    stop: &Stop,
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
    try_decode_jbig2_bilevel_packed(stream, width, height, interpolate, false, stop)
}

fn try_decode_jbig2_bilevel_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
    invert_mask: bool,
    stop: &Stop,
) -> Option<PackedBilevel> {
    if stop.wanted() || width == 0 || height == 0 {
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

    // JBIG2 uses bit 1 = black, bit 0 = white; PackedBilevel uses 1 = 255, 0 = 0.
    // Raster default Decode [0 1] maps black->0, white->255 (invert = 0xFF).
    // Stencil default Decode [0 1] paints black->255, white->0 (keep = 0x00).
    let xor_mask: u8 = if invert_decode ^ invert_mask {
        0x00
    } else {
        0xFF
    };
    let stride = (width as usize).div_ceil(8);
    let total_bytes = stride.checked_mul(height as usize)?;
    let raw = stream.raw_data();

    if globals_bytes.is_none() {
        if let Some(data) = try_decode_jbig2_generic_packed(&raw, width, height, xor_mask, stop) {
            #[cfg(test)]
            FAST_JBIG2_HITS.fetch_add(1, Ordering::Relaxed);
            return Some(PackedBilevel {
                data,
                width,
                height,
                stride,
                interpolate,
                scale_factors: (1.0, 1.0),
            });
        }
        if stop.wanted() {
            return None;
        }
        #[cfg(test)]
        FAST_JBIG2_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    } else {
        #[cfg(test)]
        FAST_JBIG2_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    }

    if stop.wanted() {
        return None;
    }
    #[allow(unused_mut)]
    let mut settings = hayro_jbig2::DecodeSettings::default();
    #[cfg(not(target_family = "wasm"))]
    if stop.is_possible() {
        let cancel = stop.clone();
        settings.cancel = Some(hayro_jbig2::CancelHandle::new(move || cancel.wanted()));
    }
    let globals = globals_bytes
        .as_deref()
        .map(|g| hayro_jbig2::Globals::new(g, &settings))
        .transpose()
        .ok()?;
    if stop.wanted() {
        return None;
    }

    let page = hayro_jbig2::Page::new_embedded(&raw, globals.as_ref(), &settings).ok()?;
    if stop.wanted() {
        return None;
    }
    let bitmap = page.decode().ok()?;
    if stop.wanted() || bitmap.width() != width || bitmap.height() != height {
        return None;
    }

    let mut data = vec![0u8; total_bytes];
    let padding_mask: u8 = !0u8 << ((8 - (width as usize % 8)) % 8);
    let xor_word: u32 = u32::from_ne_bytes([xor_mask; 4]);
    let full_words = stride / 4;
    let tail_bytes = stride % 4;
    let mut row_count = 0usize;

    for (dst_row, src_row) in data.chunks_exact_mut(stride).zip(bitmap.rows()) {
        if (row_count & 63) == 0 && stop.wanted() {
            return None;
        }
        let (dst_words, dst_tail) = dst_row.split_at_mut(full_words * 4);
        for (dst4, &word) in dst_words.as_chunks_mut::<4>().0.iter_mut().zip(src_row) {
            *dst4 = (word ^ xor_word).to_be_bytes();
        }
        if tail_bytes > 0 {
            if let Some(&word) = src_row.get(full_words) {
                let bytes = (word ^ xor_word).to_be_bytes();
                dst_tail.copy_from_slice(&bytes[..tail_bytes]);
            }
        }
        if padding_mask != 0xFF {
            dst_row[stride - 1] &= padding_mask;
        }
        row_count += 1;
    }
    if stop.wanted() || row_count != height as usize {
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

/// What is inflated between two looks at whether the picture is still wanted.
const INFLATE_PART: usize = 1 << 20;

fn inflate_exact_flate(raw: &[u8], expected_len: usize, stop: &Stop) -> Option<Vec<u8>> {
    if stop.wanted() {
        return None;
    }
    let mut input = flate_zlib_body(raw).unwrap_or(raw);
    let mut out = vec![0u8; expected_len];
    let mut inflater = Inflate::new(false, 15);
    let mut written = 0usize;
    loop {
        if stop.wanted() {
            return None;
        }
        let limit = written.saturating_add(INFLATE_PART).min(expected_len);
        let before_in = inflater.total_in();
        let before_out = inflater.total_out();
        let res = inflater.decompress(input, &mut out[written..limit], InflateFlush::NoFlush);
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
    stop: &Stop,
) -> Option<PackedBilevel> {
    try_decode_flate_bilevel_packed(stream, width, height, interpolate, true, stop)
}

/// Try to decode a single-filter `FlateDecode` 1-bit `DeviceGray` raster image
/// (without predictor, `/Mask`, or `/SMask`) directly into a compact 1-bit
/// `PackedBilevel` bitmap using SIMD `zlib-rs` (8x smaller than `Luma8`).
pub(crate) fn try_decode_flate_raster_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
    stop: &Stop,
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
    try_decode_flate_bilevel_packed(stream, width, height, interpolate, false, stop)
}

fn try_decode_flate_bilevel_packed(
    stream: &Stream<'_>,
    width: u32,
    height: u32,
    interpolate: bool,
    invert_mask: bool,
    stop: &Stop,
) -> Option<PackedBilevel> {
    if stop.wanted() || width == 0 || height == 0 {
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
    let mut data = inflate_exact_flate(&raw, total_bytes, stop)?;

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
        for chunk in data.chunks_mut(INFLATE_PART) {
            if stop.wanted() {
                return None;
            }
            for b in chunk {
                *b ^= xor_mask;
            }
        }
    }
    if padding_mask != 0xFF {
        for (row_idx, row) in data.chunks_exact_mut(stride).enumerate() {
            if (row_idx & 255) == 0 && stop.wanted() {
                return None;
            }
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
    stop: &Stop,
) -> Option<ImageData> {
    if stop.wanted() || width == 0 || height == 0 {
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
    let mut data = inflate_exact_flate(&raw, total_bytes, stop)?;
    if invert_decode {
        for chunk in data.chunks_mut(INFLATE_PART) {
            if stop.wanted() {
                return None;
            }
            for b in chunk {
                *b = 255 - *b;
            }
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
    cores: usize,
    weights_cache: &RefCell<HermiteWeightsCache>,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    extent: (Axis, Axis),
    crop: (u32, u32, u32, u32),
) -> Option<Vec<u8>> {
    let (sw, sh, dw, dh) = (
        src_w as usize,
        src_h as usize,
        extent.0.pixels() as usize,
        extent.1.pixels() as usize,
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

    let h_weights = if Axis::from(sw as u32) != extent.0 {
        Some(
            weights_cache
                .borrow_mut()
                .get_or_build(sw, extent.0, false)?,
        )
    } else {
        None
    };
    let v_weights = if Axis::from(sh as u32) != extent.1 {
        Some(
            weights_cache
                .borrow_mut()
                .get_or_build(sh, extent.1, false)?,
        )
    } else {
        None
    };

    let (across, down) = (h_weights.as_deref(), v_weights.as_deref());
    let row = x1 - x0;
    let mut out = vec![0; row * (y1 - y0)];
    fill_rows(&mut out, row, cores, |rows, part| {
        let rows = y0 + rows.start..y0 + rows.end;
        let done = hermite_luma(level, src, sw, across, down, x0..x1, rows);
        part.copy_from_slice(&done);
        Some(())
    })?;
    Some(out)
}

/// The columns and rows of a picture of `sw` columns that is resized with these
/// weights, or keeps its size along an axis without any.
pub(crate) fn hermite_luma(
    level: Level,
    src: &[u8],
    sw: usize,
    h_weights: Option<&HermiteWeights>,
    v_weights: Option<&HermiteWeights>,
    columns: std::ops::Range<usize>,
    rows: std::ops::Range<usize>,
) -> Vec<u8> {
    let (x0, x1, y0, y1) = (columns.start, columns.end, rows.start, rows.end);
    let out_w = x1 - x0;
    let out_h = y1 - y0;
    let mut out = vec![0u8; out_w * out_h];

    let Some(vw) = v_weights else {
        let Some(hw) = h_weights else {
            for (oy, y) in (y0..y1).enumerate() {
                out[oy * out_w..(oy + 1) * out_w].copy_from_slice(&src[y * sw + x0..y * sw + x1]);
            }
            return out;
        };
        let mut horiz_interleaved = Vec::new();
        let mut y_idx = y0;
        let mut oy = 0usize;
        while y_idx + 4 <= y1 {
            let (d0, rest) = out[oy * out_w..(oy + 4) * out_w].split_at_mut(out_w);
            let (d1, rest) = rest.split_at_mut(out_w);
            let (d2, d3) = rest.split_at_mut(out_w);
            convolve_horiz_u8_4rows_range(
                level,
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
                &mut horiz_interleaved,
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
        return out;
    };

    let (sx_lo, sx_hi) = if let Some(hw) = h_weights {
        let first = hw.bounds[x0];
        let last = hw.bounds[x1 - 1];
        (first.start, (last.start + last.size).min(sw))
    } else {
        (x0, x1)
    };
    let sx_span = sx_hi - sx_lo;

    if let Some(hw) = h_weights {
        let ks = hw.kernel_size;
        let h_slice = &hw.weights[x0 * ks..x1 * ks];
        let mut vert_batch = vec![0u8; sx_span * 4];
        let mut horiz_interleaved = Vec::new();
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
            convolve_horiz_u8_4rows_range(
                level,
                v0,
                v1,
                v2,
                v3,
                d0,
                d1,
                d2,
                d3,
                hw,
                x0,
                x1,
                sx_lo,
                &mut horiz_interleaved,
            );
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

    out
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
    cores: usize,
    weights_cache: &RefCell<HermiteWeightsCache>,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    extent: (Axis, Axis),
    crop: (u32, u32, u32, u32),
) -> Option<Vec<u8>> {
    let (sw, sh, dw, dh) = (
        src_w as usize,
        src_h as usize,
        extent.0.pixels() as usize,
        extent.1.pixels() as usize,
    );
    let (x0, y0, x1, y1) = (
        crop.0 as usize,
        crop.1 as usize,
        crop.2 as usize,
        crop.3 as usize,
    );
    if x0 >= x1
        || y0 >= y1
        || x1 > dw
        || y1 > dh
        || src.len() < sw.checked_mul(3)?.checked_mul(sh)?
    {
        return None;
    }

    let h_weights = if Axis::from(sw as u32) != extent.0 {
        Some(
            weights_cache
                .borrow_mut()
                .get_or_build(sw, extent.0, false)?,
        )
    } else {
        None
    };
    let v_weights = if Axis::from(sh as u32) != extent.1 {
        Some(
            weights_cache
                .borrow_mut()
                .get_or_build(sh, extent.1, false)?,
        )
    } else {
        None
    };

    let (across, down) = (h_weights.as_deref(), v_weights.as_deref());
    let row = (x1 - x0) * 3;
    let mut out = vec![0; row * (y1 - y0)];
    fill_rows(&mut out, row, cores, |rows, part| {
        let rows = y0 + rows.start..y0 + rows.end;
        let done = hermite_rgb(level, src, sw, across, down, x0..x1, rows);
        part.copy_from_slice(&done);
        Some(())
    })?;
    Some(out)
}

/// The columns and rows of a picture of `sw` columns that is resized with these
/// weights, or keeps its size along an axis without any.
pub(crate) fn hermite_rgb(
    level: Level,
    src: &[u8],
    sw: usize,
    h_weights: Option<&HermiteWeights>,
    v_weights: Option<&HermiteWeights>,
    columns: std::ops::Range<usize>,
    rows: std::ops::Range<usize>,
) -> Vec<u8> {
    let (x0, x1, y0, y1) = (columns.start, columns.end, rows.start, rows.end);
    let out_w = x1 - x0;
    let out_h = y1 - y0;
    let src_stride = sw * 3;
    let out_stride = out_w * 3;
    let mut out = vec![0u8; out_stride * out_h];

    let Some(vw) = v_weights else {
        let Some(hw) = h_weights else {
            for (oy, y) in (y0..y1).enumerate() {
                out[oy * out_stride..(oy + 1) * out_stride]
                    .copy_from_slice(&src[y * src_stride + x0 * 3..y * src_stride + x1 * 3]);
            }
            return out;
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
        return out;
    };

    let (sx_lo, sx_hi) = if let Some(hw) = h_weights {
        let first = hw.bounds[x0];
        let last = hw.bounds[x1 - 1];
        (first.start, (last.start + last.size).min(sw))
    } else {
        (x0, x1)
    };
    let byte_lo = sx_lo * 3;
    let byte_hi = sx_hi * 3;
    let byte_span = byte_hi - byte_lo;

    if let Some(hw) = h_weights {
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

    out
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
            let got_luma = resample_luma_hermite_region(
                level,
                2,
                &cache,
                &luma,
                sw,
                sh,
                (dw.into(), dh.into()),
                crop,
            )
            .unwrap();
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
            let got_rgb = resample_rgb_hermite_region(
                level,
                2,
                &cache,
                &rgb,
                sw,
                sh,
                (dw.into(), dh.into()),
                crop,
            )
            .unwrap();
            for (oy, y) in (y0..y1).enumerate() {
                assert_eq!(
                    &got_rgb[oy * cw * 3..(oy + 1) * cw * 3],
                    &expected_rgb[(y * dw as usize + x0) * 3..(y * dw as usize + x1) * 3],
                    "rgb ROI mismatch ({sw}x{sh}->{dw}x{dh}) row {y}"
                );
            }
        }
    }

    /// Reference `hayro_ccitt::decode` -> packed 1-bit rows, matching `BitPackDecoder`.
    fn reference_ccitt_packed(
        raw: &[u8],
        columns: u32,
        rows: u32,
        encoding: EncodingMode,
        rows_are_byte_aligned: bool,
        end_of_block: bool,
        white_byte: u8,
    ) -> Option<Vec<u8>> {
        let stride = (columns as usize).div_ceil(8);
        let total_bytes = stride.checked_mul(rows as usize)?;
        struct RefPack {
            output: Vec<u8>,
            columns: u32,
            stride: usize,
            white: u8,
            last_byte_mask: u8,
            decoded_rows: u32,
        }
        impl hayro_ccitt::Decoder for RefPack {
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
        let settings = DecodeSettings {
            columns,
            rows,
            end_of_block,
            end_of_line: false,
            rows_are_byte_aligned,
            encoding,
            strict: false,
            cancel: None,
        };
        let mut dec = RefPack {
            output: vec![white_byte; total_bytes],
            columns,
            stride,
            white: white_byte,
            last_byte_mask: 0xFFu8 << ((8 - columns % 8) % 8),
            decoded_rows: 0,
        };
        let res = hayro_ccitt::decode(raw, &mut dec, &settings);
        if res.is_err() || dec.decoded_rows != rows {
            return None;
        }
        Some(dec.output)
    }

    /// Minimal ITU-T T.6 Group 4 encoder for differential & fuzz test generation.
    fn encode_group4_test(
        rows_bits: &[Vec<u8>],
        width: u32,
        byte_align_rows: bool,
        with_eofb: bool,
    ) -> Vec<u8> {
        struct BitWriter {
            out: Vec<u8>,
            cur: u8,
            nbits: u8,
        }
        impl BitWriter {
            fn push(&mut self, code: u16, len: u8) {
                for i in (0..len).rev() {
                    let bit = ((code >> i) & 1) as u8;
                    self.cur = (self.cur << 1) | bit;
                    self.nbits += 1;
                    if self.nbits == 8 {
                        self.out.push(self.cur);
                        self.cur = 0;
                        self.nbits = 0;
                    }
                }
            }
            fn align(&mut self) {
                if self.nbits != 0 {
                    self.out.push(self.cur << (8 - self.nbits));
                    self.cur = 0;
                    self.nbits = 0;
                }
            }
            fn finish(mut self) -> Vec<u8> {
                self.align();
                self.out
            }
        }
        fn row_changes(bits: &[u8], width: usize) -> Vec<usize> {
            let mut changes = Vec::new();
            let mut prev = 0u8;
            for x in 0..width {
                let b = (bits[x >> 3] >> (7 - (x & 7))) & 1;
                if b != prev {
                    changes.push(x);
                    prev = b;
                }
            }
            changes
        }
        fn emit_run(bw: &mut BitWriter, mut run: usize, is_black: bool) {
            const WHITE_TERM: [(u8, u16); 64] = [
                (8, 0b00110101),
                (6, 0b000111),
                (4, 0b0111),
                (4, 0b1000),
                (4, 0b1011),
                (4, 0b1100),
                (4, 0b1110),
                (4, 0b1111),
                (5, 0b10011),
                (5, 0b10100),
                (5, 0b00111),
                (5, 0b01000),
                (6, 0b001000),
                (6, 0b000011),
                (6, 0b110100),
                (6, 0b110101),
                (6, 0b101010),
                (6, 0b101011),
                (7, 0b0100111),
                (7, 0b0001100),
                (7, 0b0001000),
                (7, 0b0010111),
                (7, 0b0000011),
                (7, 0b0000100),
                (7, 0b0101000),
                (7, 0b0101011),
                (7, 0b0010011),
                (7, 0b0100100),
                (7, 0b0011000),
                (8, 0b00000010),
                (8, 0b00000011),
                (8, 0b00011010),
                (8, 0b00011011),
                (8, 0b00010010),
                (8, 0b00010011),
                (8, 0b00010100),
                (8, 0b00010101),
                (8, 0b00010110),
                (8, 0b00010111),
                (8, 0b00101000),
                (8, 0b00101001),
                (8, 0b00101010),
                (8, 0b00101011),
                (8, 0b00101100),
                (8, 0b00101101),
                (8, 0b00000100),
                (8, 0b00000101),
                (8, 0b00001010),
                (8, 0b00001011),
                (8, 0b01010010),
                (8, 0b01010011),
                (8, 0b01010100),
                (8, 0b01010101),
                (8, 0b00100100),
                (8, 0b00100101),
                (8, 0b01011000),
                (8, 0b01011001),
                (8, 0b01011010),
                (8, 0b01011011),
                (8, 0b01001010),
                (8, 0b01001011),
                (8, 0b00110010),
                (8, 0b00110011),
                (8, 0b00110100),
            ];
            const WHITE_MK: [(u8, u16); 27] = [
                (5, 0b11011),
                (5, 0b10010),
                (6, 0b010111),
                (7, 0b0110111),
                (8, 0b00110110),
                (8, 0b00110111),
                (8, 0b01100100),
                (8, 0b01100101),
                (8, 0b01101000),
                (8, 0b01100111),
                (9, 0b011001100),
                (9, 0b011001101),
                (9, 0b011010010),
                (9, 0b011010011),
                (9, 0b011010100),
                (9, 0b011010101),
                (9, 0b011010110),
                (9, 0b011010111),
                (9, 0b011011000),
                (9, 0b011011001),
                (9, 0b011011010),
                (9, 0b011011011),
                (9, 0b010011000),
                (9, 0b010011001),
                (9, 0b010011010),
                (6, 0b011000),
                (9, 0b010011011),
            ];
            const BLACK_TERM: [(u8, u16); 64] = [
                (10, 0b0000110111),
                (3, 0b010),
                (2, 0b11),
                (2, 0b10),
                (3, 0b011),
                (4, 0b0011),
                (4, 0b0010),
                (5, 0b00011),
                (6, 0b000101),
                (6, 0b000100),
                (7, 0b0000100),
                (7, 0b0000101),
                (7, 0b0000111),
                (8, 0b00000100),
                (8, 0b00000111),
                (9, 0b000011000),
                (10, 0b0000010111),
                (10, 0b0000011000),
                (10, 0b0000001000),
                (11, 0b00001100111),
                (11, 0b00001101000),
                (11, 0b00001101100),
                (11, 0b00000110111),
                (11, 0b00000101000),
                (11, 0b00000010111),
                (11, 0b00000011000),
                (12, 0b000011001010),
                (12, 0b000011001011),
                (12, 0b000011001100),
                (12, 0b000011001101),
                (12, 0b000001101000),
                (12, 0b000001101001),
                (12, 0b000001101010),
                (12, 0b000001101011),
                (12, 0b000011010010),
                (12, 0b000011010011),
                (12, 0b000011010100),
                (12, 0b000011010101),
                (12, 0b000011010110),
                (12, 0b000011010111),
                (12, 0b000001101100),
                (12, 0b000001101101),
                (12, 0b000011011010),
                (12, 0b000011011011),
                (12, 0b000001010100),
                (12, 0b000001010101),
                (12, 0b000001010110),
                (12, 0b000001010111),
                (12, 0b000001100100),
                (12, 0b000001100101),
                (12, 0b000001010010),
                (12, 0b000001010011),
                (12, 0b000000100100),
                (12, 0b000000110111),
                (12, 0b000000111000),
                (12, 0b000000100111),
                (12, 0b000000101000),
                (12, 0b000001011000),
                (12, 0b000001011001),
                (12, 0b000000101011),
                (12, 0b000000101100),
                (12, 0b000001011010),
                (12, 0b000001100110),
                (12, 0b000001100111),
            ];
            const BLACK_MK: [(u8, u16); 27] = [
                (10, 0b0000001111),
                (12, 0b000011001000),
                (12, 0b000011001001),
                (12, 0b000001011011),
                (12, 0b000000110011),
                (12, 0b000000110100),
                (12, 0b000000110101),
                (13, 0b0000001101100),
                (13, 0b0000001101101),
                (13, 0b0000001001010),
                (13, 0b0000001001011),
                (13, 0b0000001001100),
                (13, 0b0000001001101),
                (13, 0b0000001110010),
                (13, 0b0000001110011),
                (13, 0b0000001110100),
                (13, 0b0000001110101),
                (13, 0b0000001110110),
                (13, 0b0000001110111),
                (13, 0b0000001010010),
                (13, 0b0000001010011),
                (13, 0b0000001010100),
                (13, 0b0000001010101),
                (13, 0b0000001011010),
                (13, 0b0000001011011),
                (13, 0b0000001100100),
                (13, 0b0000001100101),
            ];
            const COMMON_MK: [(u8, u16); 13] = [
                (11, 0b00000001000),
                (11, 0b00000001100),
                (11, 0b00000001101),
                (12, 0b000000010010),
                (12, 0b000000010011),
                (12, 0b000000010100),
                (12, 0b000000010101),
                (12, 0b000000010110),
                (12, 0b000000010111),
                (12, 0b000000011100),
                (12, 0b000000011101),
                (12, 0b000000011110),
                (12, 0b000000011111),
            ];
            while run >= 2560 {
                bw.push(COMMON_MK[12].1, COMMON_MK[12].0);
                run -= 2560;
            }
            if run >= 64 {
                let mult = run / 64;
                if mult >= 28 {
                    let (l, c) = COMMON_MK[mult - 28];
                    bw.push(c, l);
                } else if is_black {
                    let (l, c) = BLACK_MK[mult - 1];
                    bw.push(c, l);
                } else {
                    let (l, c) = WHITE_MK[mult - 1];
                    bw.push(c, l);
                }
                run %= 64;
            }
            let (l, c) = if is_black {
                BLACK_TERM[run]
            } else {
                WHITE_TERM[run]
            };
            bw.push(c, l);
        }

        let w = width as usize;
        let mut bw = BitWriter {
            out: Vec::new(),
            cur: 0,
            nbits: 0,
        };
        let mut ref_c: Vec<usize> = Vec::new();
        for row in rows_bits {
            let cur_c = row_changes(row, w);
            let mut a0: isize = -1;
            let mut is_black = false;
            let mut ci = 0usize;
            while (a0 as usize) < w || a0 < 0 {
                let a0_pos = if a0 < 0 { 0 } else { a0 as usize };
                if a0 >= 0 && a0_pos >= w {
                    break;
                }
                while ci < cur_c.len() && (cur_c[ci] as isize) <= a0 {
                    ci += 1;
                }
                let a1 = cur_c.get(ci).copied().unwrap_or(w);
                let a2 = cur_c.get(ci + 1).copied().unwrap_or(w);
                let mut ri = 0usize;
                while ri < ref_c.len() && (ref_c[ri] as isize) <= a0 {
                    ri += 1;
                }
                if (ri % 2 == 1) != is_black {
                    ri += 1;
                }
                let b1 = ref_c.get(ri).copied().unwrap_or(w);
                let b2 = ref_c.get(ri + 1).copied().unwrap_or(w);
                if b2 < a1 {
                    bw.push(0b0001, 4);
                    a0 = b2 as isize;
                } else {
                    let diff = a1 as isize - b1 as isize;
                    if (-3..=3).contains(&diff) {
                        match diff {
                            0 => bw.push(0b1, 1),
                            1 => bw.push(0b011, 3),
                            -1 => bw.push(0b010, 3),
                            2 => bw.push(0b000011, 6),
                            -2 => bw.push(0b000010, 6),
                            3 => bw.push(0b0000011, 7),
                            -3 => bw.push(0b0000010, 7),
                            _ => unreachable!(),
                        }
                        a0 = a1 as isize;
                        is_black = !is_black;
                    } else {
                        bw.push(0b001, 3);
                        emit_run(&mut bw, a1 - a0_pos, is_black);
                        emit_run(&mut bw, a2 - a1, !is_black);
                        a0 = a2 as isize;
                    }
                }
            }
            if byte_align_rows {
                bw.align();
            }
            ref_c = cur_c;
        }
        if with_eofb {
            bw.push(0b0000_0000_0001, 12);
            bw.push(0b0000_0000_0001, 12);
        }
        bw.finish()
    }

    #[test]
    fn ccitt_fast_group4_differential_and_bounded_fuzz_match_hayro() {
        let mut seed = 0x9e37_79b9u32;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };

        let mut fast_hits = 0usize;
        let mut total_valid = 0usize;

        // 1. Differential parity across widths (including non-byte-aligned & >2560px),
        //    EncodedByteAlign, EndOfBlock, BlackIs1 / white_byte polarities, and edge patterns.
        for &(w, h) in &[
            (1u32, 4u32),
            (7, 8),
            (8, 8),
            (9, 12),
            (13, 15),
            (63, 16),
            (64, 16),
            (65, 16),
            (257, 32),
            (3001, 10),
        ] {
            let stride = (w as usize).div_ceil(8);
            let tail_mask = 0xFFu8 << ((8 - w % 8) % 8);
            let mut rows_bits = Vec::with_capacity(h as usize);
            for y in 0..h as usize {
                let mut row = vec![0u8; stride];
                match y % 6 {
                    0 => {}              // all white
                    1 => row.fill(0xFF), // all black (incl col 0!)
                    2 => row.fill(0xAA), // alternating 1px checkerboard
                    3 => {
                        // leading black + shifted V(±1..3)
                        for b in &mut row {
                            *b = (next_u32() & 0xFF) as u8;
                        }
                        row[0] |= 0x80;
                    }
                    4 => {
                        // identical copy -> consecutive V(0)
                        if let Some(prev) = rows_bits.last() {
                            row.clone_from(prev);
                        }
                    }
                    _ => {
                        // sparse impulse noise
                        for b in &mut row {
                            let r = next_u32();
                            *b = if (r & 7) == 0 { (r >> 8) as u8 } else { 0 };
                        }
                    }
                }
                if let Some(last) = row.last_mut() {
                    *last &= tail_mask;
                }
                rows_bits.push(row);
            }

            for &byte_align in &[false, true] {
                for &with_eofb in &[false, true] {
                    let encoded = encode_group4_test(&rows_bits, w, byte_align, with_eofb);
                    for &white_byte in &[0xFFu8, 0x00u8] {
                        let expected = reference_ccitt_packed(
                            &encoded,
                            w,
                            h,
                            EncodingMode::Group4,
                            byte_align,
                            with_eofb,
                            white_byte,
                        )
                        .unwrap_or_else(|| {
                            panic!(
                                "reference hayro_ccitt failed for {w}x{h} align={byte_align} eofb={with_eofb} white={white_byte:#x} len={}",
                                encoded.len()
                            )
                        });
                        let got = try_decode_group4_packed(
                            &encoded,
                            w,
                            h,
                            byte_align,
                            white_byte,
                            &Stop::default(),
                        );
                        total_valid += 1;
                        if let Some(fast) = got {
                            fast_hits += 1;
                            assert_eq!(
                                fast, expected,
                                "ccitt_fast mismatch for {w}x{h} align={byte_align} eofb={with_eofb} white={white_byte:#x}"
                            );
                        }
                    }
                }
            }
        }
        assert!(
            fast_hits == total_valid && fast_hits > 0,
            "expected all {total_valid} valid G4 cases to take fast path, got {fast_hits}"
        );

        // 2. Bounded fuzz / mutation pass: prefix truncations, bit flips, random garbage,
        //    and oversized dimensions. Must never panic, never OOM, and whenever fast path
        //    returns Some it must match hayro_ccitt byte-for-byte.
        let sample_w = 131u32;
        let sample_h = 24u32;
        let stride = (sample_w as usize).div_ceil(8);
        let tail_mask = 0xFFu8 << ((8 - sample_w % 8) % 8);
        let sample_rows: Vec<Vec<u8>> = (0..sample_h)
            .map(|_| {
                let mut r: Vec<u8> = (0..stride).map(|_| (next_u32() & 0xFF) as u8).collect();
                *r.last_mut().unwrap() &= tail_mask;
                r
            })
            .collect();
        let valid_g4 = encode_group4_test(&sample_rows, sample_w, false, true);

        // Every truncation length
        let no_stop = Stop::default();
        for cut in 0..=valid_g4.len() {
            let slice = &valid_g4[..cut];
            if let Some(fast) =
                try_decode_group4_packed(slice, sample_w, sample_h, false, 0xFF, &no_stop)
            {
                let expected = reference_ccitt_packed(
                    slice,
                    sample_w,
                    sample_h,
                    EncodingMode::Group4,
                    false,
                    true,
                    0xFF,
                );
                assert_eq!(Some(fast), expected, "truncation cut={cut} diverged");
            }
        }

        // 400 bit-flip & corruption mutations
        let mut mutated = valid_g4.clone();
        for trial in 0..400usize {
            mutated.clone_from(&valid_g4);
            let flips = 1 + (trial % 4);
            for _ in 0..flips {
                let byte_idx = (next_u32() as usize) % mutated.len();
                let bit = 1u8 << (next_u32() & 7);
                mutated[byte_idx] ^= bit;
            }
            for &white in &[0xFFu8, 0x00u8] {
                if let Some(fast) =
                    try_decode_group4_packed(&mutated, sample_w, sample_h, false, white, &no_stop)
                {
                    let expected = reference_ccitt_packed(
                        &mutated,
                        sample_w,
                        sample_h,
                        EncodingMode::Group4,
                        false,
                        true,
                        white,
                    );
                    assert_eq!(Some(fast), expected, "bit-flip trial={trial} diverged");
                }
            }
        }

        // 200 pure random garbage streams + oversized dimension guards
        for trial in 0..200usize {
            let len = 1 + ((next_u32() as usize) % 256);
            let garbage: Vec<u8> = (0..len).map(|_| (next_u32() & 0xFF) as u8).collect();
            if let Some(fast) = try_decode_group4_packed(&garbage, 65, 16, false, 0xFF, &no_stop) {
                let expected = reference_ccitt_packed(
                    &garbage,
                    65,
                    16,
                    EncodingMode::Group4,
                    false,
                    true,
                    0xFF,
                );
                assert_eq!(Some(fast), expected, "garbage trial={trial} diverged");
            }
        }
        assert!(try_decode_group4_packed(&valid_g4, 0, 10, false, 0xFF, &no_stop).is_none());
        assert!(try_decode_group4_packed(&valid_g4, 10, 0, false, 0xFF, &no_stop).is_none());
        assert!(try_decode_group4_packed(&valid_g4, u32::MAX, 1, false, 0xFF, &no_stop).is_none());
        assert!(try_decode_group4_packed(&valid_g4, 200_000, 1, false, 0xFF, &no_stop).is_none());
        assert!(
            try_decode_group4_packed(&valid_g4, 65_536, 65_536, false, 0xFF, &no_stop).is_none()
        );
    }

    #[test]
    fn jbig2_fast_generic_differential_and_bounded_fuzz_match_hayro() {
        let mut seed = 0x1357_9bdfu32;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };

        // Build valid embedded JBIG2 MMR generic-region streams (page info + immediate generic region)
        // and verify byte-exact parity against hayro_jbig2::Page::decode, plus bounded fuzzing.
        let build_jbig2_mmr = |w: u32, h: u32, mmr: &[u8], with_trailing: bool| -> Vec<u8> {
            let mut out = Vec::new();
            // Segment 0: Page information (type 48), length 19
            out.extend_from_slice(&0u32.to_be_bytes());
            out.push(48);
            out.push(0);
            out.push(1);
            out.extend_from_slice(&19u32.to_be_bytes());
            out.extend_from_slice(&w.to_be_bytes());
            out.extend_from_slice(&h.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
            out.push(1); // lossless
            out.extend_from_slice(&0u16.to_be_bytes());
            // Segment 1: Immediate generic region (type 38), MMR flag = 1
            let region_len = (18 + mmr.len()) as u32;
            out.extend_from_slice(&1u32.to_be_bytes());
            out.push(38);
            out.push(0);
            out.push(1);
            out.extend_from_slice(&region_len.to_be_bytes());
            out.extend_from_slice(&w.to_be_bytes());
            out.extend_from_slice(&h.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
            out.push(0); // OR
            out.push(1); // MMR
            out.extend_from_slice(mmr);
            if with_trailing {
                out.extend_from_slice(&2u32.to_be_bytes());
                out.push(49); // End of page
                out.push(0);
                out.push(1);
                out.extend_from_slice(&0u32.to_be_bytes());
            }
            out
        };

        let ref_jbig2_packed = |raw: &[u8], w: u32, h: u32, xor_mask: u8| -> Option<Vec<u8>> {
            let settings = hayro_jbig2::DecodeSettings::default();
            let page = hayro_jbig2::Page::new_embedded(raw, None, &settings).ok()?;
            let bitmap = page.decode().ok()?;
            if bitmap.width() != w || bitmap.height() != h {
                return None;
            }
            let stride = (w as usize).div_ceil(8);
            let padding_mask: u8 = !0u8 << ((8 - (w as usize % 8)) % 8);
            let mut data = Vec::with_capacity(stride * h as usize);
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
            Some(data)
        };

        let no_stop = Stop::default();
        let mut fast_hits = 0usize;
        for &(w, h) in &[(7u32, 9u32), (64, 16), (131, 23)] {
            let stride = (w as usize).div_ceil(8);
            let tail_mask = 0xFFu8 << ((8 - w % 8) % 8);
            let rows_bits: Vec<Vec<u8>> = (0..h)
                .map(|_| {
                    let mut r: Vec<u8> = (0..stride).map(|_| (next_u32() & 0xFF) as u8).collect();
                    *r.last_mut().unwrap() &= tail_mask;
                    r
                })
                .collect();
            let mmr = encode_group4_test(&rows_bits, w, false, true);
            for &with_trailing in &[false, true] {
                let stream = build_jbig2_mmr(w, h, &mmr, with_trailing);
                for &xor_mask in &[0xFFu8, 0x00u8] {
                    let expected = ref_jbig2_packed(&stream, w, h, xor_mask).unwrap();
                    let got = try_decode_jbig2_generic_packed(&stream, w, h, xor_mask, &no_stop)
                        .expect("valid MMR generic JBIG2 must hit fast path");
                    fast_hits += 1;
                    assert_eq!(got, expected);
                }
            }
        }
        assert_eq!(fast_hits, 12);

        // Bounded fuzz / mutation pass on JBIG2 streams (truncations, bit flips, random garbage, oversized).
        let mmr_sample = encode_group4_test(&vec![vec![0xAA; 9]; 12], 69, false, true);
        let valid_stream = build_jbig2_mmr(69, 12, &mmr_sample, true);
        for cut in 0..=valid_stream.len() {
            let slice = &valid_stream[..cut];
            if let Some(fast) = try_decode_jbig2_generic_packed(slice, 69, 12, 0xFF, &no_stop) {
                let expected = ref_jbig2_packed(slice, 69, 12, 0xFF);
                assert_eq!(Some(fast), expected, "jbig2 truncation cut={cut} diverged");
            }
        }
        let mut mutated = valid_stream.clone();
        for trial in 0..300usize {
            mutated.clone_from(&valid_stream);
            let idx = (next_u32() as usize) % mutated.len();
            mutated[idx] ^= 1u8 << (next_u32() & 7);
            if let Some(fast) = try_decode_jbig2_generic_packed(&mutated, 69, 12, 0xFF, &no_stop) {
                let expected = ref_jbig2_packed(&mutated, 69, 12, 0xFF);
                assert_eq!(
                    Some(fast),
                    expected,
                    "jbig2 bit-flip trial={trial} diverged"
                );
            }
        }
        for _trial in 0..200usize {
            let len = 1 + ((next_u32() as usize) % 256);
            let garbage: Vec<u8> = (0..len).map(|_| (next_u32() & 0xFF) as u8).collect();
            let _ = try_decode_jbig2_generic_packed(&garbage, 69, 12, 0xFF, &no_stop);
        }
        assert!(try_decode_jbig2_generic_packed(&valid_stream, 0, 12, 0xFF, &no_stop).is_none());
        assert!(
            try_decode_jbig2_generic_packed(&valid_stream, 200_000, 1, 0xFF, &no_stop).is_none()
        );
        assert!(
            try_decode_jbig2_generic_packed(&valid_stream, 65_536, 65_536, 0xFF, &no_stop)
                .is_none()
        );

        // Real arithmetic Template-0 generic JBIG2 streams (tpgdon=false and tpgdon=true),
        // non-byte-aligned 65x24, plus full truncation & bit-flip fuzzing against hayro_jbig2.
        const JBIG2_ARITH_65X24: &[u8] = &[
            0x00, 0x00, 0x00, 0x00, 0x30, 0x00, 0x01, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00,
            0x41, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x26, 0x00, 0x01, 0x00, 0x00, 0x00, 0x61, 0x00,
            0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x03, 0xff, 0xfd, 0xff, 0x02, 0xfe, 0xfe, 0xfe, 0x9f, 0x9d, 0x5e,
            0xdc, 0xaf, 0xc6, 0xd1, 0xca, 0xea, 0x42, 0x3a, 0xca, 0x47, 0xe6, 0xe3, 0x71, 0x33,
            0x0b, 0x64, 0x3d, 0x9a, 0x1a, 0xc9, 0xb5, 0xd2, 0x53, 0x64, 0x31, 0x55, 0x5e, 0xe6,
            0x94, 0x6a, 0x0e, 0x38, 0xf8, 0xf8, 0x86, 0xd0, 0x02, 0x62, 0x5b, 0x38, 0xad, 0xdb,
            0xf5, 0x8f, 0x2a, 0xec, 0x1c, 0x57, 0x8e, 0xe0, 0x00, 0xfd, 0xa7, 0x46, 0x6f, 0x7c,
            0x9d, 0xcf, 0x80, 0xd9, 0x7a, 0x60, 0xc4, 0xab, 0x45, 0x0b, 0xff, 0xac,
        ];
        const JBIG2_ARITH_TPGD_65X24: &[u8] = &[
            0x00, 0x00, 0x00, 0x00, 0x30, 0x00, 0x01, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00,
            0x41, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x26, 0x00, 0x01, 0x00, 0x00, 0x00, 0x5d, 0x00,
            0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x08, 0x03, 0xff, 0xfd, 0xff, 0x02, 0xfe, 0xfe, 0xfe, 0xa7, 0x6f, 0xb8,
            0x75, 0xd9, 0xee, 0x9d, 0xe9, 0xc5, 0x01, 0x21, 0x4b, 0xe4, 0x2e, 0x37, 0x13, 0x30,
            0xb6, 0x6c, 0x61, 0x68, 0xd4, 0x4d, 0xae, 0x92, 0xb7, 0x18, 0x45, 0x55, 0x7b, 0x9a,
            0x51, 0xa8, 0x38, 0xeb, 0xb8, 0xe2, 0x09, 0x73, 0xb9, 0x68, 0x33, 0xe9, 0x43, 0x17,
            0x3c, 0xc1, 0xbf, 0x2b, 0xb8, 0xc0, 0xd1, 0x78, 0xa3, 0x94, 0xe7, 0x9f, 0xac, 0x1d,
            0xf5, 0xa6, 0xbf, 0x2b, 0x60, 0x68, 0xff, 0xac,
        ];

        for (label, raw) in [
            ("arith-t0", JBIG2_ARITH_65X24),
            ("arith-t0-tpgd", JBIG2_ARITH_TPGD_65X24),
        ] {
            for &xor_mask in &[0xFFu8, 0x00u8] {
                let expected = ref_jbig2_packed(raw, 65, 24, xor_mask).unwrap();
                let got = try_decode_jbig2_generic_packed(raw, 65, 24, xor_mask, &no_stop)
                    .unwrap_or_else(|| panic!("{label} must take fast path"));
                assert_eq!(got, expected, "{label} xor={xor_mask:#x} diverged");
            }
            // Truncation pass
            for cut in 0..=raw.len() {
                let slice = &raw[..cut];
                if let Some(fast) = try_decode_jbig2_generic_packed(slice, 65, 24, 0xFF, &no_stop) {
                    let expected = ref_jbig2_packed(slice, 65, 24, 0xFF);
                    assert_eq!(Some(fast), expected, "{label} cut={cut} diverged");
                }
            }
            // 300 bit-flip mutations
            let mut mut_buf = raw.to_vec();
            for trial in 0..300usize {
                mut_buf.copy_from_slice(raw);
                let idx = (next_u32() as usize) % mut_buf.len();
                mut_buf[idx] ^= 1u8 << (next_u32() & 7);
                if let Some(fast) =
                    try_decode_jbig2_generic_packed(&mut_buf, 65, 24, 0xFF, &no_stop)
                {
                    let expected = ref_jbig2_packed(&mut_buf, 65, 24, 0xFF);
                    assert_eq!(Some(fast), expected, "{label} bit-flip {trial} diverged");
                }
            }
        }
    }

    #[test]
    fn pdf_ccitt_and_jbig2_variants_match_hayro_with_observable_fast_paths() {
        use crate::{SinglePageSlice, TileBackground};
        use hayro::hayro_interpret::{InterpreterSettings, RenderContent};
        use hayro::hayro_syntax::Pdf;
        use hayro::kurbo::Affine;
        use hayro::vello_cpu::color::palette::css::WHITE;
        use hayro::vello_cpu::peniko::ImageAlphaType;
        use hayro::vello_cpu::{
            Pixmap, RasterizerSettings, RenderContext, RenderSettings as VelloRenderSettings,
            Resources, TargetInit,
        };

        fn render_both(pdf_bytes: Vec<u8>, w: u32, h: u32) {
            assert!(!compare(pdf_bytes, w, h), "a whole picture");
        }

        /// Whether the picture lacks a part of its data.
        fn compare(pdf_bytes: Vec<u8>, w: u32, h: u32) -> bool {
            let matrix = [1.0, 0.0, 0.0, -1.0, 0.0, f64::from(h)];
            let mut slice = SinglePageSlice::open(pdf_bytes.clone()).unwrap();
            let (got, partial) = slice
                .render_tile(w, h, TileBackground::OpaqueWhite, matrix)
                .unwrap()
                .shown();

            let pdf = Pdf::new(std::sync::Arc::new(pdf_bytes)).unwrap();
            let cache = hayro::RenderCache::new();
            let interp = InterpreterSettings {
                render_content: RenderContent::PAGE,
                ..InterpreterSettings::default()
            };
            let settings = hayro::RenderSettings {
                force_image_interpolation: false,
                aliasing_threshold: None,
                hinting: true,
                glyph_caching: false,
            };
            let mut ctx = RenderContext::new_with(
                w as u16,
                h as u16,
                VelloRenderSettings {
                    num_threads: 0,
                    ..VelloRenderSettings::default()
                },
            );
            hayro::render_into(
                &pdf.pages()[0],
                &cache,
                &interp,
                &settings,
                &mut ctx,
                Affine::new(matrix),
            );
            ctx.flush();
            let mut pixmap = Pixmap::new(w as u16, h as u16);
            ctx.render_with(
                &mut pixmap,
                &mut Resources::new(),
                RasterizerSettings {
                    target_init: TargetInit::Clear(WHITE),
                    ..RasterizerSettings::default()
                },
            );
            let expected = pixmap.take_rgba8(ImageAlphaType::AlphaPremultiplied);
            assert_eq!(got, expected);
            partial
        }

        fn build_image_pdf(w: u32, h: u32, extra_dict: &str, stream: &[u8]) -> Vec<u8> {
            let content = format!("q {w} 0 0 {h} 0 0 cm /Im0 Do Q\n");
            let mut objs: Vec<Vec<u8>> = Vec::new();
            objs.push(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_vec());
            objs.push(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_vec());
            objs.push(
                format!(
                    "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>\nendobj\n"
                )
                .into_bytes(),
            );
            objs.push(
                format!(
                    "4 0 obj\n<< /Length {} >>\nstream\n{content}endstream\nendobj\n",
                    content.len()
                )
                .into_bytes(),
            );
            let mut im = format!(
                "5 0 obj\n<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /BitsPerComponent 1 {extra_dict} /Length {} >>\nstream\n",
                stream.len()
            )
            .into_bytes();
            im.extend_from_slice(stream);
            im.extend_from_slice(b"\nendstream\nendobj\n");
            objs.push(im);

            let mut buf = b"%PDF-1.4\n".to_vec();
            let mut offs = vec![0usize];
            for o in &objs {
                offs.push(buf.len());
                buf.extend_from_slice(o);
            }
            let xref = buf.len();
            buf.extend_from_slice(
                format!("xref\n0 {}\n0000000000 65535 f \n", offs.len()).as_bytes(),
            );
            for off in &offs[1..] {
                buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
            }
            buf.extend_from_slice(
                format!(
                    "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                    offs.len()
                )
                .as_bytes(),
            );
            buf
        }

        // 1. CCITT Group 4 (K < 0) parameter matrix: EncodedByteAlign, BlackIs1, EndOfBlock,
        //    Rows-mismatch (< height, == height, > height, == 0), Decode [0 1] vs [1 0].
        let w = 65u32;
        let h = 16u32;
        let rows_bits: Vec<Vec<u8>> = (0..h as usize)
            .map(|y| {
                let mut r = vec![if y % 3 == 0 { 0xA5 } else { 0x3C }; 9];
                r[8] &= 0x80;
                r
            })
            .collect();
        for &align in &[false, true] {
            for &eofb in &[false, true] {
                let g4 = encode_group4_test(&rows_bits, w, align, eofb);
                for &black_is_1 in &[false, true] {
                    for &rows_param in &[0u32, h - 4, h, h + 6] {
                        for decode_arr in ["", "/Decode [1 0]"] {
                            let before_hits = FAST_CCITT_HITS.load(Ordering::Relaxed);
                            let dict = format!(
                                "/ColorSpace /DeviceGray /Filter /CCITTFaxDecode {decode_arr} /DecodeParms << /K -1 /Columns {w} /Rows {rows_param} /EncodedByteAlign {align} /BlackIs1 {black_is_1} /EndOfBlock {eofb} >>"
                            );
                            render_both(build_image_pdf(w, h, &dict, &g4), 47, 13);
                            let after_hits = FAST_CCITT_HITS.load(Ordering::Relaxed);
                            assert!(
                                after_hits > before_hits,
                                "G4 matrix case (align={align}, eofb={eofb}, b1={black_is_1}, rows={rows_param}) did not hit fast path"
                            );
                        }
                    }
                }
            }
        }

        // 1b. CCITT Group 4 ImageMask stencil (BlackIs1 false/true, Decode default & [1 0])
        //     and EndOfLine true fallback.
        let g4_stencil = encode_group4_test(&rows_bits, w, false, true);
        for &black_is_1 in &[false, true] {
            for decode_arr in ["", "/Decode [1 0]"] {
                let before_hits = FAST_CCITT_HITS.load(Ordering::Relaxed);
                let dict = format!(
                    "/ImageMask true /Filter /CCITTFaxDecode {decode_arr} /DecodeParms << /K -1 /Columns {w} /Rows {h} /BlackIs1 {black_is_1} /EndOfBlock true >>"
                );
                render_both(build_image_pdf(w, h, &dict, &g4_stencil), 47, 13);
                assert!(
                    FAST_CCITT_HITS.load(Ordering::Relaxed) > before_hits,
                    "G4 stencil (b1={black_is_1}, decode={decode_arr}) did not hit fast path"
                );
            }
        }
        // EndOfLine true with leading EOL prefix must fall back cleanly & match hayro.
        let mut g4_with_eol = vec![0x00u8, 0x10]; // 12-bit EOL (000000000001) + 4 pad bits -> triggers fallback
        g4_with_eol.extend_from_slice(&g4_stencil);
        let before_eol_fb = FAST_CCITT_FALLBACKS.load(Ordering::Relaxed);
        let partial = compare(
            build_image_pdf(
                w,
                h,
                &format!(
                    "/ColorSpace /DeviceGray /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns {w} /Rows {h} /EndOfLine true >>"
                ),
                &g4_with_eol,
            ),
            47,
            13,
        );
        assert!(partial, "no row follows the stray line code");
        assert!(FAST_CCITT_FALLBACKS.load(Ordering::Relaxed) > before_eol_fb);

        // 4. Multi-tile large packed bilevel scan (> 512x512 output) exercises both
        //    per-tile ROI resampling (`use_packed_roi`) and zero-ULP `vello_cpu`
        //    whole-image fallback when a visible vector overlay is drawn on top.
        let (lw, lh) = (800u32, 600u32);
        let lstride = (lw as usize).div_ceil(8);
        let large_rows: Vec<Vec<u8>> = (0..lh as usize)
            .map(|y| {
                let mut r = vec![0u8; lstride];
                if (80..520).contains(&y) && (y % 4 != 0) {
                    for (x, b) in r.iter_mut().enumerate().skip(10).take(lstride - 20) {
                        *b = ((x.wrapping_mul(37) ^ y.wrapping_mul(19)) & 0xFF) as u8;
                    }
                }
                r
            })
            .collect();
        let large_g4 = encode_group4_test(&large_rows, lw, false, true);
        let build_large_pdf = |extra_ops: &str| {
            let content = format!("q 600 0 0 450 0 0 cm /Im0 Do Q\n{extra_ops}");
            let mut objs: Vec<Vec<u8>> = Vec::new();
            objs.push(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_vec());
            objs.push(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_vec());
            objs.push(
                b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 450] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>\nendobj\n".to_vec(),
            );
            objs.push(
                format!(
                    "4 0 obj\n<< /Length {} >>\nstream\n{content}endstream\nendobj\n",
                    content.len()
                )
                .into_bytes(),
            );
            let mut im = format!(
                "5 0 obj\n<< /Type /XObject /Subtype /Image /Width {lw} /Height {lh} /BitsPerComponent 1 /ColorSpace /DeviceGray /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns {lw} /Rows {lh} >> /Length {} >>\nstream\n",
                large_g4.len()
            )
            .into_bytes();
            im.extend_from_slice(&large_g4);
            im.extend_from_slice(b"\nendstream\nendobj\n");
            objs.push(im);
            let mut buf = b"%PDF-1.4\n".to_vec();
            let mut offs = vec![0usize];
            for o in &objs {
                offs.push(buf.len());
                buf.extend_from_slice(o);
            }
            let xref = buf.len();
            buf.extend_from_slice(
                format!("xref\n0 {}\n0000000000 65535 f \n", offs.len()).as_bytes(),
            );
            for off in &offs[1..] {
                buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
            }
            buf.extend_from_slice(
                format!(
                    "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                    offs.len()
                )
                .as_bytes(),
            );
            buf
        };
        for (label, extra_ops) in [
            ("pure-scan-roi", ""),
            (
                "scan-with-vector-overlay",
                "0.8 0.1 0.1 rg 200 150 180 120 re f\n",
            ),
        ] {
            let pdf_bytes = build_large_pdf(extra_ops);
            let mut slice = SinglePageSlice::open(pdf_bytes.clone()).unwrap();
            let pdf = Pdf::new(std::sync::Arc::new(pdf_bytes)).unwrap();
            let cache = hayro::RenderCache::new();
            let interp = InterpreterSettings {
                render_content: RenderContent::PAGE,
                ..InterpreterSettings::default()
            };
            let settings = hayro::RenderSettings {
                force_image_interpolation: false,
                aliasing_threshold: None,
                hinting: true,
                glyph_caching: false,
            };
            // Render as 256x256 tiles (tile_pixels = 65536, dst_pixels = 600*450 = 270000 > 262144).
            for ty in 0..2u32 {
                for tx in 0..3u32 {
                    let x0 = tx * 256;
                    let y0 = ty * 256;
                    let tw = 256.min(600 - x0);
                    let th = 256.min(450 - y0);
                    let m = [1.0, 0.0, 0.0, -1.0, -(x0 as f64), 450.0 - y0 as f64];
                    let got = slice
                        .render_tile(tw, th, TileBackground::OpaqueWhite, m)
                        .and_then(crate::Rendered::complete)
                        .unwrap();
                    let mut ctx = RenderContext::new_with(
                        tw as u16,
                        th as u16,
                        VelloRenderSettings {
                            num_threads: 0,
                            ..VelloRenderSettings::default()
                        },
                    );
                    hayro::render_into(
                        &pdf.pages()[0],
                        &cache,
                        &interp,
                        &settings,
                        &mut ctx,
                        Affine::new(m),
                    );
                    ctx.flush();
                    let mut pixmap = Pixmap::new(tw as u16, th as u16);
                    ctx.render_with(
                        &mut pixmap,
                        &mut Resources::new(),
                        RasterizerSettings {
                            target_init: TargetInit::Clear(WHITE),
                            ..RasterizerSettings::default()
                        },
                    );
                    let expected = pixmap.take_rgba8(ImageAlphaType::AlphaPremultiplied);
                    assert_eq!(
                        got, expected,
                        "{label} tile ({tx},{ty}) diverged from stock hayro"
                    );
                }
            }
        }

        // 2. CCITT Group 3 1D (K = 0) and Group 3 2D (K = 2) -> must fall back cleanly & match hayro!
        // Group 3 1D: 8px wide, 2 rows: row0 = 8 white (10011), row1 = 0 white (00110101) + 8 black (000101).
        // Group 3 2D (K = 2): EOL (000000000001) + tag 1 (1D) + row0 (8 white: 10011) + EOL + tag 0 (2D) + V(0) (1).
        let g3_1d = [0b1001_1001u8, 0b1010_1000, 0b1010_0000];
        let before_fb = FAST_CCITT_FALLBACKS.load(Ordering::Relaxed);
        render_both(
            build_image_pdf(
                8,
                2,
                "/ColorSpace /DeviceGray /Filter /CCITTFaxDecode /DecodeParms << /K 0 /Columns 8 /Rows 2 /EndOfBlock false >>",
                &g3_1d,
            ),
            8,
            2,
        );
        assert!(FAST_CCITT_FALLBACKS.load(Ordering::Relaxed) > before_fb);

        // G3 2D (K = 2): EOL(12) + 1(1) + 8W(10011) + EOL(12) + 0(1) + V0(1)
        // Bits: 00000000 00011100 11000000 00000101
        let g3_2d = [0x00u8, 0x1c, 0xc0, 0x05];
        let before_fb2 = FAST_CCITT_FALLBACKS.load(Ordering::Relaxed);
        render_both(
            build_image_pdf(
                8,
                2,
                "/ColorSpace /DeviceGray /Filter /CCITTFaxDecode /DecodeParms << /K 2 /Columns 8 /Rows 2 /EndOfLine true /EndOfBlock false >>",
                &g3_2d,
            ),
            8,
            2,
        );
        assert!(FAST_CCITT_FALLBACKS.load(Ordering::Relaxed) > before_fb2);

        // 3. JBIG2 arithmetic Template 0 (tpgdon=false & true) through full PDF tile path.
        const JBIG2_T0: &[u8] = &[
            0x00, 0x00, 0x00, 0x00, 0x30, 0x00, 0x01, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00,
            0x41, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x26, 0x00, 0x01, 0x00, 0x00, 0x00, 0x61, 0x00,
            0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x03, 0xff, 0xfd, 0xff, 0x02, 0xfe, 0xfe, 0xfe, 0x9f, 0x9d, 0x5e,
            0xdc, 0xaf, 0xc6, 0xd1, 0xca, 0xea, 0x42, 0x3a, 0xca, 0x47, 0xe6, 0xe3, 0x71, 0x33,
            0x0b, 0x64, 0x3d, 0x9a, 0x1a, 0xc9, 0xb5, 0xd2, 0x53, 0x64, 0x31, 0x55, 0x5e, 0xe6,
            0x94, 0x6a, 0x0e, 0x38, 0xf8, 0xf8, 0x86, 0xd0, 0x02, 0x62, 0x5b, 0x38, 0xad, 0xdb,
            0xf5, 0x8f, 0x2a, 0xec, 0x1c, 0x57, 0x8e, 0xe0, 0x00, 0xfd, 0xa7, 0x46, 0x6f, 0x7c,
            0x9d, 0xcf, 0x80, 0xd9, 0x7a, 0x60, 0xc4, 0xab, 0x45, 0x0b, 0xff, 0xac,
        ];
        const JBIG2_T0_TPGD: &[u8] = &[
            0x00, 0x00, 0x00, 0x00, 0x30, 0x00, 0x01, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00,
            0x41, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x26, 0x00, 0x01, 0x00, 0x00, 0x00, 0x5d, 0x00,
            0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x08, 0x03, 0xff, 0xfd, 0xff, 0x02, 0xfe, 0xfe, 0xfe, 0xa7, 0x6f, 0xb8,
            0x75, 0xd9, 0xee, 0x9d, 0xe9, 0xc5, 0x01, 0x21, 0x4b, 0xe4, 0x2e, 0x37, 0x13, 0x30,
            0xb6, 0x6c, 0x61, 0x68, 0xd4, 0x4d, 0xae, 0x92, 0xb7, 0x18, 0x45, 0x55, 0x7b, 0x9a,
            0x51, 0xa8, 0x38, 0xeb, 0xb8, 0xe2, 0x09, 0x73, 0xb9, 0x68, 0x33, 0xe9, 0x43, 0x17,
            0x3c, 0xc1, 0xbf, 0x2b, 0xb8, 0xc0, 0xd1, 0x78, 0xa3, 0x94, 0xe7, 0x9f, 0xac, 0x1d,
            0xf5, 0xa6, 0xbf, 0x2b, 0x60, 0x68, 0xff, 0xac,
        ];
        for stream in [JBIG2_T0, JBIG2_T0_TPGD] {
            for dict in [
                "/ColorSpace /DeviceGray /Filter /JBIG2Decode",
                "/ColorSpace /DeviceGray /Filter /JBIG2Decode /Decode [1 0]",
                "/ImageMask true /Filter /JBIG2Decode",
                "/ImageMask true /Filter /JBIG2Decode /Decode [1 0]",
            ] {
                let before_j = FAST_JBIG2_HITS.load(Ordering::Relaxed);
                render_both(build_image_pdf(65, 24, dict, stream), 51, 19);
                assert!(
                    FAST_JBIG2_HITS.load(Ordering::Relaxed) > before_j,
                    "JBIG2 generic PDF ({dict}) did not hit fast path"
                );
            }
        }
    }

    #[test]
    fn packed_bilevel_simd_hermite_matches_pic_scale_bit_for_bit() {
        let scaler = Scaler::new(ResamplingFunction::Hermite);
        let level = Level::new();
        let cache = RefCell::new(HermiteWeightsCache::default());
        let edge = HermiteWeights::new(
            17,
            Axis {
                start: 0.,
                length: 16.55,
            },
            false,
        )
        .unwrap();
        assert!(edge.uniform_span_exact);
        for v in 0..=255 {
            let mut row = [0; 17];
            convolve_horiz_u8_row_range(&[v; 17], &mut row, &edge, 0, 17);
            assert_eq!(row, [v; 17]);
        }
        let mut seed = 0xfeed_faceu32;
        let mut next_u8 = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed & 0xFF) as u8
        };

        // Cover 200% (ks=3), fit-width (ks=6), narrow (ks=2), wide thumbnail (ks=16+),
        // non-byte-aligned source widths, and non-byte-aligned ROI crops.
        for &(sw, sh, dw, dh, crop) in &[
            (257u32, 311u32, 204u32, 247u32, None),
            (257, 311, 101, 123, None),
            (257, 311, 204, 247, Some((13u32, 17u32, 119u32, 141u32))),
            (257, 311, 101, 123, Some((7, 5, 79, 97))),
            (300, 200, 300, 77, Some((11, 3, 211, 71))),
            (300, 200, 19, 13, None),
            (131, 97, 97, 73, Some((0, 0, 97, 73))),
        ] {
            let stride = (sw as usize).div_ceil(8);
            let tail_mask = 0xFFu8 << ((8 - sw % 8) % 8);
            let mut packed_data = vec![0u8; stride * sh as usize];
            for y in 0..sh as usize {
                let row = &mut packed_data[y * stride..(y + 1) * stride];
                match y % 5 {
                    0 => {}
                    1 => row.fill(0xFF),
                    _ => {
                        for b in row.iter_mut() {
                            *b = next_u8();
                        }
                    }
                }
                row[stride - 1] &= tail_mask;
            }
            let packed = PackedBilevel {
                data: packed_data,
                width: sw,
                height: sh,
                stride,
                interpolate: false,
                scale_factors: (1.0, 1.0),
            };
            // Reference 8-bit luma expansion + pic-scale Hermite
            let mut luma = vec![0u8; (sw * sh) as usize];
            for y in 0..sh as usize {
                let row = &packed.data[y * stride..(y + 1) * stride];
                for x in 0..sw as usize {
                    if ((row[x >> 3] >> (7 - (x & 7))) & 1) != 0 {
                        luma[y * sw as usize + x] = 255;
                    }
                }
            }
            let mut expected = vec![0u8; (dw * dh) as usize];
            let plan = scaler
                .plan_planar_resampling(
                    ImageSize::new(sw as usize, sh as usize),
                    ImageSize::new(dw as usize, dh as usize),
                )
                .unwrap();
            plan.resample(
                &ImageStore::<u8, 1>::from_slice(&luma, sw as usize, sh as usize).unwrap(),
                &mut ImageStoreMut::<u8, 1>::from_slice(&mut expected, dw as usize, dh as usize)
                    .unwrap(),
            )
            .unwrap();

            let got = resample_packed_bilevel_hermite_region(
                level,
                &cache,
                &packed,
                (dw.into(), dh.into()),
                crop,
                &Stop::default(),
            )
            .unwrap();
            let (x0, y0, x1, y1) = match crop {
                Some((a, b, c, d)) => (a as usize, b as usize, c as usize, d as usize),
                None => (0, 0, dw as usize, dh as usize),
            };
            let cw = x1 - x0;
            for (oy, y) in (y0..y1).enumerate() {
                assert_eq!(
                    &got[oy * cw..(oy + 1) * cw],
                    &expected[y * dw as usize + x0..y * dw as usize + x1],
                    "packed bilevel SIMD Hermite mismatch ({sw}x{sh}->{dw}x{dh}, crop={crop:?}) row {y}"
                );
            }
        }
    }
}
