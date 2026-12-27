//! EVB: fast safe-Rust single-page JBIG2 generic region decoder directly into
//! packed 1-bit rows (`PackedBilevel` layout).
//!
//! Covers the common PDF lossless generic-region subset (no `/JBIG2Globals`,
//! page info segment + immediate generic region covering the full page using
//! either MMR or arithmetic Template 0 with nominal AT pixels and `0xFF 0xAC`
//! termination). Any other JBIG2 segment type, symbol dictionary, custom AT
//! pixel, non-Template-0, or truncated stream returns `None` so the caller
//! falls back to `hayro_jbig2::Page::decode` bit-for-bit.

use super::ccitt_fast::try_decode_group4_packed;
use hayro_interpret::Stop;

const PAGE_INFORMATION: u8 = 48;
const END_OF_PAGE: u8 = 49;
const END_OF_FILE: u8 = 51;
const IMMEDIATE_GENERIC_REGION: u8 = 38;
const IMMEDIATE_LOSSLESS_GENERIC_REGION: u8 = 39;

const PAGE_INFORMATION_LENGTH: usize = 19;
const GENERIC_REGION_BASE_HEADER_LENGTH: usize = 18;
const GENERIC_REGION_HEADER_LENGTH: usize = 26;
const NOMINAL_AT: [u8; 8] = [3, 0xff, 0xfd, 0xff, 2, 0xfe, 0xfe, 0xfe];

const CONTEXT_COUNT: usize = 1 << 16;
const TPGD_CONTEXT: u16 = 0x9b25;
const MAX_FLUSH_STUFFED_BYTES: u32 = 2;

const PACKED_MASK: u32 = 0x7f;

/// Pre-packed MQ entry stored directly in `contexts[ctx]`:
/// `(qe << 16) | (state_idx << 1) | mps`.
/// On the ~90% MPS-no-renorm fast path, a single L1 load provides both
/// `qe16 = entry & 0xffff_0000` and `mps = entry & 1` without touching the
/// transition table.
#[derive(Clone, Copy)]
struct StateTransition {
    nmps_entry: u32,
    nlps_entry: u32,
}

const fn make_entry(state_idx: usize, mps: u8) -> u32 {
    let idx = if state_idx < BASE_STATES.len() {
        state_idx
    } else {
        46
    };
    let qe = BASE_STATES[idx].0 as u32;
    (qe << 16) | ((idx as u32) << 1) | (mps as u32)
}

const INITIAL_CTX_ENTRY: u32 = make_entry(0, 0);

const BASE_STATES: [(u16, u8, u8, bool); 47] = [
    (0x5601, 1, 1, true),
    (0x3401, 2, 6, false),
    (0x1801, 3, 9, false),
    (0x0ac1, 4, 12, false),
    (0x0521, 5, 29, false),
    (0x0221, 38, 33, false),
    (0x5601, 7, 6, true),
    (0x5401, 8, 14, false),
    (0x4801, 9, 14, false),
    (0x3801, 10, 14, false),
    (0x3001, 11, 17, false),
    (0x2401, 12, 18, false),
    (0x1c01, 13, 20, false),
    (0x1601, 29, 21, false),
    (0x5601, 15, 14, true),
    (0x5401, 16, 14, false),
    (0x5101, 17, 15, false),
    (0x4801, 18, 16, false),
    (0x3801, 19, 17, false),
    (0x3401, 20, 18, false),
    (0x3001, 21, 19, false),
    (0x2801, 22, 19, false),
    (0x2401, 23, 20, false),
    (0x2201, 24, 21, false),
    (0x1c01, 25, 22, false),
    (0x1801, 26, 23, false),
    (0x1601, 27, 24, false),
    (0x1401, 28, 25, false),
    (0x1201, 29, 26, false),
    (0x1101, 30, 27, false),
    (0x0ac1, 31, 28, false),
    (0x09c1, 32, 29, false),
    (0x08a1, 33, 30, false),
    (0x0521, 34, 31, false),
    (0x0441, 35, 32, false),
    (0x02a1, 36, 33, false),
    (0x0221, 37, 34, false),
    (0x0141, 38, 35, false),
    (0x0111, 39, 36, false),
    (0x0085, 40, 37, false),
    (0x0049, 41, 38, false),
    (0x0025, 42, 39, false),
    (0x0015, 43, 40, false),
    (0x0009, 44, 41, false),
    (0x0005, 45, 42, false),
    (0x0001, 45, 43, false),
    (0x5601, 46, 46, false),
];

const STATE_TRANSITIONS: [StateTransition; 128] = {
    let mut table = [StateTransition {
        nmps_entry: make_entry(46, 0),
        nlps_entry: make_entry(46, 0),
    }; 128];
    let mut i = 0;
    while i < 64 {
        let base_idx = if i < BASE_STATES.len() { i } else { 46 };
        let (_, nmps, nlps, switch) = BASE_STATES[base_idx];
        let lps_mps0 = if switch { 1 } else { 0 };
        let lps_mps1 = if switch { 0 } else { 1 };
        table[i * 2] = StateTransition {
            nmps_entry: make_entry(nmps as usize, 0),
            nlps_entry: make_entry(nlps as usize, lps_mps0),
        };
        table[i * 2 + 1] = StateTransition {
            nmps_entry: make_entry(nmps as usize, 1),
            nlps_entry: make_entry(nlps as usize, lps_mps1),
        };
        i += 1;
    }
    table
};

const INV_QE_TABLE: [u32; 64] = {
    let mut table = [0u32; 64];
    let mut i = 0;
    while i < 64 {
        let base_idx = if i < BASE_STATES.len() { i } else { 46 };
        let qe = BASE_STATES[base_idx].0 as u64;
        table[i] = if qe <= 1 {
            0
        } else {
            (((1u64 << 32) / qe) + 1) as u32
        };
        i += 1;
    }
    table
};

#[inline(always)]
fn div_by_qe(n: u32, state_idx: usize, qe: u32) -> u32 {
    if qe == 1 {
        n
    } else {
        (u64::from(n).wrapping_mul(u64::from(INV_QE_TABLE[state_idx])) >> 32) as u32
    }
}

struct MqDecoder<'a> {
    data: &'a [u8],
    byte_position: usize,
    c: u32,
    a: u32,
    ct: u8,
    stuffed: u32,
}

impl<'a> MqDecoder<'a> {
    fn new(data: &'a [u8]) -> Option<Self> {
        let &first = data.first()?;
        let mut decoder = Self {
            data,
            byte_position: 0,
            c: u32::from(first) << 16,
            a: 0x8000_0000,
            ct: 0,
            stuffed: 0,
        };
        decoder.byte_in();
        decoder.c <<= 7;
        decoder.ct = decoder.ct.wrapping_sub(7);
        Some(decoder)
    }

    #[inline(always)]
    fn decode_u16(&mut self, contexts: &mut [u32; 65536], context: u16) -> u8 {
        self.decode_entry(&mut contexts[usize::from(context)])
    }

    #[inline(always)]
    fn decode_entry(&mut self, entry_slot: &mut u32) -> u8 {
        let entry = *entry_slot;
        let qe16 = entry & 0xffff_0000;
        let a_sub = self.a.wrapping_sub(qe16);
        if ((a_sub as i32) < 0) & (self.c >= qe16) {
            self.a = a_sub;
            self.c = self.c.wrapping_sub(qe16);
            return (entry & 1) as u8;
        }
        let c_ge_qe = self.c >= qe16;
        let a_lt_qe = a_sub < qe16;
        if c_ge_qe {
            self.c = self.c.wrapping_sub(qe16);
        }
        let is_lps = c_ge_qe == a_lt_qe;
        let a = if c_ge_qe { a_sub } else { qe16 };
        let bit = ((entry & 1) as u8) ^ u8::from(is_lps);
        let tr = STATE_TRANSITIONS[(entry & PACKED_MASK) as usize];
        *entry_slot = if is_lps { tr.nlps_entry } else { tr.nmps_entry };
        let shift = a.leading_zeros() as u8;
        if shift <= self.ct {
            self.a = a.wrapping_shl(u32::from(shift));
            self.c = self.c.wrapping_shl(u32::from(shift));
            self.ct = self.ct.wrapping_sub(shift);
        } else {
            self.renormalize_refill(a, shift);
        }
        bit
    }

    #[inline(always)]
    fn decode_byte(
        &mut self,
        contexts: &mut [u32; 65536],
        mut ctx: u16,
        next_c1: u8,
        next_c2: u8,
    ) -> (u8, u16) {
        let mut a = self.a;
        let mut c = self.c;
        let mut ct = self.ct;
        let mut n1 = u16::from(next_c1) << 4;
        let mut n2 = next_c2;
        let mut out_byte = 0u8;
        for _ in 0..8 {
            let entry_slot = &mut contexts[usize::from(ctx)];
            let entry = *entry_slot;
            // Compute the next context's upper bits in parallel with the L1 load
            // and MQ subtraction so `ctx = ctx_base | bit` adds only 1 cycle.
            let ctx_base = ((ctx << 1) & 0xf7ee) | (n1 & 0x0800) | u16::from((n2 >> 3) & 0x10);
            n1 <<= 1;
            n2 <<= 1;
            let qe16 = entry & 0xffff_0000;
            let a_sub = a.wrapping_sub(qe16);
            let bit = if ((a_sub as i32) < 0) & (c >= qe16) {
                a = a_sub;
                c = c.wrapping_sub(qe16);
                (entry & 1) as u8
            } else {
                let c_ge_qe = c >= qe16;
                let a_lt_qe = a_sub < qe16;
                if c_ge_qe {
                    c = c.wrapping_sub(qe16);
                }
                let is_lps = c_ge_qe == a_lt_qe;
                let a_next = if c_ge_qe { a_sub } else { qe16 };
                let bit = ((entry & 1) as u8) ^ u8::from(is_lps);
                let tr = STATE_TRANSITIONS[(entry & PACKED_MASK) as usize];
                *entry_slot = if is_lps { tr.nlps_entry } else { tr.nmps_entry };
                let shift = a_next.leading_zeros() as u8;
                if shift <= ct {
                    a = a_next.wrapping_shl(u32::from(shift));
                    c = c.wrapping_shl(u32::from(shift));
                    ct = ct.wrapping_sub(shift);
                } else {
                    self.c = c;
                    self.ct = ct;
                    self.renormalize_refill(a_next, shift);
                    a = self.a;
                    c = self.c;
                    ct = self.ct;
                }
                bit
            };
            out_byte = (out_byte << 1) | bit;
            ctx = ctx_base | u16::from(bit);
        }
        self.a = a;
        self.c = c;
        self.ct = ct;
        (out_byte, ctx)
    }

    #[inline]
    fn decode_const_run(
        &mut self,
        entry_slot: &mut u32,
        expected_bit: u8,
        max_bits: usize,
    ) -> (usize, bool) {
        let mut decoded = 0usize;
        while decoded < max_bits {
            let entry = *entry_slot;
            if ((entry & 1) as u8) == expected_bit {
                let state_idx = ((entry >> 1) & 0x3f) as usize;
                let qe = entry >> 16;
                let avail = self.a.wrapping_sub(0x8000_0000).min(self.c) >> 16;
                let max_fast = div_by_qe(avail, state_idx, qe) as usize;
                if max_fast > 0 {
                    let step = max_bits.wrapping_sub(decoded).min(max_fast);
                    let delta = (step as u32).wrapping_mul(entry & 0xffff_0000);
                    self.a = self.a.wrapping_sub(delta);
                    self.c = self.c.wrapping_sub(delta);
                    decoded = decoded.wrapping_add(step);
                    continue;
                }
            }
            if self.decode_entry(entry_slot) != expected_bit {
                return (decoded, true);
            }
            decoded = decoded.wrapping_add(1);
        }
        (decoded, false)
    }

    #[inline(always)]
    fn renormalize_refill(&mut self, mut a: u32, mut rem: u8) {
        if self.ct > 0 {
            let step = self.ct;
            a = a.wrapping_shl(u32::from(step));
            self.c = self.c.wrapping_shl(u32::from(step));
            rem = rem.wrapping_sub(step);
            self.ct = 0;
        }
        loop {
            self.byte_in();
            if rem <= self.ct {
                a = a.wrapping_shl(u32::from(rem));
                self.c = self.c.wrapping_shl(u32::from(rem));
                self.ct = self.ct.wrapping_sub(rem);
                self.a = a;
                return;
            }
            let step = self.ct;
            a = a.wrapping_shl(u32::from(step));
            self.c = self.c.wrapping_shl(u32::from(step));
            rem = rem.wrapping_sub(step);
            self.ct = 0;
        }
    }

    #[inline(always)]
    fn byte_in(&mut self) {
        let pos = self.byte_position;
        let next_pos = pos.wrapping_add(1);
        if next_pos < self.data.len() && self.data[pos] != 0xff {
            self.byte_position = next_pos;
            self.c = self.c.wrapping_add(u32::from(self.data[next_pos]) << 8);
            self.ct = 8;
            return;
        }
        self.byte_in_special();
    }

    #[cold]
    #[inline(never)]
    fn byte_in_special(&mut self) {
        let current = self.data[self.byte_position];
        if current == 0xff {
            let next_pos = self.byte_position.wrapping_add(1);
            let next = self.data.get(next_pos).copied().unwrap_or(0xff);
            if next > 0x8f {
                self.stuffed = self.stuffed.wrapping_add(1);
                self.c = self.c.wrapping_add(0xff00);
                self.ct = 8;
            } else {
                self.byte_position = next_pos;
                self.c = self.c.wrapping_add(u32::from(next) << 9);
                self.ct = 7;
            }
        } else {
            self.byte_position = self.byte_position.wrapping_add(1);
            self.stuffed = self.stuffed.wrapping_add(1);
            self.c = self.c.wrapping_add(0xff00);
            self.ct = 8;
        }
    }
}

#[inline(always)]
fn read_u64_ne(slice: &[u8], offset: usize) -> u64 {
    let bytes: [u8; 8] = slice[offset..offset + 8].try_into().unwrap();
    u64::from_ne_bytes(bytes)
}

#[inline]
fn scan_zero_run_above(
    above0: &[u8],
    above1: &[u8],
    start: usize,
    full_bytes: usize,
    stride: usize,
) -> usize {
    let mut end = start + 1;
    while end + 8 <= full_bytes {
        let w = read_u64_ne(above0, end) | read_u64_ne(above1, end);
        if w != 0 {
            break;
        }
        end = end.wrapping_add(8);
    }
    if end > start + 1 {
        let n_a0 = if end < stride { above0[end] } else { 0 };
        let n_a1 = if end < stride { above1[end] } else { 0 };
        if (n_a0 & 0xe0) != 0 || (n_a1 & 0xf0) != 0 {
            return end - 1;
        }
    }
    while end < full_bytes {
        if above0[end] != 0 || above1[end] != 0 {
            break;
        }
        let n_a0 = if end + 1 < stride { above0[end + 1] } else { 0 };
        let n_a1 = if end + 1 < stride { above1[end + 1] } else { 0 };
        if (n_a0 & 0xe0) != 0 || (n_a1 & 0xf0) != 0 {
            break;
        }
        end = end.wrapping_add(1);
    }
    end
}

#[inline]
fn scan_one_run_above(
    above0: &[u8],
    above1: &[u8],
    start: usize,
    full_bytes: usize,
    stride: usize,
) -> usize {
    let mut end = start + 1;
    while end + 8 <= full_bytes {
        let w = read_u64_ne(above0, end) & read_u64_ne(above1, end);
        if w != u64::MAX {
            break;
        }
        end = end.wrapping_add(8);
    }
    if end > start + 1 {
        let n_a0 = if end < stride { above0[end] } else { 0 };
        let n_a1 = if end < stride { above1[end] } else { 0 };
        if (n_a0 & 0xe0) != 0xe0 || (n_a1 & 0xf0) != 0xf0 {
            return end - 1;
        }
    }
    while end < full_bytes {
        if above0[end] != 0xff || above1[end] != 0xff {
            break;
        }
        let n_a0 = if end + 1 < stride { above0[end + 1] } else { 0 };
        let n_a1 = if end + 1 < stride { above1[end + 1] } else { 0 };
        if (n_a0 & 0xe0) != 0xe0 || (n_a1 & 0xf0) != 0xf0 {
            break;
        }
        end = end.wrapping_add(1);
    }
    end
}

#[inline(always)]
fn initial_context(above0: &[u8], above1: &[u8]) -> u16 {
    (u16::from(above0[0] >> 5) << 11) | (u16::from(above1[0] >> 4) << 4)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn decode_row(
    coder: &mut MqDecoder<'_>,
    contexts: &mut [u32; CONTEXT_COUNT],
    above0: &[u8],
    above1: &[u8],
    current: &mut [u8],
    full_bytes: usize,
    tail_bits: usize,
    stride: usize,
) {
    let mut ctx = initial_context(above0, above1);
    let mut byte_idx = 0usize;
    let mut zero_above_end = 0usize;
    let mut ones_above_end = 0usize;
    while byte_idx < full_bytes {
        let next_a0 = if byte_idx + 1 < stride {
            above0[byte_idx + 1]
        } else {
            0
        };
        let next_a1 = if byte_idx + 1 < stride {
            above1[byte_idx + 1]
        } else {
            0
        };
        let next_c1 = (((u16::from(above0[byte_idx]) << 8) | u16::from(next_a0)) >> 5) as u8;
        let next_c2 = (((u16::from(above1[byte_idx]) << 8) | u16::from(next_a1)) >> 4) as u8;

        if ctx == 0 && next_c1 == 0 && next_c2 == 0 {
            let run_start = byte_idx;
            let run_end = if zero_above_end > byte_idx {
                zero_above_end
            } else {
                let end = scan_zero_run_above(above0, above1, byte_idx, full_bytes, stride);
                zero_above_end = end;
                end
            };
            let run_bytes = run_end - run_start;
            let (zero_bits, hit_one) = coder.decode_const_run(&mut contexts[0], 0, run_bytes << 3);
            if !hit_one {
                byte_idx = run_end;
                continue;
            }
            byte_idx = run_start + (zero_bits >> 3);
            let bit_in_byte = zero_bits & 7;
            let mut out_byte = 1u8;
            ctx = 1;
            for _ in (bit_in_byte + 1)..8 {
                let bit = coder.decode_u16(contexts, ctx);
                out_byte = (out_byte << 1) | bit;
                ctx = ((ctx << 1) & 0x000e) | u16::from(bit);
            }
            current[byte_idx] = out_byte;
            byte_idx = byte_idx.wrapping_add(1);
            continue;
        }

        if ctx == 0xffff && next_c1 == 0xff && next_c2 == 0xff {
            let run_start = byte_idx;
            let run_end = if ones_above_end > byte_idx {
                ones_above_end
            } else {
                let end = scan_one_run_above(above0, above1, byte_idx, full_bytes, stride);
                ones_above_end = end;
                end
            };
            let run_bytes = run_end - run_start;
            let (one_bits, hit_zero) =
                coder.decode_const_run(&mut contexts[0xffff], 1, run_bytes << 3);
            if !hit_zero {
                current[run_start..run_end].fill(0xff);
                byte_idx = run_end;
                continue;
            }
            let full_one_bytes = one_bits >> 3;
            if full_one_bytes > 0 {
                current[run_start..run_start + full_one_bytes].fill(0xff);
            }
            byte_idx = run_start + full_one_bytes;
            let bit_in_byte = one_bits & 7;
            let mut out_byte = (((1u16 << bit_in_byte) - 1) as u8) << 1;
            ctx = 0xfffe;
            for _ in (bit_in_byte + 1)..8 {
                let bit = coder.decode_u16(contexts, ctx);
                out_byte = (out_byte << 1) | bit;
                ctx = 0xfff0 | ((ctx << 1) & 0x000e) | u16::from(bit);
            }
            current[byte_idx] = out_byte;
            byte_idx = byte_idx.wrapping_add(1);
            continue;
        }

        let (out_byte, next_ctx) = coder.decode_byte(contexts, ctx, next_c1, next_c2);
        ctx = next_ctx;
        current[byte_idx] = out_byte;
        byte_idx = byte_idx.wrapping_add(1);
    }

    if tail_bits > 0 {
        let mut n1 = u16::from(above0[full_bytes] << 3) << 4;
        let mut n2 = above1[full_bytes] << 4;
        let mut out_byte = 0u8;
        for shift in (8 - tail_bits..8).rev() {
            let bit = coder.decode_u16(contexts, ctx);
            out_byte |= bit << shift;
            ctx = ((ctx << 1) & 0xf7ee)
                | (n1 & 0x0800)
                | u16::from((n2 >> 3) & 0x10)
                | u16::from(bit);
            n1 <<= 1;
            n2 <<= 1;
        }
        current[full_bytes] = out_byte;
    }
}

struct SegmentHeader {
    number: u32,
    segment_type: u8,
    page: u32,
}

fn read_u32(data: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = data.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_be_bytes(bytes))
}

fn read_segment(data: &[u8]) -> Option<(SegmentHeader, &[u8], &[u8])> {
    if data.len() < 11 {
        return None;
    }
    let number = read_u32(data, 0)?;
    let flags = data[4];
    let segment_type = flags & 0x3f;
    let page_size_four = (flags & 0x40) != 0;
    let deferred_non_retain = (flags & 0x80) != 0;
    if deferred_non_retain {
        return None;
    }
    let ref_byte = data[5];
    let ref_count = ref_byte >> 5;
    if ref_count != 0 || (ref_byte & 0x1f) != 0 {
        return None;
    }
    let mut cursor = 6usize;
    let page = if page_size_four {
        let value = read_u32(data, cursor)?;
        cursor += 4;
        value
    } else {
        let value = u32::from(*data.get(cursor)?);
        cursor += 1;
        value
    };
    let data_length = read_u32(data, cursor)?;
    cursor += 4;
    if data_length == u32::MAX {
        return None;
    }
    let data_length = usize::try_from(data_length).ok()?;
    let end = cursor.checked_add(data_length)?;
    let payload = data.get(cursor..end)?;
    Some((
        SegmentHeader {
            number,
            segment_type,
            page,
        },
        payload,
        &data[end..],
    ))
}

fn validate_trailing_segments(mut trailing: &[u8], mut previous_number: u32) -> bool {
    let mut saw_end_of_page = false;
    while !trailing.is_empty() {
        let Some((header, payload, rest)) = read_segment(trailing) else {
            return false;
        };
        if header.number <= previous_number || !payload.is_empty() {
            return false;
        }
        previous_number = header.number;
        match header.segment_type {
            END_OF_PAGE if !saw_end_of_page && header.page == 1 => saw_end_of_page = true,
            END_OF_FILE if header.page == 0 && rest.is_empty() => return true,
            _ => return false,
        }
        trailing = rest;
    }
    true
}

/// Fast path for embedded single-page lossless generic-region JBIG2 streams
/// (no `/JBIG2Globals`). Applies `xor_mask` (`0xFF` for default raster polarity,
/// `0x00` for stencil/inverted polarity) and clears unused trailing row bits.
pub(crate) fn try_decode_jbig2_generic_packed(
    raw: &[u8],
    width: u32,
    height: u32,
    xor_mask: u8,
    stop: &Stop,
) -> Option<Vec<u8>> {
    if stop.wanted() {
        return None;
    }
    let (page_header, page_data, remaining) = read_segment(raw)?;
    if page_header.segment_type != PAGE_INFORMATION
        || page_header.page != 1
        || page_data.len() != PAGE_INFORMATION_LENGTH
    {
        return None;
    }
    let page_width = read_u32(page_data, 0)?;
    let page_height = read_u32(page_data, 4)?;
    if page_width != width || page_height != height {
        return None;
    }
    // Page flags: bit 2 = default pixel value (must be 0 = white); accept lossless/lossy bit 0.
    let page_flags = page_data[16];
    if (page_flags & !0x01) != 0 || page_data[17..19] != [0, 0] {
        return None;
    }

    let (region_header, region_data, trailing) = read_segment(remaining)?;
    if region_header.number <= page_header.number
        || !matches!(
            region_header.segment_type,
            IMMEDIATE_GENERIC_REGION | IMMEDIATE_LOSSLESS_GENERIC_REGION
        )
        || region_header.page != 1
    {
        return None;
    }
    if !validate_trailing_segments(trailing, region_header.number) {
        return None;
    }
    if region_data.len() < GENERIC_REGION_BASE_HEADER_LENGTH {
        return None;
    }
    let region_width = read_u32(region_data, 0)?;
    let region_height = read_u32(region_data, 4)?;
    let x = read_u32(region_data, 8)?;
    let y = read_u32(region_data, 12)?;
    if (region_width, region_height) != (width, height) || x != 0 || y != 0 {
        return None;
    }
    // Combination operator must be OR (0) or REPLACE (4) with no color/reserved flags set.
    let region_flags = region_data[16];
    if region_flags != 0 && region_flags != 4 {
        return None;
    }

    let generic_flags = region_data[17];
    if generic_flags == 1 {
        // MMR generic region: JBIG2 white = 0, black = 1 -> white_byte = xor_mask.
        return try_decode_group4_packed(
            &region_data[GENERIC_REGION_BASE_HEADER_LENGTH..],
            width,
            height,
            false,
            xor_mask,
            stop,
        );
    }

    // Arithmetic Template 0 with nominal AT pixels (optional TPGDON bit 3).
    const TEMPLATE_MASK: u8 = 0x06;
    const TYPICAL_PREDICTION: u8 = 0x08;
    if (generic_flags & TEMPLATE_MASK) != 0
        || (generic_flags & !(TEMPLATE_MASK | TYPICAL_PREDICTION)) != 0
    {
        return None;
    }
    if region_data.len() < GENERIC_REGION_HEADER_LENGTH {
        return None;
    }
    if region_data[18..GENERIC_REGION_HEADER_LENGTH] != NOMINAL_AT {
        return None;
    }

    let arith_data = &region_data[GENERIC_REGION_HEADER_LENGTH..];
    if arith_data.len() < 2 || !arith_data.ends_with(&[0xff, 0xac]) {
        return None;
    }

    const MAX_FAST_PACKED_BYTES: usize = 16 * 1024 * 1024;
    const MAX_FAST_WIDTH: u32 = 131_072;
    if width == 0 || height == 0 || width > MAX_FAST_WIDTH {
        return None;
    }
    let stride = (width as usize).div_ceil(8);
    let total_bytes = stride.checked_mul(height as usize)?;
    if total_bytes > MAX_FAST_PACKED_BYTES {
        return None;
    }
    let mut coder = MqDecoder::new(arith_data)?;
    let mut contexts_vec = vec![INITIAL_CTX_ENTRY; CONTEXT_COUNT];
    let contexts: &mut [u32; CONTEXT_COUNT] = contexts_vec.as_mut_slice().try_into().ok()?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(total_bytes).ok()?;
    rows.resize(total_bytes, 0u8);
    let mut ltp = false;
    let typical_prediction = (generic_flags & TYPICAL_PREDICTION) != 0;
    let pixel_width = width as usize;
    let full_bytes = pixel_width >> 3;
    let tail_bits = pixel_width & 7;
    let zero_row = vec![0u8; stride];

    for row_y in 0..height as usize {
        if (row_y & 15) == 0 && stop.wanted() {
            return None;
        }
        if typical_prediction {
            ltp ^= coder.decode_u16(contexts, TPGD_CONTEXT) != 0;
        }
        let (before, current_and_after) = rows.split_at_mut(row_y * stride);
        if ltp {
            if row_y > 0 {
                current_and_after[..stride]
                    .copy_from_slice(&before[(row_y - 1) * stride..row_y * stride]);
            }
            continue;
        }
        let current = &mut current_and_after[..stride];
        let above0 = if row_y >= 2 {
            &before[(row_y - 2) * stride..(row_y - 1) * stride]
        } else {
            &zero_row
        };
        let above1 = if row_y >= 1 {
            &before[(row_y - 1) * stride..row_y * stride]
        } else {
            &zero_row
        };
        decode_row(
            &mut coder, contexts, above0, above1, current, full_bytes, tail_bits, stride,
        );
    }

    if stop.wanted() || coder.stuffed > MAX_FLUSH_STUFFED_BYTES {
        return None;
    }

    let padding_mask: u8 = !0u8 << ((8 - (pixel_width % 8)) % 8);
    if xor_mask != 0 {
        let xor_u64 = u64::from_ne_bytes([xor_mask; 8]);
        let (chunks, rem) = rows.as_chunks_mut::<8>();
        for (idx, c) in chunks.iter_mut().enumerate() {
            if (idx & 32_767) == 0 && stop.wanted() {
                return None;
            }
            *c = (u64::from_ne_bytes(*c) ^ xor_u64).to_ne_bytes();
        }
        for b in rem {
            *b ^= xor_mask;
        }
    }
    if padding_mask != 0xFF {
        for (idx, row) in rows.chunks_exact_mut(stride).enumerate() {
            if (idx & 255) == 0 && stop.wanted() {
                return None;
            }
            row[stride - 1] &= padding_mask;
        }
    }
    if stop.wanted() {
        return None;
    }

    Some(rows)
}
