//! EVB: fast safe-Rust CCITT Group 4 (T.6 / MMR) decoder directly into packed
//! 1-bit rows (`PackedBilevel` layout).
//!
//! Uses a 64-bit unaligned-reload bit buffer, 7-bit 2D mode LUT, consecutive
//! `V(0)` collapsing, L1-resident flat Huffman run LUTs (12-bit white / 13-bit
//! black), preallocated sentinel-terminated transition arrays, and L1-local
//! row bit-packing without upfront full-plane `0xFF` fills. Any malformed,
//! truncated, EOL-prefixed, or non-strict stream returns `None` so callers
//! fall back to `hayro_ccitt::decode` bit-for-bit.

use hayro_interpret::Stop;

const MODE_INVALID: u8 = 0;
const MODE_PASS: u8 = 1;
const MODE_HORIZ: u8 = 2;
const MODE_V0: u8 = 3;
const MODE_V1: u8 = 4;
const MODE_V2: u8 = 5;
const MODE_V3: u8 = 6;
const MODE_VM1: u8 = 7;
const MODE_VM2: u8 = 8;
const MODE_VM3: u8 = 9;
const MODE_EXT: u8 = 10;

/// Delta lookup indexed by `MODE_V1..=MODE_VM3`.
const MODE_DELTA: [i32; 16] = [0, 0, 0, 0, 1, 2, 3, -1, -2, -3, 0, 0, 0, 0, 0, 0];

/// Packed 7-bit Group 4 mode lookup table: `(kind << 4) | len`.
const MODE_LUT: [u8; 128] = {
    let mut table = [MODE_INVALID; 128];
    let codes: [(u8, u8, u8); 10] = [
        (0b1, 1, MODE_V0),
        (0b011, 3, MODE_V1),
        (0b010, 3, MODE_VM1),
        (0b001, 3, MODE_HORIZ),
        (0b0001, 4, MODE_PASS),
        (0b000011, 6, MODE_V2),
        (0b000010, 6, MODE_VM2),
        (0b0000011, 7, MODE_V3),
        (0b0000010, 7, MODE_VM3),
        (0b0000001, 7, MODE_EXT),
    ];
    let mut idx = 0;
    while idx < codes.len() {
        let (code, len, kind) = codes[idx];
        let shift = 7 - len;
        let base = (code as usize) << shift;
        let count = 1usize << shift;
        let packed = (kind << 4) | len;
        let mut i = 0;
        while i < count {
            table[base + i] = packed;
            i += 1;
        }
        idx += 1;
    }
    table
};

const WHITE_TERMINATING: [(u16, u8, u16); 64] = [
    (0, 8, 0b00110101),
    (1, 6, 0b000111),
    (2, 4, 0b0111),
    (3, 4, 0b1000),
    (4, 4, 0b1011),
    (5, 4, 0b1100),
    (6, 4, 0b1110),
    (7, 4, 0b1111),
    (8, 5, 0b10011),
    (9, 5, 0b10100),
    (10, 5, 0b00111),
    (11, 5, 0b01000),
    (12, 6, 0b001000),
    (13, 6, 0b000011),
    (14, 6, 0b110100),
    (15, 6, 0b110101),
    (16, 6, 0b101010),
    (17, 6, 0b101011),
    (18, 7, 0b0100111),
    (19, 7, 0b0001100),
    (20, 7, 0b0001000),
    (21, 7, 0b0010111),
    (22, 7, 0b0000011),
    (23, 7, 0b0000100),
    (24, 7, 0b0101000),
    (25, 7, 0b0101011),
    (26, 7, 0b0010011),
    (27, 7, 0b0100100),
    (28, 7, 0b0011000),
    (29, 8, 0b00000010),
    (30, 8, 0b00000011),
    (31, 8, 0b00011010),
    (32, 8, 0b00011011),
    (33, 8, 0b00010010),
    (34, 8, 0b00010011),
    (35, 8, 0b00010100),
    (36, 8, 0b00010101),
    (37, 8, 0b00010110),
    (38, 8, 0b00010111),
    (39, 8, 0b00101000),
    (40, 8, 0b00101001),
    (41, 8, 0b00101010),
    (42, 8, 0b00101011),
    (43, 8, 0b00101100),
    (44, 8, 0b00101101),
    (45, 8, 0b00000100),
    (46, 8, 0b00000101),
    (47, 8, 0b00001010),
    (48, 8, 0b00001011),
    (49, 8, 0b01010010),
    (50, 8, 0b01010011),
    (51, 8, 0b01010100),
    (52, 8, 0b01010101),
    (53, 8, 0b00100100),
    (54, 8, 0b00100101),
    (55, 8, 0b01011000),
    (56, 8, 0b01011001),
    (57, 8, 0b01011010),
    (58, 8, 0b01011011),
    (59, 8, 0b01001010),
    (60, 8, 0b01001011),
    (61, 8, 0b00110010),
    (62, 8, 0b00110011),
    (63, 8, 0b00110100),
];

const WHITE_MAKEUP: [(u16, u8, u16); 27] = [
    (64, 5, 0b11011),
    (128, 5, 0b10010),
    (192, 6, 0b010111),
    (256, 7, 0b0110111),
    (320, 8, 0b00110110),
    (384, 8, 0b00110111),
    (448, 8, 0b01100100),
    (512, 8, 0b01100101),
    (576, 8, 0b01101000),
    (640, 8, 0b01100111),
    (704, 9, 0b011001100),
    (768, 9, 0b011001101),
    (832, 9, 0b011010010),
    (896, 9, 0b011010011),
    (960, 9, 0b011010100),
    (1024, 9, 0b011010101),
    (1088, 9, 0b011010110),
    (1152, 9, 0b011010111),
    (1216, 9, 0b011011000),
    (1280, 9, 0b011011001),
    (1344, 9, 0b011011010),
    (1408, 9, 0b011011011),
    (1472, 9, 0b010011000),
    (1536, 9, 0b010011001),
    (1600, 9, 0b010011010),
    (1664, 6, 0b011000),
    (1728, 9, 0b010011011),
];

const BLACK_TERMINATING: [(u16, u8, u16); 64] = [
    (0, 10, 0b0000110111),
    (1, 3, 0b010),
    (2, 2, 0b11),
    (3, 2, 0b10),
    (4, 3, 0b011),
    (5, 4, 0b0011),
    (6, 4, 0b0010),
    (7, 5, 0b00011),
    (8, 6, 0b000101),
    (9, 6, 0b000100),
    (10, 7, 0b0000100),
    (11, 7, 0b0000101),
    (12, 7, 0b0000111),
    (13, 8, 0b00000100),
    (14, 8, 0b00000111),
    (15, 9, 0b000011000),
    (16, 10, 0b0000010111),
    (17, 10, 0b0000011000),
    (18, 10, 0b0000001000),
    (19, 11, 0b00001100111),
    (20, 11, 0b00001101000),
    (21, 11, 0b00001101100),
    (22, 11, 0b00000110111),
    (23, 11, 0b00000101000),
    (24, 11, 0b00000010111),
    (25, 11, 0b00000011000),
    (26, 12, 0b000011001010),
    (27, 12, 0b000011001011),
    (28, 12, 0b000011001100),
    (29, 12, 0b000011001101),
    (30, 12, 0b000001101000),
    (31, 12, 0b000001101001),
    (32, 12, 0b000001101010),
    (33, 12, 0b000001101011),
    (34, 12, 0b000011010010),
    (35, 12, 0b000011010011),
    (36, 12, 0b000011010100),
    (37, 12, 0b000011010101),
    (38, 12, 0b000011010110),
    (39, 12, 0b000011010111),
    (40, 12, 0b000001101100),
    (41, 12, 0b000001101101),
    (42, 12, 0b000011011010),
    (43, 12, 0b000011011011),
    (44, 12, 0b000001010100),
    (45, 12, 0b000001010101),
    (46, 12, 0b000001010110),
    (47, 12, 0b000001010111),
    (48, 12, 0b000001100100),
    (49, 12, 0b000001100101),
    (50, 12, 0b000001010010),
    (51, 12, 0b000001010011),
    (52, 12, 0b000000100100),
    (53, 12, 0b000000110111),
    (54, 12, 0b000000111000),
    (55, 12, 0b000000100111),
    (56, 12, 0b000000101000),
    (57, 12, 0b000001011000),
    (58, 12, 0b000001011001),
    (59, 12, 0b000000101011),
    (60, 12, 0b000000101100),
    (61, 12, 0b000001011010),
    (62, 12, 0b000001100110),
    (63, 12, 0b000001100111),
];

const BLACK_MAKEUP: [(u16, u8, u16); 27] = [
    (64, 10, 0b0000001111),
    (128, 12, 0b000011001000),
    (192, 12, 0b000011001001),
    (256, 12, 0b000001011011),
    (320, 12, 0b000000110011),
    (384, 12, 0b000000110100),
    (448, 12, 0b000000110101),
    (512, 13, 0b0000001101100),
    (576, 13, 0b0000001101101),
    (640, 13, 0b0000001001010),
    (704, 13, 0b0000001001011),
    (768, 13, 0b0000001001100),
    (832, 13, 0b0000001001101),
    (896, 13, 0b0000001110010),
    (960, 13, 0b0000001110011),
    (1024, 13, 0b0000001110100),
    (1088, 13, 0b0000001110101),
    (1152, 13, 0b0000001110110),
    (1216, 13, 0b0000001110111),
    (1280, 13, 0b0000001010010),
    (1344, 13, 0b0000001010011),
    (1408, 13, 0b0000001010100),
    (1472, 13, 0b0000001010101),
    (1536, 13, 0b0000001011010),
    (1600, 13, 0b0000001011011),
    (1664, 13, 0b0000001100100),
    (1728, 13, 0b0000001100101),
];

const COMMON_MAKEUP: [(u16, u8, u16); 13] = [
    (1792, 11, 0b00000001000),
    (1856, 11, 0b00000001100),
    (1920, 11, 0b00000001101),
    (1984, 12, 0b000000010010),
    (2048, 12, 0b000000010011),
    (2112, 12, 0b000000010100),
    (2176, 12, 0b000000010101),
    (2240, 12, 0b000000010110),
    (2304, 12, 0b000000010111),
    (2368, 12, 0b000000011100),
    (2432, 12, 0b000000011101),
    (2496, 12, 0b000000011110),
    (2560, 12, 0b000000011111),
];

const fn build_flat_run_lut<const BITS: u8, const LEN: usize>(
    terminating: &[(u16, u8, u16)],
    makeup: &[(u16, u8, u16)],
) -> [u16; LEN] {
    let mut lut = [0u16; LEN];
    let groups: [&[(u16, u8, u16)]; 3] = [terminating, makeup, &COMMON_MAKEUP];
    let mut g = 0;
    while g < groups.len() {
        let entries = groups[g];
        let mut i = 0;
        while i < entries.len() {
            let (val, len, code) = entries[i];
            assert!(len >= 1 && len <= BITS);
            assert!(val < 4096);
            let packed = (val << 4) | (len as u16);
            let shift = BITS - len;
            let base = (code as usize) << shift;
            let count = 1usize << shift;
            let mut j = 0;
            while j < count {
                lut[base + j] = packed;
                j += 1;
            }
            i += 1;
        }
        g += 1;
    }
    lut
}

/// Single-level 12-bit white Huffman LUT (8 KiB, L1d-resident, zero ext branch).
const WHITE_LUT: [u16; 4096] = build_flat_run_lut::<12, 4096>(&WHITE_TERMINATING, &WHITE_MAKEUP);
/// Single-level 13-bit black Huffman LUT (16 KiB, L1d-resident, zero ext branch).
const BLACK_LUT: [u16; 8192] = build_flat_run_lut::<13, 8192>(&BLACK_TERMINATING, &BLACK_MAKEUP);

struct Group4BitReader<'a> {
    data: &'a [u8],
    buf: u64,
    bits: u32,
    buf_end_bit: usize,
}

impl<'a> Group4BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        let mut reader = Self {
            data,
            buf: 0,
            bits: 0,
            buf_end_bit: 0,
        };
        reader.refill();
        reader
    }

    /// Reloads 57..=64 fresh MSB-aligned bits in a single 64-bit load whenever
    /// at least 8 bytes remain in `data`.
    #[inline(always)]
    fn refill(&mut self) {
        let bit_pos = self.buf_end_bit.wrapping_sub(self.bits as usize);
        let byte_idx = bit_pos >> 3;
        let bit_off = (bit_pos & 7) as u32;
        if byte_idx.wrapping_add(8) <= self.data.len() {
            let word = u64::from_be_bytes([
                self.data[byte_idx],
                self.data[byte_idx.wrapping_add(1)],
                self.data[byte_idx.wrapping_add(2)],
                self.data[byte_idx.wrapping_add(3)],
                self.data[byte_idx.wrapping_add(4)],
                self.data[byte_idx.wrapping_add(5)],
                self.data[byte_idx.wrapping_add(6)],
                self.data[byte_idx.wrapping_add(7)],
            ]);
            self.buf = word.wrapping_shl(bit_off);
            self.bits = 64u32.wrapping_sub(bit_off);
            self.buf_end_bit = byte_idx.wrapping_add(8) << 3;
            return;
        }
        self.refill_tail(byte_idx, bit_off);
    }

    #[cold]
    #[inline(never)]
    fn refill_tail(&mut self, byte_idx: usize, bit_off: u32) {
        let len = self.data.len();
        if byte_idx >= len {
            self.buf = 0;
            self.bits = 0;
            self.buf_end_bit = len << 3;
            return;
        }
        let rem = len.wrapping_sub(byte_idx);
        let mut word = 0u64;
        let mut i = 0usize;
        while i < rem {
            word |= u64::from(self.data[byte_idx.wrapping_add(i)])
                << (56u32.wrapping_sub((i as u32) << 3));
            i = i.wrapping_add(1);
        }
        self.buf = word.wrapping_shl(bit_off);
        self.bits = ((rem as u32) << 3).wrapping_sub(bit_off);
        self.buf_end_bit = len << 3;
    }

    /// Consumes `n < 64` bits from the top of `self.buf`.
    #[inline(always)]
    fn consume(&mut self, n: u32) {
        self.buf = self.buf.wrapping_shl(n);
        self.bits = self.bits.wrapping_sub(n);
    }

    /// Consumes `n <= 64` bits (used by `V(0)` collapsing where `n` can be 64).
    #[inline(always)]
    fn consume_up_to_64(&mut self, n: u32) {
        self.buf = if n >= 64 { 0 } else { self.buf.wrapping_shl(n) };
        self.bits = self.bits.wrapping_sub(n);
    }

    #[inline(always)]
    fn align_byte(&mut self) {
        let rem = self.bits & 7;
        if rem != 0 {
            self.consume(rem);
        }
    }

    #[inline(always)]
    fn decode_white_run(&mut self, max_run: u32) -> Option<u32> {
        let mut total = 0u32;
        loop {
            if self.bits < 12 {
                self.refill();
            }
            let entry = WHITE_LUT[(self.buf >> 52) as usize];
            let len = u32::from(entry & 0x0f);
            if len == 0 || self.bits < len {
                return None;
            }
            self.consume(len);
            let run = u32::from(entry >> 4);
            total = total.wrapping_add(run);
            if total > max_run {
                return None;
            }
            if run < 64 {
                return Some(total);
            }
        }
    }

    #[inline(always)]
    fn decode_black_run(&mut self, max_run: u32) -> Option<u32> {
        let mut total = 0u32;
        loop {
            if self.bits < 13 {
                self.refill();
            }
            let entry = BLACK_LUT[(self.buf >> 51) as usize];
            let len = u32::from(entry & 0x0f);
            if len == 0 || self.bits < len {
                return None;
            }
            self.consume(len);
            let run = u32::from(entry >> 4);
            total = total.wrapping_add(run);
            if total > max_run {
                return None;
            }
            if run < 64 {
                return Some(total);
            }
        }
    }
}

#[inline(always)]
fn set_bit_span(row: &mut [u8], start: usize, end: usize) {
    let start_byte = start >> 3;
    let end_minus_one = end.wrapping_sub(1);
    let end_byte = end_minus_one >> 3;
    let head_mask = 0xFFu8.wrapping_shr((start & 7) as u32);
    let tail_mask = 0xFFu8.wrapping_shl(7u32.wrapping_sub((end_minus_one & 7) as u32));
    if start_byte == end_byte {
        row[start_byte] |= head_mask & tail_mask;
    } else {
        row[start_byte] |= head_mask;
        let mid_start = start_byte.wrapping_add(1);
        if mid_start < end_byte {
            row[mid_start..end_byte].fill(0xFF);
        }
        row[end_byte] |= tail_mask;
    }
}

#[inline(always)]
fn clear_bit_span(row: &mut [u8], start: usize, end: usize) {
    let start_byte = start >> 3;
    let end_minus_one = end.wrapping_sub(1);
    let end_byte = end_minus_one >> 3;
    let head_mask = !0xFFu8.wrapping_shr((start & 7) as u32);
    let tail_mask = !0xFFu8.wrapping_shl(7u32.wrapping_sub((end_minus_one & 7) as u32));
    if start_byte == end_byte {
        row[start_byte] &= head_mask | tail_mask;
    } else {
        row[start_byte] &= head_mask;
        let mid_start = start_byte.wrapping_add(1);
        if mid_start < end_byte {
            row[mid_start..end_byte].fill(0x00);
        }
        row[end_byte] &= tail_mask;
    }
}

/// Hard byte cap for fast-path packed bitmap allocations (16 MiB = 128 MP @ 1 bpp).
const MAX_FAST_PACKED_BYTES: usize = 16 * 1024 * 1024;
/// Hard width cap so per-row transition buffers stay bounded (< 512 KiB).
const MAX_FAST_WIDTH: u32 = 131_072;

/// Fast path for strict, well-formed CCITT Group 4 (`K < 0`) streams.
///
/// Produces bit-identical packed rows (`white_byte` = `0xFF` or `0x00`, trailing
/// padding bits in the final byte of each row cleared to `0`) matching
/// `hayro_ccitt` and `BitPackDecoder`, returning `None` on any EOL/EOFB-in-stream,
/// truncation, or degenerate code so the caller falls back to `hayro_ccitt::decode`.
pub(crate) fn try_decode_group4_packed(
    data: &[u8],
    columns: u32,
    rows: u32,
    rows_are_byte_aligned: bool,
    white_byte: u8,
    stop: &Stop,
) -> Option<Vec<u8>> {
    if stop.wanted()
        || columns == 0
        || rows == 0
        || columns > MAX_FAST_WIDTH
        || data.len() > (usize::MAX >> 4)
    {
        return None;
    }
    let width_usize = columns as usize;
    let width_i32 = columns as i32;
    let stride = width_usize.div_ceil(8);
    let total_bytes = stride.checked_mul(rows as usize)?;
    if total_bytes > MAX_FAST_PACKED_BYTES {
        return None;
    }
    let full_bytes = width_usize >> 3;
    let tail_bits = width_usize & 7;
    let tail_mask = if tail_bits == 0 {
        0xFFu8
    } else {
        0xFFu8.wrapping_shl(8u32.wrapping_sub(tail_bits as u32))
    };

    // Allocate zero-pages (avoids eager 1.95 MB 0xFF memset when white_byte == 0xFF).
    let mut output = Vec::new();
    output.try_reserve_exact(total_bytes).ok()?;
    output.resize(total_bytes, 0u8);
    let mut reader = Group4BitReader::new(data);

    // Preallocate bounded fixed-length transition buffers so inner loops never
    // check Vec capacity or spill registers for cold grow calls.
    let buf_cap = width_usize.wrapping_add(4);
    let mut ref_vec = Vec::new();
    ref_vec.try_reserve_exact(buf_cap).ok()?;
    ref_vec.resize(buf_cap, width_i32);
    let mut cur_vec = Vec::new();
    cur_vec.try_reserve_exact(buf_cap).ok()?;
    cur_vec.resize(buf_cap, width_i32);

    let mut ref_len = 0usize;

    for y in 0..rows as usize {
        if (y & 31) == 0 && stop.wanted() {
            return None;
        }
        let reference: &[i32] = &ref_vec;
        let current: &mut [i32] = &mut cur_vec;
        let mut cur_len = 0usize;
        let mut p = 0usize;
        let mut a0 = -1i32;
        let mut black = false;
        let mut last_pushed = -1i32;

        // If the row begins with a 7+ zero prefix (EOL/EOFB), defer to hayro_ccitt.
        if reader.bits < 24 {
            reader.refill();
        }
        if reader.bits == 0 || (reader.buf >> 57) == 0 {
            return None;
        }

        loop {
            if reader.bits < 24 {
                reader.refill();
            }
            if (reader.buf as i64) < 0 {
                if reader.bits == 0 {
                    return None;
                }
                while reference[p] <= a0 {
                    p = p.wrapping_add(2);
                }
                if p >= ref_len {
                    reader.consume(1);
                    break;
                }
                let ones = (!reader.buf).leading_zeros().min(reader.bits) as usize;
                if ones >= 2 {
                    let avail = ref_len.wrapping_sub(p);
                    if ones > avail {
                        if reference[p] <= last_pushed {
                            return None;
                        }
                        let dst_end = cur_len.wrapping_add(avail);
                        current[cur_len..dst_end].copy_from_slice(&reference[p..ref_len]);
                        cur_len = dst_end;
                        reader.consume_up_to_64(avail.wrapping_add(1) as u32);
                        break;
                    }
                    if reference[p] <= last_pushed {
                        return None;
                    }
                    let dst_end = cur_len.wrapping_add(ones);
                    let src_end = p.wrapping_add(ones);
                    current[cur_len..dst_end].copy_from_slice(&reference[p..src_end]);
                    cur_len = dst_end;
                    p = src_end;
                    last_pushed = reference[p.wrapping_sub(1)];
                    a0 = last_pushed;
                    black ^= (ones & 1) != 0;
                    reader.consume_up_to_64(ones as u32);
                    continue;
                }
                reader.consume(1);
                let a1 = reference[p];
                if a1 <= last_pushed {
                    return None;
                }
                last_pushed = a1;
                current[cur_len] = a1;
                cur_len = cur_len.wrapping_add(1);
                a0 = a1;
                p = p.wrapping_add(1);
                black = !black;
                continue;
            }

            let top7 = (reader.buf >> 57) as usize;
            let packed = MODE_LUT[top7];
            let kind = packed >> 4;
            let len = u32::from(packed & 0x0f);
            if kind == MODE_INVALID || kind == MODE_EXT || reader.bits < len {
                return None;
            }
            reader.consume(len);

            if kind >= MODE_V1 {
                let delta = MODE_DELTA[kind as usize];
                while reference[p] <= a0 {
                    p = p.wrapping_add(2);
                }
                let a1 = reference[p].wrapping_add(delta);
                if a1 <= a0 || a1 <= last_pushed || a1 > width_i32 {
                    return None;
                }
                if a1 == width_i32 {
                    break;
                }
                last_pushed = a1;
                current[cur_len] = a1;
                cur_len = cur_len.wrapping_add(1);
                a0 = a1;
                black = !black;
                if delta >= 0 {
                    p = p.wrapping_add(1);
                } else if p == 0 {
                    p = 1;
                } else {
                    p = p.wrapping_sub(1);
                    while p >= 2 && reference[p.wrapping_sub(2)] > a0 {
                        p = p.wrapping_sub(2);
                    }
                }
            } else if kind == MODE_HORIZ {
                let start = a0.max(0) as u32;
                let max_a0a1 = columns.wrapping_sub(start);
                let a0a1 = if black {
                    reader.decode_black_run(max_a0a1)?
                } else {
                    reader.decode_white_run(max_a0a1)?
                };
                let a1 = start.wrapping_add(a0a1);
                let max_a1a2 = columns.wrapping_sub(a1);
                let a1a2 = if black {
                    reader.decode_white_run(max_a1a2)?
                } else {
                    reader.decode_black_run(max_a1a2)?
                };
                let a2 = a1.wrapping_add(a1a2);
                if a0a1 == 0 {
                    if a0 >= 0 || a1a2 == 0 {
                        return None;
                    }
                    // Black pixel at column 0 at start of line.
                    current[cur_len] = 0;
                    cur_len = cur_len.wrapping_add(1);
                    if a2 < columns {
                        let a2_i = a2 as i32;
                        last_pushed = a2_i;
                        current[cur_len] = a2_i;
                        cur_len = cur_len.wrapping_add(1);
                        a0 = a2_i;
                    } else {
                        break;
                    }
                } else {
                    if a1 == columns {
                        if a1a2 != 0 {
                            return None;
                        }
                        break;
                    }
                    let a1_i = a1 as i32;
                    if a1_i <= last_pushed {
                        return None;
                    }
                    current[cur_len] = a1_i;
                    cur_len = cur_len.wrapping_add(1);
                    if a1a2 == 0 {
                        return None;
                    }
                    if a2 < columns {
                        let a2_i = a2 as i32;
                        last_pushed = a2_i;
                        current[cur_len] = a2_i;
                        cur_len = cur_len.wrapping_add(1);
                        a0 = a2_i;
                    } else {
                        break;
                    }
                }
            } else {
                // MODE_PASS
                while reference[p] <= a0 {
                    p = p.wrapping_add(2);
                }
                let p_next = p.wrapping_add(1);
                if p_next >= ref_len {
                    // b2 == width -> Pass finishes this row without flipping color.
                    break;
                }
                a0 = reference[p_next];
                p = p.wrapping_add(2);
            }
        }

        if rows_are_byte_aligned {
            reader.align_byte();
        }

        let row_start = y.wrapping_mul(stride);
        let row = &mut output[row_start..row_start.wrapping_add(stride)];
        let active_cur = &current[..cur_len];
        if white_byte == 0xFF {
            row[..full_bytes].fill(0xFF);
            if tail_bits != 0 {
                row[full_bytes] = tail_mask;
            }
            for run in active_cur.chunks(2) {
                let start = run[0] as usize;
                let end = run.get(1).map_or(width_usize, |&e| e as usize);
                clear_bit_span(row, start, end);
            }
        } else {
            for run in active_cur.chunks(2) {
                let start = run[0] as usize;
                let end = run.get(1).map_or(width_usize, |&e| e as usize);
                set_bit_span(row, start, end);
            }
        }

        current[cur_len] = width_i32;
        current[cur_len.wrapping_add(1)] = width_i32;
        current[cur_len.wrapping_add(2)] = width_i32;
        current[cur_len.wrapping_add(3)] = width_i32;
        ref_len = cur_len;
        std::mem::swap(&mut ref_vec, &mut cur_vec);
    }

    if stop.wanted() {
        return None;
    }
    Some(output)
}
