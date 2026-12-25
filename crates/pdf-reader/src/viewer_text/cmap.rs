//! Bounded, strict `/ToUnicode` CMap lexer, parser, and O(log R) range table.
//!
//! Supports `begincodespacerange` (including missing, mixed-width, or malformed
//! codespace entries that PDF.js ignores for `/ToUnicode`), `beginbfchar`,
//! `beginbfrange` (compact linear ranges stored in O(1) memory even for
//! `<0000> <FFFF> <0000>`, integer destinations, and `[...]` array form),
//! `begincidchar` / `begincidrange`, `beginnotdefchar` / `beginnotdefrange`,
//! `/Identity-H` and `/Identity-V` `usecmap`, `%` comments, literal strings,
//! odd-nibble/odd-byte hex strings, multi-codepoint ligatures, astral UTF-16
//! surrogate pairs, and strict later-rule override precedence.
//!
//! Invalid destinations (empty `<>`, unpaired UTF-16 surrogates, or overflowing
//! `bfrange` tails) are recorded as unmapped overrides instead of rejecting the
//! entire CMap, so unused corrupt entries do not poison valid glyphs while any
//! drawn invalid code still fails closed on lookup.
//!
//! Overlapping linear ranges are flattened into sorted pairwise-disjoint
//! segments so repeated/overlapping ranges cannot cause quadratic lookup cost.

use std::borrow::Cow;
use std::collections::HashMap;

use super::{Decline, MAX_CMAP_BYTES, MAX_CMAP_ENTRIES, MAX_CMAP_RANGES, MAX_CMAP_TOKENS};

#[derive(Clone, Debug)]
enum LinearRangeTarget {
    /// UTF-16 sequence whose final code unit increments by `code - lo`.
    Utf16 {
        prefix_units: Vec<u16>,
        last_unit: u16,
    },
    /// Unicode scalar sequence (`begincidrange` / integer `beginbfrange`).
    Codepoint(u32),
    /// Explicitly unmapped/invalid range (overflowing tail or empty `<>` dst)
    /// that still overrides earlier rules and fails closed on lookup.
    Invalid,
}

#[derive(Clone, Debug)]
struct LinearBfRange {
    seq: u32,
    lo: u32,
    hi: u32,
    target: LinearRangeTarget,
}

/// Stack-allocated or borrowed decoded Unicode text for one glyph, avoiding a
/// heap `String` allocation for every single character decoded from a PDF.
pub(super) enum DecodedText<'a> {
    Borrowed(&'a str),
    Inline([u8; 4], u8),
    Owned(String),
}

impl<'a> DecodedText<'a> {
    #[inline]
    pub(super) fn from_char(ch: char) -> Self {
        let mut buf = [0u8; 4];
        let len = ch.encode_utf8(&mut buf).len() as u8;
        Self::Inline(buf, len)
    }

    #[inline]
    pub(super) fn as_str(&self) -> &str {
        match self {
            Self::Borrowed(s) => s,
            Self::Inline(buf, len) => {
                // SAFETY/invariants: only constructed via `char::encode_utf8`.
                std::str::from_utf8(&buf[..usize::from(*len)]).unwrap_or("")
            }
            Self::Owned(s) => s.as_str(),
        }
    }
}

impl LinearBfRange {
    fn decode_text(&self, code: u32) -> Option<DecodedText<'_>> {
        let offset = code.checked_sub(self.lo)?;
        match &self.target {
            LinearRangeTarget::Utf16 {
                prefix_units,
                last_unit,
            } => {
                let offset = u16::try_from(offset).ok()?;
                let unit = last_unit.checked_add(offset)?;
                if prefix_units.is_empty() {
                    return char::from_u32(u32::from(unit)).map(DecodedText::from_char);
                }
                let mut units = Vec::with_capacity(prefix_units.len() + 1);
                units.extend_from_slice(prefix_units);
                units.push(unit);
                let s: String = char::decode_utf16(units)
                    .map(Result::ok)
                    .collect::<Option<_>>()?;
                Some(DecodedText::Owned(s))
            }
            LinearRangeTarget::Codepoint(start_cp) => {
                let cp = start_cp.checked_add(offset)?;
                char::from_u32(cp).map(DecodedText::from_char)
            }
            LinearRangeTarget::Invalid => None,
        }
    }

    fn decode(&self, code: u32) -> Option<String> {
        self.decode_text(code).map(|t| match t {
            DecodedText::Owned(s) => s,
            other => other.as_str().to_owned(),
        })
    }

    fn shifted(&self, new_lo: u32) -> Self {
        let shift = new_lo - self.lo;
        let target = match &self.target {
            LinearRangeTarget::Utf16 {
                prefix_units,
                last_unit,
            } => match u16::try_from(shift)
                .ok()
                .and_then(|s| last_unit.checked_add(s))
            {
                Some(new_last_unit) => LinearRangeTarget::Utf16 {
                    prefix_units: prefix_units.clone(),
                    last_unit: new_last_unit,
                },
                None => LinearRangeTarget::Invalid,
            },
            LinearRangeTarget::Codepoint(start_cp) => match start_cp.checked_add(shift) {
                Some(new_cp) if new_cp <= char::MAX as u32 => LinearRangeTarget::Codepoint(new_cp),
                _ => LinearRangeTarget::Invalid,
            },
            LinearRangeTarget::Invalid => LinearRangeTarget::Invalid,
        };
        Self {
            seq: self.seq,
            lo: new_lo,
            hi: self.hi,
            target,
        }
    }
}

#[derive(Clone, Debug)]
enum FastByteEntry {
    Absent,
    Invalid,
    Inline([u8; 4], u8),
    Heap(Box<str>),
}

#[derive(Clone, Debug)]
pub(super) struct ToUnicodeCMap {
    /// Explicit single-code mappings (`bfchar`, `cidchar`, and `bfrange` array
    /// entries) keyed by 1..=4-byte big-endian character code with precedence
    /// seq. `None` records an invalid/empty override that shadows earlier
    /// definitions and fails closed if drawn.
    singles: HashMap<u32, (u32, Option<String>)>,
    /// Sorted, pairwise-disjoint linear `bfrange`/`cidrange` segments for O(log R) lookup.
    ranges: Vec<LinearBfRange>,
    /// True when the CMap inherits `/Identity-H` or `/Identity-V` directly or
    /// via `usecmap`.
    identity_fallback: bool,
    /// Pre-resolved O(1) lookup table for 1-byte codes `0..=255`, eliminating
    /// SipHash + range binary search on every character of simple/ASCII fonts.
    fast_bytes: Option<Box<[FastByteEntry; 256]>>,
    /// True when the table stays within `MAX_CMAP_RANGES` only because its
    /// one-code ranges count as single mappings. Strict readers refuse it.
    pub(super) exceeds_strict_ranges: bool,
}

impl ToUnicodeCMap {
    pub(super) fn empty() -> Self {
        Self {
            singles: HashMap::new(),
            ranges: Vec::new(),
            identity_fallback: false,
            fast_bytes: None,
            exceeds_strict_ranges: false,
        }
    }

    pub(super) fn identity() -> Self {
        Self {
            singles: HashMap::new(),
            ranges: Vec::new(),
            identity_fallback: true,
            fast_bytes: None,
            exceeds_strict_ranges: false,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        !self.identity_fallback && self.singles.is_empty() && self.ranges.is_empty()
    }

    pub(super) fn approx_bytes(&self) -> usize {
        self.singles.len() * 48
            + self.ranges.len() * 48
            + if self.fast_bytes.is_some() {
                256 * 24
            } else {
                0
            }
    }

    fn build_fast_bytes(
        singles: &HashMap<u32, (u32, Option<String>)>,
        ranges: &[LinearBfRange],
        identity_fallback: bool,
    ) -> Option<Box<[FastByteEntry; 256]>> {
        let has_low_single = singles.keys().any(|&k| k <= 255);
        let has_low_range = ranges.first().is_some_and(|r| r.lo <= 255);
        if !has_low_single && !has_low_range {
            return None;
        }
        let mut table = Box::new(std::array::from_fn(|code| {
            if identity_fallback {
                match char::from_u32(code as u32) {
                    Some(ch) => {
                        let mut buf = [0u8; 4];
                        let len = ch.encode_utf8(&mut buf).len() as u8;
                        FastByteEntry::Inline(buf, len)
                    }
                    None => FastByteEntry::Invalid,
                }
            } else {
                FastByteEntry::Absent
            }
        }));
        let mut seqs = [0u32; 256];
        let mut has_entry = [false; 256];
        for (&code, (seq, text)) in singles {
            if code <= 255 {
                let idx = code as usize;
                seqs[idx] = *seq;
                has_entry[idx] = true;
                table[idx] = match text.as_deref() {
                    Some(s) if s.len() <= 4 => {
                        let mut buf = [0u8; 4];
                        buf[..s.len()].copy_from_slice(s.as_bytes());
                        FastByteEntry::Inline(buf, s.len() as u8)
                    }
                    Some(s) => FastByteEntry::Heap(s.into()),
                    None => FastByteEntry::Invalid,
                };
            }
        }
        for r in ranges {
            if r.lo > 255 {
                break;
            }
            let hi = r.hi.min(255);
            for code in r.lo..=hi {
                let idx = code as usize;
                if has_entry[idx] && r.seq < seqs[idx] {
                    continue;
                }
                seqs[idx] = r.seq;
                has_entry[idx] = true;
                table[idx] = match r.decode_text(code) {
                    Some(DecodedText::Inline(buf, len)) => FastByteEntry::Inline(buf, len),
                    Some(DecodedText::Owned(s)) => FastByteEntry::Heap(s.into_boxed_str()),
                    Some(DecodedText::Borrowed(s)) => FastByteEntry::Heap(s.into()),
                    None => FastByteEntry::Invalid,
                };
            }
        }
        Some(table)
    }

    pub(super) fn lookup(&self, code: u32) -> Option<Cow<'_, str>> {
        self.lookup_or_else(code, || None)
    }

    /// Zero-allocation lookup variant used by the hot glyph-decoding loop.
    #[inline]
    pub(super) fn lookup_decoded_or_else<'a>(
        &'a self,
        code: u32,
        fallback: impl FnOnce() -> Option<DecodedText<'a>>,
    ) -> Option<DecodedText<'a>> {
        if code <= 255 {
            if let Some(table) = self.fast_bytes.as_deref() {
                return match &table[code as usize] {
                    FastByteEntry::Inline(buf, len) => Some(DecodedText::Inline(*buf, *len)),
                    FastByteEntry::Heap(s) => Some(DecodedText::Borrowed(s)),
                    FastByteEntry::Invalid => None,
                    FastByteEntry::Absent => fallback(),
                };
            }
        }
        let single = self.singles.get(&code);
        let single_seq = single.map(|(seq, _)| *seq);

        if !self.ranges.is_empty() {
            let idx = self.ranges.partition_point(|range| range.hi < code);
            if let Some(range) = self.ranges.get(idx) {
                if code >= range.lo
                    && code <= range.hi
                    && single_seq.is_none_or(|seq| range.seq >= seq)
                {
                    return range.decode_text(code);
                }
            }
        }
        if let Some((_, text)) = single {
            return text.as_deref().map(DecodedText::Borrowed);
        }
        if self.identity_fallback {
            return u16::try_from(code)
                .ok()
                .and_then(|c| char::from_u32(u32::from(c)))
                .map(DecodedText::from_char);
        }
        fallback()
    }

    /// Only an absent mapping may use a simple font's encoding. An invalid
    /// mapping explicitly shadows all earlier definitions, including the base.
    pub(super) fn lookup_or_else<'a>(
        &'a self,
        code: u32,
        fallback: impl FnOnce() -> Option<Cow<'a, str>>,
    ) -> Option<Cow<'a, str>> {
        let single = self.singles.get(&code);
        let single_seq = single.map(|(seq, _)| *seq);

        let idx = self.ranges.partition_point(|range| range.hi < code);
        if let Some(range) = self.ranges.get(idx) {
            if code >= range.lo && code <= range.hi && single_seq.is_none_or(|seq| range.seq >= seq)
            {
                return range.decode(code).map(Cow::Owned);
            }
        }
        if let Some((_, text)) = single {
            return text.as_deref().map(Cow::Borrowed);
        }
        if self.identity_fallback {
            // Identity-H / Identity-V fallback covers only 16-bit codes
            // (matching PDF.js `IdentityToUnicodeMap(0, 0xffff)`). Never treat
            // 3- or 4-byte character codes as raw Unicode scalars.
            return u16::try_from(code)
                .ok()
                .and_then(|c| char::from_u32(u32::from(c)))
                .map(|ch| Cow::Owned(ch.to_string()));
        }
        fallback()
    }
}

/// Inserts a newer `LinearBfRange` into a sorted, pairwise-disjoint segment list,
/// splitting or evicting any overlapped portions of earlier segments so later
/// CMap definitions always win while keeping lookups O(log R).
fn insert_disjoint_range(
    ranges: &mut Vec<LinearBfRange>,
    incoming: LinearBfRange,
    max_segments: usize,
) -> Result<(), Decline> {
    let start = ranges.partition_point(|r| r.hi < incoming.lo);
    if start == ranges.len() || ranges[start].lo > incoming.hi {
        if ranges.len() >= max_segments {
            return Err(Decline::BudgetExceeded);
        }
        ranges.insert(start, incoming);
        return Ok(());
    }

    let mut end = start;
    while end < ranges.len() && ranges[end].lo <= incoming.hi {
        end += 1;
    }

    let mut replacement = Vec::with_capacity(3);
    // Left remnant of the first overlapping segment (if it extends below incoming.lo).
    let first = &ranges[start];
    if first.lo < incoming.lo {
        replacement.push(LinearBfRange {
            seq: first.seq,
            lo: first.lo,
            hi: incoming.lo - 1,
            target: first.target.clone(),
        });
    }

    // Right remnant of the last overlapping segment (if it extends past incoming.hi).
    let last = &ranges[end - 1];
    let right_remnant = (last.hi > incoming.hi).then(|| last.shifted(incoming.hi + 1));

    replacement.push(incoming);
    if let Some(right) = right_remnant {
        replacement.push(right);
    }

    let new_len = ranges.len() - (end - start) + replacement.len();
    if new_len > max_segments {
        return Err(Decline::BudgetExceeded);
    }
    ranges.splice(start..end, replacement);
    Ok(())
}

fn insert_utf16_range(
    ranges: &mut Vec<LinearBfRange>,
    seq: u32,
    lo: u32,
    hi: u32,
    dst_bytes: &[u8],
    max_segments: usize,
) -> Result<(), Decline> {
    let Some(mut units) = decode_cmap_dst_units(dst_bytes) else {
        return insert_disjoint_range(
            ranges,
            LinearBfRange {
                seq,
                lo,
                hi,
                target: LinearRangeTarget::Invalid,
            },
            max_segments,
        );
    };
    let Some(last_unit) = units.pop() else {
        return insert_disjoint_range(
            ranges,
            LinearBfRange {
                seq,
                lo,
                hi,
                target: LinearRangeTarget::Invalid,
            },
            max_segments,
        );
    };
    let span = hi - lo;
    let max_valid_span = u32::from(u16::MAX - last_unit);
    if span <= max_valid_span {
        return insert_disjoint_range(
            ranges,
            LinearBfRange {
                seq,
                lo,
                hi,
                target: LinearRangeTarget::Utf16 {
                    prefix_units: units,
                    last_unit,
                },
            },
            max_segments,
        );
    }
    let valid_hi = lo + max_valid_span;
    insert_disjoint_range(
        ranges,
        LinearBfRange {
            seq,
            lo,
            hi: valid_hi,
            target: LinearRangeTarget::Utf16 {
                prefix_units: units,
                last_unit,
            },
        },
        max_segments,
    )?;
    insert_disjoint_range(
        ranges,
        LinearBfRange {
            seq,
            lo: valid_hi + 1,
            hi,
            target: LinearRangeTarget::Invalid,
        },
        max_segments,
    )
}

fn insert_codepoint_range(
    ranges: &mut Vec<LinearBfRange>,
    seq: u32,
    lo: u32,
    hi: u32,
    start_cp: u32,
    max_segments: usize,
) -> Result<(), Decline> {
    let target = if start_cp <= char::MAX as u32 {
        LinearRangeTarget::Codepoint(start_cp)
    } else {
        LinearRangeTarget::Invalid
    };
    insert_disjoint_range(
        ranges,
        LinearBfRange {
            seq,
            lo,
            hi,
            target,
        },
        max_segments,
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CMapBytes {
    Inline([u8; 8], u8),
    Heap(Vec<u8>),
}

impl CMapBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline(buf, len) => &buf[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CMapToken<'a> {
    Bytes(CMapBytes),
    LBracket,
    RBracket,
    Name(&'a [u8]),
    Word(&'a [u8]),
    Other,
}

struct CMapLexer<'a> {
    bytes: &'a [u8],
    pos: usize,
    tokens_emitted: usize,
    max_tokens: usize,
}

impl<'a> CMapLexer<'a> {
    fn new(bytes: &'a [u8], max_tokens: usize) -> Self {
        Self {
            bytes,
            pos: 0,
            tokens_emitted: 0,
            max_tokens,
        }
    }

    fn skip_ws_and_comments(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0C) {
                self.pos += 1;
            } else if b == b'%' {
                self.pos += 1;
                while self.pos < self.bytes.len() && !matches!(self.bytes[self.pos], b'\r' | b'\n')
                {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn next_token(&mut self) -> Result<Option<CMapToken<'a>>, Decline> {
        self.skip_ws_and_comments();
        if self.pos >= self.bytes.len() {
            return Ok(None);
        }
        self.tokens_emitted += 1;
        if self.tokens_emitted > self.max_tokens {
            return Err(Decline::BudgetExceeded);
        }
        let b = self.bytes[self.pos];
        match b {
            b'<' => {
                if self.bytes.get(self.pos + 1) == Some(&b'<') {
                    self.pos += 2;
                    return Ok(Some(CMapToken::Other));
                }
                self.pos += 1;
                let mut inline = [0u8; 8];
                let mut len = 0usize;
                let mut heap: Option<Vec<u8>> = None;
                let mut high: Option<u8> = None;
                let push_byte = |byte: u8,
                                 inline: &mut [u8; 8],
                                 len: &mut usize,
                                 heap: &mut Option<Vec<u8>>| {
                    if let Some(vec) = heap.as_mut() {
                        vec.push(byte);
                    } else if *len < 8 {
                        inline[*len] = byte;
                        *len += 1;
                    } else {
                        let mut vec = Vec::with_capacity(16);
                        vec.extend_from_slice(&inline[..*len]);
                        vec.push(byte);
                        *heap = Some(vec);
                    }
                };
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    self.pos += 1;
                    if c == b'>' {
                        // ISO 32000-1 §7.3.4.3 and PDF.js pad odd hex strings with a trailing 0.
                        if let Some(hi) = high {
                            push_byte(hi << 4, &mut inline, &mut len, &mut heap);
                        }
                        let bytes = match heap {
                            Some(vec) => CMapBytes::Heap(vec),
                            None => CMapBytes::Inline(inline, len as u8),
                        };
                        return Ok(Some(CMapToken::Bytes(bytes)));
                    }
                    if matches!(c, b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0C) {
                        continue;
                    }
                    let digit = match c {
                        b'0'..=b'9' => c - b'0',
                        b'a'..=b'f' => c - b'a' + 10,
                        b'A'..=b'F' => c - b'A' + 10,
                        _ => return Err(Decline::MalformedToUnicodeCMap),
                    };
                    if let Some(hi) = high.take() {
                        push_byte((hi << 4) | digit, &mut inline, &mut len, &mut heap);
                    } else {
                        high = Some(digit);
                    }
                }
                Err(Decline::MalformedToUnicodeCMap)
            }
            b'>' => {
                if self.bytes.get(self.pos + 1) == Some(&b'>') {
                    self.pos += 2;
                    Ok(Some(CMapToken::Other))
                } else {
                    Err(Decline::MalformedToUnicodeCMap)
                }
            }
            b'[' => {
                self.pos += 1;
                Ok(Some(CMapToken::LBracket))
            }
            b']' => {
                self.pos += 1;
                Ok(Some(CMapToken::RBracket))
            }
            b'{' | b'}' => {
                self.pos += 1;
                Ok(Some(CMapToken::Other))
            }
            b'(' => {
                self.pos += 1;
                let mut depth = 1usize;
                let mut out = Vec::new();
                while self.pos < self.bytes.len() && depth > 0 {
                    let c = self.bytes[self.pos];
                    self.pos += 1;
                    match c {
                        b'\\' => {
                            let Some(&esc) = self.bytes.get(self.pos) else {
                                return Err(Decline::MalformedToUnicodeCMap);
                            };
                            self.pos += 1;
                            match esc {
                                b'n' => out.push(b'\n'),
                                b'r' => out.push(b'\r'),
                                b't' => out.push(b'\t'),
                                b'b' => out.push(0x08),
                                b'f' => out.push(0x0C),
                                b'(' | b')' | b'\\' => out.push(esc),
                                b'\r' => {
                                    if self.bytes.get(self.pos) == Some(&b'\n') {
                                        self.pos += 1;
                                    }
                                }
                                b'\n' => {}
                                b'0'..=b'7' => {
                                    let mut val = u16::from(esc - b'0');
                                    for _ in 0..2 {
                                        if let Some(&d @ b'0'..=b'7') = self.bytes.get(self.pos) {
                                            self.pos += 1;
                                            val = val * 8 + u16::from(d - b'0');
                                        } else {
                                            break;
                                        }
                                    }
                                    out.push((val & 0xFF) as u8);
                                }
                                other => out.push(other),
                            }
                        }
                        b'(' => {
                            depth += 1;
                            out.push(b'(');
                        }
                        b')' => {
                            depth -= 1;
                            if depth > 0 {
                                out.push(b')');
                            }
                        }
                        b'\r' => {
                            if self.bytes.get(self.pos) == Some(&b'\n') {
                                self.pos += 1;
                            }
                            out.push(b'\n');
                        }
                        other => out.push(other),
                    }
                }
                if depth != 0 {
                    return Err(Decline::MalformedToUnicodeCMap);
                }
                Ok(Some(CMapToken::Bytes(CMapBytes::Heap(out))))
            }
            b'/' => {
                self.pos += 1;
                let start = self.pos;
                while self.pos < self.bytes.len() && !is_cmap_delim(self.bytes[self.pos]) {
                    self.pos += 1;
                }
                Ok(Some(CMapToken::Name(&self.bytes[start..self.pos])))
            }
            _ => {
                let start = self.pos;
                while self.pos < self.bytes.len() && !is_cmap_delim(self.bytes[self.pos]) {
                    self.pos += 1;
                }
                if self.pos == start {
                    return Err(Decline::MalformedToUnicodeCMap);
                }
                Ok(Some(CMapToken::Word(&self.bytes[start..self.pos])))
            }
        }
    }
}

fn is_cmap_delim(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t'
            | b'\r'
            | b'\n'
            | 0x00
            | 0x0C
            | b'<'
            | b'>'
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b'('
            | b')'
            | b'/'
            | b'%'
    )
}

fn cmap_code_from_bytes(bytes: &[u8]) -> Result<u32, Decline> {
    if bytes.is_empty() || bytes.len() > 4 {
        return Err(Decline::MalformedToUnicodeCMap);
    }
    let mut val = 0u32;
    for &b in bytes {
        val = (val << 8) | u32::from(b);
    }
    Ok(val)
}

fn parse_u32_word(word: &[u8]) -> Option<u32> {
    std::str::from_utf8(word).ok()?.parse::<u32>().ok()
}

fn decode_cmap_dst_units(bytes: &[u8]) -> Option<Vec<u16>> {
    if bytes.is_empty() {
        return None;
    }
    // Match PDF.js `readToUnicode`: odd byte length prepends a leading 0x00 byte.
    let mut units = Vec::with_capacity(bytes.len().div_ceil(2));
    let mut idx = 0;
    if !bytes.len().is_multiple_of(2) {
        units.push(u16::from(bytes[0]));
        idx = 1;
    }
    for pair in bytes[idx..].chunks_exact(2) {
        units.push(u16::from_be_bytes([pair[0], pair[1]]));
    }
    Some(units)
}

fn decode_cmap_dst_string(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    if bytes.len() == 2 {
        let u = u16::from_be_bytes([bytes[0], bytes[1]]);
        return char::from_u32(u32::from(u)).map(|ch| {
            let mut buf = [0u8; 4];
            ch.encode_utf8(&mut buf).to_owned()
        });
    }
    if bytes.len() == 1 {
        return char::from_u32(u32::from(bytes[0])).map(|ch| {
            let mut buf = [0u8; 4];
            ch.encode_utf8(&mut buf).to_owned()
        });
    }
    let units = decode_cmap_dst_units(bytes)?;
    char::decode_utf16(units).map(Result::ok).collect()
}

pub(super) fn parse_to_unicode_cmap(
    bytes: &[u8],
    expected_code_len: u8,
) -> Result<ToUnicodeCMap, Decline> {
    parse_to_unicode_cmap_with_limits(
        bytes,
        expected_code_len,
        MAX_CMAP_BYTES,
        MAX_CMAP_TOKENS,
        MAX_CMAP_ENTRIES,
        MAX_CMAP_RANGES,
    )
}

pub(super) fn parse_to_unicode_cmap_with_limits(
    bytes: &[u8],
    _expected_code_len: u8,
    max_bytes: usize,
    max_tokens: usize,
    max_entries: usize,
    max_ranges: usize,
) -> Result<ToUnicodeCMap, Decline> {
    if bytes.len() > max_bytes {
        return Err(Decline::BudgetExceeded);
    }
    let mut lexer = CMapLexer::new(bytes, max_tokens);
    let mut singles = HashMap::<u32, (u32, Option<String>)>::new();
    let mut ranges = Vec::<LinearBfRange>::new();
    let mut seq: u32 = 0;
    let mut entry_count: usize = 0;
    let mut range_count: usize = 0;
    let mut one_code_ranges = 0usize;
    let mut saw_cmap_structure = false;
    let mut identity_fallback = false;
    let mut prev_name: Option<&[u8]> = None;
    let max_segments = max_ranges.saturating_mul(2).max(1);

    while let Some(token) = lexer.next_token()? {
        let word = match token {
            CMapToken::Name(name) => {
                prev_name = Some(name);
                continue;
            }
            CMapToken::Word(word) => word,
            _ => {
                prev_name = None;
                continue;
            }
        };
        let last_name = prev_name.take();
        match word {
            b"begincmap" => {
                saw_cmap_structure = true;
            }
            b"endcmap" => {
                saw_cmap_structure = true;
                break;
            }
            b"usecmap" => {
                if matches!(last_name, Some(b"Identity-H" | b"Identity-V")) {
                    identity_fallback = true;
                    saw_cmap_structure = true;
                } else {
                    return Err(Decline::MalformedToUnicodeCMap);
                }
            }
            b"begincodespacerange" => {
                // `/ToUnicode` maps already-delimited character codes; like PDF.js
                // `readToUnicode`, tolerate missing/mixed/reversed codespace bounds
                // as long as the block is properly bounded and terminated.
                saw_cmap_structure = true;
                loop {
                    let tok = lexer.next_token()?.ok_or(Decline::MalformedToUnicodeCMap)?;
                    if matches!(tok, CMapToken::Word(b"endcodespacerange")) {
                        break;
                    }
                }
            }
            b"beginnotdefchar" => {
                saw_cmap_structure = true;
                loop {
                    let tok = lexer.next_token()?.ok_or(Decline::MalformedToUnicodeCMap)?;
                    if matches!(tok, CMapToken::Word(b"endnotdefchar")) {
                        break;
                    }
                }
            }
            b"beginnotdefrange" => {
                saw_cmap_structure = true;
                loop {
                    let tok = lexer.next_token()?.ok_or(Decline::MalformedToUnicodeCMap)?;
                    if matches!(tok, CMapToken::Word(b"endnotdefrange")) {
                        break;
                    }
                }
            }
            b"beginbfchar" => {
                saw_cmap_structure = true;
                loop {
                    let first = lexer.next_token()?.ok_or(Decline::MalformedToUnicodeCMap)?;
                    if matches!(first, CMapToken::Word(b"endbfchar")) {
                        break;
                    }
                    let CMapToken::Bytes(src_bytes) = first else {
                        return Err(Decline::MalformedToUnicodeCMap);
                    };
                    let Some(CMapToken::Bytes(dst_bytes)) = lexer.next_token()? else {
                        return Err(Decline::MalformedToUnicodeCMap);
                    };
                    entry_count += 1;
                    if entry_count > max_entries {
                        return Err(Decline::BudgetExceeded);
                    }
                    let src = cmap_code_from_bytes(src_bytes.as_slice())?;
                    let text = decode_cmap_dst_string(dst_bytes.as_slice());
                    seq = seq.saturating_add(1);
                    singles.insert(src, (seq, text));
                }
            }
            b"begincidchar" => {
                saw_cmap_structure = true;
                loop {
                    let first = lexer.next_token()?.ok_or(Decline::MalformedToUnicodeCMap)?;
                    if matches!(first, CMapToken::Word(b"endcidchar")) {
                        break;
                    }
                    let CMapToken::Bytes(src_bytes) = first else {
                        return Err(Decline::MalformedToUnicodeCMap);
                    };
                    let Some(CMapToken::Word(cp_word)) = lexer.next_token()? else {
                        return Err(Decline::MalformedToUnicodeCMap);
                    };
                    let cp = parse_u32_word(cp_word).ok_or(Decline::MalformedToUnicodeCMap)?;
                    entry_count += 1;
                    if entry_count > max_entries {
                        return Err(Decline::BudgetExceeded);
                    }
                    let src = cmap_code_from_bytes(src_bytes.as_slice())?;
                    let text = char::from_u32(cp).map(|ch| ch.to_string());
                    seq = seq.saturating_add(1);
                    singles.insert(src, (seq, text));
                }
            }
            b"beginbfrange" => {
                saw_cmap_structure = true;
                loop {
                    let first = lexer.next_token()?.ok_or(Decline::MalformedToUnicodeCMap)?;
                    if matches!(first, CMapToken::Word(b"endbfrange")) {
                        break;
                    }
                    let CMapToken::Bytes(lo_bytes) = first else {
                        return Err(Decline::MalformedToUnicodeCMap);
                    };
                    let Some(CMapToken::Bytes(hi_bytes)) = lexer.next_token()? else {
                        return Err(Decline::MalformedToUnicodeCMap);
                    };
                    let lo_u32 = cmap_code_from_bytes(lo_bytes.as_slice())?;
                    let hi_u32 = cmap_code_from_bytes(hi_bytes.as_slice())?;
                    match lexer.next_token()? {
                        // Some producers write every mapping as a range of one
                        // code. Those are single mappings and count as such.
                        Some(CMapToken::Bytes(dst_bytes)) if lo_u32 == hi_u32 => {
                            entry_count += 1;
                            one_code_ranges += 1;
                            if entry_count > max_entries {
                                return Err(Decline::BudgetExceeded);
                            }
                            seq = seq.saturating_add(1);
                            let text = decode_cmap_dst_string(dst_bytes.as_slice());
                            singles.insert(lo_u32, (seq, text));
                        }
                        Some(CMapToken::Bytes(dst_bytes)) => {
                            entry_count += 1;
                            range_count += 1;
                            if entry_count > max_entries || range_count > max_ranges {
                                return Err(Decline::BudgetExceeded);
                            }
                            if lo_u32 <= hi_u32 {
                                seq = seq.saturating_add(1);
                                insert_utf16_range(
                                    &mut ranges,
                                    seq,
                                    lo_u32,
                                    hi_u32,
                                    dst_bytes.as_slice(),
                                    max_segments,
                                )?;
                            }
                        }
                        Some(CMapToken::Word(cp_word)) => {
                            let cp =
                                parse_u32_word(cp_word).ok_or(Decline::MalformedToUnicodeCMap)?;
                            entry_count += 1;
                            range_count += 1;
                            if entry_count > max_entries || range_count > max_ranges {
                                return Err(Decline::BudgetExceeded);
                            }
                            if lo_u32 <= hi_u32 {
                                seq = seq.saturating_add(1);
                                insert_codepoint_range(
                                    &mut ranges,
                                    seq,
                                    lo_u32,
                                    hi_u32,
                                    cp,
                                    max_segments,
                                )?;
                            }
                        }
                        Some(CMapToken::LBracket) => {
                            let mut index = 0u32;
                            loop {
                                let item =
                                    lexer.next_token()?.ok_or(Decline::MalformedToUnicodeCMap)?;
                                match item {
                                    CMapToken::RBracket => break,
                                    CMapToken::Bytes(dst_bytes) => {
                                        entry_count += 1;
                                        if entry_count > max_entries {
                                            return Err(Decline::BudgetExceeded);
                                        }
                                        if lo_u32 <= hi_u32 {
                                            if let Some(code_u32) = lo_u32.checked_add(index) {
                                                if code_u32 <= hi_u32 {
                                                    let text = decode_cmap_dst_string(
                                                        dst_bytes.as_slice(),
                                                    );
                                                    seq = seq.saturating_add(1);
                                                    singles.insert(code_u32, (seq, text));
                                                }
                                            }
                                        }
                                        index = index.saturating_add(1);
                                    }
                                    CMapToken::Word(cp_word) => {
                                        let cp = parse_u32_word(cp_word)
                                            .ok_or(Decline::MalformedToUnicodeCMap)?;
                                        entry_count += 1;
                                        if entry_count > max_entries {
                                            return Err(Decline::BudgetExceeded);
                                        }
                                        if lo_u32 <= hi_u32 {
                                            if let Some(code_u32) = lo_u32.checked_add(index) {
                                                if code_u32 <= hi_u32 {
                                                    let text =
                                                        char::from_u32(cp).map(|ch| ch.to_string());
                                                    seq = seq.saturating_add(1);
                                                    singles.insert(code_u32, (seq, text));
                                                }
                                            }
                                        }
                                        index = index.saturating_add(1);
                                    }
                                    _ => return Err(Decline::MalformedToUnicodeCMap),
                                }
                            }
                        }
                        _ => return Err(Decline::MalformedToUnicodeCMap),
                    }
                }
            }
            b"begincidrange" => {
                saw_cmap_structure = true;
                loop {
                    let first = lexer.next_token()?.ok_or(Decline::MalformedToUnicodeCMap)?;
                    if matches!(first, CMapToken::Word(b"endcidrange")) {
                        break;
                    }
                    let CMapToken::Bytes(lo_bytes) = first else {
                        return Err(Decline::MalformedToUnicodeCMap);
                    };
                    let Some(CMapToken::Bytes(hi_bytes)) = lexer.next_token()? else {
                        return Err(Decline::MalformedToUnicodeCMap);
                    };
                    let Some(CMapToken::Word(cp_word)) = lexer.next_token()? else {
                        return Err(Decline::MalformedToUnicodeCMap);
                    };
                    let lo_u32 = cmap_code_from_bytes(lo_bytes.as_slice())?;
                    let hi_u32 = cmap_code_from_bytes(hi_bytes.as_slice())?;
                    let cp = parse_u32_word(cp_word).ok_or(Decline::MalformedToUnicodeCMap)?;
                    entry_count += 1;
                    range_count += 1;
                    if entry_count > max_entries || range_count > max_ranges {
                        return Err(Decline::BudgetExceeded);
                    }
                    if lo_u32 <= hi_u32 {
                        seq = seq.saturating_add(1);
                        insert_codepoint_range(&mut ranges, seq, lo_u32, hi_u32, cp, max_segments)?;
                    }
                }
            }
            _ => {}
        }
    }

    if !saw_cmap_structure {
        if lexer.tokens_emitted == 0 {
            return Ok(ToUnicodeCMap::empty());
        }
        return Err(Decline::MalformedToUnicodeCMap);
    }

    let fast_bytes = ToUnicodeCMap::build_fast_bytes(&singles, &ranges, identity_fallback);
    Ok(ToUnicodeCMap {
        singles,
        ranges,
        identity_fallback,
        fast_bytes,
        exceeds_strict_ranges: range_count + one_code_ranges > max_ranges,
    })
}
