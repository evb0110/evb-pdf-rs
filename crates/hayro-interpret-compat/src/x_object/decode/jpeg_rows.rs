//! EVB: decodes a sequential JPEG on several cores.
//!
//! The codes of a JPEG only make sense from the start. Reading them for their
//! lengths alone takes a quarter of the time of decoding. Read from a wrong
//! bit, they fall into step after a few blocks, so each core can read a part.
//! Its result only counts from a bit where the part before it, known to be
//! right, also starts a group of blocks: from there on both read the same.
//!
//! The first bit of a block row and the level of each component there are
//! enough to cut rows out as a JPEG of their own for the ordinary decoder. It
//! keeps the header of the file, so what is written in front of the rows must use
//! the tables of that header, and only codes that they have.
use crate::Stop;
use crate::jpeg::{jpeg_headers, jpeg_segments, u16_at};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

/// The width of the table that takes several codes in one step.
const STEP_BITS: usize = 13;
/// The least a core reads, and the most it reads into the next part to find
/// where that is in step.
const MIN_PART_BITS: usize = 1 << 14;
const MAX_OVERLAP_BITS: usize = 1 << 18;
/// Finding the rows takes up to 160 bytes for every 64 of these.
const MAX_PIXELS: usize = 64_000_000;

struct Table {
    /// Length and symbol for the next 16 bits. Length 0 marks an unused code.
    symbols: Vec<(u8, u8)>,
    /// For the next bits, all whole codes in them: their length with the bits
    /// that follow each, the coefficients they cover, whether they end a block.
    /// Empty for the levels, of which each block has one.
    steps: Vec<(u8, u8, bool)>,
    codes: [(u16, u8); 256],
}

impl Table {
    fn new(counts: &[u8], symbols: &[u8], is_detail: bool) -> Option<Self> {
        let mut table = Self {
            symbols: vec![(0, 0); 1 << 16],
            steps: vec![(0, 0, false); usize::from(is_detail) << STEP_BITS],
            codes: [(0, 0); 256],
        };
        let (mut code, mut symbols) = (0_usize, symbols.iter());
        for (len, count) in (1_u8..).zip(counts) {
            for _ in 0..*count {
                let symbol = *symbols.next()?;
                let first = code << (16 - len);
                let same = first..first + (1 << (16 - len));
                table.symbols.get_mut(same)?.fill((len, symbol));
                table.codes[usize::from(symbol)] = (code as u16, len);
                code += 1;
            }
            code <<= 1;
        }
        for (next, step) in table.steps.iter_mut().enumerate() {
            let (mut bits, mut covers) = (0, 0_u32);
            loop {
                let (len, symbol) = table.symbols[(next << (16 - STEP_BITS) << bits) & 0xffff];
                let taken = usize::from(len + (symbol & 15));
                if len == 0 || bits + taken > STEP_BITS {
                    break;
                }
                bits += taken;
                step.2 = ends_block(symbol);
                if step.2 {
                    break;
                }
                covers += u32::from(symbol >> 4) + 1;
            }
            (step.0, step.1) = (bits as u8, covers.min(255) as u8);
        }
        Some(table)
    }

    /// The code for a symbol and its length, if there is one.
    fn code(&self, symbol: u8) -> Option<(u16, u8)> {
        Some(self.codes[usize::from(symbol)]).filter(|(_, len)| *len > 0)
    }
}

/// No more coefficients, unlike the code for 16 zeros.
fn ends_block(symbol: u8) -> bool {
    symbol & 15 == 0 && symbol != 0xf0
}

/// The first bit of a group of blocks and the level of each component there.
#[derive(Clone, Copy, Default)]
struct Start {
    bit: usize,
    levels: [i32; 4],
    /// Whether the group has a code that the tables do not know.
    faulty: bool,
}

/// One block of a group, and the tables for its level and its other coefficients.
struct Block {
    component: usize,
    /// Whether it is the first of its component in the group.
    first: bool,
    level: usize,
    detail: usize,
}

pub(super) struct JpegRows<'a> {
    file: &'a [u8],
    /// Where the height is stored, and where the coded data starts.
    height_at: usize,
    data: usize,
    height: usize,
    /// Groups of blocks across, and between two restart markers.
    across: usize,
    interval: usize,
    blocks: Vec<Block>,
    levels: [Option<Table>; 4],
    details: [Option<Table>; 4],
    /// Rows of pixels from one start to the next.
    pub(super) step: usize,
    /// Whether the decoder smooths colors across the border of two starts.
    smooth: bool,
    /// The starts and the end, and the byte of the file that each is in.
    starts: Vec<(Start, usize)>,
}

/// The bits from `bit` on, at least 57 of them. `plain` ends in 8 spare bytes.
#[inline(always)]
fn bits_at(plain: &[u8], bit: usize) -> u64 {
    let at = (bit / 8).min(plain.len() - 8);
    u64::from_be_bytes(*plain[at..].first_chunk().expect("spare bytes")) << (bit % 8)
}

/// Coded data without the bytes that are not codes, plus 8 spare bytes.
#[derive(Default)]
struct Plain {
    bytes: Vec<u8>,
    /// The length each time a byte was dropped.
    drops: Vec<usize>,
    /// The length at each restart marker.
    restarts: Vec<usize>,
    /// Where the marker that ends the data is.
    end: usize,
}

impl Plain {
    fn new(data: &[u8]) -> Self {
        const ONES: u64 = u64::from_ne_bytes([1; 8]);
        let mut plain = Self::default();
        plain.bytes.reserve(data.len() + 8);
        let mut at = 0;
        loop {
            // Eight bytes without a 0xff.
            while let Some(next) = data[at..].first_chunk::<8>()
                && let value = u64::from_ne_bytes(*next)
                && (!value).wrapping_sub(ONES) & value & (ONES << 7) == 0
            {
                plain.bytes.extend_from_slice(next);
                at += 8;
            }
            match data[at..] {
                [0xff, 0, ..] => {
                    plain.bytes.push(0xff);
                    plain.drops.push(plain.bytes.len());
                    at += 2;
                }
                [0xff, marker, ..] if usize::from(marker) == 0xd0 + plain.restarts.len() % 8 => {
                    plain.drops.extend([plain.bytes.len(); 2]);
                    plain.restarts.push(plain.bytes.len());
                    at += 2;
                }
                [0xff, ..] | [] => {
                    plain.bytes.extend_from_slice(&[0; 8]);
                    plain.end = at;
                    return plain;
                }
                [byte, ..] => {
                    plain.bytes.push(byte);
                    at += 1;
                }
            }
        }
    }

    fn bits(&self) -> usize {
        (self.bytes.len() - 8) * 8
    }
}

/// The results for all numbers below `count`, one thread for each, or nothing
/// once one has none. `work` is told to ask whether that happened.
fn on_threads<T: Send>(
    count: usize,
    work: impl Fn(usize, &AtomicBool) -> Option<T> + Sync,
) -> Option<Vec<T>> {
    let failed = AtomicBool::new(false);
    let work = |index| {
        let result = work(index, &failed);
        failed.fetch_or(result.is_none(), Ordering::Relaxed);
        result
    };
    let work = &work;
    std::thread::scope(|scope| {
        let others = (1..count).map(|index| {
            let thread = std::thread::Builder::new();
            thread.spawn_scoped(scope, move || work(index)).ok()
        });
        let others: Vec<_> = others.collect();
        let mut all = vec![work(0)?];
        for (index, other) in (1..).zip(others) {
            // Without another thread this one does it.
            all.push(other.map_or_else(|| work(index), |other| other.join().ok()?)?);
        }
        Some(all)
    })
}

impl<'a> JpegRows<'a> {
    /// `None` for a JPEG that is not coded in one pass, or has any fault: the
    /// ordinary decoder knows what to do with those.
    pub(super) fn new(file: &'a [u8], cores: usize, stop: &Stop) -> Option<Self> {
        let headers = jpeg_headers(file)?;
        let (frame, scan) = (headers.frame, headers.scan);
        let (height, width) = (u16_at(file, frame + 5)?, u16_at(file, frame + 7)?);
        let components = usize::from(*file.get(frame + 9)?);
        if !matches!(file[frame + 1], 0xc0 | 0xc1)
            || file[frame + 4] != 8
            || usize::from(*file.get(scan + 4)?) != components
            || !(1..=4).contains(&components)
        {
            return None;
        }
        let mut sampling = Vec::new();
        for component in file.get(frame + 10..)?.get(..3 * components)?.chunks(3) {
            sampling.push((
                usize::from(component[1] >> 4),
                usize::from(component[1] & 15),
            ));
        }
        let width_of_group = 8 * sampling.iter().map(|s| s.0).max()?;
        let step = 8 * sampling.iter().map(|s| s.1).max()?;
        if width * height == 0 || width * height > MAX_PIXELS || width_of_group * step == 0 {
            return None;
        }
        if components == 1 && (width_of_group, step) != (8, 8) {
            return None;
        }
        let mut rows = Self {
            file,
            height_at: frame + 5,
            data: scan + 2 + u16_at(file, scan + 2)?,
            height,
            across: width.div_ceil(width_of_group),
            interval: 0,
            blocks: Vec::new(),
            levels: Default::default(),
            details: Default::default(),
            step,
            smooth: step > 8,
            starts: Vec::new(),
        };
        for (component, (h, v)) in sampling.into_iter().enumerate() {
            let place = scan + 5 + 2 * component;
            // The scan can name the components in another order.
            if file.get(place)? != file.get(frame + 10 + 3 * component)? {
                return None;
            }
            let tables = usize::from(*file.get(place + 1)?);
            rows.blocks.extend((0..h * v).map(|index| Block {
                component,
                first: index == 0,
                level: tables >> 4 & 3,
                detail: tables & 3,
            }));
        }
        rows.read_tables()?;
        let plain = Plain::new(file.get(rows.data..)?);
        if stop.wanted() || file.get(rows.data + plain.end + 1) != Some(&0xd9) {
            return None;
        }
        let starts = if rows.interval > 0 {
            rows.restarts(&plain, cores, stop)?
        } else if !plain.restarts.is_empty() {
            return None;
        } else {
            rows.find_starts(&plain, cores, stop)?
        };
        for start in starts {
            // The rows must be reachable with the codes there are.
            rows.lead(&start)?;
            let byte = start.bit / 8;
            let dropped = plain.drops.partition_point(|drop| *drop <= byte);
            rows.starts.push((start, rows.data + byte + dropped));
        }
        Some(rows)
    }

    /// Takes what the coded data needs from the header, if nothing in there is
    /// out of the ordinary: a decoder has its own way with such things.
    fn read_tables(&mut self) -> Option<()> {
        let (mut next, mut frames) = (2, 0);
        for (marker, at) in jpeg_segments(self.file) {
            // Only fill bytes may lie between two segments.
            if !self.file.starts_with(&[0xff, 0xd8])
                || self.file.get(next..at)?.iter().any(|byte| *byte != 0xff)
            {
                return None;
            }
            next = at + 2 + u16_at(self.file, at + 2)?;
            let mut body = self.file.get(at + 4..next)?;
            match marker {
                0xc4 => {
                    while let Some((id, rest)) = body.split_first() {
                        let (counts, rest) = rest.split_at_checked(16)?;
                        let count = counts.iter().map(|count| usize::from(*count)).sum();
                        let (symbols, rest) = rest.split_at_checked(count)?;
                        let kind = match id >> 4 {
                            0 => &mut self.levels,
                            1 => &mut self.details,
                            _ => return None,
                        };
                        let table = Table::new(counts, symbols, id >> 4 == 1)?;
                        *kind.get_mut(usize::from(id & 15))? = Some(table);
                        body = rest;
                    }
                }
                0xdd => self.interval = u16_at(body, 0).filter(|_| body.len() == 2)?,
                0xc0..=0xcf => frames += 1,
                _ => {}
            }
        }
        let known = |b: &Block| self.levels[b.level].is_some() && self.details[b.detail].is_some();
        (frames == 1 && self.blocks.iter().all(known)).then_some(())
    }

    /// The tables of the blocks in a group.
    fn tables(&self) -> Vec<(usize, &Table, &Table)> {
        let tables = self.blocks.iter().filter_map(|block| {
            let level = self.levels[block.level].as_ref()?;
            Some((block.component, level, self.details[block.detail].as_ref()?))
        });
        tables.collect()
    }

    /// Reads up to `count` groups from `start` on, but none that starts behind
    /// `until`. Gives the start of each and of what follows the last. Nothing at
    /// a fault, unless `start` is a guess: that need not be in step yet.
    fn read(
        &self,
        plain: &Plain,
        mut start: Start,
        guess: bool,
        count: usize,
        until: usize,
        ended: impl Fn() -> bool,
    ) -> Option<Vec<Start>> {
        let tables = self.tables();
        let mut starts = Vec::new();
        while starts.len() < count && start.bit <= until {
            if starts.len() % 1024 == 0 && ended() {
                return None;
            }
            let next = pass_group(&plain.bytes, start, &tables);
            start.faulty = next.is_none();
            if start.faulty && !guess {
                return None;
            }
            starts.push(start);
            start = next.unwrap_or(Start {
                bit: start.bit + 1,
                ..start
            });
            start.faulty = false;
        }
        starts.push(start);
        Some(starts)
    }

    /// The first group of each row, from guesses on every core.
    fn find_starts(&self, plain: &Plain, cores: usize, stop: &Stop) -> Option<Vec<Start>> {
        let end = plain.bits();
        let groups = self.across * self.height.div_ceil(self.step);
        let parts = cores.min(end / MIN_PART_BITS).max(1);
        let border = |part: usize| end / parts * part;
        let overlap = (end / parts / 4).min(MAX_OVERLAP_BITS);
        let until = |part: usize| (border(part + 1) + overlap).min(end);
        // No block takes less than two bits.
        if groups * self.blocks.len() > end / 2 {
            return None;
        }
        let guesses = on_threads(parts, |part, failed| {
            let start = Start {
                bit: border(part),
                ..Start::default()
            };
            // Out of step there can be any number of groups. Keep a few times the
            // usual one: if a guess ends too early, the part before it goes on.
            let most = if part == 0 {
                groups
            } else {
                1024 + groups / parts * 4
            };
            let ended = || stop.wanted() || failed.load(Ordering::Relaxed);
            self.read(plain, start, part > 0, most, until(part), ended)
        })?;
        let mut guesses = guesses.into_iter();
        let mut starts = guesses.next()?;
        for (part, mut guess) in (1..).zip(guesses) {
            let from = starts.partition_point(|start| start.bit < border(part));
            let meet = (from..starts.len()).find_map(|at| {
                let same = guess.binary_search_by_key(&starts[at].bit, |start| start.bit);
                Some((at, same.ok()?))
            });
            // Out of step to the end, as when all components share their codes.
            let (at, same) = meet.unwrap_or((starts.len() - 1, 0));
            if meet.is_none() {
                let left = groups - at.min(groups);
                guess = self.read(plain, starts[at], false, left, until(part), || {
                    stop.wanted()
                })?;
            }
            let (known, guessed) = (starts[at].levels, guess[same].levels);
            starts.truncate(at);
            starts.extend(guess[same..].iter().map(|start| Start {
                levels: std::array::from_fn(|c| {
                    let change = start.levels[c].wrapping_sub(guessed[c]);
                    known[c].wrapping_add(change)
                }),
                ..*start
            }));
            // Behind the last group there is only padding.
            starts.truncate(groups + 1);
            if starts[at..]
                .iter()
                .take(groups - at.min(groups))
                .any(|start| start.faulty)
            {
                return None;
            }
        }
        (starts.len() > groups && ends_at(&starts[groups], end))
            .then(|| starts.into_iter().step_by(self.across).collect())
    }

    /// The first group of each row that begins behind a restart marker.
    fn restarts(&mut self, plain: &Plain, cores: usize, stop: &Stop) -> Option<Vec<Start>> {
        let groups = self.across * self.height.div_ceil(self.step);
        let count = groups.div_ceil(self.interval);
        if plain.restarts.len() + 1 != count {
            return None;
        }
        let border = |part: usize| match part {
            0 => 0,
            part => {
                8 * plain
                    .restarts
                    .get(part - 1)
                    .map_or(plain.bits() / 8, |at| *at)
            }
        };
        let start = |part: usize| Start {
            bit: border(part),
            ..Start::default()
        };
        on_threads(cores.min(count), |thread, failed| {
            let tables = self.tables();
            let mut passed = 0;
            for part in (thread..count).step_by(cores.min(count)) {
                let mut start = start(part);
                for _ in 0..self.interval.min(groups - part * self.interval) {
                    if passed % 1024 == 0 && (stop.wanted() || failed.load(Ordering::Relaxed)) {
                        return None;
                    }
                    passed += 1;
                    start = pass_group(&plain.bytes, start, &tables)?;
                }
                ends_at(&start, border(part + 1)).then_some(())?;
            }
            Some(())
        })?;
        // Rows until a marker is at the start of one again.
        let (mut rows, mut rest) = (self.interval, self.across);
        while rest != 0 {
            (rows, rest) = (rest, rows % rest);
        }
        let rows = self.interval / rows;
        let parts = rows * self.across / self.interval;
        self.step *= rows;
        Some(
            (0..count)
                .step_by(parts)
                .chain([count])
                .map(start)
                .collect(),
        )
    }

    /// The differences that bring each component to its level in `start`, one for
    /// each group of a row at most. Nothing if a code for that is missing.
    fn lead(&self, start: &Start) -> Option<[Vec<i32>; 4]> {
        let mut steps: [Vec<i32>; 4] = Default::default();
        if start.levels == [0; 4] {
            return Some(steps);
        }
        for block in &self.blocks {
            let table = self.levels[block.level].as_ref()?;
            // Every block of the row ends at once, and most keep their level.
            table.code(0)?;
            self.details[block.detail].as_ref()?.code(0)?;
            if !block.first {
                continue;
            }
            let mut left = start.levels[block.component];
            left.checked_abs()?;
            let steps = &mut steps[block.component];
            while left != 0 {
                let size = (1..=(left.unsigned_abs().ilog2() + 1).min(15) as u8)
                    .rev()
                    .find(|size| table.code(*size).is_some())?;
                let step = left.abs().min((1 << size) - 1) * left.signum();
                steps.push(step);
                left -= step;
                if steps.len() > self.across {
                    return None;
                }
            }
        }
        Some(steps)
    }

    pub(super) fn len(&self) -> usize {
        self.starts.len() - 1
    }

    /// A JPEG that shows `rows`, counted in steps, and the rows of pixels in it
    /// that lie above them.
    pub(super) fn cut(&self, rows: Range<usize>) -> Option<(Vec<u8>, usize)> {
        let beside = usize::from(self.smooth);
        let first = rows.start.saturating_sub(beside);
        let end = (rows.end + beside).min(self.len());
        let ((from, from_byte), (to, to_byte)) = (self.starts.get(first)?, self.starts.get(end)?);
        // A row of plain blocks in front brings the components to their level.
        let lead = usize::from(from.levels != [0; 4]);
        let height = (end * self.step).min(self.height) - first * self.step + lead * self.step;
        let mut out = Bits::default();
        out.bytes
            .reserve(self.data + (to_byte - from_byte) / 64 * 65 + (1 << 12));
        out.bytes.extend_from_slice(self.file.get(..self.data)?);
        let stored = u16::try_from(height).ok()?.to_be_bytes();
        out.bytes[self.height_at..self.height_at + 2].copy_from_slice(&stored);
        if self.interval > 0 {
            // Without the marker in front of the next row.
            let marker = if end < self.len() { 2 } else { 0 };
            let coded = out.bytes.len();
            out.bytes
                .extend_from_slice(self.file.get(*from_byte..to_byte - marker)?);
            let mut number = 0_u8;
            for at in coded..out.bytes.len() - 1 {
                if out.bytes[at] == 0xff && out.bytes[at + 1] != 0 {
                    out.bytes[at + 1] = 0xd0 + number;
                    number = (number + 1) % 8;
                }
            }
        } else {
            let steps = self.lead(from)?;
            for group in 0..lead * self.across {
                self.put_lead(&mut out, group, &steps)?;
            }
            // One more byte tells a dropped one from a marker.
            let coded = *from_byte..(to_byte + 2).min(self.file.len());
            let plain = Plain::new(self.file.get(coded)?).bytes;
            let (mut bit, last) = (from.bit % 8, to.bit - from.bit / 8 * 8);
            while bit < last {
                let count = (last - bit).min(32);
                out.put(bits_at(&plain, bit) >> (64 - count), count as u32);
                bit += count;
            }
            let padding = (8 - out.count) % 8;
            out.put((1 << padding) - 1, padding);
        }
        out.bytes.extend_from_slice(&[0xff, 0xd9]);
        Some((out.bytes, (rows.start - first + lead) * self.step))
    }

    /// One group of plain blocks on the way to the levels of a row.
    fn put_lead(&self, out: &mut Bits, group: usize, steps: &[Vec<i32>; 4]) -> Option<()> {
        for block in &self.blocks {
            let steps = steps[block.component].get(group).filter(|_| block.first);
            let step = steps.copied().unwrap_or(0);
            let size = step.unsigned_abs().checked_ilog2().map_or(0, |log| log + 1);
            let (code, len) = self.levels[block.level].as_ref()?.code(size as u8)?;
            out.put(code.into(), len.into());
            let below = if step < 0 { (1 << size) - 1 } else { 0 };
            out.put((step + below) as u64, size);
            let (code, len) = self.details[block.detail].as_ref()?.code(0)?;
            out.put(code.into(), len.into());
        }
        Some(())
    }
}

/// Whether only the padding of the last byte lies between a group and the end.
fn ends_at(last: &Start, end: usize) -> bool {
    last.bit <= end && end - last.bit < 8
}

/// Reads one group of blocks. `None` if it has a code that the tables do not
/// know, or a block with too many coefficients.
#[inline(always)]
fn pass_group(plain: &[u8], start: Start, tables: &[(usize, &Table, &Table)]) -> Option<Start> {
    let Start {
        mut bit,
        mut levels,
        ..
    } = start;
    for (component, level, detail) in tables {
        let next = bits_at(plain, bit);
        let (len, size) = level.symbols[(next >> 48) as usize];
        if len == 0 || size > 15 {
            return None;
        }
        if size > 0 {
            let value = ((next << len) >> (64 - size)) as i32;
            let below = value < 1 << (size - 1);
            let change = value - if below { (1 << size) - 1 } else { 0 };
            levels[*component] = levels[*component].wrapping_add(change);
        }
        bit += usize::from(len + size);
        let (mut at, mut ends) = (1, false);
        while at < 64 && !ends {
            let mut next = bits_at(plain, bit);
            let mut taken = 0;
            // A code with its bits has up to 31.
            while at < 64 && !ends && taken <= 57 - 31 {
                let (bits, covers, last) = detail.steps[(next >> (64 - STEP_BITS)) as usize];
                let bits = if bits > 0 && at + u32::from(covers) + u32::from(last) <= 64 {
                    (at, ends) = (at + u32::from(covers), last);
                    bits
                } else {
                    let (len, symbol) = detail.symbols[(next >> 48) as usize];
                    if len == 0 {
                        return None;
                    }
                    ends = ends_block(symbol);
                    at += if ends { 0 } else { u32::from(symbol >> 4) + 1 };
                    len + (symbol & 15)
                };
                next <<= bits;
                taken += usize::from(bits);
            }
            bit += taken;
        }
        if at > 64 {
            return None;
        }
    }
    Some(Start {
        bit,
        levels,
        faulty: false,
    })
}

/// Coded data that is written bit by bit.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    held: u64,
    count: u32,
}

impl Bits {
    /// Adds up to 32 bits.
    #[inline(always)]
    fn put(&mut self, bits: u64, count: u32) {
        self.held = self.held << count | bits;
        self.count += count;
        while self.count >= 8 {
            self.count -= 8;
            let byte = (self.held >> self.count) as u8;
            self.bytes.push(byte);
            if byte == 0xff {
                self.bytes.push(0);
            }
        }
    }
}
