//! Large CAD pages often alternate a dash phase with a single, tiny stroked
//! segment millions of times. Keep the page in paint order, but replace those
//! runs by spatially bounded, replayable strokes. Hayro still interprets the
//! remaining PDF, including all clips, fonts, images and complex paths.
//!
//! Only the page's direct content may take this path. Neither the full
//! decompressed stream nor an instruction tree is ever materialized.

mod raster;
mod scan;
mod syntax;

use hayro_interpret::hayro_syntax::object::{Dict, Name, Object, Stream};
use hayro_interpret::hayro_syntax::page::Resources;
use hayro_interpret::Stop;
use kurbo::Rect;
use std::borrow::Cow;
use std::collections::HashSet;

use crate::MAX_CONTENT_STREAM_BYTES;
pub(crate) use raster::Replay;
use syntax::{command, skip_space, Command};

const MAX_INPUT: usize = 512 * 1024 * 1024;
const MAX_OPERAND_BYTES: usize = 64 * 1024;
const MAX_SEGMENTS: usize = 8_000_000;
const MAX_DASH_STEPS: usize = 32_000_000;
const MAX_RUNS: usize = 65_536;
const MAX_RESIDUAL_OPS: usize = 1_000_000;
const BLOCK_SIZE: usize = 128;
// Keep addresses stable while streaming. A single growing Vec would briefly
// need both the old and new allocation in the non-shrinking WASM heap.
const CHUNK_SIZE: usize = 16 * 1024;
const INFLATE_BLOCK: usize = 256 * 1024;

#[derive(Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct Drawing {
    pub(crate) program: Vec<u8>,
    fills: Vec<Polygon>,
    runs: Vec<Run>,
    blocks: Vec<Block>,
    chunks: Vec<Vec<Segment>>,
}

impl Drawing {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.program.capacity()
            + size_of_val(self.fills.as_slice())
            + size_of_val(self.runs.as_slice())
            + size_of_val(self.blocks.as_slice())
            + self
                .chunks
                .iter()
                .map(|chunk| size_of_val(chunk.as_slice()))
                .sum::<usize>()
    }
}

// Only self-contained, straight-edge fills qualify. Keep the original PDF
// bytes, including the fill rule, for every polygon intersecting the tile.
#[cfg_attr(test, derive(Debug, PartialEq))]
struct Polygon {
    bounds: Rect,
    start: usize,
    end: usize,
}

#[cfg_attr(test, derive(Debug, PartialEq))]
struct Run {
    offset: usize,
    end: usize,
    color: [u8; 3],
    cap: u8,
}

#[cfg_attr(test, derive(Debug, PartialEq))]
struct Block {
    bounds: Rect,
    start: usize,
    len: usize,
}

#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
struct Segment {
    from: [f32; 2],
    to: [f32; 2],
    width: f32,
}

#[derive(Clone, Copy)]
enum Dash {
    Solid,
    Pattern {
        lengths: [f32; 6],
        count: usize,
        period: f32,
        phase: f32,
    },
    Other,
}

#[derive(Clone, Copy)]
struct State {
    width: f32,
    color: [u8; 3],
    cap: u8,
    dash: Dash,
    // An arbitrary transform or stroking graphics state delegates paths to
    // the interpreter until a matching restore returns to a simple state.
    delegated: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            width: 1.,
            color: [0; 3],
            cap: 0,
            dash: Dash::Solid,
            delegated: false,
        }
    }
}

#[derive(Default)]
struct Compiler<'a> {
    drawing: Drawing,
    state: State,
    stack: Vec<State>,
    fill_only_states: HashSet<Name<'a>>,
    path: bool,
    polygon: Option<Polygon>,
    text: bool,
    pending_dash: Vec<u8>,
    dash_prefix_len: usize,
    pending_width: Vec<u8>,
    segments: usize,
    ops: usize,
    input: usize,
    strokes: usize,
    dash_steps: usize,
    stop: Stop,
}

impl Drawing {
    pub(crate) fn compile(
        res: &Resources<'_>,
        streams: &[Stream<'_>],
        budget: &crate::ImageBudget,
    ) -> Option<Self> {
        if res.color_spaces.contains_key(b"DefaultRGB")
            || res.color_spaces.contains_key(b"DefaultGray")
        {
            return None;
        }
        let mut fill_only_states = HashSet::new();
        // Nonstroking opacity does not affect our opaque stroke batches.
        // Other graphics state effects must be rendered by Hayro. Appearance
        // forms use their own interpreter and are subject to resource limits.
        for name in res.ext_g_states.keys() {
            let state = res.ext_g_states.get::<Dict<'_>>(&name)?;
            if state
                .keys()
                .all(|key| matches!(key.as_ref(), b"Type" | b"ca"))
            {
                fill_only_states.insert(name);
            }
        }
        // Decrypted streams are copies, and a page may name one many times.
        let mut copied = 0;
        let streams = streams
            .iter()
            .map(|stream| {
                let input = input(stream)?;
                if let (Cow::Owned(raw), _) = &input {
                    copied += raw.len();
                }
                (copied <= MAX_INPUT).then_some(input)
            })
            .collect::<Option<Vec<_>>>()?;
        let inputs = streams
            .iter()
            .map(|(raw, flate)| (raw.as_ref(), *flate))
            .collect::<Vec<_>>();
        // One thread inflates and one applies. Neither ever waits for more
        // than four parsers. The browser build has no threads.
        let parsers = match budget.cores() {
            cores @ 3.. => (cores - 2).min(4),
            _ => 0,
        };
        read(&fill_only_states, &inputs, parsers, &budget.stop)
    }
}

/// Reads on several threads if there are any. The serial reader has the last
/// word: a cut inside a very long string can only fail the other one.
fn read(
    fill_only_states: &HashSet<Name<'_>>,
    inputs: &[scan::Input<'_>],
    parsers: usize,
    stop: &Stop,
) -> Option<Drawing> {
    let compiler = || Compiler {
        fill_only_states: fill_only_states.clone(),
        stop: stop.clone(),
        ..Compiler::default()
    };
    if parsers > 0 {
        let drawing = compiler().read(inputs, parsers);
        if drawing.is_some() {
            return drawing;
        }
    }
    compiler().read(inputs, 0)
}

impl Compiler<'_> {
    fn read(mut self, inputs: &[scan::Input<'_>], parsers: usize) -> Option<Drawing> {
        let mut pending = Vec::with_capacity(INFLATE_BLOCK + MAX_OPERAND_BYTES);
        if parsers == 0 || !scan::feed(&mut self, inputs, &mut pending, parsers)? {
            let mut text = scan::Text::new(inputs.to_vec());
            let mut block = vec![0; INFLATE_BLOCK];
            loop {
                let read = text.read(&mut block)?;
                if read == 0 {
                    break;
                }
                self.feed(&mut pending, &block[..read])?;
            }
        }
        self.feed(&mut pending, &[])?;
        self.flush()?;
        // Do not admit generic bombs with a stray line or whitespace padding.
        if !pending.is_empty()
            || self.text
            || !self.stack.is_empty()
            || self.path
            || self.strokes < self.input / 512
            || self.drawing.runs.is_empty()
        {
            return None;
        }
        Some(self.drawing)
    }
}

/// The stream's bytes and whether they are deflated. Refuses other filters.
fn input<'a>(stream: &Stream<'a>) -> Option<(Cow<'a, [u8]>, bool)> {
    let dict = stream.dict();
    if [b"F".as_slice(), b"DP", b"DecodeParms"]
        .iter()
        .any(|k| dict.contains_key(k))
    {
        return None;
    }
    let raw = stream.raw_data();
    if !dict.contains_key(b"Filter") {
        return Some((raw, false));
    }
    let flate = |name: &Name<'_>| matches!(name.as_ref(), b"FlateDecode" | b"Fl");
    match dict.get::<Object<'_>>(b"Filter")? {
        Object::Name(n) if flate(&n) => {}
        Object::Array(a)
            if a.iter::<Object<'_>>().take(2).count() == 1
                && a.iter::<Name<'_>>().next().is_some_and(|n| flate(&n)) => {}
        _ => return None,
    }
    Some((raw, true))
}

impl Compiler<'_> {
    fn feed(&mut self, pending: &mut Vec<u8>, block: &[u8]) -> Option<()> {
        self.input += block.len();
        if self.input > MAX_INPUT || self.stop.wanted() {
            return None;
        }
        pending.extend_from_slice(block);
        let mut pos = 0;
        loop {
            pos = skip_space(pending, pos);
            let bytes = &pending[pos..];
            if self.batches_lines()
                && matches!(bytes.first(), Some(b'0'..=b'9' | b'-' | b'.' | b'+'))
            {
                if let Some((from, to, len)) = syntax::line(bytes) {
                    self.stroke(from, to)?;
                    pos += len;
                    continue;
                }
                // Leave enough look-ahead for a line straddling two blocks.
                if bytes.len() < 128 && !block.is_empty() {
                    break;
                }
            }
            if bytes.first() == Some(&b'[') && !self.pending_dash.is_empty() {
                let prefix = &self.pending_dash[..self.dash_prefix_len];
                if let Some((offset, len)) = syntax::dash_phase(bytes, prefix) {
                    if self.repeat_dash(&bytes[..len], offset) {
                        pos += len;
                        continue;
                    }
                }
            }
            let Some(cmd) = command(bytes) else {
                break;
            };
            pos += cmd.raw.len();
            self.ordinary(&cmd)?;
        }
        pending.drain(..pos);
        (pending.len() <= MAX_OPERAND_BYTES).then_some(())
    }

    fn emit(&mut self, raw: &[u8]) -> Option<()> {
        self.ops += 1;
        if self.ops > MAX_RESIDUAL_OPS
            || self.drawing.program.len() + raw.len() + 1 > MAX_CONTENT_STREAM_BYTES
        {
            return None;
        }
        self.drawing.program.extend_from_slice(raw);
        self.drawing.program.push(b'\n');
        Some(())
    }

    fn flush(&mut self) -> Option<()> {
        let end = self.drawing.blocks.len();
        if end > self.drawing.runs.last().map_or(0, |r| r.end) {
            if self.drawing.runs.len() >= MAX_RUNS {
                return None;
            }
            self.drawing.runs.push(Run {
                offset: self.drawing.program.len(),
                end,
                color: self.state.color,
                cap: self.state.cap,
            });
        }
        // Restore the final state for any following ordinary paint (including
        // a compound stroke). Intermediate settings affected only our lines.
        let mut dash = std::mem::take(&mut self.pending_dash);
        let mut width = std::mem::take(&mut self.pending_width);
        for raw in [&mut dash, &mut width] {
            if !raw.is_empty() {
                self.emit(raw)?;
                raw.clear();
            }
        }
        self.pending_dash = dash;
        self.pending_width = width;
        Some(())
    }

    fn ordinary(&mut self, cmd: &Command<'_>) -> Option<()> {
        if !matches!(cmd.op, b"m" | b"l" | b"h" | b"f*" | b"f" | b"F") {
            self.polygon = None;
        }
        match cmd.op {
            b"d" => {
                let (array, phase) = cmd.dash()?;
                let period: f32 = array.iter().sum();
                if phase < 0.
                    || array.iter().any(|&x| x < 0.)
                    || (!array.is_empty() && period == 0.)
                {
                    return None;
                }
                self.state.dash = match array.len() {
                    0 => Dash::Solid,
                    count @ (2 | 4 | 6) if period >= 0.1 => {
                        let mut lengths = [0.; 6];
                        lengths[..count].copy_from_slice(array);
                        Dash::Pattern {
                            lengths,
                            count,
                            period,
                            phase: phase % period,
                        }
                    }
                    _ => Dash::Other,
                };
                self.dash_prefix_len = cmd.raw.iter().position(|&b| b == b']')? + 1;
                self.pending_dash.clear();
                self.pending_dash.extend_from_slice(cmd.raw);
                return Some(());
            }
            b"w" => {
                let &[width] = cmd.numbers()? else {
                    return None;
                };
                if width < 0. {
                    return None;
                }
                self.state.width = width;
                self.pending_width.clear();
                self.pending_width.extend_from_slice(cmd.raw);
                return Some(());
            }
            _ => self.flush()?,
        }
        let channel = |n: f32| (255. * n.clamp(0., 1.)).round() as u8;
        match (cmd.op, cmd.numbers()) {
            (b"q", Some([])) if self.stack.len() < 64 => self.stack.push(self.state),
            (b"Q", Some([])) => self.state = self.stack.pop()?,
            (b"cm", Some([_, _, _, _, _, _])) => self.state.delegated = true,
            (b"J", Some([cap])) if matches!(*cap, 0. | 1. | 2.) => self.state.cap = *cap as u8,
            (b"RG", Some([r, g, b])) => self.state.color = [channel(*r), channel(*g), channel(*b)],
            (b"G", Some([g])) => self.state.color = [channel(*g); 3],
            (b"m" | b"l", Some(&[x, y])) => {
                let pt = (f64::from(x), f64::from(y));
                if cmd.op == b"m" && !self.path && !self.state.delegated && !self.text {
                    self.polygon = Some(Polygon {
                        start: self.drawing.program.len(),
                        end: 0,
                        bounds: Rect::from_points(pt, pt),
                    });
                } else if let Some(p) = &mut self.polygon {
                    p.bounds = p.bounds.union_pt(pt);
                }
                self.path = true;
            }
            (b"re" | b"v" | b"y", Some([_, _, _, _]))
            | (b"c", Some([_, _, _, _, _, _]))
            | (b"h" | b"W" | b"W*", Some([])) => self.path = true,
            (b"n" | b"f" | b"F" | b"f*" | b"B" | b"B*" | b"b" | b"b*" | b"S" | b"s", Some([])) => {
                if let Some(mut polygon) = self.polygon.take() {
                    polygon.end = self.drawing.program.len() + cmd.raw.len() + 1;
                    self.drawing.fills.push(polygon);
                }
                self.path = false
            }
            (b"BT", Some([])) if !self.text => self.text = true,
            (b"ET", Some([])) if self.text => self.text = false,
            (b"gs", _) if cmd.named(0) => {
                if !self.fill_only_states.contains(cmd.name?) {
                    self.state.delegated = true;
                }
            }
            (b"Do", _) if cmd.named(0) => {}
            (b"Tf", _) if cmd.named(1) => {}
            (b"Tj", _) if self.text && cmd.text() => {}
            (b"Tm", Some([_, _, _, _, _, _]))
            | (b"Td" | b"TD", Some([_, _]))
            | (b"g" | b"j" | b"M" | b"TL" | b"Tc" | b"Tw" | b"Ts" | b"Tz", Some([_]))
            | (b"rg", Some([_, _, _]))
            | (b"k", Some([_, _, _, _])) => {}
            _ => return None,
        }
        self.emit(cmd.raw)
    }

    #[inline]
    fn stroke(&mut self, from: [f32; 2], to: [f32; 2]) -> Option<()> {
        self.strokes += 1;
        let Dash::Pattern {
            lengths,
            count,
            period,
            phase,
        } = self.state.dash
        else {
            return self.add(from, to);
        };
        let dx = to[0] - from[0];
        let dy = to[1] - from[1];
        let length = (dx * dx + dy * dy).sqrt();
        if phase < lengths[0] && length <= lengths[0] - phase {
            return self.add(from, to);
        }
        if count == 2 && phase >= lengths[0] && phase > 0. && length < period - phase {
            return Some(());
        }
        // Bound expansion separately from the number of source operators.
        if length / period > 65_536. {
            return None;
        }
        let point = |t: f64| {
            if t <= 0. {
                return from;
            }
            if t >= f64::from(length) {
                return to;
            }
            let fraction = t as f32 / length;
            [from[0] + dx * fraction, from[1] + dy * fraction]
        };
        let mut start = -f64::from(phase);
        let mut index = 0;
        // Use f64 for stepping to avoid losing tiny dashes on long lines.
        // A zero on-length with a round cap paints a dot.
        while start <= f64::from(length) {
            self.dash_steps += 1;
            if self.dash_steps > MAX_DASH_STEPS {
                return None;
            }
            let end = start + f64::from(lengths[index]);
            if index.is_multiple_of(2)
                && ((end > 0. && start < f64::from(length))
                    || (start >= 0. && (start == end || length == 0.)))
            {
                self.add(point(start), point(end))?;
            }
            start = end;
            index += 1;
            if index == count {
                index = 0;
            }
        }
        Some(())
    }

    #[inline]
    fn add(&mut self, from: [f32; 2], to: [f32; 2]) -> Option<()> {
        if from == to && self.state.cap != 1 {
            return Some(());
        }
        let start = self.segments;
        if start >= MAX_SEGMENTS {
            return None;
        }
        let blocks = &mut self.drawing.blocks;
        let width = self.state.width;
        let bounds = Rect::new(from[0] as f64, from[1] as f64, to[0] as f64, to[1] as f64)
            .abs()
            .inflate(width as f64, width as f64);
        let new_chunk = start.is_multiple_of(CHUNK_SIZE);
        if new_chunk {
            self.drawing.chunks.push(Vec::with_capacity(CHUNK_SIZE));
        }
        if new_chunk
            || blocks.len() == self.drawing.runs.last().map_or(0, |r| r.end)
            || blocks.last()?.len == BLOCK_SIZE
        {
            blocks.push(Block {
                bounds,
                start,
                len: 0,
            });
        }
        let block = blocks.last_mut()?;
        block.bounds = block.bounds.union(bounds);
        block.len += 1;
        self.drawing
            .chunks
            .last_mut()?
            .push(Segment { from, to, width });
        self.segments += 1;
        Some(())
    }
}

#[cfg(test)]
mod tests;
