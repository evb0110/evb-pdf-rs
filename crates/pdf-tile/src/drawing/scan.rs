//! Reads the page's text on several threads. Inflating is inherently serial,
//! so one thread inflates pieces which end right after a stroke, others parse
//! them, and the compiler applies the parsed steps in paint order. A piece
//! that did not start where the previous one ended (a cut inside a string)
//! goes through the serial reader instead, so the result is always the same.

use super::syntax::{command, dash_phase, is_space, line, skip_space};
use super::{Compiler, Dash, MAX_INPUT, MAX_OPERAND_BYTES};
use std::sync::{mpsc, Mutex};
use std::thread;
use zlib_rs::{Inflate, InflateFlush, Status};

const PIECE: usize = 1024 * 1024;

/// One content stream: its bytes and whether they are deflated.
pub(super) type Input<'a> = (&'a [u8], bool);

enum Member<'a> {
    Plain(&'a [u8]),
    Flate(&'a [u8], Box<Inflate>),
    End,
}

/// The page's streams as one text, joined by a space like Hayro joins them.
pub(super) struct Text<'a> {
    inputs: std::vec::IntoIter<Input<'a>>,
    member: Option<Member<'a>>,
}

impl<'a> Text<'a> {
    pub(super) fn new(inputs: Vec<Input<'a>>) -> Self {
        Self {
            inputs: inputs.into_iter(),
            member: None,
        }
    }

    /// Fills a part of `dst`, which must not be empty. Zero is the end of the
    /// text and `None` damaged data.
    pub(super) fn read(&mut self, dst: &mut [u8]) -> Option<usize> {
        loop {
            match &mut self.member {
                None => {
                    let Some((raw, flate)) = self.inputs.next() else {
                        return Some(0);
                    };
                    self.member = Some(if flate {
                        Member::Flate(raw, Box::new(Inflate::new(true, 15)))
                    } else {
                        Member::Plain(raw)
                    });
                }
                Some(Member::Plain(raw)) => {
                    if raw.is_empty() {
                        self.member = Some(Member::End);
                        continue;
                    }
                    let (now, rest) = raw.split_at(raw.len().min(dst.len()));
                    dst[..now.len()].copy_from_slice(now);
                    *raw = rest;
                    return Some(now.len());
                }
                Some(Member::Flate(raw, inflater)) => {
                    let before = inflater.total_out();
                    let status = inflater
                        .decompress(
                            &raw[inflater.total_in() as usize..],
                            dst,
                            InflateFlush::NoFlush,
                        )
                        .ok()?;
                    let produced = (inflater.total_out() - before) as usize;
                    match status {
                        Status::StreamEnd => self.member = Some(Member::End),
                        Status::Ok if produced > 0 => {}
                        _ => return None,
                    }
                    if produced > 0 {
                        return Some(produced);
                    }
                }
                Some(Member::End) => {
                    self.member = None;
                    dst[0] = b' ';
                    return Some(1);
                }
            }
        }
    }
}

#[derive(Default)]
struct Piece {
    text: Vec<u8>,
    /// The text starts and ends right after a stroke, as far as the bytes tell.
    starts_clean: bool,
    ends_clean: bool,
    steps: Vec<Step>,
    /// The end of the last complete instruction.
    end: usize,
}

struct Step {
    start: u32,
    kind: Kind,
}

enum Kind {
    Line([f32; 2], [f32; 2]),
    /// The preceding dash array with another phase, and its instruction length.
    Phase(f32, u32),
    Other,
}

impl Piece {
    fn scan(&mut self) {
        self.steps.clear();
        let text = self.text.as_slice();
        let mut prefix: &[u8] = &[];
        let mut pos = 0;
        loop {
            pos = skip_space(text, pos);
            let start = pos as u32;
            let bytes = &text[pos..];
            match bytes.first() {
                Some(b'0'..=b'9' | b'-' | b'.' | b'+') => {
                    if let Some((from, to, len)) = line(bytes) {
                        let kind = Kind::Line(from, to);
                        self.steps.push(Step { start, kind });
                        pos += len;
                        continue;
                    }
                }
                Some(b'[') if !prefix.is_empty() => {
                    if let Some((phase, len)) = dash_phase(bytes, prefix) {
                        let kind = Kind::Phase(phase, len as u32);
                        self.steps.push(Step { start, kind });
                        pos += len;
                        continue;
                    }
                }
                _ => {}
            }
            let Some(cmd) = command(bytes) else {
                break;
            };
            if cmd.op == b"d" && cmd.dash().is_some() {
                let close = cmd.raw.iter().position(|&b| b == b']');
                prefix = close.map_or(&[], |close| &bytes[..=close]);
            }
            let kind = Kind::Other;
            self.steps.push(Step { start, kind });
            pos += cmd.raw.len();
        }
        self.end = pos;
    }
}

/// The place after the last stroke near the end of `text`.
fn last_stroke(text: &[u8]) -> Option<usize> {
    let from = text.len().saturating_sub(MAX_OPERAND_BYTES);
    text[from..]
        .windows(3)
        .rposition(|w| is_space(w[0]) && w[1] == b'S' && is_space(w[2]))
        .map(|at| from + at + 3)
}

fn inflate(
    mut text: Text<'_>,
    spare: &mpsc::Receiver<Piece>,
    mut send: impl FnMut(Option<Piece>) -> bool,
) {
    let mut carry = Vec::new();
    let mut total = 0;
    let mut starts_clean = true;
    loop {
        let mut piece = spare.try_recv().unwrap_or_default();
        // Recycled text keeps its length, so nothing is zeroed twice.
        piece.text.resize(PIECE + MAX_OPERAND_BYTES, 0);
        piece.text[..carry.len()].copy_from_slice(&carry);
        let mut len = carry.len();
        let mut last = false;
        while len < PIECE {
            match text.read(&mut piece.text[len..]) {
                Some(0) => {
                    last = true;
                    break;
                }
                Some(read) => {
                    len += read;
                    total += read;
                }
                None => {
                    send(None);
                    return;
                }
            }
        }
        if total > MAX_INPUT {
            send(None);
            return;
        }
        let cut = if last {
            None
        } else {
            last_stroke(&piece.text[..len])
        };
        carry.clear();
        carry.extend_from_slice(&piece.text[cut.unwrap_or(len)..len]);
        piece.text.truncate(cut.unwrap_or(len));
        piece.starts_clean = starts_clean;
        piece.ends_clean = cut.is_some();
        starts_clean = piece.ends_clean;
        if !send(Some(piece)) || last {
            return;
        }
    }
}

/// Feeds the whole text to `compiler`. `None` refuses the page, and `false`
/// means that no thread could start and nothing was read.
pub(super) fn feed(
    compiler: &mut Compiler<'_>,
    inputs: &[Input<'_>],
    pending: &mut Vec<u8>,
    parsers: usize,
) -> Option<bool> {
    let (work_out, work) = mpsc::channel::<(Piece, mpsc::Sender<Piece>)>();
    let work = Mutex::new(work);
    // Bounds the text in flight. A piece is parsed or waits for its turn.
    let (order_out, order) = mpsc::sync_channel::<Option<mpsc::Receiver<Piece>>>(2 * parsers);
    let (spare_out, spare) = mpsc::channel();
    let work = &work;
    thread::scope(|scope| {
        // Dropped on every way out, which ends the inflater and then the parsers.
        let order = order;
        let parse = move || loop {
            let Ok((mut piece, done)) = work.lock().unwrap().recv() else {
                return;
            };
            if piece.starts_clean {
                piece.scan();
            }
            let _ = done.send(piece);
        };
        let started = (0..parsers)
            .filter(|_| thread::Builder::new().spawn_scoped(scope, parse).is_ok())
            .count();
        let text = Text::new(inputs.to_vec());
        let inflater = thread::Builder::new().spawn_scoped(scope, move || {
            if started == 0 {
                return;
            }
            inflate(text, &spare, |piece| {
                let Some(piece) = piece else {
                    return order_out.send(None).is_ok();
                };
                let (done, parsed) = mpsc::channel();
                work_out.send((piece, done)).is_ok() && order_out.send(Some(parsed)).is_ok()
            });
        });
        if started == 0 || inflater.is_err() {
            return Some(false);
        }
        for parsed in order {
            let piece = parsed?.recv().ok()?;
            compiler.piece(pending, &piece)?;
            let _ = spare_out.send(piece);
        }
        Some(true)
    })
}

impl Compiler<'_> {
    fn piece(&mut self, pending: &mut Vec<u8>, piece: &Piece) -> Option<()> {
        if !piece.starts_clean || !pending.is_empty() {
            self.feed(pending, &piece.text)?;
            if piece.ends_clean {
                // Nothing in the next piece can complete a stroke of this one.
                self.feed(pending, &[])?;
            }
            return Some(());
        }
        self.input += piece.text.len();
        if self.input > MAX_INPUT {
            return None;
        }
        let text = piece.text.as_slice();
        for (index, step) in piece.steps.iter().enumerate() {
            let start = step.start as usize;
            match step.kind {
                Kind::Line(from, to) if self.batches_lines() => {
                    self.stroke(from, to)?;
                    continue;
                }
                Kind::Phase(phase, len)
                    if self.repeat_dash(&text[start..start + len as usize], phase) =>
                {
                    continue;
                }
                _ => {}
            }
            let end = piece
                .steps
                .get(index + 1)
                .map_or(piece.end, |next| next.start as usize);
            let mut pos = start;
            while pos < end {
                let cmd = command(&text[pos..])?;
                self.ordinary(&cmd)?;
                pos = skip_space(text, pos + cmd.raw.len());
            }
        }
        pending.extend_from_slice(&text[piece.end..]);
        (pending.len() <= MAX_OPERAND_BYTES).then_some(())
    }

    /// A plain line now joins the run instead of the residual program.
    pub(super) fn batches_lines(&self) -> bool {
        !self.path && !self.text && !self.state.delegated && !matches!(self.state.dash, Dash::Other)
    }

    /// CAD exporters often emit the same dash array, with only the phase
    /// changed, before every short line. `raw` is the whole instruction.
    pub(super) fn repeat_dash(&mut self, raw: &[u8], offset: f32) -> bool {
        let prefix = self.dash_prefix_len;
        if self.pending_dash.is_empty() || !raw.starts_with(&self.pending_dash[..prefix]) {
            return false;
        }
        let Dash::Pattern { period, phase, .. } = &mut self.state.dash else {
            return false;
        };
        *phase = offset % *period;
        self.pending_dash.truncate(prefix);
        self.pending_dash.extend_from_slice(&raw[prefix..]);
        true
    }
}
