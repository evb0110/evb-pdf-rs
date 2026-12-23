//! A deliberately small grammar for the streaming drawing compiler. No inline
//! images, dictionaries or marked content. A string is always one operand,
//! even if its bytes look like a path or a drawing operator.
//! The caller retries an unfinished instruction after the next inflate block.

pub(super) struct Command<'a> {
    pub op: &'a [u8],
    pub raw: &'a [u8],
    numbers: [f32; 8],
    count: usize,
    array: Option<usize>,
    pub name: Option<&'a [u8]>,
    string: bool,
}

impl Command<'_> {
    pub fn numbers(&self) -> Option<&[f32]> {
        (self.name.is_none() && !self.string && self.array.is_none())
            .then(|| &self.numbers[..self.count])
    }

    pub fn dash(&self) -> Option<(&[f32], f32)> {
        let n = self.array?;
        (n + 1 == self.count && self.name.is_none() && !self.string)
            .then(|| (&self.numbers[..n], self.numbers[n]))
    }

    pub fn named(&self, args: usize) -> bool {
        self.name.is_some() && self.count == args && !self.string && self.array.is_none()
    }

    pub fn text(&self) -> bool {
        self.string && self.count == 0 && self.name.is_none() && self.array.is_none()
    }
}

#[inline]
pub(super) fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\r' | b'\n' | b'\t' | 12)
}

#[inline]
pub(super) fn skip_space(input: &[u8], mut pos: usize) -> usize {
    while input.get(pos).is_some_and(|&byte| is_space(byte)) {
        pos += 1;
    }
    pos
}

#[inline]
fn number(input: &[u8], pos: &mut usize) -> Option<f32> {
    let negative = *input.get(*pos)? == b'-';
    if negative || input[*pos] == b'+' {
        *pos += 1;
    }
    let start = *pos;
    let mut value = 0u32;
    // A PDF number has at most two digit runs. Only use the accumulator
    // for <= 9 digits, where it is exact. Longer numbers are parsed below
    // from their spelling, without a checked multiply per digit on WASM.
    while let b @ b'0'..=b'9' = *input.get(*pos)? {
        value = value.wrapping_mul(10).wrapping_add(u32::from(b - b'0'));
        *pos += 1;
    }
    let integers = *pos - start;
    let decimals = if input[*pos] == b'.' {
        *pos += 1;
        let first = *pos;
        while let b @ b'0'..=b'9' = *input.get(*pos)? {
            value = value.wrapping_mul(10).wrapping_add(u32::from(b - b'0'));
            *pos += 1;
        }
        *pos - first
    } else {
        0
    };
    let digits = integers + decimals;
    if digits == 0 {
        return None;
    }
    const POWERS: [f64; 10] = [
        1.,
        10.,
        100.,
        1000.,
        10000.,
        100000.,
        1000000.,
        10000000.,
        100000000.,
        1000000000.,
    ];
    if digits > 9 {
        let value = std::str::from_utf8(&input[start..*pos])
            .ok()?
            .parse::<f32>()
            .ok()?;
        return (value <= 1.0e9).then_some(if negative { -value } else { value });
    }
    let divisor = POWERS[decimals];
    let n = (f64::from(value) / divisor) as f32;
    Some(if negative { -n } else { n })
}

fn string_end(input: &[u8], mut pos: usize) -> Option<usize> {
    let mut depth = 1usize;
    while depth > 0 {
        match *input.get(pos)? {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b'\\' => pos += 1,
            _ => {}
        }
        pos += 1;
    }
    Some(pos)
}

pub(super) fn command(input: &[u8]) -> Option<Command<'_>> {
    let mut cmd = Command {
        op: &[],
        raw: &[],
        numbers: [0.; 8],
        count: 0,
        array: None,
        name: None,
        string: false,
    };
    let mut pos = 0;
    let mut in_array = false;
    loop {
        pos = skip_space(input, pos);
        let start = pos;
        match *input.get(pos)? {
            b'-' | b'+' | b'.' | b'0'..=b'9' => {
                *cmd.numbers.get_mut(cmd.count)? = number(input, &mut pos)?;
                cmd.count += 1;
                if !matches!(input[pos], b' ' | b'\r' | b'\n' | b'\t' | 12 | b']') {
                    return None;
                }
            }
            b'[' if !in_array && pos == 0 => {
                pos += 1;
                in_array = true;
            }
            b']' if in_array => {
                pos += 1;
                cmd.array = Some(cmd.count);
                in_array = false;
            }
            b'/' if pos == 0 => {
                pos += 1;
                while matches!(
                    input.get(pos),
                    Some(b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.')
                ) {
                    pos += 1;
                }
                cmd.name = Some(&input[1..pos]);
                if pos == 1 || skip_space(input, pos) == pos {
                    return None;
                }
            }
            b'(' if pos == 0 => {
                cmd.string = true;
                pos = string_end(input, pos + 1)?;
            }
            b'<' if pos == 0 => {
                cmd.string = true;
                pos += 1;
                while input.get(pos)?.is_ascii_hexdigit() || input[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if input[pos] != b'>' {
                    return None;
                }
                pos += 1;
            }
            b'a'..=b'z' | b'A'..=b'Z' if !in_array => {
                while matches!(input.get(pos), Some(b'a'..=b'z' | b'A'..=b'Z' | b'*')) {
                    pos += 1;
                }
                if skip_space(input, pos) == pos {
                    return None;
                }
                cmd.op = &input[start..pos];
                cmd.raw = &input[..pos];
                return Some(cmd);
            }
            _ => return None,
        }
    }
}

// Recognize the dominant sequence without constructing three Command values.
// Use the same number grammar and require a token boundary after every operand.
#[inline]
fn separated_number(input: &[u8], pos: &mut usize) -> Option<f32> {
    let n = number(input, pos)?;
    let next = skip_space(input, *pos);
    if next == *pos {
        return None;
    }
    *pos = next;
    Some(n)
}

#[inline]
fn operator(input: &[u8], pos: &mut usize, op: u8) -> Option<()> {
    if *input.get(*pos)? != op {
        return None;
    }
    *pos += 1;
    let end = skip_space(input, *pos);
    if *pos == end {
        return None;
    }
    *pos = end;
    Some(())
}

#[inline]
pub(super) fn line(input: &[u8]) -> Option<([f32; 2], [f32; 2], usize)> {
    let mut pos = 0;
    let from = [
        separated_number(input, &mut pos)?,
        separated_number(input, &mut pos)?,
    ];
    operator(input, &mut pos, b'm')?;
    let to = [
        separated_number(input, &mut pos)?,
        separated_number(input, &mut pos)?,
    ];
    operator(input, &mut pos, b'l')?;
    operator(input, &mut pos, b'S')?;
    Some((from, to, pos))
}

#[inline]
pub(super) fn dash_phase(input: &[u8], prefix: &[u8]) -> Option<(f32, usize)> {
    let tail = input.strip_prefix(prefix)?;
    let mut pos = skip_space(tail, 0);
    let phase = separated_number(tail, &mut pos)?;
    if phase < 0. || tail.get(pos) != Some(&b'd') || skip_space(tail, pos + 1) == pos + 1 {
        return None;
    }
    Some((phase, prefix.len() + pos + 1))
}
