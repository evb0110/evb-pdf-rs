//! Follows the codes of one progressive JPEG scan without decoding a picture.
use super::u16_at;

/// `None` if the data of the scan ends before its last block. Tables are taken
/// from everything in front of the scan. A scan that only adds bits to known
/// coefficients is not followed: its codes depend on the scans before it.
pub(super) fn holds_all_blocks(data: &[u8], frame: usize, scan: usize) -> Option<()> {
    let count = usize::from(*data.get(scan + 4)?);
    let end = scan + 5 + 2 * count;
    let [first, last, precision] = *data.get(end..)?.first_chunk::<3>()?;
    if precision >> 4 != 0 {
        return Some(());
    }
    let (tables, restart) = tables_before(data, scan)?;
    let (height, width) = (u16_at(data, frame + 5)?, u16_at(data, frame + 7)?);
    let components = data.get(frame + 10..)?;
    let components = components.get(..3 * usize::from(*data.get(frame + 9)?))?;
    let sampling = |component: &[u8]| {
        (
            usize::from(component[1] >> 4),
            usize::from(component[1] & 15),
        )
    };
    let samplings = || components.chunks_exact(3).map(sampling);
    let across = 8 * samplings().map(|(h, _)| h).max()?;
    let down = 8 * samplings().map(|(_, v)| v).max()?;
    if across == 0 || down == 0 || width == 0 || height == 0 {
        return None;
    }
    // The table of each block that is sent together.
    let mut group = Vec::new();
    let mut groups = width.div_ceil(across) * height.div_ceil(down);
    for chosen in data[scan + 5..end].chunks_exact(2) {
        let component = components.chunks_exact(3).find(|it| it[0] == chosen[0])?;
        let (h, v) = sampling(component);
        let table = if first == 0 {
            tables[usize::from(chosen[1] >> 4 & 3)]
        } else {
            tables[4 + usize::from(chosen[1] & 3)]
        }?;
        if count == 1 {
            groups = (width * h).div_ceil(across) * (height * v).div_ceil(down);
            group.push(table);
        } else {
            group.extend(std::iter::repeat_n(table, h * v));
        }
    }
    let mut bits = Bits {
        data: data.get(end + 3..)?,
        byte: 0,
        left: 0,
    };
    while groups > 0 {
        let mut part = if restart == 0 {
            groups
        } else {
            groups.min(restart)
        };
        groups -= part;
        while part > 0 {
            if first == 0 {
                for table in &group {
                    let size = bits.symbol(table)?;
                    bits.take(size)?;
                }
                part -= 1;
                continue;
            }
            let mut at = first;
            let mut blocks = 1;
            while at <= last {
                let symbol = bits.symbol(group.first()?)?;
                let (zeros, size) = (symbol >> 4, symbol & 15);
                if size == 0 && zeros < 15 {
                    // This block and some more end here.
                    blocks = (1 << zeros) + bits.take(zeros)?;
                    break;
                }
                bits.take(size)?;
                at = at.saturating_add(zeros + 1);
            }
            part = part.saturating_sub(blocks);
        }
        if groups > 0 {
            bits.restart()?;
        }
    }
    Some(())
}

/// Four tables for the first coefficient and four for the others, each with 16
/// counts and then its symbols, and the number of block groups between restarts.
type Tables<'a> = ([Option<&'a [u8]>; 8], usize);

fn tables_before(data: &[u8], scan: usize) -> Option<Tables<'_>> {
    let mut tables = [None; 8];
    let mut restart = 0;
    let mut at = data.windows(2).position(|pair| pair == [0xff, 0xd8])? + 2;
    loop {
        at += data.get(at..)?.iter().position(|byte| *byte == 0xff)?;
        if at >= scan {
            return Some((tables, restart));
        }
        match data.get(at + 1)? {
            0xff => at += 1,
            0x00 | 0x01 | 0xd0..=0xd8 => at += 2,
            marker => {
                let end = at + 2 + u16_at(data, at + 2)?;
                let mut body = data.get(at + 4..end)?;
                match marker {
                    0xdd => restart = u16_at(body, 0)?,
                    0xc4 => {
                        while let Some((id, rest)) = body.split_first() {
                            let len = rest
                                .get(..16)?
                                .iter()
                                .map(|&n| usize::from(n))
                                .sum::<usize>();
                            let table;
                            (table, body) = rest.split_at_checked(16 + len)?;
                            tables[usize::from(id >> 4 & 1) * 4 + usize::from(id & 3)] =
                                Some(table);
                        }
                    }
                    _ => {}
                }
                at = end;
            }
        }
    }
}

struct Bits<'a> {
    data: &'a [u8],
    byte: u8,
    left: u8,
}

impl Bits<'_> {
    /// `None` at a marker.
    fn bit(&mut self) -> Option<usize> {
        if self.left == 0 {
            self.data = match self.data {
                [0xff, 0x00, rest @ ..] => {
                    self.byte = 0xff;
                    rest
                }
                [0xff, ..] | [] => return None,
                [byte, rest @ ..] => {
                    self.byte = *byte;
                    rest
                }
            };
            self.left = 8;
        }
        self.left -= 1;
        Some(usize::from(self.byte >> self.left & 1))
    }

    fn take(&mut self, count: u8) -> Option<usize> {
        (0..count).try_fold(0, |value, _| Some(value << 1 | self.bit()?))
    }

    fn symbol(&mut self, table: &[u8]) -> Option<u8> {
        let (counts, symbols) = table.split_at_checked(16)?;
        // The first code of each length, and the place of its symbol.
        let (mut code, mut first, mut place) = (0, 0, 0);
        for count in counts {
            let count = usize::from(*count);
            code |= self.bit()?;
            if code < first + count {
                return symbols.get(place + code.checked_sub(first)?).copied();
            }
            place += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        None
    }

    fn restart(&mut self) -> Option<()> {
        self.left = 0;
        while let [0xff, 0xff, ..] = self.data {
            self.data = &self.data[1..];
        }
        let [0xff, 0xd0..=0xd7, rest @ ..] = self.data else {
            return None;
        };
        self.data = rest;
        Some(())
    }
}
