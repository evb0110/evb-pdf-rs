//! EVB: share the JPEG frame between admission, row checks and image decoding.
use std::borrow::Cow;

pub(crate) fn u16_at(data: &[u8], at: usize) -> Option<usize> {
    let bytes = data.get(at..)?.first_chunk::<2>()?;
    Some(usize::from(u16::from_be_bytes(*bytes)))
}

/// Locations needed to check and decode a JPEG in a PDF image.
pub struct JpegHeaders {
    /// The offset of the frame header.
    pub frame: usize,
    /// The offset of the first scan header.
    pub scan: usize,
    /// Markers inside the compressed data: restarts, or further scans, which
    /// also follow a first scan without all components.
    pub has_inner_markers: bool,
}

/// The marker and place of each segment, up to the first scan header. Ends early
/// if there is none. Follows the lengths, so an embedded preview is passed over.
pub(crate) fn jpeg_segments(data: &[u8]) -> impl Iterator<Item = (u8, usize)> + '_ {
    let start = data.windows(2).position(|pair| pair == [0xff, 0xd8]);
    let mut next = start.map(|at| at + 2);
    std::iter::from_fn(move || {
        let mut at = next.take()?;
        loop {
            at += data.get(at..)?.iter().position(|byte| *byte == 0xff)?;
            match *data.get(at + 1)? {
                0xff => at += 1,
                0x00 | 0x01 | 0xd0..=0xd8 => at += 2,
                0xd9 => return None,
                0xda => return Some((0xda, at)),
                marker => {
                    next = Some(at + 2 + u16_at(data, at + 2)?);
                    return Some((marker, at));
                }
            }
        }
    })
}

/// Find the frame and the first scan.
pub fn jpeg_headers(data: &[u8]) -> Option<JpegHeaders> {
    let mut frame = None;
    let mut has_inner_markers = false;
    for (marker, at) in jpeg_segments(data) {
        if marker == 0xda {
            let frame = frame?;
            has_inner_markers |= data.get(at + 4)? < data.get(frame + 9)?;
            return Some(JpegHeaders {
                frame,
                scan: at,
                has_inner_markers,
            });
        }
        has_inner_markers |= marker == 0xc2;
        has_inner_markers |= marker == 0xdd && u16_at(data, at + 4)? > 0;
        if matches!(marker, 0xc0..=0xcf) && !matches!(marker, 0xc4 | 0xc8 | 0xcc) {
            frame = Some(at);
        }
    }
    None
}

impl JpegHeaders {
    /// Keep the existing correction for oversized JPEGs in both the
    /// interpreter and its check for missing rows.
    pub fn prepare(&self, data: &mut Cow<'_, [u8]>, width: u32, height: u32) -> Option<()> {
        let rows = u16_at(data, self.frame + 5)?;
        let columns = u16_at(data, self.frame + 7)?;
        if rows == 0 {
            self.resolve_height(data, width, height)?;
        } else if rows as u64 * columns as u64 > u64::from(width) * u64::from(height) {
            let target = data.to_mut().get_mut(self.frame + 5..self.frame + 9)?;
            target[..2].copy_from_slice(&u16::try_from(height).ok()?.to_be_bytes());
            target[2..].copy_from_slice(&u16::try_from(width).ok()?.to_be_bytes());
        }
        Some(())
    }

    /// Give the row decoder a known height. Otherwise the full decoder
    /// allocates its maximum height and the scanline decoder refuses DNL.
    pub fn resolve_height(&self, data: &mut Cow<'_, [u8]>, width: u32, height: u32) -> Option<()> {
        if u16_at(data, self.frame + 5)? != 0 {
            return Some(());
        }
        // A zero height defers the row count to DNL after the first scan.
        // Only trust the PDF's dimensions if the frame width agrees.
        let height = u16::try_from(height).ok()?;
        if height == 0 || width == 0 || u16_at(data, self.frame + 7)? != width as usize {
            return None;
        }
        // The marker following the first entropy-coded scan, ignoring
        // stuffed bytes, fill bytes and restarts. Some writers omit DNL.
        let mut at = self.scan + 2 + u16_at(data, self.scan + 2)?;
        while let Some(offset) = data.get(at..)?.iter().position(|byte| *byte == 0xff) {
            at += offset;
            match data.get(at + 1)? {
                0xff => at += 1,
                0x00 | 0xd0..=0xd7 => at += 2,
                0xdc => {
                    if u16_at(data, at + 2)? != 4 || u16_at(data, at + 4)? != height as usize {
                        return None;
                    }
                    data.to_mut().drain(at..at + 6);
                    break;
                }
                _ => break,
            }
        }
        data.to_mut()
            .get_mut(self.frame + 5..self.frame + 7)?
            .copy_from_slice(&height.to_be_bytes());
        Some(())
    }
}
