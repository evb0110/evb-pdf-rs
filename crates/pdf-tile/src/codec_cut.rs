//! Pictures whose compressed data ends before their last row.
//!
//! The codecs draw what they can and do not tell that something is missing.
//! That suits a screen. A job that writes a file must know it.
use std::borrow::Cow;

use hayro_interpret::hayro_syntax::object::{Dict, Object, Stream};
use hayro_interpret::Stop;
use zune_jpeg::zune_core::{bytestream::ZCursor, options::DecoderOptions};
use zune_jpeg::JpegDecoder;

use crate::bands::{jpeg, ImageBudget};
use crate::render::ccitt_fast::try_decode_group4_packed;
use crate::validate::{
    decode_ascii85, decode_ascii_hex, image_dimensions, inflate, measure_lzw_bounded,
    measure_run_length_bounded, misses_rows, parse_stream_filters, Inflater, StreamFilter,
};
use crate::MAX_IMAGE_DECODED_BYTES;

mod jpeg_scan;

/// The data of one codec, without the filters around it.
#[derive(Debug, Clone, Copy)]
pub enum CodecData<'a> {
    /// A plain CCITT Group 4 picture, not aligned to bytes.
    Group4 {
        data: &'a [u8],
        columns: u32,
        rows: u32,
    },
    Jpeg {
        data: &'a [u8],
        width: u32,
        height: u32,
    },
    Jpx(&'a [u8]),
}

impl CodecData<'_> {
    /// Whether the data ends before the last row, for a job that decodes a
    /// picture itself. A page that it draws has the same verdict.
    #[must_use]
    pub fn is_cut(self) -> bool {
        match self {
            Self::Group4 {
                data,
                columns,
                rows,
            } => fax_rows_are_missing(
                data,
                &hayro_ccitt::DecodeSettings {
                    columns,
                    rows,
                    end_of_block: true,
                    end_of_line: false,
                    rows_are_byte_aligned: false,
                    encoding: hayro_ccitt::EncodingMode::Group4,
                    strict: false,
                    cancel: None,
                },
                &Stop::default(),
            ),
            Self::Jpeg {
                data,
                width,
                height,
            } => jpeg_is_cut(data, width, height, &ImageBudget::for_job()),
            Self::Jpx(data) => jpx_is_cut(data),
        }
    }

    /// Whether a picture that is not cut may still lack detail, see
    /// [`crate::SinglePageSlice::may_lack_detail`].
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn may_lack_detail(self) -> bool {
        let Self::Jpeg {
            data,
            width,
            height,
        } = self
        else {
            return false;
        };
        let budget = ImageBudget::for_job();
        !jpeg_is_cut(data, width, height, &budget) && budget.has_less_detail()
    }
}

/// Whether a picture that is drawn lost rows. Validation has measured the
/// plain samples of every picture object, so for those only a codec is left.
/// It never sees an inline picture, whose color `channels` the interpreter knows.
/// A cancelled request ends it with "yes", so ask the budget before use.
pub(crate) fn is_cut(
    stream: &Stream<'_>,
    channels: Option<u32>,
    inflater: &mut Inflater,
    budget: &ImageBudget,
) -> bool {
    let dict = stream.dict();
    let Ok(filters) = parse_stream_filters(dict) else {
        return false;
    };
    let mut data = stream.raw_data();
    let last = filters.len().saturating_sub(1);
    let limit = MAX_IMAGE_DECODED_BYTES;
    for (index, (filter, params)) in filters.iter().enumerate() {
        let plain = |len: usize| {
            dict.obj_id().is_none() && misses_rows(dict, |_| channels, len).unwrap_or(false)
        };
        match filter {
            StreamFilter::Crypt if index == 0 => {}
            StreamFilter::Crypt => return false,
            StreamFilter::AsciiHex => data = Cow::Owned(decode_ascii_hex(&data)),
            StreamFilter::Ascii85 => match decode_ascii85(&data, limit) {
                Ok(decoded) => data = Cow::Owned(decoded),
                Err(_) => return false,
            },
            StreamFilter::Flate if index == last => {
                return dict.obj_id().is_none()
                    && inflate(&data, limit, inflater, &mut |_| ()).is_ok_and(plain);
            }
            StreamFilter::Flate => {
                let mut decoded = Vec::new();
                let read = inflate(&data, limit, inflater, &mut |part| {
                    decoded.extend_from_slice(part);
                });
                if read.is_err() {
                    return false;
                }
                data = Cow::Owned(decoded);
            }
            // Nobody wraps a codec in these.
            StreamFilter::Lzw | StreamFilter::RunLength if index != last => return false,
            StreamFilter::Lzw => {
                let early_change = params.get::<u8>(b"EarlyChange") != Some(0);
                return measure_lzw_bounded(&data, early_change, limit).is_ok_and(plain);
            }
            StreamFilter::RunLength => {
                return measure_run_length_bounded(&data, limit).is_ok_and(plain);
            }
            StreamFilter::CcittFax => return fax_is_cut(&data, dict, params, &budget.stop),
            StreamFilter::Dct => {
                let (width, height) = image_dimensions(dict);
                return jpeg_is_cut(&data, width, height, budget);
            }
            StreamFilter::Jbig2 => {
                return jbig2_is_cut(&data)
                    || params
                        .get::<Stream<'_>>(b"JBIG2Globals")
                        .and_then(|globals| globals.decoded_data().ok())
                        .is_some_and(|globals| jbig2_is_cut(&globals));
            }
            StreamFilter::Jpx => return jpx_is_cut(&data),
        }
    }
    dict.obj_id().is_none() && misses_rows(dict, |_| channels, data.len()).unwrap_or(false)
}

/// The opacity planes of a picture. They can be cut on their own.
pub(crate) fn planes<'a: 'd, 'd>(
    dict: &'d Dict<'a>,
) -> impl Iterator<Item = Stream<'a>> + use<'a, 'd> {
    [b"SMask".as_slice(), b"Mask"]
        .into_iter()
        .filter_map(|key| match dict.get::<Object<'_>>(key) {
            Some(Object::Stream(plane)) => Some(plane),
            _ => None,
        })
}

/// Takes the rows of a fax. All callers share it, so that the decoder is
/// compiled only once and the web module stays small.
pub(crate) struct FaxRows<'a>(pub &'a mut dyn FnMut(&[u32]));

impl hayro_ccitt::Decoder for FaxRows<'_> {
    fn push_row(&mut self, changes: &[u32]) {
        (self.0)(changes);
    }
}

/// The browser build cannot be told to stop.
pub(crate) fn fax_cancel(stop: &Stop) -> Option<hayro_ccitt::CancelHandle> {
    #[cfg(target_family = "wasm")]
    let handle = (stop, None).1;
    #[cfg(not(target_family = "wasm"))]
    let handle = {
        let stop = stop.clone();
        Some(hayro_ccitt::CancelHandle::new(move || stop.wanted()))
    };
    handle
}

fn fax_is_cut(data: &[u8], dict: &Dict<'_>, params: &Dict<'_>, stop: &Stop) -> bool {
    use hayro_ccitt::{DecodeSettings, EncodingMode};
    let flag = |key: &[u8], default| params.get::<bool>(key).unwrap_or(default);
    let (_, rows) = image_dimensions(dict);
    let settings = DecodeSettings {
        columns: params.get::<u32>(b"Columns").unwrap_or(1728),
        rows,
        end_of_block: flag(b"EndOfBlock", true),
        end_of_line: flag(b"EndOfLine", false),
        rows_are_byte_aligned: flag(b"EncodedByteAlign", false),
        encoding: match params.get::<i32>(b"K").unwrap_or(0) {
            ..0 => EncodingMode::Group4,
            0 => EncodingMode::Group3_1D,
            1.. => EncodingMode::Group3_2D,
        },
        strict: false,
        cancel: fax_cancel(stop),
    };
    fax_rows_are_missing(data, &settings, stop)
}

fn fax_rows_are_missing(data: &[u8], settings: &hayro_ccitt::DecodeSettings, stop: &Stop) -> bool {
    // The fast decoder gives rows only when it could read every one of them.
    if settings.encoding == hayro_ccitt::EncodingMode::Group4
        && try_decode_group4_packed(
            data,
            settings.columns,
            settings.rows,
            settings.rows_are_byte_aligned,
            0xFF,
            stop,
        )
        .is_some()
    {
        return false;
    }
    let mut count = 0;
    let read = hayro_ccitt::decode(data, &mut FaxRows(&mut |_| count += 1), settings);
    // Fewer rows than the dictionary says, but closed by the encoder: the
    // height is wrong, and nothing is lost.
    count < settings.rows && !read.is_ok_and(|read| ends_fax_block(&data[..read.min(data.len())]))
}

/// Whether two end-of-line codes, with or without tag bits, close the data.
fn ends_fax_block(data: &[u8]) -> bool {
    let tail = &data[data.len().saturating_sub(12)..];
    let bits = tail
        .iter()
        .fold(0u128, |bits, byte| (bits << 8) | u128::from(*byte));
    let ends_with = |code: u128, len: usize| {
        let mut shifts = 0..(tail.len() * 8 + 1).saturating_sub(len);
        shifts.any(|shift| (bits >> shift) & ((1 << len) - 1) == code)
    };
    ends_with(0x00_1001, 24) || ends_with(0x00_3001, 25)
}

fn u16_at(data: &[u8], at: usize) -> Option<usize> {
    let bytes = data.get(at..)?.first_chunk::<2>()?;
    Some(usize::from(u16::from_be_bytes(*bytes)))
}

fn u32_at(data: &[u8], at: usize) -> Option<usize> {
    let bytes = data.get(at..)?.first_chunk::<4>()?;
    usize::try_from(u32::from_be_bytes(*bytes)).ok()
}

struct JpegHeaders {
    /// The offset of the frame header.
    frame: usize,
    /// The offset of the first scan header.
    scan: usize,
    /// Markers inside the compressed data: restarts, or further scans, which
    /// also follow a first scan without all components.
    has_inner_markers: bool,
}

fn jpeg_headers(data: &[u8]) -> Option<JpegHeaders> {
    let mut at = data.windows(2).position(|pair| pair == [0xff, 0xd8])? + 2;
    let mut frame = None;
    let mut has_inner_markers = false;
    loop {
        at += data.get(at..)?.iter().position(|byte| *byte == 0xff)?;
        match data.get(at + 1)? {
            0xff => at += 1,
            0x00 | 0x01 | 0xd0..=0xd8 => at += 2,
            0xd9 => return None,
            0xda => {
                let frame = frame?;
                has_inner_markers |= data.get(at + 4)? < data.get(frame + 9)?;
                return Some(JpegHeaders {
                    frame,
                    scan: at,
                    has_inner_markers,
                });
            }
            marker => {
                has_inner_markers |= *marker == 0xc2;
                has_inner_markers |= *marker == 0xdd && u16_at(data, at + 4)? > 0;
                if matches!(marker, 0xc0..=0xcf) && !matches!(marker, 0xc4 | 0xc8 | 0xcc) {
                    frame = Some(at);
                }
                at += 2 + u16_at(data, at + 2)?;
            }
        }
    }
}

/// What a JPEG with an end marker lacks in front of it.
enum JpegLoss {
    Nothing,
    /// Coefficients without a scan, or without their last bits. An encoder may
    /// leave them out on purpose, and then the file looks the same as one that
    /// was cut between two scans.
    Detail,
    /// A component without any scan, or the end of a scan.
    Rows,
}

/// `None` if the scans cannot be followed.
fn jpeg_loss(data: &[u8], frame: usize, scan: usize) -> Option<JpegLoss> {
    const NO_SCAN: u8 = u8::MAX;
    let progressive = is_progressive(data, frame);
    let count = usize::from(*data.get(frame + 9)?);
    let components = data.get(frame + 10..frame + 10 + 3 * count)?;
    // How many low bits of each coefficient are still to come.
    let mut open = vec![[NO_SCAN; 64]; count];
    let mut last_scan = scan;
    let mut at = scan;
    loop {
        at += data.get(at..)?.iter().position(|byte| *byte == 0xff)?;
        match data.get(at + 1)? {
            0xff => at += 1,
            0x00 | 0x01 | 0xd0..=0xd8 => at += 2,
            0xd9 => break,
            0xda => {
                last_scan = at;
                let end = at + 5 + 2 * usize::from(*data.get(at + 4)?);
                let [first, last, precision] = *data.get(end..)?.first_chunk::<3>()?;
                let (coefficients, bits) = if progressive {
                    let last = usize::from(last.min(63));
                    (usize::from(first).min(last)..=last, precision & 15)
                } else {
                    (0..=63, 0)
                };
                for chosen in data[at + 5..end].chunks_exact(2) {
                    for (component, open) in components.chunks_exact(3).zip(&mut open) {
                        if component[0] == chosen[0] {
                            open[coefficients.clone()].fill(bits);
                        }
                    }
                }
                at += 2 + u16_at(data, at + 2)?;
            }
            _ => at += 2 + u16_at(data, at + 2)?,
        }
    }
    Some(if open.iter().flatten().all(|bits| *bits == 0) {
        JpegLoss::Nothing
    } else if open.iter().any(|open| open[0] == NO_SCAN)
        || jpeg_scan::holds_all_blocks(data, frame, last_scan).is_none()
    {
        JpegLoss::Rows
    } else {
        JpegLoss::Detail
    })
}

fn is_progressive(data: &[u8], frame: usize) -> bool {
    data.get(frame + 1).is_some_and(|marker| marker & 3 == 2)
}

fn jpeg_is_cut(data: &[u8], width: u32, height: u32, budget: &ImageBudget) -> bool {
    // Without a scan nothing can be drawn, which the interpreter reports.
    let Some(JpegHeaders {
        frame,
        scan,
        has_inner_markers,
    }) = jpeg_headers(data)
    else {
        return false;
    };
    // Compressed data cannot contain this pair. A preview ahead of it can.
    let has_end = data[scan..]
        .windows(2)
        .rev()
        .any(|pair| pair == [0xff, 0xd9]);
    if has_end {
        // Someone can have closed a cut picture. To know that all rows are
        // there takes a second pass over the data. A screen does not wait for
        // it, since its reader sees the gap. A file that is written must.
        if !budget.is_job() {
            return false;
        }
        match jpeg_loss(data, frame, scan) {
            None | Some(JpegLoss::Rows) => return true,
            Some(JpegLoss::Detail) => {
                budget.note_less_detail();
                return false;
            }
            // The decoder does not tell where a progressive scan ran out of
            // data. If that was not the last one, scans are missing too. A cut
            // inside the last one stays unseen. What it costs depends on what
            // the encoder sent last: often the last bits of one component, but
            // it can be more, and of several components.
            Some(JpegLoss::Nothing) if is_progressive(data, frame) => return false,
            Some(JpegLoss::Nothing) => {}
        }
    } else if has_inner_markers {
        // The decoder takes any marker for the end of a part, so with more than
        // one part it cannot tell that the last ones are missing.
        return true;
    }
    // Only the end marker may be missing. With it in place, the decoder knows
    // whether it had all the data it needed.
    let mut data = data.to_vec();
    if !has_end {
        data.extend_from_slice(&[0xff, 0xd9]);
    }
    // The interpreter corrects a frame larger than the dictionary says.
    if let (Some(rows), Some(columns)) = (u16_at(&data, frame + 5), u16_at(&data, frame + 7)) {
        if rows as u64 * columns as u64 > u64::from(width) * u64::from(height) {
            data[frame + 5..frame + 7].copy_from_slice(&(height as u16).to_be_bytes());
            data[frame + 7..frame + 9].copy_from_slice(&(width as u16).to_be_bytes());
        }
    }
    let options = DecoderOptions::default()
        .set_max_width(usize::from(u16::MAX))
        .set_max_height(usize::from(u16::MAX))
        .set_strict_mode(true);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data.as_slice()), options);
    jpeg::stop_with(&mut decoder, &budget.stop);
    // A few rows at a time: a large picture does not fit in memory as a whole.
    let mut rows = decoder.scanline_output();
    let height = u16_at(&data, frame + 5).unwrap_or(0);
    jpeg::skip_to(&mut rows, height, budget).is_err_and(|error| {
        // A strict decoder also refuses whole pictures that break other rules.
        !has_end
            || [
                "Premature marker",
                "No more bytes left",
                "Exhausted data",
                "Missing JPEG rows",
            ]
            .iter()
            .any(|cause| error.message.contains(cause))
    })
}

/// Whether the last segment announces more data than there is.
fn jbig2_is_cut(data: &[u8]) -> bool {
    // Some writers pad the stream or end it with a line break.
    let padding = |byte: &u8| matches!(byte, 0 | b'\r' | b'\n' | b' ');
    let end = data.iter().rposition(|byte| !padding(byte));
    let mut at = 0;
    loop {
        if end.is_none_or(|end| at > end) {
            return false;
        }
        let rest = &data[at..];
        let Some((kind, header, len)) = jbig2_segment(rest) else {
            return true;
        };
        if !matches!(
            kind,
            0 | 4 | 6 | 7 | 16 | 20 | 22 | 23 | 36 | 38 | 39 | 40 | 42 | 43 | 48..=53 | 62
        ) {
            // Not a segment, so whatever follows the picture.
            return false;
        }
        // End of page, end of file.
        if matches!(kind, 49 | 51) {
            return false;
        }
        let body = &rest[header..];
        let len = if len == 0xffff_ffff {
            // A generic region of unknown length ends with its own code and a
            // row count.
            let end = match body.get(17) {
                Some(flags) if flags & 1 != 0 => [0x00, 0x00],
                Some(_) => [0xff, 0xac],
                None => return true,
            };
            match body[18..].windows(2).position(|pair| pair == end) {
                Some(found) => 18 + found + 6,
                None => return true,
            }
        } else {
            len
        };
        if len > body.len() {
            return true;
        }
        at += header + len;
    }
}

/// The type, header length and data length of a JBIG2 segment.
fn jbig2_segment(data: &[u8]) -> Option<(u8, usize, usize)> {
    let number = u32_at(data, 0)?;
    let flags = *data.get(4)?;
    let count = *data.get(5)?;
    let (referred, mut at) = if count >> 5 == 7 {
        let referred = u32_at(data, 5)? & 0x1fff_ffff;
        (referred, 9 + (referred + 1).div_ceil(8))
    } else {
        (usize::from(count >> 5), 6)
    };
    let size = match number {
        0..=256 => 1,
        257..=65536 => 2,
        _ => 4,
    };
    at = at.checked_add(referred.checked_mul(size)?)?;
    at = at.checked_add(if flags & 0x40 != 0 { 4 } else { 1 })?;
    let len = u32_at(data, at)?;
    Some((flags & 0x3f, at + 4, len))
}

/// The JPEG 2000 codestream, on its own or in its file format.
fn codestream(data: &[u8]) -> Option<&[u8]> {
    if data.starts_with(&[0xff, 0x4f]) {
        return Some(data);
    }
    let mut at = 0;
    loop {
        let len = u32_at(data, at)?;
        let kind = data.get(at + 4..at + 8)?;
        let header = if len == 1 { 16 } else { 8 };
        if kind == b"jp2c" {
            // The box may state a wrong length. The tiles state their own.
            return data.get(at + header..);
        }
        let len = match len {
            0 => return None,
            1 => usize::try_from(u64::from_be_bytes(*data.get(at + 8..)?.first_chunk()?)).ok()?,
            len => len,
        };
        at = at.checked_add(len.max(header))?;
    }
}

/// Whether tiles, or parts of them, are missing.
fn jpx_is_cut(data: &[u8]) -> bool {
    codestream(data)
        .and_then(codestream_is_cut)
        .unwrap_or(false)
}

fn codestream_is_cut(data: &[u8]) -> Option<bool> {
    let mut tiles = None;
    let mut at = 2;
    // A main header that is cut leaves nothing to draw, which is reported.
    while u16_at(data, at)? != 0xff90 {
        if u16_at(data, at)? == 0xff51 {
            let along = |axis: usize| {
                let size = u32_at(data, at + 6 + axis)?;
                let tile = u32_at(data, at + 22 + axis)?;
                let origin = u32_at(data, at + 30 + axis)?;
                (tile > 0).then(|| size.saturating_sub(origin).div_ceil(tile))
            };
            tiles = along(0)?.checked_mul(along(4)?);
        }
        at += 2 + u16_at(data, at + 2)?;
    }
    // More tiles than a part can name make the header worthless.
    let tiles = tiles.filter(|tiles| *tiles <= 1 << 16)?;
    // The parts seen and, if stated, expected of each tile.
    let mut parts = vec![(0, 0); tiles];
    let lacks_tiles = |parts: &[(u32, u8)]| parts.iter().any(|(seen, _)| *seen == 0);
    while let Some(marker) = u16_at(data, at) {
        match marker {
            0xff90 => {}
            0xffd9 => return Some(lacks_tiles(&parts)),
            // Not a codestream any more.
            _ => return Some(false),
        }
        let (Some(tile), Some(len), Some(expected)) = (
            u16_at(data, at + 4),
            u32_at(data, at + 6),
            data.get(at + 11),
        ) else {
            return Some(true);
        };
        let part = parts.get_mut(tile)?;
        part.0 += 1;
        part.1 = part.1.max(*expected);
        if len == 0 {
            // The last part has no length. It ends with the codestream.
            let tail = &data[data.len().saturating_sub(16)..];
            let ended = tail.windows(2).any(|pair| pair == [0xff, 0xd9]);
            return Some(!ended || lacks_tiles(&parts));
        }
        at = at.checked_add(len)?;
        if at > data.len() + 2 {
            return Some(true);
        }
    }
    let short = |(seen, expected): &(u32, u8)| *seen == 0 || *seen < u32::from(*expected);
    Some(parts.iter().any(short))
}

#[cfg(test)]
mod tests {
    use super::jbig2_is_cut;
    use std::time::{Duration, Instant};

    #[test]
    fn zero_bytes_in_jbig2_data_are_read_once() {
        // Each 11 of them look like an empty segment.
        let mut data = vec![0; 11 * 40_000];
        assert!(!jbig2_is_cut(&data));
        data.push(1);
        let started = Instant::now();
        assert!(jbig2_is_cut(&data));
        // Reading to the end at each segment takes 9 billion steps.
        assert!(started.elapsed() < Duration::from_secs(2));
    }
}
