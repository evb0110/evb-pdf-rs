use std::borrow::Cow;

use evb_pdf_wasm_support::{NativeError, NativeErrorCode};
use hayro_interpret::hayro_syntax::object::Stream;
use hayro_interpret::Stop;
use zune_jpeg::errors::DecodeErrors;
use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
use zune_jpeg::{JpegDecoder, ScanlineCheckpoint, ScanlineDecodeSession, ScanlineReadStatus};

use super::{cancelled, ImageBudget, Layout, Samples};
use crate::validate::too_large;

pub(crate) fn map_error(error: DecodeErrors, stop: &Stop) -> NativeError {
    if matches!(error, DecodeErrors::Cancelled) || stop.wanted() {
        cancelled()
    } else {
        decode_error(error)
    }
}

/// The JPEG of a scan. Some writers announce far more rows in its frame than
/// they store. The dictionary's height is then the right one, as the decoder
/// of smaller pictures also assumes.
pub(crate) fn data<'a>(stream: &Stream<'a>, layout: Layout) -> Cow<'a, [u8]> {
    let mut data = stream.raw_data();
    if let Some(frame) = hayro_interpret::jpeg::jpeg_headers(&data) {
        let at = frame.frame;
        let rows = u16::from_be_bytes([data[at + 5], data[at + 6]]);
        let width = u16::from_be_bytes([data[at + 7], data[at + 8]]);
        if rows == 0 {
            // An unresolved frame is refused by decoder's dimension check.
            let _ = frame.resolve_height(&mut data, layout.width, layout.height);
        } else if u32::from(width) == layout.width && u32::from(rows) > layout.height {
            data.to_mut()[at + 5..at + 7].copy_from_slice(&(layout.height as u16).to_be_bytes());
        }
    }
    data
}

pub(crate) fn decoder<'a>(
    data: &'a [u8],
    layout: Layout,
    stop: &Stop,
) -> Result<JpegDecoder<ZCursor<&'a [u8]>>, NativeError> {
    let color = if layout.samples == Samples::Rgb {
        ColorSpace::RGB
    } else {
        ColorSpace::Luma
    };
    let mut decoder = JpegDecoder::new_with_options(
        ZCursor::new(data),
        DecoderOptions::default()
            .set_max_width(layout.width as usize)
            .set_max_height(layout.height as usize)
            .jpeg_set_out_colorspace(color)
            .set_strict_mode(true),
    );
    stop_with(&mut decoder, stop);
    decoder
        .decode_headers()
        .map_err(|err| map_error(err, stop))?;
    let info = decoder.info().expect("JPEG headers decoded");
    let channels = layout.samples.channels() as u8;
    if u32::from(info.width) != layout.width
        || u32::from(info.height) != layout.height
        || info.pixel_density != 8
        || info.components != channels
    {
        return Err(too_large("JPEG frame does not match the image dictionary"));
    }

    if info.sof.is_progressive() {
        return Ok(decoder);
    }

    // The decoder stops just after SOS. A sequential scan with every component
    // in that header can stream without retaining a full frame of coefficients.
    let end = decoder.inner_reader().position().map_err(decode_error)? as usize;
    let sos_len = 6 + 2 * channels;
    let sos = end.checked_sub(usize::from(sos_len) + 2);
    if !info.sof.is_sequential_dct()
        || sos.and_then(|start| data.get(start..start + 5))
            != Some(&[0xff, 0xda, 0, sos_len, channels])
    {
        return Err(too_large(
            "Large JPEG requires one interleaved sequential scan",
        ));
    }
    Ok(decoder)
}

/// Lets a cancelled request leave the decoder in the middle of a picture.
pub(crate) fn stop_with(decoder: &mut JpegDecoder<ZCursor<&[u8]>>, stop: &Stop) {
    if stop.is_possible() {
        let stop = stop.clone();
        decoder.set_cancel(move || stop.wanted());
    }
}

pub(crate) const CHECKPOINT_STRIDE: usize = 64;

pub(crate) fn note_checkpoint(
    rows: &ScanlineDecodeSession<'_, ZCursor<&[u8]>>,
    notes: &mut Vec<ScanlineCheckpoint>,
    next_note: &mut usize,
) {
    if rows.output_scanline() >= *next_note {
        if let Some(cp) = rows.checkpoint() {
            if notes
                .last()
                .is_none_or(|last| last.usable_from() < cp.usable_from())
            {
                notes.push(cp);
            }
            *next_note = rows.output_scanline() + CHECKPOINT_STRIDE;
        }
    }
}

/// Decodes the rows before `end` without keeping them.
// One copy: the web modules are close to their size limit.
#[inline(never)]
pub(crate) fn skip_to(
    rows: &mut ScanlineDecodeSession<'_, ZCursor<&[u8]>>,
    end: usize,
    budget: &ImageBudget,
    mut notes: Option<(&mut Vec<ScanlineCheckpoint>, &mut usize)>,
) -> Result<(), NativeError> {
    rows.start().map_err(|err| map_error(err, &budget.stop))?;
    while rows.output_scanline() < end {
        budget.check()?;
        let skip = end - rows.output_scanline();
        if !matches!(
            rows.skip_scanlines(skip)
                .map_err(|err| map_error(err, &budget.stop))?,
            ScanlineReadStatus::RowsProcessed { rows: 1.. }
        ) {
            return Err(decode_error("Missing JPEG rows"));
        }
        if let Some((list, next)) = notes.as_mut() {
            note_checkpoint(rows, list, next);
        }
    }
    Ok(())
}

pub(crate) fn decode_error(error: impl std::fmt::Debug) -> NativeError {
    NativeError::new(
        NativeErrorCode::DamagedImage,
        format!("Cannot decode JPEG scan: {error:?}"),
    )
}
