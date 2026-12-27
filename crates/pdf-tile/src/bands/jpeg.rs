use evb_pdf_wasm_support::{NativeError, NativeErrorCode};
use hayro_interpret::Stop;
use zune_jpeg::errors::DecodeErrors;
use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
use zune_jpeg::{JpegDecoder, ScanlineDecodeSession, ScanlineReadStatus};

use super::{cancelled, ImageBudget, Layout, Samples};
use crate::validate::too_large;

pub(crate) fn stop_with(decoder: &mut JpegDecoder<ZCursor<&[u8]>>, stop: &Stop) {
    if stop.is_possible() {
        let cancel = stop.clone();
        decoder.set_cancel(move || cancel.wanted());
    }
}

pub(crate) fn map_error(error: DecodeErrors, stop: &Stop) -> NativeError {
    if matches!(error, DecodeErrors::Cancelled) || stop.wanted() {
        cancelled()
    } else {
        decode_error(error)
    }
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

/// Decodes the rows before `end` without keeping them.
// One copy: the web modules are close to their size limit.
#[inline(never)]
pub(crate) fn skip_to(
    rows: &mut ScanlineDecodeSession<'_, ZCursor<&[u8]>>,
    end: usize,
    budget: &ImageBudget,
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
    }
    Ok(())
}

pub(crate) fn decode_error(error: impl std::fmt::Debug) -> NativeError {
    NativeError::new(
        NativeErrorCode::DamagedImage,
        format!("Cannot decode JPEG scan: {error:?}"),
    )
}
