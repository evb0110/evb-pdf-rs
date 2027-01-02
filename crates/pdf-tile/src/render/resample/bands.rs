//! EVB: reduce an image in source order without retaining the decoded plane.
//! Hermite has radius one. During reduction, a source row can contribute to
//! at most two destination rows. Keep their sums at the original horizontal
//! resolution, then apply the ordinary horizontal filter at the full phase.
use evb_pdf_wasm_support::{NativeError, NativeErrorCode};
use hayro_interpret::{hayro_syntax::object::Stream, CacheKey, RasterImage};
use zune_jpeg::{JpegScale, ScanlineReadStatus};

use super::{Axis, HermiteWeights, PRECISION, ROUNDING_CONST};
use crate::bands::{jpeg, Layout, Samples};
use crate::render::{image::ImagePlanes, GlobalState};
use crate::validate::too_large;

pub(in crate::render) fn render(
    global: &GlobalState,
    image: &RasterImage<'_>,
    layout: Layout,
    size: (Axis, Axis),
    region: (u32, u32, u32, u32),
) -> Result<Vec<u8>, NativeError> {
    let bands = &global.bands;
    let stream = image.stream();
    if layout.is_jpeg() {
        let data = jpeg::data(stream, layout);
        let mut decoder = jpeg::decoder(&data, layout, &bands.budget.stop)?;
        for scale in [JpegScale::Eighth, JpegScale::Quarter, JpegScale::Half] {
            let (width, height) = decoder
                .scaled_dimensions(scale)
                .ok_or_else(|| too_large("Invalid scaled JPEG dimensions"))?;
            // The codec holds up to three padded i16 planes alongside the
            // packed RGB output. Use rows if that would exceed about 180 MB.
            if width >= size.0.pixels() as usize
                && height >= size.1.pixels() as usize
                && (layout.max_size() != (layout.width, layout.height)
                    || width.next_multiple_of(16) * height.next_multiple_of(16) <= 20_000_000)
            {
                let reduced = layout.resized(width as u32, height as u32);
                let stride = reduced.row();
                let mut pixels = vec![0; stride * height];
                decoder
                    .decode_scaled_into(scale, &mut pixels)
                    .map_err(|err| jpeg::map_error(err, &bands.budget.stop))?;
                bands.budget.check()?;
                drop(decoder);
                return resample(global, image, reduced, size, region, |y, row, _| {
                    row.copy_from_slice(&pixels[y * stride..][..stride]);
                    Ok(())
                });
            }
        }

        let cache_key = stream
            .dict()
            .obj_id()
            .map(|_| (image.cache_key(), layout.samples == Samples::Rgb));
        let mut scanlines = decoder.scanline_output();
        let mut sought = false;
        let mut notes = Vec::new();
        let mut next_note = jpeg::CHECKPOINT_STRIDE;
        let res = resample(global, image, layout, size, region, |y, row, _| {
            if !sought {
                sought = true;
                if let Some(cp) =
                    cache_key.and_then(|k| global.image_cache.borrow_mut().jpeg_checkpoint(k, y))
                {
                    scanlines
                        .seek_to_checkpoint(&cp)
                        .map_err(|err| jpeg::map_error(err, &bands.budget.stop))?;
                    next_note = cp.usable_from() + jpeg::CHECKPOINT_STRIDE;
                }
            }
            jpeg::skip_to(
                &mut scanlines,
                y,
                &bands.budget,
                Some((&mut notes, &mut next_note)),
            )?;
            match scanlines
                .read_scanlines(row, row.len())
                .map_err(|err| jpeg::map_error(err, &bands.budget.stop))?
            {
                ScanlineReadStatus::RowsProcessed { rows: 1 } => {
                    jpeg::note_checkpoint(&scanlines, &mut notes, &mut next_note);
                    Ok(())
                }
                _ => Err(jpeg::decode_error("Missing JPEG row")),
            }
        });
        if res.is_ok()
            || res
                .as_ref()
                .is_err_and(|err| err.code == NativeErrorCode::Timeout)
        {
            if let Some(key) = cache_key {
                global
                    .image_cache
                    .borrow_mut()
                    .record_jpeg_checkpoints(key, &notes);
            }
        }
        return res;
    }

    let mut input = bands.plane(stream);
    let mut opacity = stream
        .dict()
        .get::<Stream<'_>>(b"SMask")
        .as_ref()
        .map(|mask| bands.plane(mask));
    let mut next = 0;
    resample(global, image, layout, size, region, |y, row, mask| {
        while next <= y {
            bands.budget.check()?;
            input.read_row(layout, row)?;
            if let Some(alpha) = &mut opacity {
                alpha.read_known(mask)?;
            }
            next += 1;
        }
        Ok(())
    })
}

fn resample(
    global: &GlobalState,
    image: &RasterImage<'_>,
    layout: Layout,
    size: (Axis, Axis),
    region: (u32, u32, u32, u32),
    mut read: impl FnMut(usize, &mut [u8], &mut [u8]) -> Result<(), NativeError>,
) -> Result<Vec<u8>, NativeError> {
    let bands = &global.bands;
    let weights = |input: u32, output: Axis| {
        if Axis::from(input) == output {
            return Ok(None);
        }
        global
            .hermite_cache
            .borrow_mut()
            .get_or_build(input as usize, output, false)
            .map(Some)
            .ok_or_else(|| too_large("Invalid image reduction"))
    };
    let hw = weights(layout.width, size.0)?;
    let vw = weights(layout.height, size.1)?;
    let (x0, y0, x1, y1) = (
        region.0 as usize,
        region.1 as usize,
        region.2 as usize,
        region.3 as usize,
    );
    let stride = (x1 - x0) * 4;
    let len = stride
        .checked_mul(y1 - y0)
        .ok_or_else(|| too_large("Visible image region size overflowed"))?;
    bands.reserve_pixmap(len)?;
    let mut out = vec![0; len];

    let support = |weights: Option<&HermiteWeights>, lo: usize, hi: usize| {
        weights.map_or((lo, hi), |w| {
            let last = w.bounds[hi - 1];
            (w.bounds[lo].start, last.start + last.size)
        })
    };
    let (left, right) = support(hw.as_deref(), x0, x1);
    let (top, bottom) = support(vw.as_deref(), y0, y1);
    let mut samples = vec![0; layout.row()];
    let mut converted = Vec::new();
    let mut mask = vec![0; layout.width as usize];
    let span = (right - left) * 4;
    let mut sums = [vec![ROUNDING_CONST; span], vec![ROUNDING_CONST; span]];
    let mut vertical = vec![0; span];
    let mut next = y0;
    for sy in top..bottom {
        bands.budget.check()?;
        read(sy, &mut samples, &mut mask)?;
        let cols = (right - left) as u32;
        let channels = layout.samples.channels();
        let cropped = || &samples[left * channels..right * channels];
        let calibrated = layout.managed && {
            converted.resize(cols as usize * 3, 0);
            // Without a usable profile the JPEG's own colours stand.
            image
                .convert_samples_to_rgb(cropped(), &mut converted)
                .is_some()
        };
        let pixels = match layout.samples {
            _ if calibrated => ImagePlanes::Rgb(&converted),
            Samples::Rgb if layout.alpha => ImagePlanes::RgbAlpha(cropped(), &mask[left..right]),
            Samples::Rgb => ImagePlanes::Rgb(cropped()),
            Samples::Gray8 if layout.alpha => ImagePlanes::LumaAlpha(cropped(), &mask[left..right]),
            Samples::Gray8 => ImagePlanes::Luma(cropped()),
            Samples::Gray1 => {
                converted.clear();
                converted.extend((left..right).map(|x| {
                    if samples[x / 8] & (0x80 >> (x % 8)) == 0 {
                        0
                    } else {
                        255
                    }
                }));
                ImagePlanes::Luma(&converted)
            }
            Samples::Gray16 | Samples::Rgb16 => {
                converted.clear();
                converted.extend(
                    samples[2 * left * channels..2 * right * channels]
                        .chunks_exact(2)
                        .map(|v| ((u32::from(u16::from_be_bytes([v[0], v[1]])) + 128) / 257) as u8),
                );
                if channels == 3 {
                    ImagePlanes::Rgb(&converted)
                } else {
                    ImagePlanes::Luma(&converted)
                }
            }
            Samples::Indexed | Samples::Cmyk => {
                converted.resize(cols as usize * 3, 0);
                image
                    .convert_samples_to_rgb(cropped(), &mut converted)
                    .ok_or_else(|| too_large("Cannot convert image samples to RGB"))?;
                ImagePlanes::Rgb(&converted)
            }
        }
        .expand(global.level, cols, 0, 0, cols, 1);
        let mut emit = |y: usize, row: &[u8]| {
            let start = (y - y0) * stride;
            let dest = &mut out[start..start + stride];
            if let Some(hw) = &hw {
                horizontal(row, dest, hw, x0, left);
            } else {
                dest.copy_from_slice(row);
            }
        };
        let Some(vw) = &vw else {
            emit(sy, &pixels);
            continue;
        };
        for (dy, bound) in vw.bounds.iter().enumerate().take(y1).skip(next) {
            if bound.start > sy {
                break;
            }
            let weight = i32::from(vw.weights[dy * vw.kernel_size + sy - bound.start]);
            let acc = &mut sums[dy % 2];
            for (sum, &sample) in acc.iter_mut().zip(&pixels) {
                *sum += weight * i32::from(sample);
            }
            if sy + 1 == bound.start + bound.size {
                for (value, sum) in vertical.iter_mut().zip(acc) {
                    *value = (*sum >> PRECISION).clamp(0, 255) as u8;
                    *sum = ROUNDING_CONST;
                }
                emit(dy, &vertical);
                next = dy + 1;
            }
        }
    }
    if !layout.alpha {
        for a in out.iter_mut().skip(3).step_by(4) {
            *a = 255;
        }
    }
    Ok(out)
}

fn horizontal(src: &[u8], dst: &mut [u8], hw: &HermiteWeights, x0: usize, left: usize) {
    for (x, pixel) in dst.chunks_exact_mut(4).enumerate() {
        let dx = x0 + x;
        let taps = hw.bounds[dx];
        let offset = (taps.start - left) * 4;
        let start = dx * hw.kernel_size;
        let mut sums = [ROUNDING_CONST; 4];
        for (color, &w) in src[offset..]
            .chunks_exact(4)
            .zip(&hw.weights[start..start + taps.size])
        {
            for (acc, &v) in sums.iter_mut().zip(color) {
                *acc += i32::from(v) * i32::from(w);
            }
        }
        for (dst, sum) in pixel.iter_mut().zip(sums) {
            *dst = (sum >> PRECISION).clamp(0, 255) as u8;
        }
    }
}
