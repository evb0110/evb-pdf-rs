//! EVB: reduce an image in source order without retaining the decoded plane.
//! Hermite has radius one. During reduction, a source row can contribute to
//! at most two destination rows. Keep their sums at the original horizontal
//! resolution, then apply the ordinary horizontal filter at the full phase.
use evb_pdf_wasm_support::NativeError;
use hayro_interpret::{hayro_syntax::object::Stream, RasterImage};

use super::{HermiteWeights, PRECISION, ROUNDING_CONST};
use crate::bands::{Layout, Samples};
use crate::render::{image::ImagePlanes, GlobalState};
use crate::validate::too_large;

pub(in crate::render) fn render(
    global: &GlobalState,
    image: &RasterImage<'_>,
    layout: Layout,
    size: (u32, u32),
    region: (u32, u32, u32, u32),
) -> Result<Vec<u8>, NativeError> {
    let bands = &global.bands;
    let weights = |input: u32, output: u32| {
        if input == output {
            return Ok(None);
        }
        global
            .hermite_cache
            .borrow_mut()
            .get_or_build(input as usize, output as usize, false)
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
    let stream = image.stream();
    let mut input = bands.plane(stream);
    let mut opacity = stream
        .dict()
        .get::<Stream<'_>>(b"SMask")
        .as_ref()
        .map(|mask| bands.plane(mask));
    let mut samples = vec![0; layout.row()];
    let mut converted = Vec::new();
    let mut mask = vec![0; layout.width as usize];
    let span = (right - left) * 4;
    let mut sums = [vec![ROUNDING_CONST; span], vec![ROUNDING_CONST; span]];
    let mut vertical = vec![0; span];
    let mut next = y0;
    for sy in 0..bottom {
        bands.budget.check()?;
        input.read_row(layout, &mut samples)?;
        if let Some(alpha) = &mut opacity {
            alpha.read(&mut mask)?;
        }
        if sy < top {
            continue;
        }
        let cols = (right - left) as u32;
        let channels = layout.samples.channels();
        let cropped = || &samples[left * channels..right * channels];
        let pixels = match layout.samples {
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
            Samples::Gray16 => {
                converted.clear();
                converted.extend(
                    samples[2 * left..2 * right]
                        .chunks_exact(2)
                        .map(|v| ((u32::from(u16::from_be_bytes([v[0], v[1]])) + 128) / 257) as u8),
                );
                ImagePlanes::Luma(&converted)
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
