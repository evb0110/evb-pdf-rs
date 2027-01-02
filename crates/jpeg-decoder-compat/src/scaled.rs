/*
 * Copyright (c) 2026.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! Reduced-IDCT decoding with coded and decoded geometry kept separate.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use zune_core::bytestream::ZByteReaderTrait;

use crate::decoder::{IDCTPtr, McuDecodeOutput, ScanlineCheckpoint, MAX_COMPONENTS};
use crate::errors::DecodeErrors;
use crate::idct::scalar::{
    idct_scaled_10x10, idct_scaled_12x12, idct_scaled_14x14, idct_scaled_1x1, idct_scaled_2x2,
    idct_scaled_3x3, idct_scaled_4x4, idct_scaled_5x5, idct_scaled_6x6, idct_scaled_7x7,
};
use crate::worker::color_convert;
use crate::{JpegDecoder, JpegScale};

const SCALED_CHECKPOINT_STRIDE_ROWS: usize = 64;

pub(crate) struct ScaledDecodeState {
    scale: JpegScale,
    output: ScaledOutput,
    complete: bool,
}

pub(crate) struct ScaledSink<'output, 'notes> {
    pub(crate) output: &'output mut ScaledOutput,
    pub(crate) notes: Option<&'notes mut Vec<ScanlineCheckpoint>>,
    pub(crate) next_note_mcu: usize,
    pub(crate) note_stride_mcu: usize,
}

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    /// Reduced width and height, each rounded up from the coded dimensions.
    ///
    /// Returns `None` if headers or nonzero dimensions are unavailable at
    /// scan start, including images whose height is declared after SOS, or
    /// if the frame uses predictive lossless coding instead of the DCT.
    /// This does not select an output mode or change coded metadata.
    #[must_use]
    pub fn scaled_dimensions(&self, scale: JpegScale) -> Option<(usize, usize)> {
        if !self.headers_decoded
            || self.info.sof.is_lossless()
            || self.info.width == 0
            || self.info.height == 0
            || self.scan_starts_with_unknown_height()
        {
            return None;
        }
        Some((
            (usize::from(self.info.width) * scale.numerator()).div_ceil(scale.denominator()),
            (usize::from(self.info.height) * scale.numerator()).div_ceil(scale.denominator()),
        ))
    }

    /// Required packed reduced-output bytes for the current output colorspace.
    ///
    /// Returns `None` until dimensions are known, or if the size overflows.
    #[must_use]
    pub fn scaled_output_buffer_size(&self, scale: JpegScale) -> Option<usize> {
        let (width, height) = self.scaled_dimensions(scale)?;
        width
            .checked_mul(height)?
            .checked_mul(self.options.jpeg_get_out_colorspace().num_components())
    }

    /// First MCU row required to produce scaled output starting at `row`.
    ///
    /// Returns `None` when scaled geometry is unavailable, `row` is out of
    /// bounds, or the frame cannot seek baseline MCU rows.
    #[must_use]
    pub fn scaled_start_mcu_row(&self, scale: JpegScale, row: usize) -> Option<usize> {
        let (_, full_height) = self.scaled_dimensions(scale)?;
        if row >= full_height || !self.can_range_scaled() {
            return None;
        }
        let (mcu_start, _) = ScaledOutput::mcu_row_range(self, scale, row..row + 1).ok()?;
        Some(mcu_start)
    }

    /// Decode a complete reduced frame into packed pixels.
    ///
    /// A short buffer is rejected before decoding. Bytes beyond
    /// [`Self::scaled_output_buffer_size`] are untouched. Enable
    /// [`Self::set_incremental_mode`] for growing input and retry with the same
    /// scale: reduced planes and entropy checkpoints survive recoverable scan
    /// EOF, without publishing partial pixels. Successful calls with the same
    /// scale copy the cached frame without decoding the input again.
    ///
    /// Changing scale, changing options, or switching between scaled and
    /// full-size/raw/scanline output discards the previous output sequence and
    /// replays from scan start. The explicit ratio takes precedence over the
    /// scale in `DecoderOptions` for this call only. Coded metadata is unchanged.
    /// This API does not publish packed progress or progressive previews.
    pub fn decode_scaled_into(
        &mut self,
        scale: JpegScale,
        output: &mut [u8],
    ) -> Result<(), DecodeErrors> {
        self.pixels_decoded = 0;
        self.progressive_displayed_scans = 0;
        self.decode_headers()?;
        self.ensure_scaled_encoding()?;
        let (_, full_height) = self
            .scaled_dimensions(scale)
            .ok_or(Self::SCALED_OUTPUT_SIZE_ERROR)?;
        self.decode_scaled_rows(scale, 0..full_height, None, None, output)
    }

    /// Decode reduced-IDCT rows `rows` into packed pixels.
    ///
    /// Single-scan baseline Huffman frames allocate reduced planes only for the
    /// MCU rows covering `rows` (including vertical neighbor lines for 2:1
    /// chroma), resume from `note` when provided, entropy-skip MCU rows above
    /// the range without IDCT, record clean checkpoints into `notes` (kept on
    /// cancel, discarded on decode errors), and stop after the last needed MCU
    /// row. Progressive and multi-scan frames decode whole planes and pack
    /// `rows`.
    pub fn decode_scaled_rows(
        &mut self,
        scale: JpegScale,
        rows: Range<usize>,
        note: Option<&ScanlineCheckpoint>,
        mut notes: Option<&mut Vec<ScanlineCheckpoint>>,
        output: &mut [u8],
    ) -> Result<(), DecodeErrors> {
        self.pixels_decoded = 0;
        self.progressive_displayed_scans = 0;
        self.decode_headers()?;
        self.ensure_scaled_encoding()?;
        let (full_width, full_height) = self
            .scaled_dimensions(scale)
            .ok_or(Self::SCALED_OUTPUT_SIZE_ERROR)?;
        if rows.start > rows.end || rows.end > full_height {
            return Err(DecodeErrors::FormatStatic(
                "scaled output row range out of bounds",
            ));
        }
        let length = full_width
            .checked_mul(rows.len())
            .and_then(|pixels| {
                pixels.checked_mul(self.options.jpeg_get_out_colorspace().num_components())
            })
            .ok_or(Self::SCALED_OUTPUT_SIZE_ERROR)?;
        if output.len() < length {
            return Err(DecodeErrors::TooSmallOutput(length, output.len()));
        }
        if rows.is_empty() {
            return Ok(());
        }
        self.abort_raw_pull_sequence();
        self.abort_scanline_sequence();

        let full_frame = rows.start == 0 && rows.end == full_height;
        let cache_whole = full_frame && note.is_none() && notes.is_none();

        let mut state = if cache_whole {
            match self.scaled_output.take() {
                Some(state) if state.scale == scale => state,
                _ => {
                    self.clear_scan_checkpoints();
                    Box::new(ScaledDecodeState {
                        scale,
                        output: ScaledOutput::new(self, scale, rows.clone(), false)?,
                        complete: false,
                    })
                }
            }
        } else {
            self.scaled_output = None;
            self.clear_scan_checkpoints();
            let ranged = self.can_range_scaled();
            Box::new(ScaledDecodeState {
                scale,
                output: ScaledOutput::new(self, scale, rows.clone(), ranged)?,
                complete: false,
            })
        };

        let initial_notes_len = notes.as_deref().map_or(0, Vec::len);
        let note_stride_mcu = state.output.checkpoint_stride_mcu();
        let mut start_mcu = 0usize;
        if state.output.ranged {
            if let Some(cp) = note {
                if cp.mcu_row > state.output.mcu_start {
                    return Err(DecodeErrors::FormatStatic(
                        "checkpoint is past requested scaled row range",
                    ));
                }
                if cp.mcu_row > 0 {
                    self.install_scanline_checkpoint(cp)?;
                    start_mcu = cp.mcu_row;
                }
            }
        }
        let next_note_mcu = (start_mcu / note_stride_mcu + 1) * note_stride_mcu;

        let result = (|| {
            if !state.complete {
                self.prepare_for_scan_decode()?;
                let ranged = state.output.ranged;
                let sink = ScaledSink {
                    output: &mut state.output,
                    notes: if ranged { notes.as_deref_mut() } else { None },
                    next_note_mcu,
                    note_stride_mcu,
                };
                self.decode_mcu_output_with_success_cleanup(&mut McuDecodeOutput::Scaled(sink))?;
                state.complete = true;
            }
            state.output.pack(self, rows, &mut output[..length])
        })();

        self.pixels_decoded = 0;
        self.progressive_displayed_scans = 0;
        if cache_whole {
            self.scaled_output = Some(state);
        } else if let Err(ref err) = result {
            self.clear_scan_checkpoints();
            if !matches!(err, DecodeErrors::Cancelled) {
                if let Some(list) = notes {
                    list.truncate(initial_notes_len);
                }
            }
        }
        result
    }

    /// Whether this frame can decode a sub-range of baseline MCU rows.
    #[must_use]
    pub fn can_range_scaled(&self) -> bool {
        if self.is_progressive
            || self.is_arithmetic
            || self.expects_dnl
            || self.components.is_empty()
            || usize::from(self.num_scans) != self.components.len()
        {
            return false;
        }
        // `decode_mcu_ycbcr_baseline_inner` adjusts `mcu_height` when converting
        // vertically subsampled multi-component scans directly to Luma with v_max > h_max.
        if self.components.len() > 1 && self.options.jpeg_get_out_colorspace().num_components() == 1
        {
            let h_max = self
                .components
                .iter()
                .map(|c| c.horizontal_sample)
                .max()
                .unwrap_or(1);
            let v_max = self
                .components
                .iter()
                .map(|c| c.vertical_sample)
                .max()
                .unwrap_or(1);
            if v_max > h_max {
                return false;
            }
        }
        true
    }

    pub(crate) const SCALED_OUTPUT_SIZE_ERROR: DecodeErrors =
        DecodeErrors::FormatStatic("scaled output size overflow or unknown image dimensions");

    pub(crate) const LOSSLESS_SCALE_ERROR: DecodeErrors =
        DecodeErrors::FormatStatic("Reduced-IDCT output is not supported for lossless JPEG");

    pub(crate) fn ensure_scaled_encoding(&self) -> Result<(), DecodeErrors> {
        if self.info.sof.is_lossless() {
            return Err(Self::LOSSLESS_SCALE_ERROR);
        }
        Ok(())
    }

    pub(crate) fn abort_scaled_sequence(&mut self) {
        if self.scaled_output.take().is_some() {
            self.clear_scan_checkpoints();
        }
    }
}

pub(crate) struct ScaledOutput {
    width: usize,
    pub(crate) mcu_start: usize,
    pub(crate) mcu_end: usize,
    pub(crate) ranged: bool,
    mcu_pixel_height: usize,
    planes: Vec<ScaledPlane>,
}

struct ScaledPlane {
    width: usize,
    height: usize,
    stride: usize,
    block_size: usize,
    horizontal_expand: usize,
    vertical_expand: usize,
    fancy: bool,
    transform: IDCTPtr,
    block_y_offset: usize,
    stored_block_rows: usize,
    total_block_rows: usize,
    row_offset: usize,
    samples: Vec<i16>,
}

struct PlaneSpec {
    eff_v_samp: usize,
    width: usize,
    height: usize,
    stride: usize,
    block_size: usize,
    horizontal_expand: usize,
    vertical_expand: usize,
    fancy: bool,
    transform: IDCTPtr,
}

impl ScaledOutput {
    fn plan_planes<T: ZByteReaderTrait>(
        decoder: &JpegDecoder<T>,
        scale: JpegScale,
    ) -> Result<(usize, usize, Vec<PlaneSpec>), DecodeErrors> {
        let width = usize::from(decoder.info.width);
        let height = usize::from(decoder.info.height);
        if width == 0 || height == 0 {
            return Err(DecodeErrors::FormatStatic(
                "scaled decoding requires known image dimensions",
            ));
        }
        let minimum = 8 * scale.numerator() / scale.denominator();
        let single_component = decoder.components.len() == 1;
        let h_max = if single_component {
            1
        } else {
            decoder
                .components
                .iter()
                .map(|c| c.horizontal_sample)
                .max()
                .ok_or(DecodeErrors::FormatStatic("scaled image has no components"))?
        };
        let v_max = if single_component {
            1
        } else {
            decoder
                .components
                .iter()
                .map(|c| c.vertical_sample)
                .max()
                .ok_or(DecodeErrors::FormatStatic("scaled image has no components"))?
        };
        let total_mcu_rows = height.div_ceil(v_max * 8);
        let mut specs = Vec::with_capacity(decoder.components.len());
        for component in &decoder.components {
            let eff_h_samp = if single_component {
                1
            } else {
                component.horizontal_sample
            };
            let eff_v_samp = if single_component {
                1
            } else {
                component.vertical_sample
            };
            let mut block_size = minimum;
            // Match native component-size selection: e.g. half-scale 4:2:0
            // reconstructs 4x4 luma and 8x8 chroma, requiring no upsampling.
            while block_size < 8
                && (h_max * minimum) % (eff_h_samp * block_size * 2) == 0
                && (v_max * minimum) % (eff_v_samp * block_size * 2) == 0
            {
                block_size *= 2;
            }
            let transform = match block_size {
                1 => idct_scaled_1x1,
                2 => idct_scaled_2x2,
                3 => idct_scaled_3x3,
                4 => idct_scaled_4x4,
                5 => idct_scaled_5x5,
                6 => idct_scaled_6x6,
                7 => idct_scaled_7x7,
                8 => decoder.idct_func,
                10 => idct_scaled_10x10,
                12 => idct_scaled_12x12,
                14 => idct_scaled_14x14,
                _ => unreachable!(),
            };
            let stride = width.div_ceil(h_max * 8) * eff_h_samp * block_size;
            specs.push(PlaneSpec {
                eff_v_samp,
                width: (width * eff_h_samp * block_size).div_ceil(h_max * 8),
                height: (height * eff_v_samp * block_size).div_ceil(v_max * 8),
                stride,
                block_size,
                horizontal_expand: h_max * minimum / (eff_h_samp * block_size),
                vertical_expand: v_max * minimum / (eff_v_samp * block_size),
                fancy: minimum > 1,
                transform,
            });
        }
        Ok((v_max, total_mcu_rows, specs))
    }

    fn compute_mcu_range(
        specs: &[PlaneSpec],
        total_mcu_rows: usize,
        rows: Range<usize>,
    ) -> (usize, usize) {
        let mut mcu_start = total_mcu_rows;
        let mut mcu_end = 0usize;
        for spec in specs {
            let max_plane_y = spec.height.saturating_sub(1);
            let (min_py, max_py) = if spec.vertical_expand == 1 {
                (rows.start.min(max_plane_y), (rows.end - 1).min(max_plane_y))
            } else {
                (
                    (rows.start / spec.vertical_expand)
                        .saturating_sub(1)
                        .min(max_plane_y),
                    ((rows.end - 1) / spec.vertical_expand + 1).min(max_plane_y),
                )
            };
            let rows_per_mcu = spec.eff_v_samp * spec.block_size;
            let comp_start = min_py / rows_per_mcu;
            let comp_end = (max_py / rows_per_mcu + 1).min(total_mcu_rows);
            mcu_start = mcu_start.min(comp_start);
            mcu_end = mcu_end.max(comp_end);
        }
        (mcu_start.min(mcu_end), mcu_end)
    }

    fn mcu_row_range<T: ZByteReaderTrait>(
        decoder: &JpegDecoder<T>,
        scale: JpegScale,
        rows: Range<usize>,
    ) -> Result<(usize, usize), DecodeErrors> {
        let (_, total_mcu_rows, specs) = Self::plan_planes(decoder, scale)?;
        Ok(Self::compute_mcu_range(&specs, total_mcu_rows, rows))
    }

    fn new<T: ZByteReaderTrait>(
        decoder: &JpegDecoder<T>,
        scale: JpegScale,
        rows: Range<usize>,
        ranged: bool,
    ) -> Result<Self, DecodeErrors> {
        let width = usize::from(decoder.info.width);
        let (v_max, total_mcu_rows, specs) = Self::plan_planes(decoder, scale)?;
        let (mcu_start, mcu_end) = if ranged {
            Self::compute_mcu_range(&specs, total_mcu_rows, rows)
        } else {
            (0, total_mcu_rows)
        };
        let mut planes = Vec::with_capacity(specs.len());
        for spec in specs {
            let block_y_offset = mcu_start * spec.eff_v_samp;
            let stored_block_rows = (mcu_end - mcu_start) * spec.eff_v_samp;
            let total_block_rows = total_mcu_rows * spec.eff_v_samp;
            let row_offset = block_y_offset * spec.block_size;
            let stored_rows = stored_block_rows * spec.block_size;
            let length = spec
                .stride
                .checked_mul(stored_rows)
                .ok_or(DecodeErrors::FormatStatic("scaled component size overflow"))?;
            planes.push(ScaledPlane {
                width: spec.width,
                height: spec.height,
                stride: spec.stride,
                block_size: spec.block_size,
                horizontal_expand: spec.horizontal_expand,
                vertical_expand: spec.vertical_expand,
                fancy: spec.fancy,
                transform: spec.transform,
                block_y_offset,
                stored_block_rows,
                total_block_rows,
                row_offset,
                samples: vec![128; length],
            });
        }
        Ok(Self {
            width: (width * scale.numerator()).div_ceil(scale.denominator()),
            mcu_start,
            mcu_end,
            ranged,
            mcu_pixel_height: v_max * 8,
            planes,
        })
    }

    pub(crate) const fn wants_mcu_row(&self, mcu_row: usize) -> bool {
        mcu_row >= self.mcu_start && mcu_row < self.mcu_end
    }

    pub(crate) fn checkpoint_stride_mcu(&self) -> usize {
        (SCALED_CHECKPOINT_STRIDE_ROWS / self.mcu_pixel_height.max(8)).max(1)
    }

    pub(crate) fn write_block(
        &mut self,
        component: usize,
        x: usize,
        y: usize,
        coefficients: &[i32; 64],
    ) -> Result<(), DecodeErrors> {
        let plane = self
            .planes
            .get_mut(component)
            .ok_or(DecodeErrors::FormatStatic(
                "invalid scaled output component",
            ))?;
        let side = plane.block_size;
        if x >= plane.stride / side || y >= plane.total_block_rows {
            return Err(DecodeErrors::FormatStatic("scaled block outside component"));
        }
        let Some(local_y) = y.checked_sub(plane.block_y_offset) else {
            return Ok(());
        };
        if local_y >= plane.stored_block_rows {
            return Ok(());
        }
        let offset = local_y * side * plane.stride + x * side;
        // Full-size chroma IDCTs may mutate their input. Keep the entropy
        // decoder's sparse scratch coefficients intact on every backend.
        let mut coefficients = *coefficients;
        (plane.transform)(
            &mut coefficients,
            &mut plane.samples[offset..],
            plane.stride,
        );
        Ok(())
    }

    fn pack<T: ZByteReaderTrait>(
        &self,
        decoder: &JpegDecoder<T>,
        row_range: Range<usize>,
        output: &mut [u8],
    ) -> Result<(), DecodeErrors> {
        let padded_width = self.width.div_ceil(16) * 16;
        let mut rows: [Vec<i16>; MAX_COMPONENTS] = core::array::from_fn(|_| vec![0; padded_width]);
        let output_colorspace = decoder.options.jpeg_get_out_colorspace();
        let row_bytes = self.width * output_colorspace.num_components();
        let mut cancel = decoder.cancel_debounced(self.width.div_ceil(8));
        for (y, row) in row_range.zip(output.chunks_exact_mut(row_bytes)) {
            if cancel.is_cancelled() {
                return Err(DecodeErrors::Cancelled);
            }
            for (plane, samples) in self.planes.iter().zip(rows.iter_mut()) {
                if plane.horizontal_expand == 1 && plane.vertical_expand == 1 {
                    let py = y.min(plane.height - 1) - plane.row_offset;
                    let start = py * plane.stride;
                    let width = self.width.min(plane.width);
                    samples[..width].copy_from_slice(&plane.samples[start..start + width]);
                    let edge = samples[width - 1];
                    samples[width..self.width].fill(edge);
                } else {
                    for (x, sample) in samples[..self.width].iter_mut().enumerate() {
                        *sample = plane.sample(x, y);
                    }
                }
                let edge = samples[self.width - 1];
                samples[self.width..].fill(edge);
            }
            color_convert(
                &core::array::from_fn(|index| rows[index].as_slice()),
                decoder.color_convert_16,
                decoder.color_convert_row,
                decoder.input_colorspace,
                output_colorspace,
                row,
                self.width,
                padded_width,
            )?;
        }
        Ok(())
    }
}

impl ScaledPlane {
    fn at(&self, x: usize, y: usize) -> i16 {
        let py = y.min(self.height - 1) - self.row_offset;
        self.samples[py * self.stride + x.min(self.width - 1)]
    }

    fn sample(&self, x: usize, y: usize) -> i16 {
        let source_x = x / self.horizontal_expand;
        let source_y = y / self.vertical_expand;
        let current = self.at(source_x, source_y);
        let adjacent_x = if x % 2 == 0 {
            source_x.saturating_sub(1)
        } else {
            source_x + 1
        };
        let adjacent_y = if y % 2 == 0 {
            source_y.saturating_sub(1)
        } else {
            source_y + 1
        };
        match (self.horizontal_expand, self.vertical_expand) {
            (2, 1) if self.fancy && self.width > 2 => {
                (3 * current + self.at(adjacent_x, source_y) + if x % 2 == 0 { 1 } else { 2 }) >> 2
            }
            (1, 2) if self.fancy => {
                (3 * current + self.at(source_x, adjacent_y) + if y % 2 == 0 { 1 } else { 2 }) >> 2
            }
            (2, 2) if self.fancy && self.width > 2 => {
                let near = 3 * current + self.at(source_x, adjacent_y);
                let far = 3 * self.at(adjacent_x, source_y) + self.at(adjacent_x, adjacent_y);
                (3 * near + far + if x % 2 == 0 { 8 } else { 7 }) >> 4
            }
            _ => current,
        }
    }
}
