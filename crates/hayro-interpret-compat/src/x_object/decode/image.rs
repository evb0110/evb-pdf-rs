use super::mask::decode_mask;
use super::{
    DecodeContext, PART_PIXELS, Part, decode_context, decode_u8_samples, fix_image_length,
    unpack_samples,
};
use crate::color::{ColorComponents, ToLuma, ToRgb};
use crate::fill_rows;
use crate::interpret::state::ActiveTransferFunction;
use crate::x_object::image::ImageXObject;
use crate::{ImageData, LumaData, RgbData, Stop};
use hayro_syntax::object::Stream;
use hayro_syntax::object::dict::keys::*;
use smallvec::SmallVec;
use std::ops::Range;

pub(crate) struct DecodedImage {
    pub(crate) image: ImageData,
    pub(crate) alpha: Option<LumaData>,
    pub(crate) part: Option<Part>,
}

pub(crate) fn decode_image(
    obj: &ImageXObject<'_>,
    target_dimension: Option<(u32, u32)>,
    rows: Option<Range<u32>>,
) -> Option<DecodedImage> {
    ImageDecoder::new(obj, target_dimension, rows)?.decode()
}

struct ImageDecoder<'a, 'b> {
    obj: &'a ImageXObject<'b>,
    ctx: DecodeContext<'b>,
    target_dimension: Option<(u32, u32)>,
    color_key_mask: Option<SmallVec<[u16; 4]>>,
    decoded_color_key_mask: Option<LumaData>,
}

impl<'a, 'b> ImageDecoder<'a, 'b> {
    fn new(
        obj: &'a ImageXObject<'b>,
        target_dimension: Option<(u32, u32)>,
        rows: Option<Range<u32>>,
    ) -> Option<Self> {
        let ctx = decode_context(obj, target_dimension, rows)?;
        let color_key_mask = obj.stream.dict().get::<SmallVec<[u16; 4]>>(MASK);

        Some(Self {
            obj,
            ctx,
            target_dimension,
            color_key_mask,
            decoded_color_key_mask: None,
        })
    }

    fn decode(mut self) -> Option<DecodedImage> {
        let mut image = self.decode_image()?;
        if self.obj.stop.wanted() {
            return None;
        }
        let alpha = self.decode_alpha(&mut image);
        if self.obj.stop.wanted() {
            return None;
        }

        let part = self.ctx.part;
        Some(DecodedImage { image, alpha, part })
    }

    fn decode_image(&mut self) -> Option<ImageData> {
        let num_components = self.ctx.color_space.num_components() as usize;

        // To prevent a panic when calling the `chunks` method.
        if num_components == 0 {
            return None;
        }

        let component_ranges = self.ctx.color_space.component_ranges();
        let default_decode = self
            .ctx
            .color_space
            .default_decode_arr(self.ctx.bits_per_component as f32);
        let inverted_default_decode = self
            .ctx
            .color_space
            .inverted_default_decode_arr(self.ctx.bits_per_component as f32);
        let inverted_component_ranges = component_ranges
            .iter()
            .map(|(min, max)| (*max, *min))
            .collect::<SmallVec<[(f32, f32); 4]>>();
        let is_indexed = self.ctx.color_space.is_indexed();

        let direct_invert = if self.ctx.bits_per_component == 8
            && (self.ctx.decode_arr == component_ranges
                || is_indexed && self.ctx.decode_arr == default_decode)
        {
            Some(false)
        } else if self.ctx.bits_per_component == 8
            && (self.ctx.decode_arr == inverted_component_ranges
                || is_indexed && self.ctx.decode_arr == inverted_default_decode)
        {
            Some(true)
        } else {
            None
        };

        let mut components = if let Some(invert) = direct_invert {
            fix_image_length(
                self.ctx.decoded.data.to_mut(),
                self.ctx.width,
                &mut self.ctx.height,
                0,
                num_components,
            )?;

            if self.color_key_mask.is_some() {
                self.decoded_color_key_mask = self.decode_color_key_mask();
            }

            if invert {
                for chunk in self
                    .ctx
                    .decoded
                    .data
                    .to_mut()
                    .chunks_mut(PART_PIXELS * num_components)
                {
                    if self.obj.stop.wanted() {
                        return None;
                    }
                    chunk.iter_mut().for_each(|v| *v = 255 - *v);
                }
            }

            core::mem::take(&mut self.ctx.decoded.data).into_owned()
        } else {
            let mut components = decode_u8_samples(
                &self.ctx.decoded.data,
                self.ctx.width,
                self.ctx.height,
                &self.ctx.color_space,
                self.ctx.bits_per_component,
                &self.ctx.decode_arr,
                &self.obj.stop,
            )?;

            fix_image_length(
                &mut components,
                self.ctx.width,
                &mut self.ctx.height,
                0,
                num_components,
            )?;

            components
        };

        let (space, stop) = (&self.ctx.color_space, &self.obj.stop);
        let mut to_luma_ok = self
            .obj
            .transfer_function
            .as_ref()
            .is_none_or(|t| matches!(t, ActiveTransferFunction::Single(_)))
            && num_components == 1;
        if to_luma_ok && !space.is_identity_luma() {
            for (i, chunk) in components.chunks_mut(PART_PIXELS).enumerate() {
                if stop.wanted() {
                    return None;
                }
                if space.to_luma(chunk).is_none() {
                    if i > 0 {
                        return None;
                    }
                    to_luma_ok = false;
                    break;
                }
            }
        }
        if to_luma_ok {
            self.apply_transfer_function(&mut components, 1)?;
            return Some(ImageData::Luma(LumaData {
                data: components,
                width: self.ctx.width,
                height: self.ctx.height,
                interpolate: self.obj.interpolate,
                scale_factors: self.ctx.scale_factors,
            }));
        }

        let mut rgb_data = self.convert_to_rgb(components)?;
        self.apply_transfer_function(&mut rgb_data.data, 3)?;
        Some(ImageData::Rgb(rgb_data))
    }

    fn convert_to_rgb(&self, mut decoded: Vec<u8>) -> Option<RgbData> {
        let (space, stop) = (&self.ctx.color_space, &self.obj.stop);
        if !space.is_identity_rgb() {
            let part = PART_PIXELS * space.num_components() as usize;
            // The first part tells whether the colors have an in-place form.
            let probe = part.min(decoded.len());
            let (first, rest) = decoded.split_at_mut(probe);
            if space.convert_in_place(first).is_some() {
                fill_rows(rest, part, self.obj.cores, |_, parts| {
                    for part in parts.chunks_mut(part) {
                        (!stop.wanted()).then(|| space.convert_in_place(part))??;
                    }
                    Some(())
                })?;
            } else {
                let mut output = vec![0; self.ctx.width as usize * self.ctx.height as usize * 3];
                fill_rows(
                    &mut output,
                    PART_PIXELS * 3,
                    self.obj.cores,
                    |parts, out| {
                        let from = decoded.chunks(part).skip(parts.start);
                        for (src, dst) in from.zip(out.chunks_mut(PART_PIXELS * 3)) {
                            (!stop.wanted()).then(|| space.convert(src, dst))??;
                        }
                        Some(())
                    },
                )?;
                decoded = output;
            }
        }
        if stop.wanted() {
            return None;
        }

        Some(RgbData {
            data: decoded,
            width: self.ctx.width,
            height: self.ctx.height,
            interpolate: self.obj.interpolate,
            scale_factors: self.ctx.scale_factors,
        })
    }

    fn apply_transfer_function(&self, data: &mut [u8], channels: usize) -> Option<()> {
        if let Some(tf) = &self.obj.transfer_function {
            for chunk in data.chunks_mut(PART_PIXELS * channels) {
                if self.obj.stop.wanted() {
                    return None;
                }
                tf.apply_to(chunk);
            }
        }
        Some(())
    }

    fn decode_alpha(&mut self, image: &mut ImageData) -> Option<LumaData> {
        if let Some((alpha, matte_rgb)) = self.resolve_matte()
            && alpha.width == self.ctx.width
            && alpha.height == self.ctx.height
        {
            unpremultiply(image, &alpha.data, &matte_rgb, &self.obj.stop)?;

            return Some(alpha);
        }

        // Drop an invalid alpha channel so the image itself still renders (PDFJS-19611).
        let dict = self.obj.stream.dict();

        if let Some(1) = dict.get::<u8>(SMASK_IN_DATA) {
            let mut data = self
                .ctx
                .decoded
                .image_data
                .as_mut()
                .and_then(|image| image.alpha.take())?;
            fix_image_length(&mut data, self.ctx.width, &mut self.ctx.height, 0, 1)?;

            Some(LumaData {
                data,
                width: self.ctx.width,
                height: self.ctx.height,
                interpolate: self.obj.interpolate,
                scale_factors: self.ctx.scale_factors,
            })
            // `SMask` takes precedence over `Mask`.
        } else if let Some(s_mask) = dict
            .get::<Stream<'_>>(SMASK)
            .or_else(|| dict.get::<Stream<'_>>(MASK))
        {
            let obj = self.mask_object(&s_mask)?;

            decode_mask(&obj, self.target_dimension).map(|decoded| decoded.luma)
        } else if self.color_key_mask.is_some() {
            self.decoded_color_key_mask
                .take()
                .or_else(|| self.decode_color_key_mask())
        } else {
            None
        }
    }

    fn mask_object(&self, mask: &Stream<'b>) -> Option<ImageXObject<'b>> {
        let obj = self.obj;
        ImageXObject::new_mask(mask, &obj.warning_sink, &obj.cache, &obj.stop)
    }

    fn resolve_matte(&self) -> Option<(LumaData, [u8; 3])> {
        let s_mask = self.obj.stream.dict().get::<Stream<'_>>(SMASK)?;
        let matte = s_mask.dict().get::<ColorComponents>(MATTE)?;

        if matte.len() != self.ctx.color_space.num_components() as usize {
            return None;
        }

        // Matte is applied in RGB rather than the image's color space.
        let mut matte_rgb = [0_u8; 3];
        self.ctx.color_space.convert_values(&matte, &mut matte_rgb);

        let mask_obj = self.mask_object(&s_mask)?;
        let alpha = decode_mask(&mask_obj, self.target_dimension)?.luma;

        Some((alpha, matte_rgb))
    }

    fn decode_color_key_mask(&self) -> Option<LumaData> {
        let color_key_mask = self.color_key_mask.as_deref()?;
        let num_components = self.ctx.color_space.num_components() as usize;
        let components = unpack_samples(
            &self.ctx.decoded.data,
            self.ctx.width,
            self.ctx.height,
            num_components,
            self.ctx.bits_per_component,
            &self.obj.stop,
        )?;
        let mut data = Vec::with_capacity(self.ctx.width as usize * self.ctx.height as usize);

        for chunk in components.chunks(PART_PIXELS * num_components) {
            if self.obj.stop.wanted() {
                return None;
            }
            for pixel in chunk.chunks_exact(num_components) {
                let mut value = 0;

                for (component, min_max) in pixel.iter().zip(color_key_mask.as_chunks::<2>().0) {
                    if *component > min_max[1] || *component < min_max[0] {
                        value = 255;
                    }
                }

                data.push(value);
            }
        }

        let mut height = self.ctx.height;
        fix_image_length(&mut data, self.ctx.width, &mut height, 0, 1)?;

        Some(LumaData {
            data,
            width: self.ctx.width,
            height,
            interpolate: self.obj.interpolate,
            scale_factors: self.ctx.scale_factors,
        })
    }
}

fn unpremultiply(image: &mut ImageData, alpha: &[u8], matte_rgb: &[u8], stop: &Stop) -> Option<()> {
    match image {
        ImageData::Rgb(rgb) => {
            for (pixels, alphas) in rgb
                .data
                .as_chunks_mut::<3>()
                .0
                .chunks_mut(PART_PIXELS)
                .zip(alpha.chunks(PART_PIXELS))
            {
                if stop.wanted() {
                    return None;
                }
                for (pixel, &a) in pixels.iter_mut().zip(alphas.iter()) {
                    if a == 0 {
                        continue;
                    }
                    let inv_alpha = 255.0 / a as f32;
                    for (c, &m) in pixel.iter_mut().zip(matte_rgb.iter()) {
                        let m = m as f32;
                        *c = (m + (*c as f32 - m) * inv_alpha) as u8;
                    }
                }
            }
        }
        ImageData::Luma(luma) => {
            let m = matte_rgb[0] as f32;
            for (pixels, alphas) in luma
                .data
                .chunks_mut(PART_PIXELS)
                .zip(alpha.chunks(PART_PIXELS))
            {
                if stop.wanted() {
                    return None;
                }
                for (c, &a) in pixels.iter_mut().zip(alphas.iter()) {
                    if a == 0 {
                        continue;
                    }
                    let inv_alpha = 255.0 / a as f32;
                    *c = (m + (*c as f32 - m) * inv_alpha) as u8;
                }
            }
        }
    }
    Some(())
}
