use super::xobject_oc;
use crate::context::Context;
use crate::device::Device;
use crate::{BlendMode, ClipPath, FillRule, interpret};
use hayro_syntax::content::TypedIter;
use hayro_syntax::object::Dict;
use hayro_syntax::object::Stream;
use hayro_syntax::object::dict::keys::*;
use hayro_syntax::page::Resources;
use kurbo::{Affine, Rect, Shape};
use std::borrow::Cow;

pub(crate) struct FormXObject<'a> {
    pub(crate) decoded: Cow<'a, [u8]>,
    pub(crate) matrix: Affine,
    pub(crate) bbox: [f32; 4],
    is_transparency_group: bool,
    isolated: bool,
    knockout: bool,
    pub(crate) dict: Dict<'a>,
    pub(crate) resources: Option<Resources<'a>>,
}

impl<'a> FormXObject<'a> {
    pub(crate) fn new(stream: &Stream<'a>) -> Option<Self> {
        let dict = stream.dict();

        let decoded = stream.decoded_data().ok()?;
        let resources = dict.get(RESOURCES).map(Resources::new);

        let matrix = Affine::new(
            dict.get::<[f64; 6]>(MATRIX)
                .unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        );
        let bbox = dict.get::<[f32; 4]>(BBOX)?;
        let group = dict.get::<Dict<'_>>(GROUP);
        let flag = |key| {
            group
                .as_ref()
                .and_then(|g| g.get::<bool>(key))
                .unwrap_or(false)
        };

        Some(Self {
            decoded,
            matrix,
            is_transparency_group: group.is_some(),
            isolated: flag(I),
            knockout: flag(K),
            bbox,
            dict: dict.clone(),
            resources,
        })
    }

    pub(crate) fn draw(
        &self,
        resources: &Resources<'a>,
        context: &mut Context<'a>,
        device: &mut impl Device<'a>,
    ) {
        self.draw_with_cost(resources, context, device, 1);
    }

    pub(crate) fn draw_with_cost(
        &self,
        resources: &Resources<'a>,
        context: &mut Context<'a>,
        device: &mut impl Device<'a>,
        cost: u32,
    ) {
        if !context.ocg_state.is_visible() {
            return;
        }

        if !context.begin_form(&self.dict, cost) {
            return;
        }

        let has_oc = xobject_oc(&self.dict, context);
        if !context.ocg_state.is_visible() {
            if has_oc {
                context.ocg_state.end_marked_content();
            }
            context.end_form();
            return;
        }

        let iter = TypedIter::new(self.decoded.as_ref());

        context.path_mut().truncate(0);
        context.save_state();
        context.pre_concat_affine(self.matrix);
        context.push_root_transform();

        // EVB: objects of a plain group that is not isolated blend with what is
        // below the group, which a layer of its own would hide from them.
        let paints_through = !self.isolated
            && !self.knockout
            && context.fill_paint().alpha == 1.0
            && context.compositing().soft_mask.is_none()
            && context.compositing().blend_mode == BlendMode::Normal;
        let has_layer = self.is_transparency_group && !paints_through;
        if has_layer {
            device.push_transparency_group(
                context.fill_paint().alpha,
                std::mem::take(&mut context.compositing_mut().soft_mask),
                std::mem::take(&mut context.compositing_mut().blend_mode),
                self.isolated,
                self.knockout,
            );
        }
        if self.is_transparency_group {
            context.fill_paint_mut().alpha = 1.0;
            context.stroke_paint_mut().alpha = 1.0;
        }

        device.push_clip_path(&ClipPath {
            path: context.ctm()
                * Rect::new(
                    self.bbox[0] as f64,
                    self.bbox[1] as f64,
                    self.bbox[2] as f64,
                    self.bbox[3] as f64,
                )
                .to_path(0.1),
            fill: FillRule::NonZero,
        });

        if let Some(own) = &self.resources {
            context.push_outer_resources(resources);
            interpret(iter, own, context, device);
            context.pop_outer_resources();
        } else {
            interpret(iter, resources, context, device);
        }

        device.pop_clip();

        if has_layer {
            device.pop_transparency_group();
        }

        context.pop_root_transform();
        context.restore_state(device);

        if has_oc {
            context.ocg_state.end_marked_content();
        }

        context.end_form();
    }
}
