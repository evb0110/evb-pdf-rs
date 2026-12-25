use crate::context::Context;
use crate::device::Device;
use crate::font::{Glyph, GlyphRun, PositionedGlyph, UNITS_PER_EM, get_glyph};
use crate::interpret::state::TextStateFont;
use crate::{DrawMode, FillRule};
use hayro_cmap::WritingMode;
use hayro_syntax::object;
use hayro_syntax::page::Resources;
use kurbo::{Affine, BezPath};

pub(crate) fn show_text_string<'a>(
    ctx: &mut Context<'a>,
    device: &mut impl Device<'a>,
    resources: &Resources<'a>,
    text: &object::String<'_>,
) {
    begin_glyph_run(ctx);
    append_text_string(ctx, resources, text, device.needs_invisible_text());
    show_glyph_run(ctx, device);
}

pub(crate) fn show_text_array<'a>(
    ctx: &mut Context<'a>,
    device: &mut impl Device<'a>,
    resources: &Resources<'a>,
    array: &object::Array<'_>,
) {
    let Some(font) = ctx.text_state().font.clone() else {
        return;
    };
    begin_glyph_run(ctx);
    let skip_invisible = !device.needs_invisible_text()
        && matches!(ctx.text_state().render_mode, TextRenderingMode::Invisible);
    let ocg_visible = ctx.ocg_state.is_visible();
    let is_real_font = matches!(font, TextStateFont::Font(..));
    let table_arc = font.code_table().clone();
    let mut table = table_arc.lock().unwrap();

    for obj in array.iter::<object::Object<'_>>() {
        match obj {
            object::Object::Number(num) => {
                ctx.text_state_mut().apply_adjustment(num.as_f32());
            }
            object::Object::String(text) => {
                let bytes = text.as_bytes();
                let emit_visible =
                    !skip_invisible && ocg_visible && (is_real_font || bytes.is_ascii());
                let mut cur_idx = 0;
                while cur_idx < bytes.len() {
                    let code = font.read_code(bytes, cur_idx);
                    cur_idx += code.len as usize;
                    let cached = table.get_or_compute(&font, code, emit_visible);
                    let advance = cached.advance;
                    if emit_visible {
                        let origin_displacement = cached.origin_displacement;
                        let glyph_id = cached.glyph_id;
                        let glyph_stretch = cached.glyph_stretch;
                        let transform = ctx.text_state().full_transform()
                            * Affine::scale(1.0 / UNITS_PER_EM as f64)
                            * Affine::translate(origin_displacement)
                            * Affine::scale_non_uniform(glyph_stretch, 1.0);
                        if let Some((outline, outline_key)) = cached.outline.as_ref() {
                            ctx.glyph_scratch.push(PositionedGlyph {
                                glyph: Glyph::Outline(outline.clone()),
                                transform,
                                outline_key: Some(*outline_key),
                            });
                        } else {
                            drop(table);
                            let glyph = get_glyph(&font, glyph_id, code, ctx, resources);
                            ctx.glyph_scratch.push(PositionedGlyph {
                                glyph,
                                transform,
                                outline_key: None,
                            });
                            table = table_arc.lock().unwrap();
                        }
                    }
                    ctx.text_state_mut().apply_advance(code, advance);
                }
            }
            _ => {}
        }
    }
    drop(table);
    show_glyph_run(ctx, device);
}

pub(crate) fn begin_glyph_run(ctx: &mut Context<'_>) {
    ctx.glyph_scratch.clear();
}

pub(crate) fn append_text_string<'a>(
    ctx: &mut Context<'a>,
    resources: &Resources<'a>,
    text: &object::String<'_>,
    needs_invisible_text: bool,
) {
    let Some(font) = ctx.text_state().font.clone() else {
        return;
    };

    let bytes = text.as_bytes();
    let skip_invisible = !needs_invisible_text
        && matches!(ctx.text_state().render_mode, TextRenderingMode::Invisible);

    let show_glyphs = !skip_invisible
        && (matches!(font, TextStateFont::Font(..))
            || (matches!(font, TextStateFont::Fallback(..)) && bytes.is_ascii()));
    let emit_visible = show_glyphs && ctx.ocg_state.is_visible();

    let table_arc = font.code_table().clone();
    let mut table = table_arc.lock().unwrap();
    let mut cur_idx = 0;
    while cur_idx < bytes.len() {
        let code = font.read_code(bytes, cur_idx);
        cur_idx += code.len as usize;

        let cached = table.get_or_compute(&font, code, emit_visible);
        let advance = cached.advance;

        if emit_visible {
            let origin_displacement = cached.origin_displacement;
            let glyph_id = cached.glyph_id;
            let glyph_stretch = cached.glyph_stretch;
            let transform = ctx.text_state().full_transform()
                * Affine::scale(1.0 / UNITS_PER_EM as f64)
                * Affine::translate(origin_displacement)
                * Affine::scale_non_uniform(glyph_stretch, 1.0);
            if let Some((outline, outline_key)) = cached.outline.as_ref() {
                ctx.glyph_scratch.push(PositionedGlyph {
                    glyph: Glyph::Outline(outline.clone()),
                    transform,
                    outline_key: Some(*outline_key),
                });
            } else {
                // Release lock before Type 3 glyph construction / potential nested rendering.
                drop(table);
                let glyph = get_glyph(&font, glyph_id, code, ctx, resources);
                ctx.glyph_scratch.push(PositionedGlyph {
                    glyph,
                    transform,
                    outline_key: None,
                });
                table = table_arc.lock().unwrap();
            }
        }

        ctx.text_state_mut().apply_advance(code, advance);
    }
}

pub(crate) fn next_line(ctx: &mut Context<'_>, tx: f64, ty: f64) {
    let new_matrix = ctx.text_state_mut().text_line_matrix * Affine::translate((tx, ty));
    ctx.text_state_mut().text_line_matrix = new_matrix;
    ctx.text_state_mut().text_matrix = new_matrix;
}

pub(crate) fn show_glyph_run<'a>(ctx: &mut Context<'a>, device: &mut impl Device<'a>) {
    if ctx.glyph_scratch.is_empty() {
        return;
    }

    let render_mode = ctx.text_state().render_mode;
    let stroke_props = ctx.stroke_props().clone();
    let fill_props = ctx.draw_props(false);
    let stroke_draw_props = ctx.draw_props(true);

    let writing_mode = if ctx.text_state().font_horizontal() {
        WritingMode::Horizontal
    } else {
        WritingMode::Vertical
    };

    let clip_path = {
        let run = GlyphRun {
            glyphs: &ctx.glyph_scratch,
            writing_mode,
        };

        let clip_path = if matches!(
            render_mode,
            TextRenderingMode::Clip
                | TextRenderingMode::FillAndClip
                | TextRenderingMode::StrokeAndClip
                | TextRenderingMode::FillAndStrokeAndClip
        ) {
            let mut clip_path = BezPath::new();
            for glyph in run.glyphs() {
                clip_glyph(&mut clip_path, glyph);
            }
            Some(clip_path)
        } else {
            None
        };

        match render_mode {
            TextRenderingMode::Invisible => {
                // Invisible text still reaches the device, e.g. for text extraction.
                device.draw_glyph_run(&run, fill_props, &DrawMode::Invisible);
            }
            TextRenderingMode::Clip => {
                // TODO: Pass clipping-only text with its own draw mode, so that devices
                // can tell it apart from invisible text.
                device.draw_glyph_run(&run, fill_props, &DrawMode::Invisible);
            }
            _ if matches!(&*run.glyphs[0], Glyph::Type3(_)) => {
                device.draw_glyph_run(&run, fill_props, &DrawMode::Fill(FillRule::NonZero));
            }
            TextRenderingMode::Fill | TextRenderingMode::FillAndClip => {
                device.draw_glyph_run(&run, fill_props, &DrawMode::Fill(FillRule::NonZero));
            }
            TextRenderingMode::Stroke | TextRenderingMode::StrokeAndClip => {
                device.draw_glyph_run(&run, stroke_draw_props, &DrawMode::Stroke(stroke_props));
            }
            TextRenderingMode::FillStroke | TextRenderingMode::FillAndStrokeAndClip => {
                device.draw_glyph_run(&run, fill_props, &DrawMode::Fill(FillRule::NonZero));
                device.draw_glyph_run(&run, stroke_draw_props, &DrawMode::Stroke(stroke_props));
            }
        }

        clip_path
    };

    if let Some(clip_path) = clip_path {
        ctx.text_state_mut().clip_paths.extend(clip_path);
    }

    ctx.glyph_scratch.clear();
}

fn clip_glyph(clip_path: &mut BezPath, glyph: &PositionedGlyph<'_>) {
    match &**glyph {
        Glyph::Outline(outline_glyph) => {
            let outline = glyph.transform() * outline_glyph.outline();
            let has_outline = outline.segments().next().is_some();

            if has_outline {
                clip_path.extend(outline);
            }
        }
        Glyph::Type3(_) => {}
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) enum TextRenderingMode {
    #[default]
    Fill,
    Stroke,
    FillStroke,
    Invisible,
    FillAndClip,
    StrokeAndClip,
    FillAndStrokeAndClip,
    Clip,
}
