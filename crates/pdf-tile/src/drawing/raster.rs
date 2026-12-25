//! Replay one-color runs as sparse premultiplied tiles. Compositing their
//! coverage first is equivalent to repeated opaque source-over of that color.
//! The existing renderer owns clipping and interleaved PDF paint operations.

use super::{Drawing, Segment, CHUNK_SIZE};
use hayro_interpret::hayro_syntax::content::TypedIter;
use hayro_interpret::Stop;
use kurbo::{Affine, Rect};
use vello_cpu::Pixmap;

const CELL: usize = 64;
const MAX_PIXMAP_PIXELS: usize = 24_000_000;
const MAX_PIXMAPS: usize = 100_000;
const MAX_SAMPLES: usize = 256_000_000;

#[derive(Default, Clone, Copy)]
struct Dirty {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
}

pub(crate) struct Replay<'a> {
    drawing: &'a Drawing,
    transform: [f32; 6],
    scale: f32,
    stroke_space: [f32; 4],
    visible: Rect,
    next: usize,
    cursor: usize,
    fill: usize,
    width: usize,
    height: usize,
    coverage: Vec<u8>,
    cells: Vec<Dirty>,
    touched: Vec<usize>,
    pixels: usize,
    pixmaps: usize,
    samples: usize,
    failed: bool,
    stop: &'a Stop,
}

impl<'a> Replay<'a> {
    pub(crate) fn new(
        drawing: &'a Drawing,
        transform: Affine,
        width: u16,
        height: u16,
        stop: &'a Stop,
    ) -> Self {
        let target = Rect::new(-2., -2., f64::from(width) + 2., f64::from(height) + 2.);
        let width = usize::from(width);
        let height = usize::from(height);
        let [a, b, c, d, _, _] = transform.as_coeffs();
        // The row norms bound the device extent of a circular pen in X and
        // Y. Measure distances back in stroke space, in scaled point units.
        // Orthogonal rows need only two factors, even after a quarter turn.
        let (rx, ry) = (a.hypot(c), b.hypot(d));
        let scale = rx.max(ry);
        let inverse = transform.inverse();
        let stroke_space = if (a * b + c * d).abs() <= rx * ry * f64::EPSILON {
            [(scale / rx) as f32, 0., 0., (scale / ry) as f32]
        } else {
            let [ia, ib, ic, id, _, _] = inverse.as_coeffs();
            [ia, ib, ic, id].map(|v| (v * scale) as f32)
        };
        Self {
            drawing,
            transform: transform.as_coeffs().map(|v| v as f32),
            scale: scale as f32,
            stroke_space,
            visible: inverse.transform_rect_bbox(target),
            next: 0,
            cursor: 0,
            fill: 0,
            width,
            height,
            coverage: vec![0; width * height],
            cells: vec![Dirty::default(); width.div_ceil(CELL) * height.div_ceil(CELL)],
            touched: Vec::new(),
            pixels: MAX_PIXMAP_PIXELS,
            pixmaps: MAX_PIXMAPS,
            samples: MAX_SAMPLES,
            failed: false,
            stop,
        }
    }

    pub(crate) fn complete(&self) -> bool {
        !self.failed
            && self.next == self.drawing.runs.len()
            && self.cursor == self.drawing.program.len()
    }

    // Yield slices of the unmodified PDF instructions up to the next stroke
    // run. Skip self-contained off-tile fills before tokenization. No copying,
    // and state, clipping, text and nested form invocations remain in order.
    pub(crate) fn next_program(
        &mut self,
        mut emit: impl FnMut(Pixmap, Affine),
    ) -> Option<TypedIter<'a>> {
        let program = &self.drawing.program;
        loop {
            let run = self.drawing.runs.get(self.next);
            let end = run.map_or(program.len(), |r| r.offset);
            while let Some(fill) = self.drawing.fills.get(self.fill) {
                if fill.start >= end {
                    break;
                }
                self.fill += 1;
                if !self.visible.overlaps(fill.bounds) {
                    let start = self.cursor;
                    self.cursor = fill.end;
                    if start < fill.start {
                        return Some(TypedIter::new(&program[start..fill.start]));
                    }
                }
            }
            if self.cursor < end {
                let start = self.cursor;
                self.cursor = end;
                return Some(TypedIter::new(&program[start..end]));
            }
            run?;
            if self.run(&mut emit).is_none() {
                self.failed = true;
                return None;
            }
        }
    }

    fn run(&mut self, mut emit: impl FnMut(Pixmap, Affine)) -> Option<()> {
        let start = if self.next == 0 {
            0
        } else {
            self.drawing.runs[self.next - 1].end
        };
        let run = self.drawing.runs.get(self.next)?;
        self.next += 1;
        for block in &self.drawing.blocks[start..run.end] {
            if !self.visible.overlaps(block.bounds) {
                continue;
            }
            if self.stop.wanted() {
                return None;
            }
            let chunk = &self.drawing.chunks[block.start / CHUNK_SIZE];
            let start = block.start % CHUNK_SIZE;
            for segment in &chunk[start..start + block.len] {
                self.line(segment, run.cap)?;
            }
        }
        for index in self.touched.drain(..) {
            if self.stop.wanted() {
                return None;
            }
            let Dirty {
                left,
                top,
                right,
                bottom,
            } = std::mem::take(&mut self.cells[index]);
            let w = right - left;
            let h = bottom - top;
            self.pixels = self.pixels.checked_sub(w * h)?;
            self.pixmaps = self.pixmaps.checked_sub(1)?;
            let mut pixmap = Pixmap::new(w as u16, h as u16);
            for (y, row) in pixmap
                .data_as_u8_slice_mut()
                .chunks_exact_mut(w * 4)
                .enumerate()
            {
                let offset = (top + y) * self.width + left;
                for (pixel, alpha) in row
                    .chunks_exact_mut(4)
                    .zip(&mut self.coverage[offset..offset + w])
                {
                    let a = u16::from(std::mem::take(alpha));
                    for (out, c) in pixel[..3].iter_mut().zip(run.color) {
                        *out = ((a * u16::from(c) + 127) / 255) as u8;
                    }
                    pixel[3] = a as u8;
                }
            }
            emit(pixmap, Affine::translate((left as f64, top as f64)));
        }
        Some(())
    }

    #[inline]
    fn line(&mut self, segment: &Segment, cap: u8) -> Option<()> {
        let [a, b, c, d, e, f] = self.transform;
        let map = |[x, y]: [f32; 2]| (x * a + y * c + e, x * b + y * d + f);
        let (x, y) = map(segment.from);
        let (u, v) = map(segment.to);
        let radius = (segment.width * self.scale).max(1.) * 0.5;
        let mut reach = radius + 0.5;
        if cap != 1 {
            reach *= std::f32::consts::SQRT_2;
        }
        if x.max(u) + reach < 0.
            || y.max(v) + reach < 0.
            || x.min(u) - reach > self.width as f32
            || y.min(v) - reach > self.height as f32
        {
            return Some(());
        }
        let dx = u - x;
        let dy = v - y;
        // Short strokes and axis-aligned lines are common in technical
        // drawings. Scan their tight box in row order without normalizing a
        // direction vector or sweeping along a near-zero major axis.
        let [a, b, c, d] = if segment.width == 0. {
            [1., 0., 0., 1.] // PDF hairlines stay one device pixel wide.
        } else {
            self.stroke_space
        };
        if cap == 1
            && b == 0.
            && c == 0.
            && (dx == 0. || dy == 0. || (dx.abs() <= 1. && dy.abs() <= 1.))
        {
            return self.capsule(x, y, u, v, reach, [a, d]);
        }
        let swap = dx.abs() > dy.abs();
        let slope = if swap {
            dy / dx
        } else if dy == 0. {
            0.
        } else {
            dx / dy
        };
        let (sx, sy) = (a * dx + c * dy, b * dx + d * dy);
        let length = (sx * sx + sy * sy).sqrt();
        let (tx, ty) = if length > 0. {
            (sx / length, sy / length)
        } else {
            (1., 0.)
        };
        let (ax, ay) = (tx * a + ty * b, tx * c + ty * d);
        let (nx, ny) = (ty * a - tx * b, ty * c - tx * d);
        // Sweep along the major axis, bounding work by stroke length and
        // width, even for an almost diagonal line crossing a large tile.
        let (x, y, u, v, ax, ay, nx, ny, w, h) = if swap {
            (y, x, v, u, ay, ax, ny, nx, self.height, self.width)
        } else {
            (x, y, u, v, ax, ay, nx, ny, self.width, self.height)
        };
        // Only sample pixel centers that can actually touch the stroke.
        let top = ((y.min(v) - reach + 0.5) as usize).min(h);
        let bottom = ((y.max(v) + reach + 0.5) as usize).min(h);
        let xmin = x.min(u) - reach + 0.5;
        let xmax = x.max(u) + reach + 0.5;
        for row in top..bottom {
            let py = row as f32 + 0.5 - y;
            let center = x + py * slope + 0.5;
            let left = (xmin.max(center - 2. * reach) as usize).min(w);
            let right = (xmax.min(center + 2. * reach) as usize).min(w);
            self.samples = self.samples.checked_sub(1 + right.saturating_sub(left))?;
            for col in left..right {
                let (i, j) = if swap { (row, col) } else { (col, row) };
                if self.coverage[j * self.width + i] == 255 {
                    continue;
                }
                let px = col as f32 + 0.5 - x;
                let along = px * ax + py * ay;
                let across = (px * nx + py * ny).abs();
                let beyond = (-along).max(along - length);
                let distance = match cap {
                    1 if beyond > 0. => (beyond * beyond + across * across).sqrt(),
                    0 => across.max(beyond + radius),
                    _ => across.max(beyond),
                };
                let alpha = ((radius + 0.5 - distance).clamp(0., 1.) * 255. + 0.5) as u8;
                if alpha != 0 {
                    self.cover(i, j, alpha);
                }
            }
        }
        Some(())
    }

    #[inline]
    fn capsule(
        &mut self,
        x: f32,
        y: f32,
        u: f32,
        v: f32,
        reach: f32,
        [mx, my]: [f32; 2],
    ) -> Option<()> {
        let x0 = x.min(u);
        let x1 = x.max(u);
        let y0 = y.min(v);
        let y1 = y.max(v);
        let left = ((x0 - reach + 0.5) as usize).min(self.width);
        let right = ((x1 + reach + 0.5) as usize).min(self.width);
        let top = ((y0 - reach + 0.5) as usize).min(self.height);
        let bottom = ((y1 + reach + 0.5) as usize).min(self.height);
        self.samples = self
            .samples
            .checked_sub((right - left + 1) * (bottom - top))?;
        let dx = (u - x) * mx;
        let dy = (v - y) * my;
        let axis = dx == 0. || dy == 0.;
        let len_sq = dx * dx + dy * dy;
        for j in top..bottom {
            let py = j as f32 + 0.5;
            let by = (y0 - py).max(py - y1).max(0.) * my;
            let offset = j * self.width;
            for i in left..right {
                if self.coverage[offset + i] == 255 {
                    continue;
                }
                let px = i as f32 + 0.5;
                let (bx, by) = if axis {
                    ((x0 - px).max(px - x1).max(0.) * mx, by)
                } else {
                    let ax = (px - x) * mx;
                    let ay = (py - y) * my;
                    let t = ((ax * dx + ay * dy) / len_sq).clamp(0., 1.);
                    (ax - dx * t, ay - dy * t)
                };
                let distance = (bx * bx + by * by).sqrt();
                let alpha = ((reach - distance).clamp(0., 1.) * 255. + 0.5) as u8;
                if alpha != 0 {
                    self.cover(i, j, alpha);
                }
            }
        }
        Some(())
    }

    #[inline]
    fn cover(&mut self, x: usize, y: usize, a: u8) {
        let pixel = &mut self.coverage[y * self.width + x];
        if *pixel == 0 {
            let index = (y / CELL) * self.width.div_ceil(CELL) + x / CELL;
            let cell = &mut self.cells[index];
            if cell.right == 0 {
                self.touched.push(index);
                *cell = Dirty {
                    left: x,
                    top: y,
                    right: x + 1,
                    bottom: y + 1,
                };
            } else {
                cell.left = cell.left.min(x);
                cell.right = cell.right.max(x + 1);
                cell.top = cell.top.min(y);
                cell.bottom = cell.bottom.max(y + 1);
            }
            *pixel = a;
        } else if *pixel != 255 {
            *pixel += ((u16::from(255 - *pixel) * u16::from(a) + 127) / 255) as u8;
        }
    }
}
