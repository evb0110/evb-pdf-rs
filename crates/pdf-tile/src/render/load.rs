//! EVB: bounds what one tile leaves in `vello_cpu` before it is painted.
//!
//! The rasterizer keeps the edge coverage of every draw until the scene is
//! rendered, and indexes it with 31 bits. A page with some hundred thousand
//! long strokes needs gigabytes there and then panics. Its storage is private,
//! so each draw charges an upper estimate of what it adds.
use super::Renderer;
use kurbo::{Affine, BezPath, PathEl, Point, Rect, Vec2};
use std::cell::Cell;

/// The tile device paints a scene of this size into the tile and starts anew.
/// Unit tests paint nearly every draw by itself, to compare more tiles that did.
const PAINT_BYTES: usize = if cfg!(test) { 64 << 10 } else { 64 << 20 };
/// No scene may grow beyond this. An open transparency group cannot be painted
/// early, so such a tile is given up and drawn in parts instead.
const MAX_BYTES: usize = if cfg!(test) { 16 << 20 } else { 1 << 30 };
/// Coverage, strip and paint records of one 4x4 cell and of one draw.
const CELL_BYTES: f64 = 32.0;
const DRAW_BYTES: usize = 256;

#[derive(Default)]
pub(super) struct Load {
    bytes: Cell<usize>,
    overflowed: Cell<bool>,
}

impl Load {
    /// Whether the draw still fits. A scene that overflowed takes no more.
    fn add(&self, cells: f64) -> bool {
        if self.overflowed.get() {
            return false;
        }
        let bytes = (cells * CELL_BYTES) as usize;
        let total = self.bytes.get().saturating_add(bytes + DRAW_BYTES);
        self.bytes.set(total);
        self.overflowed.set(total > MAX_BYTES);
        total <= MAX_BYTES
    }

    pub(super) fn wants_painting(&self) -> bool {
        self.bytes.get() > PAINT_BYTES && !self.overflowed.get()
    }

    pub(super) fn painted(&self) {
        self.bytes.set(0);
    }

    pub(super) fn give_up(&self) {
        self.overflowed.set(true);
    }

    pub(super) fn overflowed(&self) -> bool {
        self.overflowed.get()
    }

    /// Runs `draw` in a scene of its own, which is freed afterwards.
    pub(super) fn child<R>(&self, draw: impl FnOnce() -> R) -> R {
        let outer = self.bytes.get();
        let result = draw();
        self.bytes.set(outer);
        result
    }
}

impl Renderer<'_> {
    fn scene_cells(&self) -> f64 {
        let cells = |pixels: u16| f64::from(pixels) / 4.0 + 1.0;
        cells(self.ctx.width()) * cells(self.ctx.height())
    }

    /// Charges a fill that covers `bbox` in tile space.
    pub(super) fn charge_area(&self, bbox: Rect) -> bool {
        let cells = |length: f64, pixels: u16| length.min(f64::from(pixels)) / 4.0 + 2.0;
        let area = cells(bbox.width(), self.ctx.width()) * cells(bbox.height(), self.ctx.height());
        self.global.load.add(area.min(self.scene_cells()))
    }

    /// Charges a path. All of it shares the cells of the tile, so it never adds
    /// more than one full tile.
    pub(super) fn charge_path(
        &self,
        path: &BezPath,
        transform: Affine,
        stroke: Option<&kurbo::Stroke>,
    ) -> bool {
        let [a, b, c, d, _, _] = transform.as_coeffs();
        let (width, height) = (f64::from(self.ctx.width()), f64::from(self.ctx.height()));
        // Cells along an edge, and those a stroke adds at its ends and dashes.
        let (sides, ends) = stroke.map_or((1.0, 0.0), |stroke| {
            let across = stroke.width * f64::from(super::path::max_factor(&transform)) / 4.0 + 2.0;
            if stroke.dash_pattern.is_empty() {
                (2.0, 2.0 * across)
            } else {
                (across.max(2.0), 2.0 * across)
            }
        });
        let limit = self.scene_cells();
        let mut cells = 0.0;
        let (mut start, mut at) = (Point::ZERO, Point::ZERO);
        let edge = |from: Point, to: Point| {
            let Vec2 { x, y } = to - from;
            let dx = (a * x + c * y).abs().min(width);
            let dy = (b * x + d * y).abs().min(height);
            ((dx + dy) / 4.0 + 2.0) * sides + ends
        };
        for element in path.elements() {
            match *element {
                PathEl::MoveTo(to) => {
                    start = to;
                    at = to;
                }
                PathEl::LineTo(to) => {
                    cells += edge(at, to);
                    at = to;
                }
                PathEl::QuadTo(p, to) => {
                    cells += edge(at, p) + edge(p, to);
                    at = to;
                }
                PathEl::CurveTo(p, q, to) => {
                    cells += edge(at, p) + edge(p, q) + edge(q, to);
                    at = to;
                }
                PathEl::ClosePath => {
                    cells += edge(at, start);
                    at = start;
                }
            }
            if cells >= limit {
                break;
            }
        }
        // Also covers a path of non-finite points.
        self.global.load.add(cells.min(limit))
    }
}
