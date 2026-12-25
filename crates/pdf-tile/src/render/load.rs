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
/// So much of a scene takes about ten milliseconds to paint. That cannot be
/// stopped, so a larger scene is painted earlier, or in bands.
const PAINT_CELLS: f64 = if cfg!(test) { 2048.0 } else { 1024.0 * 1024.0 };
/// Coverage, strip and paint records of one 4x4 cell and of one draw.
const CELL_BYTES: f64 = 32.0;
const DRAW_BYTES: usize = 256;

#[derive(Default)]
pub(super) struct Load {
    bytes: Cell<usize>,
    /// The cells of 4x4 pixels to paint, for the edges and what they surround.
    cells: Cell<f64>,
    overflowed: Cell<bool>,
}

impl Load {
    /// Whether the draw still fits. A scene that overflowed takes no more.
    fn add(&self, cells: f64) -> bool {
        if self.overflowed.get() {
            return false;
        }
        self.note(cells);
        let bytes = (cells * CELL_BYTES) as usize;
        let total = self.bytes.get().saturating_add(bytes + DRAW_BYTES);
        self.bytes.set(total);
        self.overflowed.set(total > MAX_BYTES);
        total <= MAX_BYTES
    }

    /// Counts work that leaves nothing in memory.
    fn note(&self, cells: f64) {
        self.cells.set(self.cells.get() + cells);
    }

    pub(super) fn wants_painting(&self) -> bool {
        let early = !cfg!(target_family = "wasm") && self.cells.get() > PAINT_CELLS;
        (early || self.bytes.get() > PAINT_BYTES) && !self.overflowed.get()
    }

    /// In how many bands to paint the scene.
    pub(super) fn bands(&self) -> u16 {
        (self.cells.get() / PAINT_CELLS) as u16 + 1
    }

    pub(super) fn painted(&self) {
        self.bytes.set(0);
        self.cells.set(0.0);
    }

    pub(super) fn give_up(&self) {
        self.overflowed.set(true);
    }

    pub(super) fn overflowed(&self) -> bool {
        self.overflowed.get()
    }

    /// Runs `draw` in a scene of its own, which is freed afterwards.
    pub(super) fn child<R>(&self, draw: impl FnOnce() -> R) -> R {
        let (bytes, cells) = (self.bytes.get(), self.cells.replace(0.0));
        let result = draw();
        self.bytes.set(bytes);
        self.cells.set(cells);
        result
    }
}

impl Renderer<'_> {
    fn scene_cells(&self) -> f64 {
        let cells = |pixels: u16| f64::from(pixels) / 4.0 + 1.0;
        cells(self.ctx.width()) * cells(self.ctx.height())
    }

    fn area_cells(&self, bbox: Rect) -> f64 {
        let cells = |length: f64, pixels: u16| length.min(f64::from(pixels)) / 4.0 + 2.0;
        let area = cells(bbox.width(), self.ctx.width()) * cells(bbox.height(), self.ctx.height());
        area.min(self.scene_cells())
    }

    /// A group is composed over all of the tile.
    pub(super) fn note_group(&self) {
        self.global.load.note(self.scene_cells());
    }

    /// A path fills about half of `bbox`, and that in larger spans than its edges.
    pub(super) fn note_inside(&self, bbox: Rect) {
        self.global.load.note(self.area_cells(bbox) / 4.0);
    }

    /// Charges a fill that covers `bbox` in tile space. False if it must not be
    /// drawn, because the scene is full or nobody wants the tile any more.
    pub(super) fn charge_area(&self, bbox: Rect) -> bool {
        !self.stopped() && self.global.load.add(self.area_cells(bbox))
    }

    /// Charges a path. All of it shares the cells of the tile, so it never adds
    /// more than one full tile.
    pub(super) fn charge_path(
        &self,
        path: &BezPath,
        transform: Affine,
        stroke: Option<&kurbo::Stroke>,
    ) -> bool {
        if self.stopped() {
            return false;
        }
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
