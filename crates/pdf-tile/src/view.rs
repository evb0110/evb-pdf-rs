//! The visible area of a page with a compiled drawing. Replaying such a
//! drawing costs about as much for a small tile as for the whole view, so the
//! first tile of a view draws all of it, in strips on several threads, and
//! the next ones are copied. Strips are ordinary tiles: paint order, clips and
//! seams are the same as for tiles drawn one by one.

use super::{
    cores, validate, CachedPdf, NativeError, Pdf, RenderCache, RenderScratch, SinglePageSlice,
    TileBackground, MAX_CACHED_LINEAR_TRANSFORMS, MAX_TILE_PIXELS,
};
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};
use std::thread;

/// Bounds the picture kept between tiles to 128 MiB, a full 5K screen twice.
const MAX_VIEW_PIXELS: u64 = 32 * 1024 * 1024;
const MIN_STRIP_ROWS: u32 = 16;
/// Every thread decodes the page's pictures for itself, so only small ones.
pub(super) const MAX_STRIP_IMAGE_PIXELS: u64 = 4_000_000;
const MAX_THREADS: usize = 8;

/// A rectangle in the pixels of the requested tile, whose corner is `[0, 0]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

pub(super) struct ViewPicture {
    matrix: [f64; 6],
    background: TileBackground,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl ViewPicture {
    pub(super) fn bytes(&self) -> usize {
        self.pixels.len()
    }

    /// The tile's pixels, if it lies in this picture at the same scale.
    fn tile(
        &self,
        width: u32,
        height: u32,
        background: TileBackground,
        matrix: [f64; 6],
    ) -> Option<Vec<u8>> {
        if background != self.background || matrix[..4] != self.matrix[..4] {
            return None;
        }
        let offset = |axis: usize, len: u32, whole: u32| {
            let offset = self.matrix[axis] - matrix[axis];
            let pixel = offset.round();
            ((offset - pixel).abs() < 1e-3
                && pixel >= 0.
                && pixel + f64::from(len) <= f64::from(whole))
            .then_some(pixel as usize)
        };
        let x = offset(4, width, self.width)?;
        let y = offset(5, height, self.height)?;
        let mut tile = Vec::with_capacity(width as usize * height as usize * 4);
        for row in self
            .pixels
            .chunks_exact(self.width as usize * 4)
            .skip(y)
            .take(height as usize)
        {
            tile.extend_from_slice(&row[x * 4..(x + width as usize) * 4]);
        }
        Some(tile)
    }
}

impl SinglePageSlice {
    /// Rasterize one tile of `view`, the area whose tiles the caller is about
    /// to request, or the tile itself. The result is that of
    /// [`Self::render_tile`]. A page with a large drawing keeps the picture of
    /// the whole view for the other tiles.
    pub fn render_view_tile(
        &mut self,
        width: u32,
        height: u32,
        background: TileBackground,
        pdf_to_target: [f64; 6],
        view: ViewRect,
    ) -> Result<Vec<u8>, NativeError> {
        validate::validate_dimensions(width, height)?;
        validate::validate_matrix(pdf_to_target)?;
        let kept = |page: &Self| {
            page.view
                .as_ref()
                .and_then(|kept| kept.tile(width, height, background, pdf_to_target))
        };
        if let Some(tile) = kept(self) {
            return Ok(tile);
        }
        let pixels = u64::from(view.width) * u64::from(view.height);
        if self.drawing.is_some() && pixels <= MAX_VIEW_PIXELS {
            let alone = (view.x, view.y, view.width, view.height) == (0, 0, width, height);
            if !alone {
                self.view = None;
            }
            let mut matrix = pdf_to_target;
            matrix[4] -= f64::from(view.x);
            matrix[5] -= f64::from(view.y);
            // Without a picture of the whole view, the tile reports what is wrong.
            if let Some(pixels) = self.render_strips(view.width, view.height, background, matrix)? {
                if alone {
                    return Ok(pixels);
                }
                self.view = Some(ViewPicture {
                    matrix,
                    background,
                    width: view.width,
                    height: view.height,
                    pixels,
                });
                if let Some(tile) = kept(self) {
                    return Ok(tile);
                }
            }
        }
        self.render_tile(width, height, background, pdf_to_target)
    }

    /// Whether the page has a large compiled drawing, which takes much longer
    /// to prepare than to draw.
    #[must_use]
    pub fn has_drawing(&self) -> bool {
        self.drawing.is_some()
    }

    /// Frees the picture of the last view.
    pub fn release_view(&mut self) {
        self.view = None;
    }

    fn render_strips(
        &mut self,
        width: u32,
        height: u32,
        background: TileBackground,
        matrix: [f64; 6],
    ) -> Result<Option<Vec<u8>>, NativeError> {
        if validate::validate_dimensions(width, 1).is_err() {
            return Ok(None);
        }
        let threads = if self.splits_views {
            cores().clamp(1, MAX_THREADS)
        } else {
            1
        };
        let rows = height
            .div_ceil(threads as u32)
            .max(MIN_STRIP_ROWS)
            .min(MAX_TILE_PIXELS / width)
            .max(1);
        let count = height.div_ceil(rows) as usize;
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        // Draws the next strip. False when there is none left or one failed.
        let draw = |page: &mut SinglePageSlice, done: &mut Vec<(usize, Vec<u8>)>| {
            if stop.load(Ordering::Relaxed) {
                return false;
            }
            let strip = next.fetch_add(1, Ordering::Relaxed);
            if strip >= count {
                return false;
            }
            let top = strip as u32 * rows;
            let mut matrix = matrix;
            matrix[5] -= f64::from(top);
            match page.render_tile(width, rows.min(height - top), background, matrix) {
                Ok(pixels) => done.push((strip, pixels)),
                Err(_) => stop.store(true, Ordering::Relaxed),
            }
            true
        };
        let data = self.pdf.borrow_owner().data().clone();
        let drawing = self.drawing.clone();
        let mut done = Vec::with_capacity(count);
        let cancelled = thread::scope(|scope| {
            let helpers: Vec<_> = (1..threads.min(count))
                .filter_map(|_| {
                    let (data, drawing, draw) = (data.clone(), drawing.clone(), &draw);
                    thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            let mut done = Vec::new();
                            if let Ok(pdf) = Pdf::new(data) {
                                let mut page = Self::strip_painter(pdf, drawing);
                                while draw(&mut page, &mut done) {}
                            }
                            done
                        })
                        .ok()
                })
                .collect();
            // Only this thread can ask whether the request was cancelled.
            let cancelled = loop {
                let check = self
                    .pdf
                    .with_dependent(|_, cache| cache.bands.budget.check());
                if check.is_err() {
                    stop.store(true, Ordering::Relaxed);
                    break check;
                }
                if !draw(self, &mut done) {
                    break Ok(());
                }
            };
            for helper in helpers {
                done.extend(helper.join().unwrap_or_default());
            }
            cancelled
        });
        cancelled?;
        if done.len() != count {
            return Ok(None);
        }
        done.sort_unstable_by_key(|(strip, _)| *strip);
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        for (_, strip) in done {
            pixels.extend_from_slice(&strip);
        }
        Ok(Some(pixels))
    }

    /// The same validated page for another thread, with caches of its own.
    fn strip_painter(pdf: Pdf, drawing: Option<Arc<crate::drawing::Drawing>>) -> Self {
        Self {
            pdf: CachedPdf::new(pdf, |_| {
                RenderCache::new(
                    false,
                    crate::bands::Bands::new(crate::ImageBudget::default()),
                )
            }),
            drawing,
            view: None,
            splits_views: false,
            cached_linear_transforms: Vec::with_capacity(MAX_CACHED_LINEAR_TRANSFORMS),
            scratch: RenderScratch::default(),
            reuse_context: true,
        }
    }
}
