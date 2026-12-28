//! The visible area of a page. Replaying a page's instructions costs about as
//! much for a small tile as for the whole view, so the first tile of a view
//! draws all of it, in strips on several threads if there is enough to do, and
//! the next ones are copied. Strips are ordinary tiles: paint order, clips and
//! seams are the same as for tiles drawn one by one.

use super::{
    cores, validate, CachedPdf, NativeError, Pdf, RenderCache, RenderScratch, Rendered,
    SinglePageSlice, TileBackground, MAX_CACHED_LINEAR_TRANSFORMS, MAX_TILE_PIXELS,
};
use hayro_interpret::hayro_syntax::object::ObjectIdentifier;
use hayro_interpret::Stop;
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};
use std::thread;

/// Bounds the picture kept between tiles to 128 MiB, a full 5K screen twice.
const MAX_VIEW_PIXELS: u64 = 32 * 1024 * 1024;
const MIN_STRIP_ROWS: u32 = 16;
/// The most pixels [`SinglePageSlice::render_rows`] holds at a time, 16 MiB.
const MAX_ROWS_PIXELS: u32 = 4 * 1024 * 1024;
/// Threads for a compiled drawing, of which a strip replays only its part.
const MAX_DRAWING_THREADS: usize = 8;
/// Every strip of another page replays all instructions. More threads only
/// share the painting, which stops paying off early.
const MAX_THREADS: usize = 4;
/// The least work for a thread: pixels to paint, or bytes of a drawing.
const MIN_THREAD_WORK: usize = 768 * 1024;
/// Bytes of fonts and pictures decoded in the time it takes to paint a pixel.
const PREPARE_SPEED: usize = 3;
/// What all threads together may hold for themselves.
const MAX_THREAD_BYTES: usize = 512 * 1024 * 1024;
/// A path of short operators takes this many times its bytes once parsed. A
/// page can be one such path.
const PATH_GROWTH: usize = 10;

/// What drawing the page takes, to choose the number of threads.
#[derive(Clone, Copy, Default)]
pub(super) struct Cost {
    /// Whether threads can draw parts of the page independently.
    pub(super) shares: bool,
    /// Bytes of the compiled drawing.
    pub(super) drawing: usize,
    /// Bytes of fonts and pictures that every thread decodes for itself.
    pub(super) prepare: usize,
    /// Bytes of instructions that every thread parses for itself.
    pub(super) instructions: usize,
}

impl Cost {
    fn threads(self, pixels: usize) -> usize {
        if !self.shares {
            return 1;
        }
        let most = if self.drawing > 0 {
            MAX_DRAWING_THREADS
        } else {
            MAX_THREADS
        };
        let held = self
            .prepare
            .saturating_add(self.instructions.saturating_mul(PATH_GROWTH));
        (self.drawing.saturating_add(pixels) / MIN_THREAD_WORK.max(self.prepare / PREPARE_SPEED))
            .min(MAX_THREAD_BYTES / held.max(1))
            .min(cores())
            .clamp(1, most)
    }
}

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
    partial: bool,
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
    ) -> Option<Rendered> {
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
        Some(Rendered::new(tile, self.partial))
    }
}

impl SinglePageSlice {
    /// Rasterize one tile of `view`, the area whose tiles the caller is about
    /// to request, or the tile itself. The result is that of
    /// [`Self::render_tile`]. The page keeps the picture of the whole view for
    /// the other tiles.
    pub fn render_view_tile(
        &mut self,
        width: u32,
        height: u32,
        background: TileBackground,
        pdf_to_target: [f64; 6],
        view: ViewRect,
    ) -> Result<Rendered, NativeError> {
        validate::validate_dimensions(width, height)?;
        validate::validate_matrix(pdf_to_target)?;
        self.pdf
            .with_dependent(|_, cache| cache.bands.budget.check())?;
        let reset = |page: &Self| {
            page.pdf.with_dependent(|_, cache| {
                cache
                    .bands
                    .text_status
                    .pending
                    .store(u64::MAX, Ordering::Relaxed)
            })
        };
        reset(self);
        let kept = |page: &Self| {
            page.view
                .as_ref()
                .and_then(|kept| kept.tile(width, height, background, pdf_to_target))
        };
        if let Some(tile) = kept(self) {
            return Ok(tile);
        }
        let pixels = u64::from(view.width) * u64::from(view.height);
        let alone = (view.x, view.y, view.width, view.height) == (0, 0, width, height);
        if pixels <= MAX_VIEW_PIXELS && !(alone && self.cost.threads(pixels as usize) == 1) {
            if !alone {
                self.view = None;
            }
            let mut matrix = pdf_to_target;
            matrix[4] -= f64::from(view.x);
            matrix[5] -= f64::from(view.y);
            // Without a picture of the whole view, the tile reports what is wrong.
            if let Some(picture) =
                self.render_strips(view.width, view.height, background, matrix)?
            {
                if alone {
                    return Ok(picture);
                }
                // A whole-view picture would freeze a temporary shape and mark
                // its neighbours. Draw only this tile until the font arrives.
                if self.provisional_generation().is_some() {
                    reset(self);
                    return self.render_tile(width, height, background, pdf_to_target);
                }
                let (pixels, partial) = picture.shown();
                self.view = Some(ViewPicture {
                    matrix,
                    background,
                    width: view.width,
                    height: view.height,
                    pixels,
                    partial,
                });
                if let Some(tile) = kept(self) {
                    return Ok(tile);
                }
            }
        }
        self.render_tile(width, height, background, pdf_to_target)
    }

    /// Rasterize a whole picture for a caller that needs it once, such as OCR
    /// or an export. `sink` gets full rows from top to bottom, as many at a
    /// time as fit the budget, because each part replays the page. Such jobs
    /// already work on several pages at once, so this uses one thread. A page
    /// with a partial picture fails, maybe after some rows.
    pub fn render_rows<E: From<NativeError>>(
        &mut self,
        width: u32,
        height: u32,
        background: TileBackground,
        pdf_to_target: [f64; 6],
        mut sink: impl FnMut(Vec<u8>) -> Result<(), E>,
    ) -> Result<(), E> {
        validate::validate_dimensions(width, 1)?;
        let rows = (MAX_ROWS_PIXELS / width).max(1);
        for top in (0..height).step_by(rows as usize) {
            let mut matrix = pdf_to_target;
            matrix[5] -= f64::from(top);
            let part = self.render_tile(width, rows.min(height - top), background, matrix)?;
            sink(part.complete()?)?;
        }
        Ok(())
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
    ) -> Result<Option<Rendered>, NativeError> {
        if validate::validate_dimensions(width, 1).is_err() {
            return Ok(None);
        }
        let threads = self.cost.threads(width as usize * height as usize);
        let rows = height
            .div_ceil(threads as u32)
            .max(MIN_STRIP_ROWS)
            .min(MAX_TILE_PIXELS / width)
            .max(1);
        let count = height.div_ceil(rows) as usize;
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        // Draws the next strip. False when there is none left or one failed.
        let draw = |page: &mut SinglePageSlice, done: &mut Vec<(usize, Rendered)>| {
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
                Ok(part) => done.push((strip, part)),
                Err(_) => stop.store(true, Ordering::Relaxed),
            }
            true
        };
        let pdf = Arc::clone(self.pdf.borrow_owner());
        let drawing = self.drawing.clone();
        let (partial, job, text_status, budget_stop) = self.pdf.with_dependent(|_, cache| {
            let bands = &cache.bands;
            (
                bands.partial(),
                bands.budget.is_job(),
                bands.text_status.clone(),
                bands.budget.stop.clone(),
            )
        });
        let mut done = Vec::with_capacity(count);
        let cancelled = thread::scope(|scope| {
            let helpers: Vec<_> = (1..threads.min(count))
                .filter_map(|_| {
                    let (pdf, drawing, draw) = (Arc::clone(&pdf), drawing.clone(), &draw);
                    let (partial, text_status) = (partial.clone(), text_status.clone());
                    let budget_stop = budget_stop.clone();
                    thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            let mut done = Vec::new();
                            let mut page = Self::strip_painter(
                                pdf,
                                drawing,
                                partial,
                                job,
                                text_status,
                                budget_stop,
                            );
                            while draw(&mut page, &mut done) {}
                            done
                        })
                        .ok()
                })
                .collect();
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
        self.pdf
            .with_dependent(|_, cache| cache.bands.budget.check())?;
        if done.len() != count {
            return Ok(None);
        }
        done.sort_unstable_by_key(|(strip, _)| *strip);
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        // Only this page knows that it lost instructions.
        let mut partial = self.pdf.with_dependent(|_, cache| cache.bands.page_partial);
        for (_, strip) in done {
            let (rows, cut) = strip.shown();
            pixels.extend_from_slice(&rows);
            partial |= cut;
        }
        Ok(Some(Rendered::new(pixels, partial)))
    }

    /// The same validated page for another thread, with caches of its own.
    fn strip_painter(
        pdf: Arc<Pdf>,
        drawing: Option<Arc<crate::drawing::Drawing>>,
        partial: HashMap<ObjectIdentifier, bool>,
        job: bool,
        text_status: Arc<crate::bands::TextStatus>,
        stop: Stop,
    ) -> Self {
        Self {
            pdf: CachedPdf::new(pdf, |_| {
                RenderCache::new(
                    false,
                    crate::bands::Bands::with_partial(partial, job, text_status, stop),
                )
            }),
            drawing,
            view: None,
            cost: Cost::default(),
            page_content_bytes: 0,
            cached_linear_transforms: Vec::with_capacity(MAX_CACHED_LINEAR_TRANSFORMS),
            scratch: RenderScratch::default(),
            reuse_context: true,
            _large_page_turn: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_share_a_memory_limit() {
        let page = |instructions, prepare| Cost {
            shares: true,
            instructions,
            prepare,
            ..Cost::default()
        };
        let pixels = 4000 * 2000;
        let most = cores().min(MAX_THREADS);
        assert_eq!(page(1 << 20, 0).threads(pixels), most);
        // One path of six million segments takes 350 MiB on each thread.
        assert_eq!(page(35 << 20, 0).threads(pixels), 1);
        assert_eq!(page(15 << 20, 0).threads(pixels), most.min(3));
        assert_eq!(page(usize::MAX, usize::MAX).threads(pixels), 1);
    }
}
