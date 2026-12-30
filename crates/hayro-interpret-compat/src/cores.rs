//! EVB: work on the rows of a picture, shared among several cores.
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

/// Bytes that are worth another thread.
const MIN_PART: usize = 1 << 16;

/// Fills rows of `row` bytes, a few at a time. The last one can be shorter.
/// Ends early with `None` once `draw` gives that.
pub fn fill_rows(
    out: &mut [u8],
    row: usize,
    cores: usize,
    draw: impl Fn(Range<usize>, &mut [u8]) -> Option<()> + Sync,
) -> Option<()> {
    let row = row.max(1);
    let count = out.len().div_ceil(row);
    // Not all cores are equally free, so there are more parts than cores.
    let parts = if cores > 1 { 2 * cores } else { 1 };
    let rows = count.div_ceil(parts).max(MIN_PART.div_ceil(row));
    if cfg!(target_family = "wasm") || rows >= count {
        return draw(0..count, out);
    }
    let threads = cores.min(count.div_ceil(rows));
    let parts = Mutex::new(out.chunks_mut(rows * row).enumerate());
    let failed = AtomicBool::new(false);
    let work = || {
        while !failed.load(Ordering::Relaxed) {
            let part = parts.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some((index, part)) = part else { break };
            let first = index * rows;
            if draw(first..first + part.len().div_ceil(row), part).is_none() {
                failed.store(true, Ordering::Relaxed);
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            // Without another thread this one does all.
            let _ = std::thread::Builder::new().spawn_scoped(scope, work);
        }
        work();
    });
    (!failed.into_inner()).then_some(())
}
