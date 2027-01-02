//! Used pixel buffers for the next tile. A fresh one costs a page fault for
//! every few KB. A host gives a tile's pixels back with [`give`] once they are
//! written out, and calls [`release`] when no tile follows.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// The most bytes kept, a row of tiles across a wide window. Allocators map
/// larger buffers anew each time and return them at once.
const LIMIT: usize = 8 * 1024 * 1024;

/// Least recently used first.
struct Buffers(Vec<Vec<u8>>);

static KEPT: Mutex<Buffers> = Mutex::new(Buffers(Vec::new()));

fn kept() -> MutexGuard<'static, Buffers> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Buffers {
    /// The smallest buffer that holds `len` bytes and not over twice as many.
    fn take(&mut self, len: usize) -> Option<Vec<u8>> {
        let (index, _) = (self.0.iter().map(Vec::capacity).enumerate())
            .filter(|(_, capacity)| (len..=len.saturating_mul(2)).contains(capacity))
            .min_by_key(|&(_, capacity)| capacity)?;
        Some(self.0.remove(index))
    }

    fn give(&mut self, buffer: Vec<u8>) {
        // A pixmap takes only whole pixels.
        if buffer.capacity() > LIMIT || !buffer.capacity().is_multiple_of(4) {
            return;
        }
        self.0.push(buffer);
        while self.0.iter().map(Vec::capacity).sum::<usize>() > LIMIT {
            self.0.remove(0);
        }
    }
}

/// A buffer of `len` bytes with any content. The caller overwrites all of it.
pub(crate) fn take(len: usize) -> Vec<u8> {
    let used = kept().take(len);
    let mut buffer = used.unwrap_or_else(|| vec![0; len]);
    buffer.resize(len, 0);
    if cfg!(debug_assertions) {
        // Shows in tests what was not overwritten.
        buffer.fill(0xA5);
    }
    buffer
}

/// Keeps a buffer for the next tile.
pub fn give(buffer: Vec<u8>) {
    kept().give(buffer);
}

/// Frees all kept buffers.
pub fn release() {
    kept().0 = Vec::new();
}

#[cfg(test)]
mod tests {
    use super::{Buffers, LIMIT};

    #[test]
    fn keeps_the_last_used_buffers_within_the_limit() {
        let mut kept = Buffers(Vec::new());
        let buffer = |len| Vec::<u8>::with_capacity(len);
        kept.give(buffer(LIMIT + 4));
        assert!(kept.0.is_empty(), "larger than the limit");

        let (half, quarter) = (buffer(LIMIT / 2), buffer(LIMIT / 4));
        let (half_at, quarter_at) = (half.as_ptr(), quarter.as_ptr());
        kept.give(half);
        kept.give(quarter);
        assert!(kept.take(LIMIT / 2 + 4).is_none(), "too small");
        assert!(kept.take(LIMIT / 8 - 4).is_none(), "over twice as large");
        let taken = kept.take(LIMIT / 4).expect("the smallest that fits");
        assert_eq!(taken.as_ptr(), quarter_at);
        kept.give(taken);

        kept.give(buffer(LIMIT / 2));
        assert_eq!(kept.0.len(), 2, "the oldest goes first");
        assert!(kept.0.iter().all(|buffer| buffer.as_ptr() != half_at));
    }
}
