//! The pixels of the last tile that was written out, for the next one. A fresh
//! buffer costs a page fault for every few KB.
//!
//! None is kept while a page draws its first tile, because decoding its
//! pictures needs the most memory. A host may write out the tile of the page
//! before at that time, so it is refused.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// `None` refuses buffers.
static USED: Mutex<Option<Vec<u8>>> = Mutex::new(None);

fn used() -> MutexGuard<'static, Option<Vec<u8>>> {
    USED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A buffer of `len` bytes with any content. The caller overwrites all of it.
pub(crate) fn take(len: usize) -> Vec<u8> {
    let mut buffer = used().as_mut().map(std::mem::take).unwrap_or_default();
    if buffer.capacity() < len {
        drop(buffer);
        buffer = vec![0; len];
    }
    buffer.resize(len, 0);
    if cfg!(debug_assertions) {
        // Shows in tests what was not overwritten.
        buffer.fill(0xA5);
    }
    buffer
}

/// Keeps a buffer for the next tile instead of the one before.
pub fn give(buffer: Vec<u8>) {
    if let Some(used) = used().as_mut() {
        *used = buffer;
    }
}

/// Frees the buffer and refuses others until a tile is drawn.
pub fn release() {
    *used() = None;
}

/// A tile is drawn, so its buffer may come back.
pub(crate) fn accept() {
    used().get_or_insert_default();
}
