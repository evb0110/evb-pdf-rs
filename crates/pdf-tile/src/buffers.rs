//! The pixels of the last tile that was written out, for the next one. A fresh
//! buffer costs a page fault for every few KB.

use std::sync::{Mutex, PoisonError};

static USED: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// A buffer of `len` bytes with any content. The caller overwrites all of it.
pub(crate) fn take(len: usize) -> Vec<u8> {
    let mut buffer = std::mem::take(&mut *USED.lock().unwrap_or_else(PoisonError::into_inner));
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

/// Keeps a buffer for the next tile instead of the one before. An empty one
/// frees it.
pub fn give(buffer: Vec<u8>) {
    *USED.lock().unwrap_or_else(PoisonError::into_inner) = buffer;
}
