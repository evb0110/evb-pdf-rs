// Copyright 2026 the Vello Authors / EVB local counters
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Test- and benchmark-only thread-local rasterizer counters.

use core::cell::Cell;

/// Per-render rasterization work counters collected during fine rasterization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderCounters {
    /// Pixels painted by `PaintFill` and `DepthFill` commands.
    pub pixels_painted: u64,
    /// Pixels composited by `LayerFill` commands.
    pub pixels_composed: u64,
    /// Pixels zeroed by `PushBuf` commands.
    pub pixels_cleared: u64,
    /// Number of `LayerFill` commands executed.
    pub layer_fills: u64,
    /// Number of `PushBuf` commands executed.
    pub push_bufs: u64,
    /// Empty rows (no depth or render commands) unpacked/packed under `TargetInit::SrcOver`.
    pub srcover_empty_rows_unpacked: u64,
    /// Empty rows skipped under `TargetInit::SrcOver`.
    pub srcover_empty_rows_skipped: u64,
}

std::thread_local! {
    static COUNTERS: Cell<RenderCounters> = const {
        Cell::new(RenderCounters {
            pixels_painted: 0,
            pixels_composed: 0,
            pixels_cleared: 0,
            layer_fills: 0,
            push_bufs: 0,
            srcover_empty_rows_unpacked: 0,
            srcover_empty_rows_skipped: 0,
        })
    };
    static LEGACY_LAYER_SPANS: Cell<bool> = const { Cell::new(false) };
}

/// Toggle legacy full-width unclipped layer spans and full-row `SrcOver`
/// unpack/pack for byte-for-byte differential tests. Returns the previous value.
pub fn set_legacy_layer_spans(legacy: bool) -> bool {
    LEGACY_LAYER_SPANS.with(|flag| flag.replace(legacy))
}

#[inline]
pub(crate) fn legacy_layer_spans() -> bool {
    LEGACY_LAYER_SPANS.with(Cell::get)
}

/// Return the counters accumulated on the current thread and reset them to zero.
pub fn take_counters() -> RenderCounters {
    COUNTERS.with(|c| c.replace(RenderCounters::default()))
}

/// Reset the counters accumulated on the current thread to zero.
pub fn reset_counters() {
    let _ = take_counters();
}

#[inline]
pub(crate) fn add_painted(pixels: u64) {
    COUNTERS.with(|c| {
        let mut v = c.get();
        v.pixels_painted = v.pixels_painted.saturating_add(pixels);
        c.set(v);
    });
}

#[inline]
pub(crate) fn add_composed(pixels: u64) {
    COUNTERS.with(|c| {
        let mut v = c.get();
        v.pixels_composed = v.pixels_composed.saturating_add(pixels);
        v.layer_fills = v.layer_fills.saturating_add(1);
        c.set(v);
    });
}

#[inline]
pub(crate) fn add_push_buf(cleared_pixels: u64) {
    COUNTERS.with(|c| {
        let mut v = c.get();
        v.push_bufs = v.push_bufs.saturating_add(1);
        v.pixels_cleared = v.pixels_cleared.saturating_add(cleared_pixels);
        c.set(v);
    });
}

#[inline]
pub(crate) fn add_srcover_empty_unpacked() {
    COUNTERS.with(|c| {
        let mut v = c.get();
        v.srcover_empty_rows_unpacked = v.srcover_empty_rows_unpacked.saturating_add(1);
        c.set(v);
    });
}

#[inline]
pub(crate) fn add_srcover_empty_skipped() {
    COUNTERS.with(|c| {
        let mut v = c.get();
        v.srcover_empty_rows_skipped = v.srcover_empty_rows_skipped.saturating_add(1);
        c.set(v);
    });
}
