// Copyright 2026 the EVB Viewer Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Masks placed at a scene-space pixel origin with an explicit outside value.

use alloc::vec::Vec;
use vello_common::geometry::RectU16;
use vello_common::mask::Mask;

/// A mask covering `[origin_x, origin_x + width) x [origin_y, origin_y + height)`
/// in scene pixel coordinates, returning `outside_value` everywhere outside.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacedMask {
    mask: Mask,
    origin_x: u16,
    origin_y: u16,
    outside_value: u8,
}

impl PlacedMask {
    /// Create a placed mask positioned at `(origin_x, origin_y)`.
    pub fn new(mask: Mask, origin_x: u16, origin_y: u16, outside_value: u8) -> Self {
        Self {
            mask,
            origin_x,
            origin_y,
            outside_value,
        }
    }

    /// Create a constant mask with zero backing storage.
    pub fn constant(outside_value: u8) -> Self {
        Self {
            mask: Mask::from_parts(Vec::new(), 0, 0),
            origin_x: 0,
            origin_y: 0,
            outside_value,
        }
    }

    /// Wrap a full-origin [`Mask`] with the specified out-of-bounds value.
    pub fn from_mask(mask: Mask, outside_value: u8) -> Self {
        Self::new(mask, 0, 0, outside_value)
    }

    /// Scene-space pixel origin of the stored mask data.
    #[inline(always)]
    pub fn origin(&self) -> (u16, u16) {
        (self.origin_x, self.origin_y)
    }

    /// Width of the stored mask data in pixels.
    #[inline(always)]
    pub fn width(&self) -> u16 {
        self.mask.width()
    }

    /// Height of the stored mask data in pixels.
    #[inline(always)]
    pub fn height(&self) -> u16 {
        self.mask.height()
    }

    /// Scene-space bounding rectangle covered by the stored mask data.
    #[inline(always)]
    pub fn bounds(&self) -> RectU16 {
        RectU16::new(
            self.origin_x,
            self.origin_y,
            self.origin_x.saturating_add(self.mask.width()),
            self.origin_y.saturating_add(self.mask.height()),
        )
    }

    /// Constant value returned for pixels outside [`Self::bounds`].
    #[inline(always)]
    pub fn outside_value(&self) -> u8 {
        self.outside_value
    }

    /// Underlying [`Mask`] covering `[origin_x, origin_x + width) x [origin_y, origin_y + height)`.
    #[inline(always)]
    pub(crate) fn inner(&self) -> &Mask {
        &self.mask
    }

    /// Sample the mask at scene-space pixel coordinates `(x, y)`.
    #[inline(always)]
    pub fn sample(&self, x: u16, y: u16) -> u8 {
        if let (Some(lx), Some(ly)) = (x.checked_sub(self.origin_x), y.checked_sub(self.origin_y))
            && lx < self.mask.width()
            && ly < self.mask.height()
        {
            self.mask.sample(lx, ly)
        } else {
            self.outside_value
        }
    }
}
