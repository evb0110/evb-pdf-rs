//! Large images whose exact layout is known before inflating a single byte.
//! The default reader does not opt in. The budget limits both validation of
//! distinct resources and replay of repeated draws in a tile.
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;

use evb_pdf_wasm_support::{NativeError, NativeErrorCode};
use hayro_interpret::hayro_syntax::object::{Dict, Name, ObjectIdentifier, Stream};
use zlib_rs::{Inflate, InflateFlush, Status};

use crate::validate::too_large;
use crate::{MAX_IMAGE_DECODED_BYTES, MAX_IMAGE_PIXELS};

/// Caller limits on decoded image work and retention. The callback
/// checks the current request, including when the parsed slice is reused.
#[derive(Clone, Default)]
pub struct ImageBudget {
    max_bytes: usize,
    pub(crate) cache_bytes: Option<usize>,
    cancelled: Option<Rc<dyn Fn() -> bool>>,
}

impl ImageBudget {
    /// Maximum aggregate sample bytes to validate on open or process in one tile.
    pub fn new(max_bytes: usize, cancelled: impl Fn() -> bool + 'static) -> Self {
        Self {
            max_bytes,
            cache_bytes: None,
            cancelled: Some(Rc::new(cancelled)),
        }
    }

    /// Set the LRU budget for decoded and drawn images in this page slice.
    /// This never changes the limit on eager whole-image pixmaps or decoding.
    #[must_use]
    pub fn with_cache_bytes(mut self, bytes: usize) -> Self {
        self.cache_bytes = Some(bytes);
        self
    }

    pub(crate) fn check(&self) -> Result<(), NativeError> {
        if self.cancelled.as_ref().is_some_and(|cancel| cancel()) {
            return Err(NativeError::new(
                NativeErrorCode::Timeout,
                "Image request cancelled",
            ));
        }
        Ok(())
    }
}

/// Only direct device samples with an unambiguous layout can take this
/// path. A producer-specific annotation marker is never an admission check.
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub width: u32,
    pub height: u32,
    pub channels: usize,
    pub alpha: bool,
}

impl Layout {
    fn plane(dict: &Dict<'_>) -> Option<Self> {
        let width = dict.get::<u32>(b"Width")?;
        let height = dict.get::<u32>(b"Height")?;
        if width.min(height) == 0
            || width.max(height) > u32::from(u16::MAX)
            || dict.get::<Name<'_>>(b"Subtype").as_deref() != Some(b"Image")
            || dict.get::<Name<'_>>(b"Filter").as_deref() != Some(b"FlateDecode")
            || dict.get::<u32>(b"BitsPerComponent") != Some(8)
            || [
                b"ImageMask".as_slice(),
                b"Mask",
                b"SMaskInData",
                b"Matte",
                b"Decode",
                b"DecodeParms",
                b"F",
                b"IM",
                b"I",
                b"CS",
                b"D",
                b"BPC",
                b"DP",
                b"W",
                b"H",
            ]
            .iter()
            .any(|k| dict.contains_key(k))
        {
            return None;
        }
        let channels = match dict.get::<Name<'_>>(b"ColorSpace")?.as_ref() {
            b"DeviceRGB" => 3,
            b"DeviceGray" => 1,
            _ => return None,
        };
        Some(Self {
            width,
            height,
            channels,
            alpha: dict.contains_key(b"SMask"),
        })
    }

    pub fn bytes(self) -> Option<usize> {
        (self.width as usize)
            .checked_mul(self.height as usize)?
            .checked_mul(self.channels + usize::from(self.alpha))
    }
}

pub(crate) struct Bands {
    pub budget: ImageBudget,
    layouts: HashMap<ObjectIdentifier, Layout>,
    remaining: Cell<usize>,
    // Vello holds pixmaps until the tile has been flushed, even on LRU eviction.
    pixmap_bytes: Cell<usize>,
    error: Cell<Option<NativeError>>,
}

impl Bands {
    pub fn new(budget: ImageBudget) -> Self {
        Self {
            remaining: Cell::new(budget.max_bytes),
            pixmap_bytes: Cell::new(0),
            budget,
            layouts: HashMap::new(),
            error: Cell::new(None),
        }
    }

    pub fn reuse(&mut self, budget: &ImageBudget) -> bool {
        // Keep the validation result only for the allowance that admitted it.
        if self.budget.max_bytes != budget.max_bytes
            || self.budget.cache_bytes != budget.cache_bytes
        {
            return false;
        }
        self.budget.clone_from(budget);
        true
    }

    pub fn is_empty(&self) -> bool {
        self.layouts.is_empty()
    }

    pub fn layout(&self, stream: &Stream<'_>) -> Option<Layout> {
        if cfg!(target_family = "wasm") || self.is_empty() {
            return None;
        }
        self.layouts.get(&stream.dict().obj_id()?).copied()
    }

    pub fn begin_tile(&self) {
        self.remaining.set(self.budget.max_bytes);
        self.pixmap_bytes.set(0);
    }

    pub fn reserve_pixmap(&self, bytes: usize) -> Result<(), NativeError> {
        let total = self
            .pixmap_bytes
            .get()
            .checked_add(bytes)
            .filter(|&n| n <= MAX_IMAGE_DECODED_BYTES)
            .ok_or_else(|| too_large("Visible image regions exceed the tile pixmap budget"))?;
        self.pixmap_bytes.set(total);
        Ok(())
    }

    pub fn fail(&self, error: NativeError) {
        self.error.set(Some(self.error.take().unwrap_or(error)));
        self.remaining.set(0);
    }

    pub fn finish_tile(&self) -> Result<(), NativeError> {
        self.error.take().map_or(Ok(()), Err)
    }

    pub fn charge(&self, layout: Layout) -> Result<(), NativeError> {
        self.budget.check()?;
        let bytes = layout
            .bytes()
            .ok_or_else(|| too_large("Image byte count overflowed"))?;
        self.remaining.set(
            self.remaining
                .get()
                .checked_sub(bytes)
                .ok_or_else(|| too_large("Image work exceeds the caller's byte budget"))?,
        );
        Ok(())
    }

    /// Check both streams through their ends. Rendering can then stop at the
    /// last contributing row, even when that is near the top of the image.
    pub fn admit(&mut self, stream: &Stream<'_>) -> Result<bool, NativeError> {
        if cfg!(target_family = "wasm") || self.budget.max_bytes == 0 {
            return Ok(false);
        }
        let dict = stream.dict();
        let Some(layout) = Layout::plane(dict) else {
            return Ok(false);
        };
        let Some(id) = dict.obj_id() else {
            return Ok(false);
        };
        let pixels = u64::from(layout.width) * u64::from(layout.height);
        if pixels <= MAX_IMAGE_PIXELS
            && pixels * layout.channels as u64 <= MAX_IMAGE_DECODED_BYTES as u64
        {
            return Ok(false);
        }
        self.charge(layout)?;
        let mut scratch = vec![0; 64 * 1024];
        let mut validate = |source: &Stream<'_>, bytes: usize| {
            let mut input = Plane::new(source);
            for length in (0..bytes).step_by(scratch.len()) {
                self.budget.check()?;
                let n = scratch.len().min(bytes - length);
                input.read(&mut scratch[..n])?;
            }
            input.finish()
        };
        let pixels = pixels as usize;
        validate(stream, pixels * layout.channels)?;
        if layout.alpha {
            let mask = dict
                .get::<Stream<'_>>(b"SMask")
                .ok_or_else(|| too_large("Missing image opacity plane"))?;
            if !Layout::plane(mask.dict()).is_some_and(|m| {
                m.width == layout.width
                    && m.height == layout.height
                    && m.channels == 1
                    && !m.alpha
                    && mask.dict().get::<bool>(b"Interpolate").unwrap_or(false)
                        == dict.get::<bool>(b"Interpolate").unwrap_or(false)
            }) {
                return Err(too_large(
                    "Image opacity plane does not match its color plane",
                ));
            }
            validate(&mask, pixels)?;
        }
        self.layouts.insert(id, layout);
        Ok(true)
    }
}

/// A fixed-size output window over a single Flate stream.
pub(crate) struct Plane<'a> {
    data: Cow<'a, [u8]>,
    inflater: Inflate,
    done: bool,
}

impl<'a> Plane<'a> {
    pub fn new(stream: &Stream<'a>) -> Self {
        Self {
            data: stream.raw_data(),
            inflater: Inflate::new(true, 15),
            done: false,
        }
    }

    fn fill(&mut self, dst: &mut [u8]) -> Result<usize, NativeError> {
        let start = self.inflater.total_in() as usize;
        let before = self.inflater.total_out();
        let result = self
            .inflater
            .decompress(&self.data[start..], dst, InflateFlush::NoFlush)
            .map_err(|_| too_large("Invalid Flate image data"))?;
        self.done = result == Status::StreamEnd;
        let written = (self.inflater.total_out() - before) as usize;
        if !self.done && written == 0 && self.inflater.total_in() as usize == start {
            return Err(too_large("Incomplete Flate image"));
        }
        Ok(written)
    }

    pub fn read(&mut self, mut dst: &mut [u8]) -> Result<(), NativeError> {
        while !dst.is_empty() {
            if self.done {
                return Err(too_large("Short Flate image row"));
            }
            let n = self.fill(dst)?;
            dst = &mut dst[n..];
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), NativeError> {
        while !self.done {
            if self.fill(&mut [0])? != 0 {
                return Err(too_large("Flate image exceeds its declared rows"));
            }
        }
        if self.inflater.total_in() as usize != self.data.len() {
            return Err(too_large("Trailing data after the Flate image"));
        }
        Ok(())
    }
}
