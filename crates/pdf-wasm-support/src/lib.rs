use serde::Serialize;
use std::{any::Any, error::Error};
use thiserror::Error;

pub mod bounded_io;
pub mod pdf_catalog;
pub mod wasm_request_allocation;

/// Bound source work even when only a few rows or resolution levels are kept.
pub const MAX_DIRECT_PIXELS: u64 = 160_000_000;

pub mod jpeg {
    pub fn u16_at(data: &[u8], at: usize) -> Option<usize> {
        let bytes = data.get(at..)?.first_chunk::<2>()?;
        Some(usize::from(u16::from_be_bytes(*bytes)))
    }

    /// The marker and place of each segment, up to the first scan header. Ends early
    /// if there is none. Follows the lengths, so an embedded preview is passed over.
    pub fn jpeg_segments(data: &[u8]) -> impl Iterator<Item = (u8, usize)> + '_ {
        let start = data.windows(2).position(|pair| pair == [0xff, 0xd8]);
        let mut next = start.map(|at| at + 2);
        std::iter::from_fn(move || {
            let mut at = next.take()?;
            loop {
                at += data.get(at..)?.iter().position(|byte| *byte == 0xff)?;
                match *data.get(at + 1)? {
                    0xff => at += 1,
                    0x00 | 0x01 | 0xd0..=0xd8 => at += 2,
                    0xd9 => return None,
                    0xda => return Some((0xda, at)),
                    marker => {
                        next = Some(at + 2 + u16_at(data, at + 2)?);
                        return Some((marker, at));
                    }
                }
            }
        })
    }

    /// ISO 32000-1, Table 13. The last Adobe APP14 before SOS overrides the PDF value.
    pub fn color_transform(data: &[u8], pdf: Option<i64>) -> Option<i64> {
        jpeg_segments(data)
            .filter_map(|(marker, at)| {
                if marker != 0xee {
                    return None;
                }
                let end = at + 2 + u16_at(data, at + 2)?;
                let adobe = data.get(at + 4..end)?.strip_prefix(b"Adobe")?;
                Some(i64::from(*adobe.get(6)?))
            })
            .last()
            .or(pdf)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Error)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "kebab-case")]
pub enum NativeErrorCode {
    #[error("encrypted")]
    Encrypted,
    #[error("needs-password")]
    NeedsPassword,
    #[error("too-large")]
    TooLarge,
    #[error("corrupt-xref")]
    CorruptXref,
    #[error("damaged-image")]
    DamagedImage,
    #[error("unsupported-filter")]
    UnsupportedFilter,
    #[error("no-pages")]
    NoPages,
    #[error("invalid-request")]
    InvalidRequest,
    #[error("io")]
    Io,
    #[error("timeout")]
    Timeout,
    #[error("panic")]
    Panic,
    #[error("native-failure")]
    NativeFailure,
}

#[derive(Debug, Error)]
#[error("{message}")]
pub struct NativeError {
    pub code: NativeErrorCode,
    pub message: String,
}

impl NativeError {
    pub fn new(code: NativeErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeErrorEnvelope {
    pub code: NativeErrorCode,
    pub message: String,
}

impl NativeErrorEnvelope {
    pub fn from_error(error: &(dyn Error + 'static)) -> Self {
        let code = if let Some(native_error) = error.downcast_ref::<NativeError>() {
            native_error.code
        } else if error.downcast_ref::<std::io::Error>().is_some() {
            NativeErrorCode::Io
        } else {
            NativeErrorCode::NativeFailure
        };
        Self {
            code,
            message: error.to_string(),
        }
    }

    pub fn from_panic(payload: Box<dyn Any + Send>) -> Self {
        let message = payload
            .downcast_ref::<&str>()
            .map(|message| (*message).to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "Native tool panicked".to_string());
        Self {
            code: NativeErrorCode::Panic,
            message,
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| {
            r#"{"code":"native-failure","message":"Failed to serialize native error"}"#.to_string()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_typed_domain_codes_in_serialized_envelopes() {
        for code in [
            NativeErrorCode::Encrypted,
            NativeErrorCode::NeedsPassword,
            NativeErrorCode::TooLarge,
            NativeErrorCode::CorruptXref,
            NativeErrorCode::UnsupportedFilter,
            NativeErrorCode::NoPages,
            NativeErrorCode::InvalidRequest,
        ] {
            let error = NativeError::new(code, "localized detail");
            let envelope = NativeErrorEnvelope::from_error(&error);
            assert_eq!(envelope.code, code);
            assert!(envelope.to_json().contains("localized detail"));
        }
    }
}
