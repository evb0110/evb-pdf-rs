#[cfg(not(target_family = "wasm"))]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// Tells long work that nobody wants its result any more.
///
/// Once the host said so it stays said, because work was left out from then on.
/// The browser build has no threads to be told from, so there the answer is
/// always no and costs nothing.
#[derive(Clone, Default)]
pub struct Stop(#[cfg(not(target_family = "wasm"))] Option<Arc<Request>>);

#[cfg(not(target_family = "wasm"))]
struct Request {
    ended: AtomicBool,
    ask: Box<dyn Fn() -> bool + Send + Sync>,
}

impl Stop {
    /// `ask` is called very often, from every thread that draws.
    pub fn new(_ask: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        #[cfg(target_family = "wasm")]
        {
            Self()
        }
        #[cfg(not(target_family = "wasm"))]
        {
            Self(Some(Arc::new(Request {
                ended: AtomicBool::new(false),
                ask: Box::new(_ask),
            })))
        }
    }

    /// Whether it can ever be wanted.
    #[inline]
    pub fn is_possible(&self) -> bool {
        #[cfg(target_family = "wasm")]
        {
            false
        }
        #[cfg(not(target_family = "wasm"))]
        {
            self.0.is_some()
        }
    }

    /// Whether to end the work now.
    #[inline]
    pub fn wanted(&self) -> bool {
        #[cfg(target_family = "wasm")]
        {
            false
        }
        #[cfg(not(target_family = "wasm"))]
        {
            self.0.as_ref().is_some_and(|request| {
                let ended = request.ended.load(Ordering::Relaxed) || (request.ask)();
                if ended {
                    request.ended.store(true, Ordering::Relaxed);
                }
                ended
            })
        }
    }

    /// Whether some work was told to end, so that the result lacks it.
    #[inline]
    pub fn happened(&self) -> bool {
        #[cfg(target_family = "wasm")]
        {
            false
        }
        #[cfg(not(target_family = "wasm"))]
        {
            self.0
                .as_ref()
                .is_some_and(|request| request.ended.load(Ordering::Relaxed))
        }
    }
}
