use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Tells long work that nobody wants its result any more.
///
/// Once the host said so it stays said, because work was left out from then on.
/// The browser build has no threads to be told from, so there the answer is
/// always no and costs nothing.
#[derive(Clone, Default)]
pub struct Stop(Option<Arc<Request>>);

struct Request {
    ended: AtomicBool,
    ask: Box<dyn Fn() -> bool + Send + Sync>,
}

impl Stop {
    /// `ask` is called very often, from every thread that draws.
    pub fn new(ask: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self(Some(Arc::new(Request {
            ended: AtomicBool::new(false),
            ask: Box::new(ask),
        })))
    }

    /// Whether it can ever be wanted.
    #[inline]
    pub fn is_possible(&self) -> bool {
        !cfg!(target_family = "wasm") && self.0.is_some()
    }

    /// Whether to end the work now.
    #[inline]
    pub fn wanted(&self) -> bool {
        if cfg!(target_family = "wasm") {
            return false;
        }
        self.0.as_ref().is_some_and(|request| {
            let ended = request.ended.load(Ordering::Relaxed) || (request.ask)();
            if ended {
                request.ended.store(true, Ordering::Relaxed);
            }
            ended
        })
    }

    /// Whether some work was told to end, so that the result lacks it.
    #[inline]
    pub fn happened(&self) -> bool {
        !cfg!(target_family = "wasm")
            && (self.0.as_ref()).is_some_and(|request| request.ended.load(Ordering::Relaxed))
    }
}
