use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use roest_whisper::Result;
use roest_whisper::mel::Spectrogram;
use roest_whisper::transcript::Work;

/// The owner keeps this until the answer arrives or the request is revoked.
/// Identity is the allocation, even for two requests for identical audio.
/// Only the worker's early exit depends on seeing the flag.
pub(super) struct Pending(Option<Arc<AtomicBool>>);

impl Pending {
    pub fn matches(&self, request: &Request) -> bool {
        self.0
            .as_ref()
            .is_some_and(|id| Arc::ptr_eq(id, &request.cancelled))
    }

    /// Disarm revocation when accepting an answer, including an error.
    pub fn complete(&mut self) {
        self.0.take();
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(flag) = &self.0 {
            flag.store(true, Ordering::Relaxed);
        }
    }
}

#[cfg_attr(test, derive(Clone))]
pub(super) struct Request {
    pub range: Range<usize>,
    pub clip: Arc<Spectrogram>,
    cancelled: Arc<AtomicBool>,
}

impl Request {
    pub fn new(range: Range<usize>, clip: Arc<Spectrogram>) -> (Pending, Self) {
        let cancelled = Arc::new(AtomicBool::new(false));
        let pending = Pending(Some(Arc::clone(&cancelled)));
        (
            pending,
            Self {
                range,
                clip,
                cancelled,
            },
        )
    }

    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

pub(super) enum Job {
    Final(Request),
    Preview { request: Request, draft: Vec<u32> },
}

/// The display text and the tokens to verify on the next preview.
pub(super) struct Guess {
    pub text: String,
    pub tokens: Vec<u32>,
}

/// Even a failure goes back to the kind of search that produced it.
pub(super) enum Reply {
    Final(Request, Result<(String, Work)>),
    Preview(Request, Result<(Guess, Work)>),
}

#[cfg(test)]
impl Job {
    fn request(&self) -> &Request {
        match self {
            Self::Final(request) | Self::Preview { request, .. } => request,
        }
    }

    pub fn range(&self) -> Range<usize> {
        self.request().range.clone()
    }

    pub fn samples(&self) -> &[f32] {
        &self.request().clip.samples()[..self.range().len()]
    }

    pub fn is_preview(&self) -> bool {
        matches!(self, Self::Preview { .. })
    }

    pub fn cancelled(&self) -> bool {
        self.request().cancelled()
    }

    pub fn answer(&self, text: String, tokens: Vec<u32>) -> Reply {
        match self {
            Self::Final(request) => Reply::Final(request.clone(), Ok((text, Work::default()))),
            Self::Preview { request, .. } => Reply::Preview(
                request.clone(),
                Ok((Guess { text, tokens }, Work::default())),
            ),
        }
    }

    pub fn failed(&self) -> Reply {
        let error = roest_whisper::Error::Scores {
            window_start: roest_whisper::Frames::ZERO,
            step: 0,
            row: 0,
        };
        match self {
            Self::Final(request) => Reply::Final(request.clone(), Err(error)),
            Self::Preview { request, .. } => Reply::Preview(request.clone(), Err(error)),
        }
    }
}
