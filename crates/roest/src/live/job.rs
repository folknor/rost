use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use roest_whisper::{Error, GrowingClip};

use crate::listen::DictationId;
use crate::transcribe::Cleaned;

/// Why a piece of audio is transcribed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Text to show while someone speaks.
    Preview,
    /// A final begun before the end of its piece was certain. It is thrown away
    /// if the piece ends elsewhere, and asked for again if it failed.
    Speculative,
    /// The final of a piece whose end is known.
    Final,
}

impl Phase {
    pub fn name(self) -> &'static str {
        match self {
            Self::Preview => "preview",
            Self::Speculative => "speculative",
            Self::Final => "final",
        }
    }
}

/// What a job is for, as known when it was given to the worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobInfo {
    pub dictation: DictationId,
    /// Counts from zero, like the pieces of the final text. For a preview it is
    /// the piece that is still growing.
    pub piece: usize,
    pub phase: Phase,
}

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
    pub serial: usize,
    pub about: JobInfo,
    pub range: Range<usize>,
    pub clip: Arc<GrowingClip>,
    cancelled: Arc<AtomicBool>,
}

impl Request {
    pub fn new(about: JobInfo, range: Range<usize>, clip: Arc<GrowingClip>) -> (Pending, Self) {
        let cancelled = Arc::new(AtomicBool::new(false));
        let pending = Pending(Some(Arc::clone(&cancelled)));
        (
            pending,
            Self {
                serial: {
                    static NEXT: std::sync::atomic::AtomicUsize =
                        std::sync::atomic::AtomicUsize::new(1);
                    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                        .expect("request count")
                },
                about,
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
    Preview(Request),
}

/// The cause is shared by the text it is missing from and the diagnostics.
pub(super) type Answer = Result<Cleaned, Arc<Error>>;

/// Even a failure goes back to the kind of search that produced it.
pub(super) enum Reply {
    Final(Request, Answer),
    Preview(Request, Answer),
}

#[cfg(test)]
impl Job {
    pub fn request(&self) -> &Request {
        match self {
            Self::Final(request) | Self::Preview(request) => request,
        }
    }

    pub fn range(&self) -> Range<usize> {
        self.request().range.clone()
    }

    pub fn samples(&self) -> &[f32] {
        &self.request().clip.samples()[..self.range().len()]
    }

    pub fn is_preview(&self) -> bool {
        matches!(self, Self::Preview(_))
    }

    pub fn cancelled(&self) -> bool {
        self.request().cancelled()
    }

    pub fn answer(&self, text: String) -> Reply {
        let result = Ok(Cleaned {
            text,
            ..Cleaned::default()
        });
        match self {
            Self::Final(request) => Reply::Final(request.clone(), result),
            Self::Preview(request) => Reply::Preview(request.clone(), result),
        }
    }

    pub fn failed(&self) -> Reply {
        let error = Arc::new(Error::Scores {
            window_start: roest_whisper::Frames::ZERO,
            step: 0,
            row: 0,
        });
        match self {
            Self::Final(request) => Reply::Final(request.clone(), Err(error)),
            Self::Preview(request) => Reply::Preview(request.clone(), Err(error)),
        }
    }
}
