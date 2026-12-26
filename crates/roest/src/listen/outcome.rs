use std::fmt;
use std::num::NonZeroU64;

/// Assigned in order by one listener, starting at one.
/// Equality includes the listener session. Display and get give the local number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DictationId {
    session: usize,
    number: NonZeroU64,
}

impl DictationId {
    #[cfg(feature = "live")]
    pub(crate) fn first() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Global since it only hands out identities, to drivers that know
        // nothing of each other. No state of a dictation belongs here.
        static NEXT_SESSION: AtomicUsize = AtomicUsize::new(0);
        let session = NEXT_SESSION
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("listener count");
        Self {
            session,
            number: NonZeroU64::MIN,
        }
    }

    #[cfg(feature = "live")]
    pub(super) fn next(self) -> Self {
        Self {
            session: self.session,
            number: self.number.checked_add(1).expect("dictation count"),
        }
    }

    pub fn get(self) -> u64 {
        self.number.get()
    }
}

impl fmt::Display for DictationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.number.fmt(f)
    }
}

/// Why the recording ran out of audio. Speech already recorded can still be kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lost {
    Interrupted,
    Overflow,
    EndOfInput,
}

impl fmt::Display for Lost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Interrupted => "the audio was interrupted",
            Self::Overflow => "audio came faster than it was handled",
            Self::EndOfInput => "the input ended",
        })
    }
}

/// The same fault whether the recording is kept or dropped.
const VAD_FAULT: &str = "the VAD keeps failing";

/// Why recording stopped and the text is being finalized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kept {
    Silence,
    Limit,
    /// Without a clear pause the word stays and may appear in the text.
    SubmitWord {
        removed: bool,
    },
    VadFault,
    AudioLost(Lost),
}

impl fmt::Display for Kept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Silence => "silence",
            Self::Limit => "it reached the maximum length",
            Self::SubmitWord { .. } => "submit word",
            Self::VadFault => VAD_FAULT,
            Self::AudioLost(reason) => return reason.fmt(f),
        })
    }
}

/// Why a dictation has no final text, during recording or while waiting for text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dropped {
    CancelWord,
    /// Too little speech in one go, at the timeout or at the maximum length.
    NoSpeech,
    VadFault,
    AudioLost(Lost),
    Cancelled,
    ConsumerLag,
    Shutdown,
    WorkerDied,
    OwnerDied,
}

impl fmt::Display for Dropped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::CancelWord => "cancel word",
            Self::NoSpeech => "no speech",
            Self::VadFault => VAD_FAULT,
            Self::AudioLost(reason) => return reason.fmt(f),
            Self::Cancelled => "cancelled",
            Self::ConsumerLag => "the updates were not read",
            Self::Shutdown => "shutting down",
            Self::OwnerDied => "the dictation thread panicked",
            Self::WorkerDied => "the transcription thread panicked",
        })
    }
}
