use std::fmt;
use std::num::NonZeroU64;

/// Assigned in order by one listener, starting at one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DictationId(NonZeroU64);

impl DictationId {
    #[cfg(feature = "live")]
    pub(super) fn next(previous: Option<Self>) -> Self {
        Self(previous.map_or(NonZeroU64::MIN, |id| {
            id.0.checked_add(1).expect("dictation count")
        }))
    }

    pub fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for DictationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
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
            Self::VadFault => "the VAD keeps failing",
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
            Self::VadFault => "the VAD keeps failing",
            Self::AudioLost(reason) => return reason.fmt(f),
            Self::Cancelled => "cancelled",
            Self::ConsumerLag => "the updates were not read",
            Self::Shutdown => "shutting down",
            Self::OwnerDied => "the dictation thread panicked",
            Self::WorkerDied => "the transcription thread panicked",
        })
    }
}
