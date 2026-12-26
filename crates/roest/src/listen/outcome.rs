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
    /// With `removed`, what was said after the last pause is left out as the
    /// submit word. Otherwise the word stays, and may appear in the text.
    /// [`SubmitWord`] says when, what can be lost, and what a listener's
    /// observer gets to know.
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

/// What became of the submit word that ended a recording.
///
/// Its score says only roughly where a word ends, and not where it began. So
/// the listener proposes all that was said after the last clear pause, of a
/// third of a second, if that began at most two seconds ago. The start of the
/// recording counts as a pause. Then it listens to that part again. The part goes
/// only if the word is heard in it alone, and no longer without its beginning.
/// Otherwise something else may have been said there, and all of it stays.
///
/// This is a judgement and no proof. Something shorter than about a third of
/// a second right before the word can be taken for part of it. If the check
/// is mistaken, about two seconds of dictated speech can go, which may be the
/// whole dictation. A pause before the word avoids that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitWord {
    /// Left out, in samples from the start of the recording. `end` is
    /// exclusive, and is where the recording ended.
    Removed {
        start: usize,
        end: usize,
    },
    Kept(WordKept),
}

/// Why a submit word was not left out. `Display` completes "it stays, since".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordKept {
    /// There was no clear pause in the two seconds before the word was heard.
    NoPause,
    /// After the last clear pause there was no clear speech. The word was
    /// spoken softly, or heard long after it was said.
    NoSpeech,
    /// The word is heard also without the beginning of what followed the
    /// pause, so that may have been dictated.
    HeardWithoutBeginning,
    /// What followed the pause is not recognized as the word by itself, even
    /// with a little of the quiet before it.
    NotHeardAlone,
    /// Too little followed the pause to tell.
    TooShort,
    /// The audio could not be checked, such as for a sample that is not
    /// finite.
    CheckFailed,
}

impl fmt::Display for WordKept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoPause => "there was no clear pause shortly before it",
            Self::NoSpeech => "nothing was clearly spoken after the last pause",
            Self::HeardWithoutBeginning => "something else may have been said since the last pause",
            Self::NotHeardAlone => "what followed the last pause does not sound like it alone",
            Self::TooShort => "too little followed the last pause",
            Self::CheckFailed => "what followed the last pause could not be checked",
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
