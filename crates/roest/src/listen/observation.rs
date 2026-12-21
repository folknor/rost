use crate::listen::Score;

/// What a word is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Starts a recording.
    Wake,
    /// Ends a recording and keeps what was said.
    Submit,
    /// Ends a recording and drops what was said.
    Cancel,
}

impl Role {
    /// `"wake"`, `"submit"` or `"cancel"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wake => "wake",
            Self::Submit => "submit",
            Self::Cancel => "cancel",
        }
    }
}

/// Something seen while listening, for diagnostics. Nothing here changes what
/// is heard. Each comes with the number of input samples fed up to the end of
/// the audio it is about: for a score or a classifier failure, the last sample
/// of the embedding scored.
#[derive(Debug, Clone, Copy)]
pub enum Observation<'a> {
    /// The mel or embedding model failed on audio. The classifiers forget
    /// their windows, and nothing is heard in that audio.
    FrontEndFailed(&'a crate::wake::Error),
    /// A classifier scored a new embedding.
    Score { role: Role, score: Score },
    /// A classifier failed. It forgets its window, and the others go on.
    ClassifierFailed {
        role: Role,
        error: &'a crate::wake::Error,
    },
    /// The wake words took `samples` more samples, the loudest with amplitude
    /// `peak`. Follows every other observation about those samples. Audio in
    /// which no classifier ran has no `Score` before it.
    Fed { samples: usize, peak: f32 },
    /// The wake words forgot all audio, since the next does not follow it.
    Reset,
    /// The wake word started a recording.
    RecordingStarted { dictation_id: u64 },
    /// The VAD scored a frame of the recording.
    Vad { probability: f32 },
    /// The VAD failed on a frame of the recording.
    VadFailed(&'a crate::vad::Error),
    /// The VAD failed too often for the endpoint options. The recording ends
    /// with this frame, for this reason unless a cancel or submit word heard
    /// in the same frame ends it first.
    VadFault,
    /// A piece was cut without a pause, so the cut may go through a word.
    ForcedCut,
    /// The submit word came without a clear pause before it, so it stays in
    /// the audio and may be typed too.
    SubmitWithoutPause,
}
