//! What a transcription gives: the text in segments, and what was decided and done to get it.

use std::time::Duration;

use crate::Frames;
use crate::transcript::join;

/// Work in a completed transcription, including attempts whose text was discarded. Frames are
/// plain counts here: totals over windows and jobs, which stand for no place or length in a clip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// Ordinary windows decoded, excluding recovery and those taken from an earlier attempt.
    pub windows: usize,
    /// Real 10 ms frames encoded by one of these windows although an earlier window of the same
    /// transcription covered them, also one taken from an earlier attempt.
    pub overlap_frames: usize,
    /// Fallback searches started, including speculative draws and recovery. Those of a recovery
    /// pair that failed are not known.
    pub fallbacks: usize,
    /// Both halves of each recovery pair judged without error. Both prompts run even when
    /// one winner rules out the pair before the other search finishes.
    /// A failed pair contributes zero, even if one half finished before the other failed.
    pub recovery_halves: usize,
    /// Recovery pairs abandoned after a decode error.
    pub recovery_failures: usize,
    /// Log-mel frames taken from an earlier job, before scaling.
    pub reused_frames: usize,
    /// Log-mel frames transformed for this job, including the right edge.
    pub computed_frames: usize,
}

impl std::ops::AddAssign for Work {
    fn add_assign(&mut self, other: Self) {
        self.windows += other.windows;
        self.overlap_frames += other.overlap_frames;
        self.fallbacks += other.fallbacks;
        self.recovery_halves += other.recovery_halves;
        self.recovery_failures += other.recovery_failures;
        self.reused_frames += other.reused_frames;
        self.computed_frames += other.computed_frames;
    }
}

/// A transcription and the decisions made while producing it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TranscriptionReport {
    pub transcript: Transcript,
    /// One entry per ordinary window, in decode order.
    pub windows: Vec<WindowReport>,
    pub mel: MelWork,
}

impl TranscriptionReport {
    /// What the whole transcription took, added up from its stages.
    pub fn work(&self) -> Work {
        let decoded = || self.windows.iter().filter(|window| !window.reused);
        let mut work = Work {
            windows: decoded().count(),
            reused_frames: self.mel.reused_frames,
            computed_frames: self.mel.computed_frames,
            ..Work::default()
        };
        for window in decoded() {
            work.overlap_frames += window.overlap_frames;
            work.fallbacks += window.fallbacks;
            match window.recovery {
                Recovery::NotAttempted => {}
                Recovery::EncodingFailed { .. }
                | Recovery::ProjectionFailed { .. }
                | Recovery::NoSpeechFailed { .. }
                | Recovery::RankingFailed { .. }
                | Recovery::SamplingFailed { .. }
                | Recovery::Unexpected { .. } => work.recovery_failures += 1,
                Recovery::UncredibleHalf
                | Recovery::InsufficientNewWords
                | Recovery::RepeatedPassage
                | Recovery::MissingOriginalWords
                | Recovery::Accepted => work.recovery_halves += 2,
            }
        }
        work
    }
}

/// What the spectrogram of a clip took, in log-mel frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MelWork {
    /// Transformed for this clip, including the right edge.
    pub computed_frames: usize,
    /// Taken from an earlier transcription of a growing clip, before scaling.
    pub reused_frames: usize,
}

/// How the chosen search for an ordinary window ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StopReason {
    #[default]
    EndToken,
    TokenLimit,
    ContextLimit,
    ClipEnd,
    Repetition,
}

/// What happened when the engine considered splitting a window to recover speech.
///
/// On failure the original survives. A false `right_half` means the left half failed.
/// Score rows are local to a step within that half. No fallback totals are available
/// for a failed pair.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Recovery {
    #[default]
    NotAttempted,
    EncodingFailed {
        right_half: bool,
    },
    ProjectionFailed {
        right_half: bool,
    },
    /// Prefill row one, before any search.
    NoSpeechFailed {
        right_half: bool,
        window_start: Frames,
    },
    /// Greedy or beam search at temperature zero.
    RankingFailed {
        right_half: bool,
        window_start: Frames,
        step: usize,
        row: usize,
    },
    /// The one-based ladder attempt stays fixed as rows are renumbered.
    SamplingFailed {
        right_half: bool,
        window_start: Frames,
        step: usize,
        row: usize,
        attempt: usize,
        temperature: f32,
    },
    /// An error that no half should give, by its kind.
    Unexpected {
        cause: &'static str,
    },
    /// One winner ruled out the pair. The other search may have stopped early.
    UncredibleHalf,
    InsufficientNewWords,
    RepeatedPassage,
    MissingOriginalWords,
    Accepted,
}

/// Diagnostics for one ordinary window. How the search ended is told of the window's own text,
/// before any replacement by recovery.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WindowReport {
    /// From the start of the clip.
    pub start: Duration,
    /// Real 10 ms frames in this window that an earlier one had encoded already.
    pub overlap_frames: usize,
    /// Not decoded, but taken from the [`Attempt`](crate::Attempt) before this one, where it was the
    /// same window. The rest of this report is from there, except for the overlap.
    pub reused: bool,
    pub dropped_as_silence: bool,
    pub stop: StopReason,
    /// Zero for the initial greedy or beam search.
    pub winning_temperature: f32,
    /// Fallback searches started, including both halves unless the recovery pair failed.
    pub fallbacks: usize,
    pub recovery: Recovery,
}

/// What was said in a clip.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transcript {
    pub segments: Vec<Segment>,
}

impl Transcript {
    /// The text of all segments, without space at either end.
    pub fn text(&self) -> String {
        join(self.segments.iter().map(|s| s.text.as_str()))
    }
}

/// A stretch of text between two timestamps. Its start and end can coincide,
/// for example when an opening timestamp is clamped to the clip end.
#[derive(Clone, PartialEq)]
pub struct Segment {
    /// From the start of the clip.
    pub start: Duration,
    pub end: Duration,
    /// As the model wrote it, so usually with a space in front.
    pub text: String,
    /// Probability that the audio decoded in this pass contains no speech, scored at the
    /// start of the transcript.
    /// Recovery halves have separate scores. The window report omits the split point.
    pub no_speech_prob: f32,
    /// The average log-probability per token of the pass that produced this segment.
    pub avg_logprob: f32,
}

/// The length of the text, never what was said.
impl std::fmt::Debug for Segment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Segment")
            .field("start", &self.start)
            .field("end", &self.end)
            .field("text_bytes", &self.text.len())
            .field("no_speech_prob", &self.no_speech_prob)
            .field("avg_logprob", &self.avg_logprob)
            .finish()
    }
}

/// A stretch of text on the clock of its window, in the frames the model's timestamps and the cuts
/// of recovery give. [`Self::on_clip`] makes the [`Segment`] of it that callers see.
#[derive(Clone, PartialEq)]
pub(crate) struct WindowSegment {
    /// From the start of the window.
    pub start: Frames,
    pub end: Frames,
    pub text: String,
    pub no_speech_prob: f32,
    pub avg_logprob: f32,
}

/// The length of the text, never what was said.
impl std::fmt::Debug for WindowSegment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowSegment")
            .field("start", &self.start)
            .field("end", &self.end)
            .field("text_bytes", &self.text.len())
            .field("no_speech_prob", &self.no_speech_prob)
            .field("avg_logprob", &self.avg_logprob)
            .finish()
    }
}

impl WindowSegment {
    /// The segment as heard in a longer window, of which its own began at `offset`.
    #[must_use]
    pub fn delayed(self, offset: Frames) -> Self {
        Self {
            start: self.start + offset,
            end: self.end + offset,
            ..self
        }
    }

    /// The segment on the clock of the clip, for a window that starts at `window`.
    pub fn on_clip(self, window: Frames) -> Segment {
        Segment {
            start: (window + self.start).duration(),
            end: (window + self.end).duration(),
            text: self.text,
            no_speech_prob: self.no_speech_prob,
            avg_logprob: self.avg_logprob,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_is_that_of_all_segments() {
        let segment = |text: &str| Segment {
            start: Duration::ZERO,
            end: Duration::ZERO,
            text: text.to_owned(),
            no_speech_prob: 0.0,
            avg_logprob: 0.0,
        };
        let transcript = Transcript {
            segments: vec![segment(" Hei."), segment(" Ha det.")],
        };
        assert_eq!(transcript.text(), "Hei. Ha det.");
        assert_eq!(Transcript::default().text(), "");
    }

    #[test]
    fn work_adds_up_the_windows_and_the_spectrogram() {
        let window = |overlap_frames, fallbacks, recovery| WindowReport {
            overlap_frames,
            fallbacks,
            recovery,
            ..WindowReport::default()
        };
        let report = TranscriptionReport {
            transcript: Transcript::default(),
            windows: vec![
                window(0, 5, Recovery::NotAttempted),
                window(40, 2, Recovery::Accepted),
                window(3, 0, Recovery::UncredibleHalf),
                window(0, 1, Recovery::EncodingFailed { right_half: true }),
            ],
            mel: MelWork {
                computed_frames: 7,
                reused_frames: 9,
            },
        };
        let expected = Work {
            windows: 4,
            overlap_frames: 43,
            fallbacks: 8,
            recovery_halves: 4,
            recovery_failures: 1,
            reused_frames: 9,
            computed_frames: 7,
        };
        assert_eq!(report.work(), expected);
    }

    #[test]
    fn debug_hides_prompt_and_transcript() {
        let marker = "private-speech-marker";
        let prompt = crate::Prompt::new(marker);
        let transcript = Transcript {
            segments: vec![Segment {
                start: Duration::ZERO,
                end: Duration::from_secs(1),
                text: marker.into(),
                no_speech_prob: 0.0,
                avg_logprob: 0.0,
            }],
        };
        let printed = format!("{prompt:?}{transcript:#?}");
        assert!(!printed.contains(marker));
        assert!(printed.contains("end: 1s"), "{printed}");
    }
}
