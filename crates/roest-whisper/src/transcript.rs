use std::time::Duration;

use crate::Frames;

/// Work in a completed transcription, including attempts whose text was discarded. Frames are
/// plain counts here: totals over windows and jobs, which stand for no place or length in a clip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// Ordinary windows, excluding recovery.
    pub windows: usize,
    /// Real 10 ms frames encoded again by a later ordinary window.
    pub overlap_frames: usize,
    /// Fallback searches started, including speculative draws and recovery.
    pub fallbacks: usize,
    /// Independent halves decoded, including discarded pairs.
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
#[derive(Debug)]
pub struct TranscriptionReport {
    pub transcript: Transcript,
    /// One entry per ordinary window, in decode order.
    pub windows: Vec<WindowReport>,
    /// The spectrogram cache could not be locked, so all frames were recomputed.
    pub mel_cache_bypassed: bool,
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Recovery {
    #[default]
    NotAttempted,
    DecodeFailed,
    UncredibleHalf,
    InsufficientNewWords,
    RepeatedPassage,
    MissingOriginalWords,
    Accepted,
}

/// Diagnostics for the ordinary window before any replacement by recovery.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WindowReport {
    /// From the start of the clip.
    pub start: Duration,
    pub dropped_as_silence: bool,
    pub stop: StopReason,
    /// Zero for the initial greedy or beam search.
    pub winning_temperature: f32,
    pub recovery: Recovery,
}

/// What was said in a clip.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transcript {
    pub segments: Vec<Segment>,
    pub work: Work,
    /// Chosen tokens of the first window for [crate::Engine::preview_mel].
    /// Empty for ordinary transcriptions.
    pub preview_tokens: Vec<u32>,
}

impl Transcript {
    /// The text of all segments, without space at either end.
    pub fn text(&self) -> String {
        let all: String = self.segments.iter().map(|s| s.text.as_str()).collect();
        all.trim().to_owned()
    }
}

/// A stretch of text between two timestamps.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// From the start of the clip.
    pub start: Duration,
    pub end: Duration,
    /// As the model wrote it, so usually with a space in front.
    pub text: String,
    /// The probability that the segment's window holds no speech, from the model's output at the
    /// start of the transcript. All segments of a window share it.
    pub no_speech_prob: f32,
    /// The average log-probability per token of the segment's window.
    pub avg_logprob: f32,
}

/// A stretch of text on the clock of its window, in the frames the model's timestamps and the cuts
/// of recovery give. [`Self::on_clip`] makes the [`Segment`] of it that callers see.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowSegment {
    /// From the start of the window.
    pub start: Frames,
    pub end: Frames,
    pub text: String,
    pub no_speech_prob: f32,
    pub avg_logprob: f32,
}

impl WindowSegment {
    /// The segment as heard in a longer window, of which its own began at `offset`.
    #[must_use]
    pub(crate) fn delayed(self, offset: Frames) -> Self {
        Self {
            start: self.start + offset,
            end: self.end + offset,
            ..self
        }
    }

    /// The segment on the clock of the clip, for a window that starts at `window`.
    pub(crate) fn on_clip(self, window: Frames) -> Segment {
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
    fn text_joins_segments_as_the_model_spaced_them() {
        let segment = |text: &str| Segment {
            start: Duration::ZERO,
            end: Duration::ZERO,
            text: text.to_owned(),
            no_speech_prob: 0.0,
            avg_logprob: 0.0,
        };
        let transcript = Transcript {
            segments: vec![segment(" Hei."), segment(" Ha det.")],
            ..Transcript::default()
        };
        assert_eq!(transcript.text(), "Hei. Ha det.");
        assert_eq!(Transcript::default().text(), "");
    }
}
