use std::time::Duration;

use crate::{Frames, MAX_LETTERS_PER_SECOND, SAMPLE_RATE};

/// Work in a completed transcription, including attempts whose text was discarded. Frames are
/// plain counts here: totals over windows and jobs, which stand for no place or length in a clip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// Ordinary windows, excluding recovery.
    pub windows: usize,
    /// Real 10 ms frames encoded again by a later ordinary window.
    pub overlap_frames: usize,
    /// Fallback searches started, including speculative draws and recovery. Those of a recovery
    /// pair that failed are not known.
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
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptionReport {
    pub transcript: Transcript,
    /// One entry per ordinary window, in decode order.
    pub windows: Vec<WindowReport>,
    pub mel: MelWork,
}

impl TranscriptionReport {
    /// What the whole transcription took, added up from its stages.
    pub fn work(&self) -> Work {
        let mut work = Work {
            windows: self.windows.len(),
            reused_frames: self.mel.reused_frames,
            computed_frames: self.mel.computed_frames,
            ..Work::default()
        };
        for window in &self.windows {
            work.overlap_frames += window.overlap_frames;
            work.fallbacks += window.fallbacks;
            match window.recovery {
                Recovery::NotAttempted => {}
                Recovery::DecodeFailed => work.recovery_failures += 1,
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
    /// Another transcription was using the cache of the growing clip, so nothing was reused.
    pub cache_bypassed: bool,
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

/// Diagnostics for one ordinary window. How the search ended is told of the window's own text,
/// before any replacement by recovery.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WindowReport {
    /// From the start of the clip.
    pub start: Duration,
    /// Real 10 ms frames in this window that an earlier one had encoded already.
    pub overlap_frames: usize,
    pub dropped_as_silence: bool,
    pub stop: StopReason,
    /// Zero for the initial greedy or beam search.
    pub winning_temperature: f32,
    /// Fallback searches started, also in the two halves of a recovery that did not fail.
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

/// The text of segments in a row, without space at either end. Nothing is added or removed between
/// them: the model writes the space in front of a word itself, also at the start of a window, and a
/// segment without one goes on from the text before it.
pub fn join(segments: impl IntoIterator<Item = impl AsRef<str>>) -> String {
    let mut all = String::new();
    for segment in segments {
        all.push_str(segment.as_ref());
    }
    all.trim().to_owned()
}

/// The letters and digits in a text, which is how its length is measured against that of audio.
pub fn letters(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

/// Whether a text is short enough to have been said in this many samples of audio. Repetition loops
/// often are not. A text without letters always fits.
pub fn fits_speech_rate(text: &str, samples: usize) -> bool {
    letters(text) * SAMPLE_RATE <= MAX_LETTERS_PER_SECOND * samples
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
        };
        assert_eq!(transcript.text(), "Hei. Ha det.");
        assert_eq!(Transcript::default().text(), "");
        assert_eq!(
            join([" På arbeids", "plassen", ".  Ja. "]),
            "På arbeidsplassen.  Ja."
        );
    }

    #[test]
    fn text_that_cannot_be_said_in_the_time_does_not_fit() {
        assert_eq!(letters(" På 2 språk!"), 8);
        let looped = "Ble godtatt.ble godtatt.ble godtatt.ble godtatt.";
        assert!(!fits_speech_rate(looped, SAMPLE_RATE));
        assert!(fits_speech_rate("Ble godtatt.", SAMPLE_RATE));
        // Really said twice in 3 s.
        assert!(fits_speech_rate(
            "Hei, Jarvis. Hei, Jarvis.",
            3 * SAMPLE_RATE
        ));
        let most = "a".repeat(MAX_LETTERS_PER_SECOND);
        assert!(fits_speech_rate(&most, SAMPLE_RATE));
        assert!(!fits_speech_rate(&most, SAMPLE_RATE - 1));
        assert!(fits_speech_rate("", 0));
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
                window(0, 1, Recovery::DecodeFailed),
            ],
            mel: MelWork {
                computed_frames: 7,
                reused_frames: 9,
                cache_bypassed: false,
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
}
