use std::time::Duration;

/// Work in a completed transcription, including attempts whose text was discarded.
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
