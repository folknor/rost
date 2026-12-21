use crate::vad::attempt::Attempt;
use crate::vad::{Threshold, frames};

/// The recording ends after this many failed frames without intervening speech.
const FAULT_LIMIT: usize = frames(2000);

/// Why a recording ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// Silence after speech.
    Silence,
    /// Nobody spoke before the timeout.
    NoSpeech,
    /// The detector failed on too many frames to tell speech from silence.
    Fault,
    /// The recording reached its maximum length.
    Limit,
}

/// When a recording is over.
///
/// Times are counted in whole frames, rounded down, but at least one.
/// Each duration is converted independently so a short recording cap remains valid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndpointOptions {
    pub threshold: Threshold,
    /// A recording with speech in it ends after this long without any.
    pub silence_ms: u32,
    /// Less speech than this in one attempt does not count as speech.
    pub min_speech_ms: u32,
    /// The recording ends when no speech has begun after this long.
    pub no_speech_timeout_ms: u32,
    /// The recording ends here whatever is in it.
    /// This cap can end a recording before the no-speech timeout.
    pub max_ms: u32,
}

/// Decides from speech probabilities when a recording is over, while it is being made.
///
/// It always ends: at the latest when it reaches its maximum length, however
/// the probabilities behave. All times are counted in frames of audio.
///
/// Everything below the threshold counts as silence, also what is not clearly
/// quiet. Otherwise some background noise could keep a recording open.
#[derive(Debug, Clone)]
pub struct Endpointer {
    threshold: Threshold,
    silence_limit: usize,
    min_speech: usize,
    onset_limit: usize,
    max_frames: usize,
    frames: usize,
    /// Only matters until the speech in it qualifies.
    attempt: Attempt,
    /// Frames since the last speech frame, by what is known about them.
    quiet: usize,
    unknown: usize,
    qualified: bool,
}

impl Endpointer {
    pub fn new(options: &EndpointOptions) -> Self {
        Self {
            threshold: options.threshold,
            silence_limit: frames(options.silence_ms),
            min_speech: frames(options.min_speech_ms),
            onset_limit: frames(options.no_speech_timeout_ms),
            max_frames: frames(options.max_ms),
            frames: 0,
            attempt: Attempt::default(),
            quiet: 0,
            unknown: 0,
            qualified: false,
        }
    }

    /// Whether there has been enough speech to count as speech.
    pub fn qualified(&self) -> bool {
        self.qualified
    }

    /// Add the speech probability of the next frame, `None` if the detector
    /// failed. Once this has returned an end, the recording is over, and what
    /// it returns for later frames means nothing.
    ///
    /// A failed frame is neither speech nor silence. Both kinds of count are
    /// reset by speech only, so a mix of silence and failures ends too.
    pub fn push(&mut self, probability: Option<f32>) -> Option<End> {
        // Callers own the recording lifecycle and may drop it before an end.
        // Before the frame is counted, so that an attempt already under way at
        // the timeout may finish, but no new one can start.
        if !self.qualified && self.attempt.speech() == 0 && self.frames >= self.onset_limit {
            return Some(End::NoSpeech);
        }
        self.frames += 1;

        let is_speech = probability.is_some_and(|p| self.threshold.is_speech(p));
        self.attempt.push(is_speech);
        if is_speech {
            self.quiet = 0;
            self.unknown = 0;
            self.qualified |= self.attempt.speech() >= self.min_speech;
        } else if probability.is_some() {
            self.quiet += 1;
        } else {
            self.unknown += 1;
        }

        if self.unknown >= FAULT_LIMIT {
            Some(End::Fault)
        } else if self.qualified && self.quiet >= self.silence_limit {
            Some(End::Silence)
        } else if self.frames >= self.max_frames {
            Some(End::Limit)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEECH: Option<f32> = Some(0.9);
    const QUIET: Option<f32> = Some(0.1);
    const FAILED: Option<f32> = None;

    /// 62 frames of silence end it, 7 of speech qualify, 156 without are too many.
    fn endpointer() -> Endpointer {
        Endpointer::new(&EndpointOptions {
            threshold: Threshold::default(),
            silence_ms: 2000,
            min_speech_ms: 250,
            no_speech_timeout_ms: 5000,
            max_ms: 300_000,
        })
    }

    /// How it ended, and on which frame, counted from 1.
    fn run(frames: impl IntoIterator<Item = Option<f32>>) -> Option<(End, usize)> {
        let mut endpointer = endpointer();
        frames
            .into_iter()
            .enumerate()
            .find_map(|(i, p)| endpointer.push(p).map(|end| (end, i + 1)))
    }

    fn frames(parts: &[(Option<f32>, usize)]) -> Vec<Option<f32>> {
        parts
            .iter()
            .flat_map(|&(p, n)| std::iter::repeat_n(p, n))
            .collect()
    }

    #[test]
    fn silence_after_speech_ends_it() {
        let audio = frames(&[
            (QUIET, 30),
            (SPEECH, 7),
            (QUIET, 61),
            (SPEECH, 1),
            (QUIET, 99),
        ]);
        assert_eq!(run(audio), Some((End::Silence, 30 + 7 + 61 + 1 + 62)));
    }

    #[test]
    fn it_gives_up_when_nobody_speaks() {
        assert_eq!(run(frames(&[(QUIET, 999)])), Some((End::NoSpeech, 157)));
        // The tail of the wake word is too short to count as speech.
        let tail = frames(&[(SPEECH, 6), (QUIET, 999)]);
        assert_eq!(run(tail), Some((End::NoSpeech, 157)));
        // Clicks do not add up, and do not postpone the end.
        let clicks = frames(&[(SPEECH, 1), (QUIET, 40)]).repeat(99);
        assert_eq!(run(clicks).map(|(end, _)| end), Some(End::NoSpeech));
    }

    #[test]
    fn only_speech_under_way_outlasts_the_timeout() {
        let under_way = frames(&[(QUIET, 155), (SPEECH, 7), (QUIET, 99)]);
        assert_eq!(run(under_way), Some((End::Silence, 155 + 7 + 62)));
        let too_late = frames(&[(QUIET, 156), (SPEECH, 99)]);
        assert_eq!(run(too_late), Some((End::NoSpeech, 157)));
        let lapsed = frames(&[(QUIET, 155), (SPEECH, 3), (QUIET, 11), (SPEECH, 99)]);
        assert_eq!(run(lapsed), Some((End::NoSpeech, 155 + 3 + 11 + 1)));
    }

    #[test]
    fn failed_frames_are_no_evidence_but_cannot_keep_it_open() {
        // One failure does not end it early or start the silence over.
        let one = frames(&[(SPEECH, 7), (QUIET, 61), (FAILED, 1), (QUIET, 99)]);
        assert_eq!(run(one), Some((End::Silence, 7 + 61 + 1 + 1)));
        let all = frames(&[(SPEECH, 7), (FAILED, 99)]);
        let mut long_silence = endpointer();
        long_silence.silence_limit = crate::vad::frames(10_000);
        assert_eq!(
            all.into_iter().find_map(|p| long_silence.push(p)),
            Some(End::Fault)
        );
        assert_eq!(long_silence.frames, 7 + 62);
        assert_eq!(run(frames(&[(FAILED, 99)])), Some((End::Fault, 62)));
        let every_other = frames(&[(SPEECH, 7)])
            .into_iter()
            .chain([QUIET, FAILED].repeat(99));
        assert_eq!(run(every_other), Some((End::Silence, 7 + 123)));
    }

    #[test]
    fn endless_noise_reaches_the_limit() {
        assert_eq!(run(frames(&[(SPEECH, 9999)])), Some((End::Limit, 9375)));
    }
}
