use super::attempt::Attempt;
use crate::vad::{Score, Threshold, Verdict, frames};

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
    onset_limit: usize,
    max_frames: usize,
    frames: usize,
    /// Only matters until the speech in it qualifies.
    attempt: Attempt,
    /// Frames since the last speech frame, by what is known about them.
    silence: usize,
    unknown: usize,
    qualified: bool,
    end: Option<End>,
}

impl Endpointer {
    pub fn new(options: &EndpointOptions) -> Self {
        Self {
            threshold: options.threshold,
            silence_limit: frames(options.silence_ms),
            onset_limit: frames(options.no_speech_timeout_ms),
            max_frames: frames(options.max_ms),
            frames: 0,
            attempt: Attempt::new(frames(options.min_speech_ms)),
            silence: 0,
            unknown: 0,
            qualified: false,
            end: None,
        }
    }

    /// Whether there has been enough speech to count as speech.
    pub fn qualified(&self) -> bool {
        self.qualified
    }

    /// Add the next frame. After the first end, return that same end
    /// without counting further frames or changing qualification.
    ///
    /// A failed frame is neither speech nor silence. Both kinds of count are
    /// reset by speech only, so a mix of silence and failures ends too.
    pub fn push(&mut self, score: Score) -> Option<End> {
        if self.end.is_none() {
            self.end = self.advance(score);
        }
        self.end
    }

    fn advance(&mut self, score: Score) -> Option<End> {
        // Before the frame is counted, so that an attempt already under way at
        // the timeout may finish, but no new one can start.
        if !self.qualified && self.attempt.speech() == 0 && self.frames >= self.onset_limit {
            return Some(End::NoSpeech);
        }
        self.frames += 1;

        let verdict = self.threshold.verdict(score);
        self.attempt.push(verdict == Verdict::Speech);
        match verdict {
            Verdict::Speech => {
                self.silence = 0;
                self.unknown = 0;
                self.qualified |= self.attempt.qualifies();
            }
            Verdict::Unsure | Verdict::Quiet => self.silence += 1,
            Verdict::Unknown => self.unknown += 1,
        }

        if self.unknown >= FAULT_LIMIT {
            Some(End::Fault)
        } else if self.qualified && self.silence >= self.silence_limit {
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

    const SPEECH: Score = Score::heard(0.9);
    const QUIET: Score = Score::heard(0.1);
    const FAILED: Score = Score::Failed;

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
    fn run(frames: impl IntoIterator<Item = Score>) -> Option<(End, usize)> {
        let mut endpointer = endpointer();
        frames
            .into_iter()
            .enumerate()
            .find_map(|(i, p)| endpointer.push(p).map(|end| (end, i + 1)))
    }

    fn frames(parts: &[(Score, usize)]) -> Vec<Score> {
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
    fn unsure_frames_count_toward_silence() {
        let audio = frames(&[(SPEECH, 7), (Score::heard(0.4), 62)]);
        assert_eq!(run(audio), Some((End::Silence, 69)));
    }

    #[test]
    fn the_first_end_freezes_evidence_and_reason() {
        let mut detector = endpointer();
        for _ in 0..FAULT_LIMIT {
            detector.push(FAILED);
        }
        for _ in 0..10 {
            assert_eq!(detector.push(SPEECH), Some(End::Fault));
        }
        assert_eq!(detector.frames, FAULT_LIMIT);
        assert!(!detector.qualified());
    }

    #[test]
    fn endless_noise_reaches_the_limit() {
        assert_eq!(run(frames(&[(SPEECH, 9999)])), Some((End::Limit, 9375)));
    }
}
