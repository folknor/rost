use std::time::Duration;

use super::at_least_one;
use super::attempt::Attempt;
use crate::vad::{Frames, Score, Threshold, Verdict};

/// The recording ends after failed frames this long without intervening speech.
const VAD_FAILURE_LIMIT: Frames = Frames::floor(Duration::from_secs(2));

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
/// Times are counted in whole [`Frames`], rounded down, but at least one.
/// Each duration is converted independently so a short recording cap remains valid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndpointOptions {
    pub threshold: Threshold,
    /// A recording with speech in it ends after this long without any.
    pub silence: Duration,
    /// Less speech than this in one attempt does not count as speech.
    pub min_speech: Duration,
    /// An attempt can start on the last allowed frame. End on that frame if
    /// there is no attempt, or as soon as it lapses without qualifying.
    /// A simultaneous fault wins over this timeout, which wins over the cap.
    pub no_speech_timeout: Duration,
    /// The recording ends here whatever is in it. A listener then keeps it
    /// only if some attempt had `min_speech`. This cap can end a recording before the no-speech timeout.
    ///
    /// Without it, a noise that the detector takes for speech would keep a
    /// recording open for good. A listener starts no dictation meanwhile.
    pub max: Duration,
}

impl EndpointOptions {
    /// Effective times on the detector clock. Keep the established whole-frame
    /// counts for speech, silence and onset. The cap must never round up
    /// beyond the requested length except for the one-frame minimum.
    pub fn effective(self) -> Self {
        Self {
            threshold: self.threshold,
            silence: at_least_one(self.silence).duration(),
            min_speech: at_least_one(self.min_speech).duration(),
            no_speech_timeout: at_least_one(self.no_speech_timeout).duration(),
            max: at_least_one(self.max).duration(),
        }
    }
}

/// A dictation after a wake word, as `rost` records it.
impl Default for EndpointOptions {
    fn default() -> Self {
        Self {
            threshold: Threshold::default(),
            silence: Duration::from_secs(2),
            min_speech: Duration::from_millis(250),
            no_speech_timeout: Duration::from_secs(5),
            max: Duration::from_secs(300),
        }
    }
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
    silence_limit: Frames,
    onset_limit: Frames,
    max: Frames,
    frames: Frames,
    /// Only matters until the speech in it qualifies.
    attempt: Attempt,
    /// Since the last speech frame, by what is known about them.
    silence: Frames,
    unknown: Frames,
    qualified: bool,
    end: Option<End>,
}

impl Endpointer {
    pub fn new(options: &EndpointOptions) -> Self {
        Self {
            threshold: options.threshold,
            silence_limit: at_least_one(options.silence),
            onset_limit: at_least_one(options.no_speech_timeout),
            max: at_least_one(options.max),
            frames: Frames::ZERO,
            attempt: Attempt::new(at_least_one(options.min_speech)),
            silence: Frames::ZERO,
            unknown: Frames::ZERO,
            qualified: false,
            end: None,
        }
    }

    /// Whether there has been enough speech to count as speech.
    pub fn qualified(&self) -> bool {
        self.qualified
    }

    /// How much more silence ends the recording, if nothing else does before.
    /// `None` until there has been enough speech.
    pub fn silence_left(&self) -> Option<Frames> {
        self.qualified.then(|| self.silence_limit - self.silence)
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
        self.frames += Frames::ONE;

        let verdict = self.threshold.verdict(score);
        self.attempt.push(verdict == Verdict::Speech);
        match verdict {
            Verdict::Speech => {
                self.silence = Frames::ZERO;
                self.unknown = Frames::ZERO;
                self.qualified |= self.attempt.qualifies();
            }
            Verdict::Unsure | Verdict::Quiet => self.silence += Frames::ONE,
            Verdict::Unknown => self.unknown += Frames::ONE,
        }

        if self.unknown >= VAD_FAILURE_LIMIT {
            Some(End::Fault)
        } else if self.qualified && self.silence >= self.silence_limit {
            Some(End::Silence)
        } else if !self.qualified
            && self.frames >= self.onset_limit
            && self.attempt.speech() == Frames::ZERO
        {
            Some(End::NoSpeech)
        } else if self.frames >= self.max {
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
    /// Written out, since the tests count on these numbers.
    fn options() -> EndpointOptions {
        EndpointOptions {
            threshold: Threshold::default(),
            silence: Duration::from_secs(2),
            min_speech: Duration::from_millis(250),
            no_speech_timeout: Duration::from_secs(5),
            max: Duration::from_secs(300),
        }
    }

    fn endpointer() -> Endpointer {
        Endpointer::new(&options())
    }

    #[test]
    fn independent_timing_boundaries() {
        for (gap, qualifies) in [(9, true), (10, true), (11, false)] {
            let mut detector = endpointer();
            for score in frames(&[(SPEECH, 6), (QUIET, gap), (SPEECH, 1)]) {
                assert_eq!(detector.push(score), None);
            }
            assert_eq!(detector.qualified(), qualifies, "gap {gap}");
        }
        for (count, reached) in [(61, false), (62, true), (63, true)] {
            for (score, reason) in [(QUIET, End::Silence), (FAILED, End::Fault)] {
                let end = run(frames(&[(SPEECH, 7), (score, count)]));
                assert_eq!(end, reached.then_some((reason, 7 + 62)), "{count}");
            }
        }
    }

    #[test]
    fn the_defaults_are_the_policy_tested_here() {
        assert_eq!(EndpointOptions::default(), options());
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
    fn the_silence_left_counts_down_to_the_end() {
        let mut detector = endpointer();
        for _ in 0..6 {
            detector.push(SPEECH);
        }
        assert_eq!(detector.silence_left(), None);
        detector.push(SPEECH);
        assert_eq!(detector.silence_left(), Some(Frames::new(62)));
        for left in (0..62).rev() {
            let end = detector.push(QUIET);
            assert_eq!(detector.silence_left(), Some(Frames::new(left)));
            assert_eq!(end.is_some(), left == 0);
        }
    }

    #[test]
    fn it_gives_up_when_nobody_speaks() {
        assert_eq!(run(frames(&[(QUIET, 999)])), Some((End::NoSpeech, 156)));
        // The tail of the wake word is too short to count as speech.
        let tail = frames(&[(SPEECH, 6), (QUIET, 999)]);
        assert_eq!(run(tail), Some((End::NoSpeech, 156)));
        // Clicks do not add up, and do not postpone the end.
        let clicks = frames(&[(SPEECH, 1), (QUIET, 40)]).repeat(99);
        assert_eq!(run(clicks).map(|(end, _)| end), Some(End::NoSpeech));
    }

    #[test]
    fn one_frame_timeout_decides_on_the_first_frame() {
        let mut policy = options();
        policy.no_speech_timeout = Duration::from_millis(32);
        policy.max = policy.no_speech_timeout;
        assert_eq!(Endpointer::new(&policy).push(QUIET), Some(End::NoSpeech));
        assert_eq!(Endpointer::new(&policy).push(SPEECH), Some(End::Limit));
    }

    #[test]
    fn only_speech_under_way_outlasts_the_timeout() {
        let under_way = frames(&[(QUIET, 155), (SPEECH, 7), (QUIET, 99)]);
        assert_eq!(run(under_way), Some((End::Silence, 155 + 7 + 62)));
        let too_late = frames(&[(QUIET, 156), (SPEECH, 99)]);
        assert_eq!(run(too_late), Some((End::NoSpeech, 156)));
        let lapsed = frames(&[(QUIET, 155), (SPEECH, 3), (QUIET, 11), (SPEECH, 99)]);
        assert_eq!(run(lapsed), Some((End::NoSpeech, 155 + 3 + 11)));
    }

    #[test]
    fn failed_frames_are_no_evidence_but_cannot_keep_it_open() {
        // One failure does not end it early or start the silence over.
        let one = frames(&[(SPEECH, 7), (QUIET, 61), (FAILED, 1), (QUIET, 99)]);
        assert_eq!(run(one), Some((End::Silence, 7 + 61 + 1 + 1)));
        let all = frames(&[(SPEECH, 7), (FAILED, 99)]);
        let mut long_silence = endpointer();
        long_silence.silence_limit = Frames::floor(Duration::from_secs(10));
        assert_eq!(
            all.into_iter().find_map(|p| long_silence.push(p)),
            Some(End::Fault)
        );
        assert_eq!(long_silence.frames, Frames::new(7 + 62));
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
        for _ in 0..VAD_FAILURE_LIMIT.get() {
            detector.push(FAILED);
        }
        for _ in 0..10 {
            assert_eq!(detector.push(SPEECH), Some(End::Fault));
        }
        assert_eq!(detector.frames, VAD_FAILURE_LIMIT);
        assert!(!detector.qualified());
    }

    #[test]
    fn endless_noise_reaches_the_limit() {
        assert_eq!(run(frames(&[(SPEECH, 9999)])), Some((End::Limit, 9375)));
    }
}
