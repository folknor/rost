use crate::config::VadConfig;
use crate::vad::FRAME_MS;

/// Frames without speech (0.32s) that are still part of one attempt to speak.
/// After a longer gap the count towards `min_speech_duration_ms` starts over,
/// so that separate clicks do not add up to speech.
const MAX_ONSET_GAP: u32 = 10;

/// Why a recording ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// Silence after speech.
    Silence,
    /// Nobody spoke before the timeout.
    NoSpeech,
    /// The VAD failed on too many frames to tell speech from silence.
    Fault,
    /// The recording reached its maximum length.
    Limit,
}

/// Decides from speech probabilities when a recording is over.
///
/// It always ends: at the latest when it reaches its maximum length, however
/// the probabilities behave. All times are counted in frames of audio.
pub struct Endpointer {
    speech_threshold: f32,
    silence_limit: u32,
    min_speech: u32,
    onset_limit: u32,
    max_frames: u32,
    frames: u32,
    /// Speech frames in the current attempt. Only used until it qualifies.
    speech: u32,
    /// Frames since the last speech frame, by what is known about them.
    quiet: u32,
    unknown: u32,
    qualified: bool,
}

impl Endpointer {
    pub fn new(config: &VadConfig, max_seconds: u32) -> Self {
        // At least 1, so that a small setting still needs an actual frame.
        let frames = |ms: u32| (ms / FRAME_MS).max(1);
        Self {
            speech_threshold: config.speech_threshold,
            silence_limit: frames(config.silence_duration_ms),
            min_speech: frames(config.min_speech_duration_ms),
            onset_limit: frames(config.no_speech_timeout_ms),
            max_frames: max_seconds * 1000 / FRAME_MS,
            frames: 0,
            speech: 0,
            quiet: 0,
            unknown: 0,
            qualified: false,
        }
    }

    /// Whether there has been enough speech to count as speech.
    pub fn qualified(&self) -> bool {
        self.qualified
    }

    /// Add the speech probability of the next frame, `None` if the VAD failed.
    ///
    /// A failed frame is neither speech nor silence. Both kinds of count are
    /// reset by speech only, so a mix of silence and failures ends too.
    pub fn push(&mut self, probability: Option<f32>) -> Option<End> {
        // Before the frame is counted, so that an attempt already under way at
        // the timeout may finish, but no new one can start.
        if !self.qualified && self.speech == 0 && self.frames >= self.onset_limit {
            return Some(End::NoSpeech);
        }
        self.frames += 1;

        match probability {
            Some(p) if p >= self.speech_threshold => {
                self.speech += 1;
                self.quiet = 0;
                self.unknown = 0;
                self.qualified |= self.speech >= self.min_speech;
            }
            Some(_) => self.quiet += 1,
            None => self.unknown += 1,
        }
        if self.quiet + self.unknown > MAX_ONSET_GAP {
            self.speech = 0;
        }

        if self.unknown >= self.silence_limit {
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
        let config = VadConfig {
            model_path: String::new(),
            speech_threshold: 0.5,
            silence_duration_ms: 2000,
            min_speech_duration_ms: 250,
            no_speech_timeout_ms: 5000,
        };
        Endpointer::new(&config, 300)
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
        assert_eq!(run(all), Some((End::Fault, 7 + 62)));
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
