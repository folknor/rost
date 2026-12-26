//! Whether a word is alone in a stretch of audio, by listening to it again
//! with more and more of its beginning silenced.
//!
//! The check tells well in the one trial there was, with one speaker's "Hey
//! Jarvis". A word after a pause was not heard without its first 300 ms, while
//! one with 220 ms or more of other speech joined to it nearly always was. That
//! follows from no rule. Another classifier can need less of its phrase, and then
//! the word stays. It can also need what came before the phrase, and then
//! the check is mistaken.

use super::WordKept;
use crate::vad::{FRAME_SAMPLES, Frames};
use crate::wake::{Detector, Embedding, FrontEnd, HOP, Result};

/// How much is silenced at first. Less, and a word by itself is often still
/// heard. More, and short words before it are missed.
const MASKED_FRAMES: Frames = Frames::new(9);

/// The part of a word's threshold that counts as heard here. Silence in
/// place of what came before alters the scores, also of a word left whole.
const HEARD_AGAIN: f32 = 0.5;

type Checked<T> = std::result::Result<T, WordKept>;

/// Check a word heard at the end of `audio`, in what begins at `start`. The
/// audio before that is quiet.
pub(super) fn word_alone(
    front_end: &FrontEnd,
    detector: &mut Detector,
    audio: &[f32],
    start: usize,
) -> Checked<()> {
    let cutoff = detector.word().threshold().get() * HEARD_AGAIN;
    let mut again = Again::new(front_end, detector, audio).map_err(|_| WordKept::CheckFailed)?;
    alone(start, audio.len(), |from| {
        let score = again.score(from).map_err(|_| WordKept::CheckFailed)?;
        Ok(score >= cutoff)
    })
}

/// `heard` says whether the word is heard with all before a sample silenced.
/// Only a check that was made and found nothing lets the word go.
fn alone(start: usize, end: usize, mut heard: impl FnMut(usize) -> Checked<bool>) -> Checked<()> {
    let masked = start + MASKED_FRAMES.samples();
    if masked >= end {
        return Err(WordKept::TooShort);
    }
    let mut any = |starts: &mut dyn Iterator<Item = usize>| {
        for from in starts {
            if heard(from)? {
                return Ok(true);
            }
        }
        Ok(false)
    };
    // If the word is not heard with all of it there, missing it later says nothing.
    if !any(&mut (0..=start).rev().step_by(FRAME_SAMPLES))? {
        return Err(WordKept::NotHeardAlone);
    }
    if any(&mut (masked..end).step_by(FRAME_SAMPLES))? {
        return Err(WordKept::HeardWithoutBeginning);
    }
    Ok(())
}

/// Scores the end of the audio, on its own front end and window.
struct Again<'a> {
    /// The front end after nothing but silence, and what it then gives.
    silent: FrontEnd,
    silence: Embedding,
    detector: &'a mut Detector,
    audio: &'a [f32],
}

impl<'a> Again<'a> {
    fn new(front_end: &FrontEnd, detector: &'a mut Detector, audio: &'a [f32]) -> Result<Self> {
        let mut silent = front_end.clone();
        silent.reset();
        let embeddings = silent.process(&[0.0; FrontEnd::FIRST_EMBEDDING_SAMPLES])?;
        let &[(_, silence)] = embeddings.as_slice() else {
            panic!("one embedding from as many samples as the first takes");
        };
        Ok(Self {
            silent,
            silence,
            detector,
            audio,
        })
    }

    /// The score where the word was heard. The last embedding ends with the
    /// audio, as it did then, so silence fills up the first hop.
    fn score(&mut self, start: usize) -> Result<f32> {
        let kept = &self.audio[start..];
        let mut hops = vec![0.0; kept.len().next_multiple_of(HOP) - kept.len()];
        hops.extend_from_slice(kept);
        let window = self.detector.word().window();
        let mut embeddings = vec![self.silence; window];
        let heard = self.silent.clone().process(&hops)?;
        embeddings.extend(heard.iter().map(|(_, embedding)| embedding));
        let last = &embeddings[embeddings.len() - window..];
        Ok(self.detector.score_apart(last)?.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wake::{ThresholdSource, Word, fixtures};

    const FRAME: usize = FRAME_SAMPLES;
    const START: usize = 6 * FRAME;
    const END: usize = START + 25 * FRAME + 100;

    /// Check a run in which the word is heard from these samples on.
    fn check(end: usize, heard: impl Fn(usize) -> bool) -> Checked<()> {
        alone(START, end, |from| Ok(heard(from)))
    }

    #[test]
    fn only_a_word_that_needs_its_beginning_is_alone() {
        assert_eq!(check(END, |from| from <= START), Ok(()));
        // The first frames may be missed, and the soft beginning may be needed.
        assert_eq!(check(END, |from| from < START + 9 * FRAME), Ok(()));
        assert_eq!(check(END, |from| from == 0), Ok(()));

        let dictated = Err(WordKept::HeardWithoutBeginning);
        assert_eq!(check(END, |from| from <= START + 9 * FRAME), dictated);
        // Scores do not fall evenly, and one that is heard is enough.
        let last = START + 25 * FRAME;
        assert_eq!(check(END, |from| from <= START || from == last), dictated);
    }

    #[test]
    fn what_was_not_checked_stays() {
        assert_eq!(check(END, |_| false), Err(WordKept::NotHeardAlone));
        // Without a single sample past what is silenced, silence is all there is to hear.
        for end in [START, START + FRAME, START + 9 * FRAME] {
            assert_eq!(check(end, |from| from <= START), Err(WordKept::TooShort));
        }
        assert_eq!(check(START + 9 * FRAME + 1, |from| from <= START), Ok(()));
        for broken in [START, START + 20 * FRAME] {
            let checked = alone(START, END, |from| {
                if from == broken {
                    return Err(WordKept::CheckFailed);
                }
                Ok(from <= START)
            });
            assert_eq!(checked, Err(WordKept::CheckFailed));
        }
    }

    /// With enough audio to fill every window, the second hearing is the first
    /// one over again, on the same hops.
    #[test]
    #[ignore = "requires the openWakeWord v0.5.1 files"]
    fn a_word_is_heard_again_as_it_was_the_first_time() {
        let dir = fixtures::model_dir();
        let mut front_end = fixtures::front_end(&dir);
        let bytes = fixtures::model(&dir, fixtures::JARVIS);
        let threshold = ThresholdSource::Default.value();
        let mut detector =
            Detector::new(Word::from_bytes("jarvis", &bytes, threshold).expect("classifier"));
        let end = FrontEnd::FIRST_EMBEDDING_SAMPLES + 20 * HOP;
        let audio: Vec<_> = (0..end)
            .map(|i| 0.5 * (i as f32 * 0.1 + (i as f32 * 0.001).sin() * 40.0).sin())
            .collect();
        let mut first = None;
        for (_, embedding) in front_end.process(&audio).expect("embeddings") {
            first = detector.push(&embedding).expect("score");
        }
        let first = first.expect("a full window").confidence.get();
        let mut again = Again::new(&front_end, &mut detector, &audio).expect("silence");
        assert_eq!(again.score(0).expect("score").to_bits(), first.to_bits());

        // Shorter audio is as if all before it had been silent.
        let window = FrontEnd::FIRST_EMBEDDING_SAMPLES + (again.detector.word().window() - 1) * HOP;
        for kept in [
            1,
            HOP - 1,
            HOP,
            HOP + 1,
            3 * HOP,
            16 * FRAME,
            53 * FRAME + 7,
        ] {
            let mut whole = vec![0.0; window];
            whole[window - kept..].copy_from_slice(&audio[end - kept..]);
            front_end.reset();
            let all: Vec<_> = front_end
                .process(&whole)
                .expect("embeddings")
                .into_iter()
                .map(|(_, embedding)| embedding)
                .collect();
            let expected = again.detector.score_apart(&all).expect("score").get();
            let score = again.score(end - kept).expect("score");
            assert_eq!(score.to_bits(), expected.to_bits(), "{kept} samples");
        }
        again.audio = &[0.0, f32::NAN];
        assert!(again.score(0).is_err());
        assert!(again.score(1).is_err());
    }
}
