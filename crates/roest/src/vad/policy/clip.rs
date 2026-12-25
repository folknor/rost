use std::ops::Range;
use std::time::Duration;

use super::attempt::Attempt;
use super::{Threshold, Verdict, at_least_one, cut_point};
use crate::Probability;
use crate::vad::{Error, FRAME_SAMPLES, Frames, OptionError, Score};

/// What counts as speech in a clip, and how to divide it.
///
/// Times are counted in whole [`Frames`], rounded down, with a minimum of one except for padding.
/// The cutting algorithm requires a maximum of at least three frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipOptions {
    pub threshold: Threshold,
    /// Less speech than this in one attempt to speak does not count, unless it
    /// is near some that does.
    pub min_speech: Duration,
    /// Speech on either side of a silence shorter than this stays together. Below
    /// 350 ms it makes no difference: such gaps also occur inside words.
    pub min_silence: Duration,
    /// Audio to keep before and after speech. Soft beginnings and ends of words
    /// are often below the threshold.
    pub padding: Duration,
    /// The longest range, padding included. One that would be longer is divided,
    /// at a pause if there is one, into parts of at least a third of the maximum
    /// frame count, rounded down to whole frames.
    pub max: Duration,
}

impl ClipOptions {
    /// Use the usual speech, silence and padding thresholds. The caller
    /// supplies the longest clip its recognizer should receive.
    pub fn new(max: Duration) -> Self {
        Self {
            threshold: Threshold::default(),
            min_speech: Duration::from_millis(100),
            min_silence: Duration::from_secs(1),
            padding: Duration::from_millis(300),
            max,
        }
    }
}

/// Speech with only short gaps in it, as the indices of its scores.
struct Spoken {
    frames: Range<usize>,
    qualified: bool,
}

/// The ranges of a clip that have speech in them, in samples.
///
/// `probabilities` has one for each frame of 512 samples, the last of which may
/// be incomplete. Each probability must be finite and in 0..=1. `samples` is the
/// clip length. Ranges are ordered and never overlap. Without any, nobody spoke.
///
/// Only frames at or above the threshold are evidence of speech. Everything else
/// is left out, except for short gaps and the padding, however long it goes on.
pub fn speech_ranges(
    probabilities: &[f32],
    samples: usize,
    options: &ClipOptions,
) -> crate::vad::Result<Vec<Range<usize>>> {
    // Keep accepting raw probabilities from whole-clip callers. Check
    // them once before grouping or ranking frames.
    let expected = samples.div_ceil(FRAME_SAMPLES);
    if probabilities.len() != expected {
        return Err(OptionError::FrameCount {
            expected,
            actual: probabilities.len(),
            samples,
        }
        .into());
    }
    let scores = probabilities
        .iter()
        .enumerate()
        .map(|(frame, &value)| {
            Probability::new(value)
                .map(Score::Heard)
                .ok_or(OptionError::Probability { frame, value })
        })
        .collect::<Result<Vec<_>, _>>()?;
    scored_ranges(&scores, samples, options).map_err(Error::Options)
}

/// The detector already has one checked score per frame, including the tail.
pub(in crate::vad) fn scored_ranges(
    scores: &[Score],
    samples: usize,
    options: &ClipOptions,
) -> Result<Vec<Range<usize>>, OptionError> {
    debug_assert_eq!(scores.len(), samples.div_ceil(FRAME_SAMPLES));
    // From here on frames are indices of `scores`.
    let longest = at_least_one(options.max).get();
    let shortest = longest / 3;
    if shortest == 0 {
        return Err(OptionError::RangeTooShort { max: options.max });
    }

    let stretches = stretches(scores, options);
    let padding = Frames::floor(options.padding).get();
    // Stretches are built from ordered, disjoint attempts and only merged
    // with their immediate predecessor, so adjacent gaps cannot underflow.
    let mut ranges = Vec::new();
    for (i, stretch) in stretches.iter().enumerate() {
        // Neighbours share a gap that is too short for the padding of both.
        let before = match i.checked_sub(1) {
            Some(last) => padding.min((stretch.start - stretches[last].end) / 2),
            None => padding.min(stretch.start),
        };
        let after = match stretches.get(i + 1) {
            Some(next) => padding.min((next.start - stretch.end) / 2),
            None => padding.min(scores.len() - stretch.end),
        };
        let mut start = stretch.start - before;
        let end = stretch.end + after;
        // A partial last frame counts against the maximum but cannot supply
        // a whole frame toward the minimum left after a cut.
        let whole_end = end.min(Frames::whole_in(samples).get());
        while end - start > longest {
            let latest = (start + longest).min(whole_end - shortest);
            let cut = cut_point(
                &scores[start..latest],
                options.threshold,
                Frames::new(shortest),
            )
            .at
            .get();
            ranges.push(start..start + cut);
            start += cut;
        }
        ranges.push(start..end);
    }
    let in_samples = |range: Range<usize>| {
        range.start * FRAME_SAMPLES..Frames::new(range.end).samples().min(samples)
    };
    Ok(ranges.into_iter().map(in_samples).collect())
}

/// The stretches of frames that belong together, from speech to speech.
fn stretches(scores: &[Score], options: &ClipOptions) -> Vec<Range<usize>> {
    let min_silence = at_least_one(options.min_silence).get();
    let attempts = attempts(scores, options);
    // Only the closest qualifying attempt on each side can be needed.
    // Advance the iterator once per qualifying attempt, so short bursts
    // cannot extend the reach and the grouping takes linear time.
    let mut qualifying = attempts
        .iter()
        .filter(|attempt| attempt.qualified)
        .peekable();
    let mut previous_end = None;
    let mut stretches: Vec<Range<usize>> = Vec::new();
    for attempt in &attempts {
        if attempt.qualified {
            previous_end = Some(attempt.frames.end);
            qualifying.next();
        } else {
            let near_previous =
                previous_end.is_some_and(|end| attempt.frames.start - end < min_silence);
            let near_next = qualifying
                .peek()
                .is_some_and(|next| next.frames.start - attempt.frames.end < min_silence);
            if !near_previous && !near_next {
                continue;
            }
        }
        match stretches.last_mut() {
            Some(last) if attempt.frames.start - last.end < min_silence => {
                last.end = attempt.frames.end;
            }
            _ => stretches.push(attempt.frames.clone()),
        }
    }
    stretches
}

fn attempts(scores: &[Score], options: &ClipOptions) -> Vec<Spoken> {
    let mut attempts: Vec<Spoken> = Vec::new();
    let mut attempt = Attempt::new(at_least_one(options.min_speech));
    for (i, &score) in scores.iter().enumerate() {
        let is_speech = options.threshold.verdict(score) == Verdict::Speech;
        attempt.push(is_speech);
        if !is_speech {
            continue;
        }
        match attempts.last_mut() {
            Some(last) if attempt.speech() > Frames::ONE => {
                last.frames.end = i + 1;
                last.qualified = attempt.qualifies();
            }
            _ => attempts.push(Spoken {
                frames: i..i + 1,
                qualified: attempt.qualifies(),
            }),
        }
    }
    attempts
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEECH: f32 = 0.9;
    const UNSURE: f32 = 0.4;
    const QUIET: f32 = 0.1;

    /// Three frames of speech are enough, 31 without divide it, 9 are kept on
    /// each side, and 99 are the most in a range.
    fn options() -> ClipOptions {
        ClipOptions::new(Frames::new(99).duration())
    }

    /// The ranges in frames, for a clip that is a whole number of them.
    fn ranges(parts: &[(f32, usize)]) -> Vec<(usize, usize)> {
        let probabilities: Vec<f32> = parts
            .iter()
            .flat_map(|&(p, n)| std::iter::repeat_n(p, n))
            .collect();
        let samples = probabilities.len() * FRAME_SAMPLES;
        speech_ranges(&probabilities, samples, &options())
            .expect("ranges")
            .into_iter()
            .map(|r| (r.start / FRAME_SAMPLES, r.end / FRAME_SAMPLES))
            .collect()
    }

    #[test]
    fn rejects_invalid_probabilities_before_ranking_frames() {
        for invalid in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
            let result = speech_ranges(&[SPEECH, invalid], 2 * FRAME_SAMPLES, &options());
            assert!(matches!(
                result,
                Err(Error::Options(OptionError::Probability { frame: 1, .. }))
            ));
        }
        assert!(speech_ranges(&[0.0, 1.0], 2 * FRAME_SAMPLES, &options()).is_ok());
    }

    #[test]
    fn mismatched_score_count_returns_an_error() {
        assert!(speech_ranges(&[], FRAME_SAMPLES, &options()).is_err());
        assert!(speech_ranges(&[SPEECH], 0, &options()).is_err());
    }

    #[test]
    fn a_clip_without_speech_has_no_ranges() {
        assert_eq!(ranges(&[]), []);
        assert_eq!(ranges(&[(QUIET, 500)]), []);
        assert_eq!(ranges(&[(UNSURE, 500)]), []);
        assert_eq!(ranges(&[(QUIET, 50), (SPEECH, 2), (QUIET, 50)]), []);
        // Clicks do not add up.
        assert_eq!(ranges(&[(SPEECH, 1), (QUIET, 11)].repeat(99)), []);
    }

    #[test]
    fn silence_before_and_after_speech_is_left_out() {
        assert_eq!(
            ranges(&[(QUIET, 200), (SPEECH, 3), (QUIET, 300)]),
            [(191, 212)]
        );
        assert_eq!(ranges(&[(QUIET, 4), (SPEECH, 3), (QUIET, 5)]), [(0, 12)]);
        // The same when it is not clear that it is silence.
        for middle in [&[(UNSURE, 900)][..], &[(QUIET, 1), (UNSURE, 899)]] {
            let clip = [&[(SPEECH, 10)], middle].concat();
            assert_eq!(ranges(&clip), [(0, 19)]);
        }
    }

    #[test]
    fn only_a_long_silence_divides_speech() {
        let with_gap = |gap| ranges(&[(SPEECH, 5), (QUIET, gap), (SPEECH, 5)]);
        assert_eq!(with_gap(30), [(0, 40)]);
        assert_eq!(with_gap(31), [(0, 14), (27, 41)]);
        let mut short = options();
        short.min_silence = Duration::from_millis(160);
        // Too short a gap for the padding of both: one frame is nobody's.
        let mut probabilities = [SPEECH; 15];
        probabilities[5..10].fill(QUIET);
        // Within one attempt a gap is never long enough to divide it.
        let found = speech_ranges(&probabilities, 15 * FRAME_SAMPLES, &short).expect("ranges");
        assert_eq!(found.len(), 1);
        short.min_silence = Duration::from_millis(352);
        let mut probabilities = [SPEECH; 21];
        probabilities[5..16].fill(QUIET);
        let found = speech_ranges(&probabilities, 21 * FRAME_SAMPLES, &short).expect("ranges");
        let expected = [
            0..10 * FRAME_SAMPLES,
            11 * FRAME_SAMPLES..21 * FRAME_SAMPLES,
        ];
        assert_eq!(found, expected);
    }

    #[test]
    fn a_short_word_counts_only_near_speech() {
        let word = (SPEECH, 2);
        let clip = [(SPEECH, 5), (QUIET, 20), word, (QUIET, 40), word];
        assert_eq!(ranges(&clip), [(0, 36)]);
        let before = [word, (QUIET, 20), (SPEECH, 5)];
        assert_eq!(ranges(&before), [(0, 27)]);
        // A row of clicks reaches no further than the first one or so.
        let clicks = [(QUIET, 20), (SPEECH, 1)].repeat(50);
        let clip = [&[(SPEECH, 5)], &clicks[..]].concat();
        assert_eq!(ranges(&clip), [(0, 5 + 21 + 9)]);
        let clicks = [(SPEECH, 1), (QUIET, 20)].repeat(50);
        let clip = [&clicks[..], &[(SPEECH, 5)]].concat();
        assert_eq!(ranges(&clip), [(1050 - 21 - 9, 1055)]);
    }

    #[test]
    fn long_speech_is_divided_and_nothing_of_it_lost() {
        // In a pause.
        let clip = [(SPEECH, 60), (QUIET, 10), (SPEECH, 60)];
        assert_eq!(ranges(&clip), [(0, 65), (65, 130)]);
        // Without one. Both parts are long enough, also just above the limit.
        for len in 100..700 {
            let found = ranges(&[(SPEECH, len)]);
            assert_eq!((found[0].0, found.last().map(|r| r.1)), (0, Some(len)));
            assert!(found.windows(2).all(|pair| pair[0].1 == pair[1].0));
            assert!(found.iter().all(|r| (33..=99).contains(&(r.1 - r.0))));
        }
        assert_eq!(ranges(&[(SPEECH, 99)]), [(0, 99)]);
    }

    #[test]
    fn a_split_leaves_whole_frames_before_a_partial_tail() {
        let options = ClipOptions::new(Duration::from_millis(96));
        for tail in [1, FRAME_SAMPLES - 1] {
            let samples = 3 * FRAME_SAMPLES + tail;
            let found = speech_ranges(&[SPEECH, SPEECH, 0.8, SPEECH], samples, &options);
            assert_eq!(found.expect("ranges"), [0..1024, 1024..samples]);
        }
    }

    #[test]
    fn the_last_range_ends_with_the_clip() {
        let found = speech_ranges(&[SPEECH; 4], 3 * FRAME_SAMPLES + 1, &options());
        let only = 0..3 * FRAME_SAMPLES + 1;
        assert_eq!(found.ok().as_deref(), Some(std::slice::from_ref(&only)));
    }

    #[test]
    fn ranges_must_have_room_to_divide() {
        let options = ClipOptions {
            max: Frames::new(2).duration(),
            ..options()
        };
        assert!(speech_ranges(&[], 0, &options).is_err());
    }
}
