use crate::vad::{Frames, Score, Threshold, Verdict};

/// The fewest quiet frames that count as a pause. Shorter ones also
/// occur inside words, so keep this floor fixed when choosing cut points.
/// Live text starts its next preview at such a pause too.
pub(crate) const MIN_PAUSE: Frames = Frames::new(3);

/// Where to divide a recording that is too long.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cut {
    /// Where to cut, from the start.
    pub at: Frames,
    /// Without a pause, the cut may go through a word.
    pub in_pause: bool,
}

/// Finds the best place to divide a recording, from its frame scores.
///
/// That is the middle of its longest pause, or else just after the frame that is
/// least like speech. No cut comes before `earliest` unless it is past the end.
/// If no frames remain at or after `earliest`, returns the end without a pause.
pub fn cut_point(scores: &[Score], threshold: Threshold, earliest: Frames) -> Cut {
    // Below, frames are indices of `scores`.
    let earliest = earliest.get();
    match longest_pause(scores, threshold, earliest) {
        Some(at) => Cut {
            at: Frames::new(at),
            in_pause: true,
        },
        None => Cut {
            at: Frames::new(least_speechlike(scores, earliest)),
            in_pause: false,
        },
    }
}

/// The middle of the longest pause that is not too early, the last of equals.
/// A closed winner is safe against later pauses once it beats even
/// the trailing quiet plus all frames still to come. Equality can move it.
/// That settles a choice for a full window only. A recording that stops
/// short can still need the whole window in one transcription.
fn longest_pause(scores: &[Score], threshold: Threshold, earliest: usize) -> Option<usize> {
    let is_quiet = |p| threshold.verdict(p) == Verdict::Quiet;
    let mut best: Option<(usize, usize)> = None;
    let mut start = 0;
    for run in scores.chunk_by(|&a, &b| is_quiet(a) == is_quiet(b)) {
        let len = run.len();
        let middle = start + len / 2;
        if is_quiet(run[0])
            && len >= MIN_PAUSE.get()
            && middle >= earliest
            && best.is_none_or(|(longest, _)| len >= longest)
        {
            best = Some((len, middle));
        }
        start += len;
    }
    best.map(|(_, middle)| middle)
}

/// Just after the frame least like speech, or the end if the detector failed on
/// all of them.
fn least_speechlike(scores: &[Score], earliest: usize) -> usize {
    scores
        .iter()
        .enumerate()
        .skip(earliest)
        .filter_map(|(i, &score)| match score {
            Score::Heard(p) => Some((i, p.get())),
            Score::Failed => None,
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(scores.len(), |(i, _)| i + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEECH: Score = Score::heard(0.9);
    const QUIET: Score = Score::heard(0.1);

    fn cut(scores: &[Score], earliest: usize) -> (usize, bool) {
        let cut = cut_point(scores, Threshold::default(), Frames::new(earliest));
        (cut.at.get(), cut.in_pause)
    }

    #[test]
    fn no_frames_at_or_after_earliest_means_cut_at_the_end() {
        assert_eq!(cut(&[], 0), (0, false));
        assert_eq!(cut(&[QUIET; 3], 3), (3, false));
        assert_eq!(cut(&[QUIET; 3], usize::MAX), (3, false));
    }

    #[test]
    fn the_longest_late_pause_wins() {
        let mut scores = vec![SPEECH; 100];
        scores[10..30].fill(QUIET); // longest, but too early
        scores[50..54].fill(QUIET);
        scores[60..66].fill(QUIET);
        scores[80..86].fill(QUIET);
        assert_eq!(cut(&scores, 40), (83, true));
        assert_eq!(cut(&scores, 0), (20, true));
    }

    #[test]
    fn without_a_pause_the_least_speechlike_frame_is_used() {
        let mut scores = vec![SPEECH; 100];
        scores[50] = Score::heard(0.2); // too short for a pause
        scores[70..80].fill(Score::heard(0.4)); // not clearly quiet
        assert_eq!(cut(&scores, 40), (51, false));
        assert_eq!(cut(&scores, 60), (71, false));
        // Failures are neither.
        scores[40..].fill(Score::Failed);
        assert_eq!(cut(&scores, 40), (100, false));
    }
}
