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
    let mut search = CutSearch::default();
    // Of the runs that start before the lower bound, only the one
    // touching it can win. Earlier frames cannot win the fallback either.
    let mut start = earliest.get().min(scores.len());
    while start > 0 && threshold.verdict(scores[start - 1]) == Verdict::Quiet {
        start -= 1;
    }
    for (i, &score) in scores.iter().enumerate().skip(start) {
        search.push(Frames::new(i), score, threshold.verdict(score), earliest);
    }
    search.best(Frames::new(scores.len()))
}

/// One search for both a growing piece and a complete slice.
#[derive(Default)]
pub(crate) struct CutSearch {
    quiet: Frames,
    longest: Option<(Frames, Frames)>,
    least: Option<(f32, Frames)>,
}

impl CutSearch {
    pub(crate) fn push(&mut self, at: Frames, score: Score, verdict: Verdict, earliest: Frames) {
        if verdict == Verdict::Quiet {
            self.quiet += Frames::ONE;
            // The current run competes again each frame. Its midpoint
            // can become eligible late, and the last of equal runs wins.
            let middle = at + Frames::ONE - Frames::new(self.quiet.get().div_ceil(2));
            if self.quiet >= MIN_PAUSE
                && middle >= earliest
                && self.longest.is_none_or(|(len, _)| self.quiet >= len)
            {
                self.longest = Some((self.quiet, middle));
            }
        } else {
            self.quiet = Frames::ZERO;
        }
        // The fallback takes the first of equals, skipping failed frames.
        if at >= earliest
            && let Score::Heard(p) = score
            && self
                .least
                .is_none_or(|(low, _)| p.get().total_cmp(&low).is_lt())
        {
            self.least = Some((p.get(), at + Frames::ONE));
        }
    }

    pub(crate) fn best(&self, end: Frames) -> Cut {
        Cut {
            at: self
                .longest
                .map(|(_, at)| at)
                .or_else(|| self.least.map(|(_, at)| at))
                .unwrap_or(end),
            in_pause: self.longest.is_some(),
        }
    }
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
