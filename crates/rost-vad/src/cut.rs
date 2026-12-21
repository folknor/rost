use crate::Threshold;

/// The fewest quiet frames (96 ms) that count as a pause. Shorter ones also
/// occur inside words, so keep this floor fixed when choosing cut points.
const MIN_PAUSE: usize = 3;

/// Where to divide a recording that is too long.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cut {
    /// Frames before the cut.
    pub at: usize,
    /// Without a pause, the cut may go through a word.
    pub in_pause: bool,
}

/// Finds the best place to divide a recording, from the probability of each of
/// its frames, `None` where the detector failed.
///
/// That is the middle of its longest pause, or else just after the frame that is
/// least like speech. No cut comes before `earliest` unless it is past the end.
/// If no frames remain at or after `earliest`, returns the end without a pause.
pub fn cut_point(probabilities: &[Option<f32>], threshold: Threshold, earliest: usize) -> Cut {
    cut_scored(probabilities, threshold, earliest)
}

pub(crate) fn cut_scored<P: Copy + Into<Option<f32>>>(
    probabilities: &[P],
    threshold: Threshold,
    earliest: usize,
) -> Cut {
    match longest_pause(probabilities, threshold, earliest) {
        Some(at) => Cut { at, in_pause: true },
        None => Cut {
            at: least_speechlike(probabilities, earliest),
            in_pause: false,
        },
    }
}

/// The middle of the longest pause that is not too early, the last of equals.
fn longest_pause<P: Copy + Into<Option<f32>>>(
    probabilities: &[P],
    threshold: Threshold,
    earliest: usize,
) -> Option<usize> {
    let is_quiet = |p: P| threshold.is_known_quiet(p.into());
    let mut best: Option<(usize, usize)> = None;
    let mut start = 0;
    for run in probabilities.chunk_by(|&a, &b| is_quiet(a) == is_quiet(b)) {
        let len = run.len();
        let middle = start + len / 2;
        if is_quiet(run[0])
            && len >= MIN_PAUSE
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
fn least_speechlike<P: Copy + Into<Option<f32>>>(probabilities: &[P], earliest: usize) -> usize {
    probabilities
        .iter()
        .enumerate()
        .skip(earliest)
        .filter_map(|(i, &p)| p.into().map(|p| (i, p)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(probabilities.len(), |(i, _)| i + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEECH: Option<f32> = Some(0.9);
    const QUIET: Option<f32> = Some(0.1);

    fn cut(probabilities: &[Option<f32>], earliest: usize) -> (usize, bool) {
        let cut = cut_point(probabilities, Threshold::default(), earliest);
        (cut.at, cut.in_pause)
    }

    #[test]
    fn no_frames_at_or_after_earliest_means_cut_at_the_end() {
        assert_eq!(cut(&[], 0), (0, false));
        assert_eq!(cut(&[QUIET; 3], 3), (3, false));
        assert_eq!(cut(&[QUIET; 3], usize::MAX), (3, false));
    }

    #[test]
    fn the_longest_late_pause_wins() {
        let mut probabilities = vec![SPEECH; 100];
        probabilities[10..30].fill(QUIET); // longest, but too early
        probabilities[50..54].fill(QUIET);
        probabilities[60..66].fill(QUIET);
        probabilities[80..86].fill(QUIET);
        assert_eq!(cut(&probabilities, 40), (83, true));
        assert_eq!(cut(&probabilities, 0), (20, true));
    }

    #[test]
    fn without_a_pause_the_least_speechlike_frame_is_used() {
        let mut probabilities = vec![SPEECH; 100];
        probabilities[50] = Some(0.2); // too short for a pause
        probabilities[70..80].fill(Some(0.4)); // not clearly quiet
        assert_eq!(cut(&probabilities, 40), (51, false));
        assert_eq!(cut(&probabilities, 60), (71, false));
        // Failures are neither.
        probabilities[40..].fill(None);
        assert_eq!(cut(&probabilities, 40), (100, false));
    }
}
