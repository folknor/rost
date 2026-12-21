//! Which tokens may follow a text.

use super::{TOO_SHORT, Window};
use crate::Error;
use crate::FRAMES_PER_POSITION;
use crate::kernels::Isa;
use crate::options::TranscribeOptions;
use crate::vocab::{SpecialTokens, Vocab};

/// The latest timestamp a text can begin with: one second.
const LATEST_FIRST_STEP: usize = 50;

/// What the last token of a text is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Last {
    /// There is none.
    #[default]
    Nothing,
    Words,
    /// A timestamp that starts a segment.
    Opening,
    /// A timestamp that ends one.
    Closing,
}

/// How far a text has come. The end token does not count.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Progress {
    pub last: Last,
    /// The last timestamp, in frames. Zero if there is none: words without one in front start with
    /// the window.
    pub time: usize,
    /// The end of the last finished segment, in frames.
    pub finished: Option<usize>,
}

impl Progress {
    /// Adds a word, or the timestamp at `time`.
    pub fn push(&mut self, time: Option<usize>) {
        self.last = match (time, self.last) {
            (None, _) => Last::Words,
            (Some(_), Last::Words) => Last::Closing,
            (Some(_), _) => Last::Opening,
        };
        self.time = time.unwrap_or(self.time);
        if self.last == Last::Closing {
            self.finished = time;
        }
    }
}

/// The rules for one window.
pub(super) struct Rules<'a> {
    special: SpecialTokens,
    /// Text tokens that are never chosen.
    suppressed: &'a [u32],
    /// The token that is a lone space.
    blank: Option<u32>,
    /// The latest timestamp in steps of 20 ms, or `None` to do without timestamps.
    latest_step: Option<usize>,
    /// Frames to the end of the clip.
    remaining: usize,
    pub window_start: usize,
}

impl<'a> Rules<'a> {
    pub fn new(vocab: &'a Vocab, options: &TranscribeOptions, window: Window) -> Self {
        Self {
            special: *vocab.special(),
            suppressed: vocab.suppressed(options.suppress_non_speech),
            blank: vocab.blank(),
            latest_step: options.timestamps.then_some(window.positions()),
            remaining: window.remaining,
            window_start: window.start,
        }
    }

    pub fn end_of_text(&self) -> u32 {
        self.special.end_of_text
    }

    /// The time of a timestamp in frames, or `None` for any other token.
    pub fn time(&self, token: u32) -> Option<usize> {
        token
            .checked_sub(self.special.timestamp_begin)
            .map(|step| index(step) * FRAMES_PER_POSITION)
    }

    /// Whether what follows `time` is too short to hold speech.
    pub fn is_clip_end(&self, time: usize) -> bool {
        time + TOO_SHORT >= self.remaining
    }

    /// Sets the scores of tokens that may not follow a text to negative infinity. Subtracting the
    /// result from a score that is left gives its log-probability.
    ///
    /// Timestamps compete with words as a group: if their probabilities add up to more than that of
    /// the likeliest other token, only they are left. That rule does not count in the result, as
    /// the choice it makes says nothing about how sure the model is of one of them.
    pub fn restrict(
        &self,
        isa: Isa,
        scores: &mut [f32],
        progress: &Progress,
    ) -> Result<f32, InvalidScores> {
        let (words, times) = self.mask_suffix(0, scores, progress);
        let all_times = isa.log_sum_exp(times);
        let total = isa.log_sum_exp(&[isa.log_sum_exp(words), all_times]);
        if !total.is_finite() {
            return Err(InvalidScores);
        }
        let likeliest = words.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if all_times > likeliest {
            words.fill(f32::NEG_INFINITY);
        }
        Ok(total)
    }

    pub fn mask_words(&self, first: usize, words: &mut [f32], progress: &Progress) {
        if progress.last == Last::Closing {
            words.fill(f32::NEG_INFINITY);
            return;
        }
        let start = self.suppressed.partition_point(|&id| index(id) < first);
        for &id in &self.suppressed[start..] {
            let Some(score) = words.get_mut(index(id) - first) else {
                break;
            };
            *score = f32::NEG_INFINITY;
        }
        if progress.last == Last::Nothing
            && let Some(blank) = self.blank
            && let Some(score) = words.get_mut(index(blank).wrapping_sub(first))
        {
            *score = f32::NEG_INFINITY;
        }
    }

    pub fn timestamps(&self) -> usize {
        index(self.special.timestamp_begin)
    }

    pub fn limit(&self, progress: &Progress) -> usize {
        let latest = match progress.last {
            Last::Opening => None,
            Last::Nothing => self.latest_step.map(|n| n.min(LATEST_FIRST_STEP)),
            _ => self.latest_step,
        };
        self.timestamps() + latest.map_or(0, |step| step + 1)
    }

    /// Last product tile, or the whole raw row for sampling and prefill.
    pub fn mask_suffix<'scores>(
        &self,
        first: usize,
        scores: &'scores mut [f32],
        progress: &Progress,
    ) -> (&'scores mut [f32], &'scores mut [f32]) {
        let end = index(self.special.end_of_text) - first;
        let (words, times) = scores.split_at_mut(self.timestamps() - first);
        self.mask_words(first, &mut words[..end], progress);
        words[end + 1..].fill(f32::NEG_INFINITY);
        if progress.last == Last::Nothing {
            words[end] = f32::NEG_INFINITY;
        }
        let earliest =
            progress.time / FRAMES_PER_POSITION + usize::from(progress.last == Last::Words);
        let after = (self.limit(progress) - self.timestamps()).min(times.len());
        times[after..].fill(f32::NEG_INFINITY);
        times[..earliest.min(after)].fill(f32::NEG_INFINITY);
        (words, times)
    }

    /// Of the tokens that would end the text with the same words and the same advance, leaves only
    /// the likeliest. Otherwise they fill a beam with copies of one text, and end its search.
    pub fn merge_endings(&self, offset: usize, scores: &mut [f32], progress: &Progress) {
        let clip_end = self
            .remaining
            .saturating_sub(TOO_SHORT)
            .div_ceil(FRAMES_PER_POSITION);
        let first = (self.timestamps() - offset + clip_end).min(scores.len());
        let end = index(self.special.end_of_text) - offset;
        let end = match progress.last {
            Last::Nothing | Last::Opening => return,
            // After a finished segment the end token is another matter: it leaves this one to the
            // next window.
            Last::Words => progress.finished.is_none().then_some(end),
            Last::Closing => Some(end),
        };
        let endings = end.into_iter().chain(first..scores.len());
        let Some(best) = endings.reduce(|a, b| if scores[b] > scores[a] { b } else { a }) else {
            return;
        };
        let kept = scores[best];
        if let Some(end) = end {
            scores[end] = f32::NEG_INFINITY;
        }
        scores[first..].fill(f32::NEG_INFINITY);
        scores[best] = kept;
    }
}

#[derive(Debug)]
pub(super) struct InvalidScores;

impl InvalidScores {
    pub fn at(self, window_start: usize, step: usize, row: usize) -> Error {
        Error::Scores {
            window_start,
            step,
            row,
        }
    }
}

/// Token ids index the scores.
pub(super) fn index(token: u32) -> usize {
    token as usize
}
