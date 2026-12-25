//! Which tokens may follow a text.

use crate::token_model::Window;
use crate::vocab::{SpecialTokens, Token, Vocab};
use crate::{Error, Frames, Positions};

/// The latest timestamp a text can begin with: one second.
const LATEST_FIRST: Positions = Positions::covering(Frames::from_secs(1));

/// What the last token of a text is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Last {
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
pub(crate) struct Progress {
    pub last: Last,
    /// The last timestamp. Zero if there is none: words without one in front start with the window.
    pub time: Positions,
    /// The end of the last finished segment.
    pub finished: Option<Positions>,
}

impl Progress {
    /// The end token stops the path without advancing its segment.
    pub(crate) fn push(&mut self, token: Token) {
        match token {
            Token::Text => self.last = Last::Words,
            Token::Timestamp(time) => {
                self.time = time;
                self.last = if self.last == Last::Words {
                    self.finished = Some(self.time);
                    Last::Closing
                } else {
                    Last::Opening
                };
            }
            Token::EndOfText | Token::Other => unreachable!("only text and timestamps advance"),
        }
    }

    pub(super) fn allows_words(&self) -> bool {
        self.last != Last::Closing
    }
}

/// The rules for one window.
pub(crate) struct Rules<'a> {
    pub(crate) special: SpecialTokens,
    /// Text tokens that are never chosen.
    suppressed: &'a [u32],
    /// The token that is a lone space.
    blank: Option<u32>,
    /// The latest timestamp, or `None` to do without timestamps.
    latest: Option<Positions>,
    pub(crate) window: Window,
}

impl<'a> Rules<'a> {
    pub fn new(
        vocab: &'a Vocab,
        window: Window,
        timestamps: bool,
        suppress_non_speech: bool,
    ) -> Self {
        Self {
            special: *vocab.special(),
            suppressed: vocab.suppressed(suppress_non_speech),
            blank: vocab.blank(),
            latest: timestamps.then_some(window.length.positions()),
            window,
        }
    }

    pub(super) fn mask_words(&self, first: usize, words: &mut [f32], progress: &Progress) {
        if !progress.allows_words() {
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

    /// A suffix starts at or before the end token. All indexing into
    /// that tile is relative to its first vocabulary id.
    pub(super) fn end_token(&self, first: usize) -> usize {
        index(self.special.end_of_text) - first
    }

    pub(super) fn timestamps(&self, first: usize) -> usize {
        index(self.special.timestamp_begin) - first
    }

    pub(super) fn limit(&self, progress: &Progress) -> usize {
        let latest = match progress.last {
            Last::Opening => None,
            Last::Nothing => self.latest.map(|time| time.min(LATEST_FIRST)),
            _ => self.latest,
        };
        self.timestamps(0) + latest.map_or(0, |time| time.get() + 1)
    }

    /// Last product tile, or the whole raw row for sampling and prefill.
    pub(super) fn mask_suffix<'scores>(
        &self,
        first: usize,
        scores: &'scores mut [f32],
        progress: &Progress,
    ) -> (&'scores mut [f32], &'scores mut [f32]) {
        let end = self.end_token(first);
        let (words, times) = scores.split_at_mut(self.timestamps(first));
        self.mask_words(first, &mut words[..end], progress);
        words[end + 1..].fill(f32::NEG_INFINITY);
        if progress.last == Last::Nothing {
            words[end] = f32::NEG_INFINITY;
        }
        let earliest = progress.time.get() + usize::from(progress.last == Last::Words);
        let after = (self.limit(progress) - self.timestamps(0)).min(times.len());
        times[after..].fill(f32::NEG_INFINITY);
        times[..earliest.min(after)].fill(f32::NEG_INFINITY);
        (words, times)
    }

    /// Of the tokens that would end the text with the same words and the same advance, leaves only
    /// the likeliest. Otherwise they fill a beam with copies of one text, and end its search.
    /// Returns the number of distinct endings still competing for beam slots.
    pub fn merge_endings(&self, offset: usize, scores: &mut [f32], progress: &Progress) -> usize {
        let clip_end = self.window.first_clip_end().get();
        let first = (self.timestamps(offset) + clip_end).min(scores.len());
        let end = self.end_token(offset);
        let eot = usize::from(scores[end].is_finite());
        let merge_eot = match progress.last {
            // An initial timestamp never stops the text. After an opening only words or EOT fit.
            Last::Nothing | Last::Opening => return eot,
            // After a finished segment the end token is another matter: it leaves this one to the
            // next window.
            Last::Words => progress.finished.is_none(),
            Last::Closing => true,
        };
        let endings = merge_eot
            .then_some(end)
            .into_iter()
            .chain(first..scores.len());
        let Some(best) = endings.reduce(|a, b| if scores[b] > scores[a] { b } else { a }) else {
            return eot;
        };
        let kept = scores[best];
        if merge_eot {
            scores[end] = f32::NEG_INFINITY;
        }
        scores[first..].fill(f32::NEG_INFINITY);
        scores[best] = kept;
        usize::from(kept.is_finite()) + if merge_eot { 0 } else { eot }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct InvalidScores;

impl InvalidScores {
    pub fn at(self, window_start: Frames, step: usize, row: usize) -> Error {
        Error::Scores {
            window_start,
            step,
            row,
        }
    }
}

/// Token ids index the scores.
pub(crate) fn index(token: u32) -> usize {
    token as usize
}
