//! The units that a row of scores is reduced in.

use super::{extend_best, ids, index};
use crate::kernels::{LogMass, Mass, PANEL};
use crate::vocab::SpecialTokens;

/// Scores per unit of words, in whole panels of weights since the product cannot start inside one.
///
/// Each unit has a maximum and a sum of its own, so this is part of how the total is rounded. Small
/// units divide evenly between threads, and stay in the innermost cache with a few rows of them.
const WORDS: usize = 256;
const _: () = assert!(WORDS > 0 && WORDS.is_multiple_of(PANEL));

/// Where a vocabulary is cut: into units of [`WORDS`] tokens that are all words, and a last one with
/// the end token, the other special tokens and all timestamps.
///
/// The last unit stays whole. The timestamps are weighed against one word, and rounding a sum of parts
/// can turn that around and with it which kind of token follows. For the vocabularies of Whisper it has
/// at most 1690 tokens, less than the share of one of 16 threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cut {
    /// How many units come before the last.
    words: usize,
}

impl Cut {
    pub fn new(special: &SpecialTokens) -> Self {
        Self {
            words: index(special.end_of_text) / WORDS,
        }
    }

    /// For `width` scores that nothing is asked of but to be copied.
    pub fn plain(width: usize) -> Self {
        assert!(width > 0);
        Self {
            words: (width - 1) / WORDS,
        }
    }

    /// The number of the last unit.
    pub fn last(self) -> usize {
        self.words
    }

    /// The first token of a unit.
    pub fn start(self, unit: usize) -> usize {
        assert!(unit <= self.words);
        unit * WORDS
    }

    /// Where a unit ends in a row that ends at `end`.
    pub fn end(self, unit: usize, end: usize) -> usize {
        if unit == self.words {
            end
        } else {
            self.start(unit) + WORDS
        }
    }

    /// Divides the units from `first` on between `threads`, by how many tokens they have up to `end`.
    /// Nobody gets an empty range.
    pub fn shares(
        self,
        first: usize,
        end: usize,
        threads: usize,
    ) -> impl Iterator<Item = std::ops::Range<usize>> {
        let start = self.start(first);
        let width = end - start;
        let bound = move |thread: usize| {
            if thread == threads {
                self.words + 1
            } else {
                let at = start + width * thread / threads;
                ((at + WORDS / 2) / WORDS).clamp(first, self.words)
            }
        };
        (0..threads)
            .map(move |thread| bound(thread)..bound(thread + 1))
            .filter(|units| !units.is_empty())
    }

    /// The units of a whole row, each with its first token.
    pub fn units(self, row: &[f32]) -> impl Iterator<Item = (usize, &[f32])> {
        (0..=self.words).map(move |unit| {
            let start = self.start(unit);
            (start, &row[start..self.end(unit, row.len())])
        })
    }

    pub fn units_mut(self, row: &mut [f32]) -> impl Iterator<Item = (usize, &mut [f32])> {
        let (words, last) = row.split_at_mut(self.start(self.words));
        words
            .as_chunks_mut::<WORDS>()
            .0
            .iter_mut()
            .map(<[f32; WORDS]>::as_mut_slice)
            .chain([last])
            .enumerate()
            .map(move |(unit, scores)| (self.start(unit), scores))
    }
}

/// What one question needs of some units that follow each other.
#[derive(Default)]
pub(super) struct Summary {
    /// Of each unit, without the timestamps if they are weighed apart.
    pub masses: Vec<Mass>,
    /// The best words, as many as the question keeps.
    pub best: Vec<(f32, u32)>,
    /// The score of the one token that is asked for or treated by name, if the last unit is here: the
    /// end token, or the one for silence.
    pub token: f32,
    /// Only with the last unit.
    pub times: Option<Times>,
}

/// The timestamps that may follow.
pub(super) struct Times {
    pub mass: LogMass,
    /// Whether the best one that ends the clip stands for all of those.
    pub clip_end: bool,
    pub best: Vec<(f32, u32)>,
}

impl Summary {
    /// Forgets everything, and keeps the allocations that grow with the units.
    pub fn clear(&mut self) {
        self.masses.clear();
        self.best.clear();
        self.token = f32::NEG_INFINITY;
        self.times = None;
    }

    /// Takes the best of `scores` too, which come after all before. None is higher than `max`.
    pub fn offer(&mut self, count: usize, max: f32, first: usize, scores: &[f32]) {
        if max > super::lowest(&self.best, count) {
            let scores = scores.iter().copied().zip(ids(first));
            extend_best(&mut self.best, count, scores);
        }
    }
}

#[test]
fn shares_cover_all_units_in_order_and_evenly() {
    let special = SpecialTokens::for_vocab_size(51_865).expect("vocab");
    let cut = Cut::new(&special);
    assert_eq!(cut.start(cut.last()), 50_176);
    for end in [50_364, 51_000, 51_865] {
        for first in [0, cut.last()] {
            for threads in [1, 2, 6, 12, 16, 31, 64, 300] {
                let mut next = first;
                let mut widest = 0;
                for units in cut.shares(first, end, threads) {
                    assert_eq!(units.start, next);
                    next = units.end;
                    let width = cut.end(units.end - 1, end) - cut.start(units.start);
                    widest = widest.max(width);
                }
                assert_eq!(next, cut.last() + 1);
                let share = (end - cut.start(first)).div_ceil(threads);
                assert!(widest <= (share + WORDS).max(end - cut.start(cut.last())));
            }
        }
    }
}
