//! Ranking a raw row or a sequence of vocabulary tiles under the same rules.

mod rules;
mod tiles;

use crate::BeamWidth;
use crate::kernels::{Isa, LogMass};
pub use rules::InvalidScores;
pub(crate) use rules::{Last, Progress, Rules, index};
pub(crate) use tiles::Tiles;

pub struct Ranked {
    /// Log of the total weight before the timestamp group competes with words.
    pub(crate) total: LogMass,
    /// Score and token id, ordered by decreasing score and then increasing id.
    pub best: Vec<(f32, u32)>,
}

impl std::fmt::Debug for Ranked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ranked").finish_non_exhaustive()
    }
}

/// Raw rows live in the decoder's reusable logits buffer.
#[derive(Debug)]
pub(crate) enum Output {
    Raw,
    Ranked(Result<Ranked, InvalidScores>),
}

/// A draw needs the raw distribution. Greedy and beam searches can
/// accept the candidates directly from the output product.
#[derive(Clone, Copy)]
pub enum Selection<'a> {
    Raw,
    Rank(RankRequest<'a>),
}

#[derive(Clone, Copy)]
pub struct RankRequest<'a> {
    pub(crate) rules: &'a Rules<'a>,
    pub(crate) progress: Progress,
    pub(crate) beam: BeamWidth,
}

/// The final tile contains the end token and all timestamps. On a raw
/// row it also contains every word.
#[derive(Debug, Default)]
struct Groups {
    max: f32,
    times: LogMass,
}

#[derive(Clone, Copy)]
pub(crate) struct Distribution {
    pub(crate) total: LogMass,
    timestamps_only: bool,
}

impl Rules<'_> {
    fn groups(&self, isa: Isa, first: usize, scores: &mut [f32], progress: &Progress) -> Groups {
        let (words, times) = self.mask_suffix(first, scores, progress);
        Groups {
            max: words.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            times: isa.log_mass(times),
        }
    }

    /// The whole row is one tile for prefill, scalar steps and temperature draws.
    pub(crate) fn restrict(
        &self,
        isa: Isa,
        scores: &mut [f32],
        progress: &Progress,
    ) -> Result<Distribution, InvalidScores> {
        let groups = self.groups(isa, 0, scores, progress);
        let words = &mut scores[..self.timestamps(0)];
        groups.normalise(isa.log_mass(words), words)
    }
}

impl Groups {
    /// Timestamps compete as a group. The normaliser still includes
    /// words when they lose, so the model's confidence is unchanged.
    fn normalise(&self, words: LogMass, tail: &mut [f32]) -> Result<Distribution, InvalidScores> {
        let total = words.join(self.times);
        if !total.is_finite() {
            return Err(InvalidScores);
        }
        let timestamps_only = self.times.relative_to(self.max) > 0.0;
        if timestamps_only {
            tail.fill(f32::NEG_INFINITY);
        }
        Ok(Distribution {
            total,
            timestamps_only,
        })
    }
}

impl RankRequest<'_> {
    fn count(&self) -> usize {
        // Even a tile of words can lose one candidate to repetition.
        // See the bound beside LONGEST_PHRASE in decoding/search.rs.
        if self.beam == BeamWidth::GREEDY {
            1
        } else {
            usize::from(self.beam.get()) + 1
        }
    }

    pub(crate) fn raw(&self, isa: Isa, scores: &mut [f32]) -> Result<Ranked, InvalidScores> {
        let distribution = self.rules.restrict(isa, scores, &self.progress)?;
        Ok(self.finish(distribution, 0, scores, std::iter::empty()))
    }

    fn finish(
        &self,
        distribution: Distribution,
        offset: usize,
        suffix: &mut [f32],
        prefix: impl Iterator<Item = (f32, u32)>,
    ) -> Ranked {
        let count = self.count();
        let endings = if self.beam == BeamWidth::GREEDY {
            0
        } else {
            self.rules.merge_endings(offset, suffix, &self.progress)
        };
        let mut best = Vec::with_capacity(count + endings + 1);
        // Apply the same cutoff to all words, even when the whole row is one tile.
        let end = self.rules.end_token(offset);
        let (words, rest) = suffix.split_at(end);
        if !distribution.timestamps_only {
            extend_best(&mut best, count, prefix);
            extend_best(&mut best, count, words.iter().copied().zip(ids(offset)));
        }
        extend_best(
            &mut best,
            count + endings,
            rest.iter().copied().zip(ids(offset + end)),
        );
        Ranked {
            total: distribution.total,
            best,
        }
    }
}

fn ids(offset: usize) -> std::ops::RangeFrom<u32> {
    u32::try_from(offset).expect("token id")..
}

/// Adapted from oxinfer's top_k. See THIRD-PARTY-NOTICES.md.
/// Tiles arrive in token order. Inserting after equals preserves the
/// lower token id on a tie, including across a tile boundary.
fn extend_best(best: &mut Vec<(f32, u32)>, count: usize, scores: impl Iterator<Item = (f32, u32)>) {
    let mut lowest = if best.len() == count {
        best[count - 1].0
    } else {
        f32::NEG_INFINITY
    };
    for (score, id) in scores {
        if score > lowest {
            let at = best.partition_point(|&(other, _)| other >= score);
            best.insert(at, (score, id));
            best.truncate(count);
            if best.len() == count {
                lowest = best[count - 1].0;
            }
        }
    }
}

#[cfg(test)]
mod tests;
