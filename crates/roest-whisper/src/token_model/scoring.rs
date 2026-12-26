//! What a search asks about the scores of one row, and the one way to answer it.
//!
//! A row is reduced in units, one after another, and none of its scores is needed again once its unit
//! is done. So a thread that has just projected some units can throw their scores away, and what comes
//! out does not depend on who projected what. The units follow from the vocabulary alone, see [`Cut`].

mod rules;
mod tiles;
mod units;

use crate::BeamWidth;
use crate::kernels::{Isa, LogMass, Mass};
use crate::vocab::SpecialTokens;
pub use rules::InvalidScores;
pub(crate) use rules::{Last, Progress, Rules, index};
pub(crate) use tiles::{Question, Tiles};
use units::{Cut, Summary, Times};

#[derive(Clone)]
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

/// The answer to one [`Selection`], always of its kind.
pub enum Answer {
    Raw(Vec<f32>),
    Ranked(Result<Ranked, InvalidScores>),
    /// The probability that nobody speaks.
    NoSpeech(Result<f32, InvalidScores>),
}

impl std::fmt::Debug for Answer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Raw(_) => "Raw",
            Self::Ranked(_) => "Ranked",
            Self::NoSpeech(_) => "NoSpeech",
        })
    }
}

impl Answer {
    pub(crate) fn raw(&self) -> &[f32] {
        match self {
            Self::Raw(scores) => scores,
            _ => unreachable!("raw scores were asked for"),
        }
    }

    pub(crate) fn ranked(&self) -> Result<&Ranked, InvalidScores> {
        match self {
            Self::Ranked(ranked) => ranked.as_ref().map_err(|&error| error),
            _ => unreachable!("ranks were asked for"),
        }
    }

    pub(crate) fn no_speech(&self) -> Result<f32, InvalidScores> {
        match *self {
            Self::NoSpeech(probability) => probability,
            _ => unreachable!("the probability of silence was asked for"),
        }
    }
}

/// What is asked about a row of scores.
#[derive(Clone, Copy)]
pub enum Selection<'a> {
    /// All of them, which a draw needs.
    Raw,
    /// The likeliest tokens that may follow, for greedy and beam searches.
    Rank(RankRequest<'a>),
    /// The probability of the token for silence, out of all tokens.
    NoSpeech(&'a SpecialTokens),
}

#[derive(Clone, Copy)]
pub struct RankRequest<'a> {
    pub(crate) rules: &'a Rules<'a>,
    pub(crate) progress: Progress,
    pub(crate) beam: BeamWidth,
}

pub(crate) struct Distribution {
    pub(crate) total: LogMass,
    timestamps_only: bool,
}

impl Distribution {
    /// Weighs the timestamps against the rest of the units.
    ///
    /// Timestamps compete as a group. The normaliser still includes
    /// words when they lose, so the model's confidence is unchanged.
    fn of(
        words: impl Iterator<Item = Mass> + Clone,
        times: LogMass,
    ) -> Result<Self, InvalidScores> {
        let max = words
            .clone()
            .fold(f32::NEG_INFINITY, |max, unit| max.max(unit.max));
        let total = LogMass::of(words).join(times);
        if !total.is_finite() {
            return Err(InvalidScores);
        }
        Ok(Self {
            total,
            // One score against a sum that is never cut, so how the words are cut has no say in it.
            timestamps_only: times.relative_to(max) > 0.0,
        })
    }
}

impl Rules<'_> {
    /// What a temperature draws from: a whole raw row, with what may not follow masked.
    pub(crate) fn restrict(
        &self,
        isa: Isa,
        scores: &mut [f32],
        progress: &Progress,
    ) -> Result<Distribution, InvalidScores> {
        let cut = Cut::new(self.vocab.special());
        let mut times = LogMass::default();
        let mut words = Vec::with_capacity(cut.last() + 1);
        for (first, unit) in cut.units_mut(scores) {
            let (mass, group) = self.weigh(isa, cut, first, unit, progress);
            words.push(mass);
            times = group.unwrap_or(times);
        }
        let distribution = Distribution::of(words.iter().copied(), times)?;
        if distribution.timestamps_only {
            scores[..self.timestamps(0)].fill(f32::NEG_INFINITY);
        }
        Ok(distribution)
    }

    /// Masks a unit and gives the weight of what is left, and for the last unit that of the
    /// timestamps apart.
    fn weigh(
        &self,
        isa: Isa,
        cut: Cut,
        first: usize,
        scores: &mut [f32],
        progress: &Progress,
    ) -> (Mass, Option<LogMass>) {
        if first < cut.start(cut.last()) {
            self.mask_words(first, scores, progress);
            return (isa.mass(scores), None);
        }
        let (words, times) = self.mask_suffix(first, scores, progress);
        (isa.mass(words), Some(isa.log_mass(times)))
    }
}

impl RankRequest<'_> {
    fn count(&self) -> usize {
        // Even a unit of words can lose one candidate to repetition.
        // See the bound beside LONGEST_PHRASE in decoding/search.rs.
        if self.beam == BeamWidth::GREEDY {
            1
        } else {
            usize::from(self.beam.get()) + 1
        }
    }

    /// Ranks a whole row.
    #[cfg(test)]
    pub(crate) fn whole(&self, isa: Isa, scores: &[f32]) -> Result<Ranked, InvalidScores> {
        match Selection::Rank(*self).whole(isa, scores) {
            Answer::Ranked(ranked) => ranked,
            _ => unreachable!("ranks were asked for"),
        }
    }

    /// Takes in one unit, whose scores are free to be masked.
    fn reduce(&self, isa: Isa, cut: Cut, first: usize, scores: &mut [f32], into: &mut Summary) {
        let (mass, times) = self.rules.weigh(isa, cut, first, scores, &self.progress);
        into.masses.push(mass);
        let count = self.count();
        let Some(times) = times else {
            into.offer(count, mass.max, first, scores);
            return;
        };
        let end = self.rules.end_token(first);
        into.offer(count, mass.max, first, &scores[..end]);
        into.token = scores[end];
        let clip_end = self.beam != BeamWidth::GREEDY
            && self.rules.merge_clip_ends(first, scores, &self.progress);
        // The end token and the end of the clip get a place each on top of the count, so no more
        // timestamps than this can be among the best.
        let mut best = Vec::with_capacity(count + 3);
        let start = self.rules.timestamps(first);
        extend_best(
            &mut best,
            count + 2,
            scores[start..].iter().copied().zip(ids(first + start)),
        );
        into.times = Some(Times {
            mass: times,
            clip_end,
            best,
        });
    }

    /// Ranks a row from the summaries of all its units, which come in order.
    fn rank<'s>(
        &self,
        parts: impl Iterator<Item = &'s Summary> + Clone,
    ) -> Result<Ranked, InvalidScores> {
        let last = parts.clone().last().expect("the last unit");
        let times = last.times.as_ref().expect("the last unit has the times");
        let words = parts.clone().flat_map(|part| part.masses.iter().copied());
        let Distribution {
            total,
            timestamps_only,
        } = Distribution::of(words, times.mass)?;
        let count = self.count();
        let mut best = Vec::with_capacity(count + 3);
        if !timestamps_only {
            for part in parts {
                extend_best(&mut best, count, part.best.iter().copied());
            }
        }
        let end = (!timestamps_only && last.token.is_finite())
            .then(|| (last.token, self.rules.vocab.special().end_of_text));
        // An ending has its place because it is possible, whether or not it ends up among the best.
        let endings = if self.beam == BeamWidth::GREEDY {
            0
        } else {
            usize::from(times.clip_end) + usize::from(end.is_some())
        };
        let rest = end.into_iter().chain(times.best.iter().copied());
        extend_best(&mut best, count + endings, rest);
        Ok(Ranked { total, best })
    }
}

impl Selection<'_> {
    /// Where the vocabulary changes from words to the end token and to timestamps, for the questions
    /// that depend on it. Those that share a product have to agree on it.
    pub(crate) fn layout(&self) -> Option<[usize; 2]> {
        let special = self.special()?;
        Some([special.end_of_text, special.timestamp_begin].map(index))
    }

    fn special(&self) -> Option<&SpecialTokens> {
        match self {
            Self::Raw => None,
            Self::Rank(rank) => Some(rank.rules.vocab.special()),
            Self::NoSpeech(special) => Some(special),
        }
    }

    /// Takes in one unit, which starts at token `first`. The scores stay as they are for others who
    /// ask about the same row, and `masked` is a place for a copy.
    fn reduce(
        &self,
        isa: Isa,
        cut: Cut,
        first: usize,
        scores: &[f32],
        masked: &mut Vec<f32>,
        into: &mut Summary,
    ) {
        let last = first == cut.start(cut.last());
        match self {
            Self::Raw => {}
            // Nothing but masked words. Its row is projected all the same if the others need theirs: a
            // text closes a segment too seldom to pay for quantizing the input once more without it.
            Self::Rank(rank) if !last && !rank.progress.allows_words() => {}
            Self::Rank(rank) => {
                masked.clear();
                masked.extend_from_slice(scores);
                rank.reduce(isa, cut, first, masked, into);
            }
            Self::NoSpeech(special) => {
                into.masses.push(isa.mass(scores));
                if last {
                    into.token = scores[index(special.no_speech) - first];
                }
            }
        }
    }

    /// Answers from the summaries of all units, which come in order. Raw scores are not summed up.
    fn answer<'s>(&self, parts: impl Iterator<Item = &'s Summary> + Clone) -> Answer {
        match self {
            Self::Raw => unreachable!("raw scores have no summary"),
            Self::Rank(rank) => Answer::Ranked(rank.rank(parts)),
            Self::NoSpeech(_) => {
                let token = parts.clone().last().expect("the last unit").token;
                let total = LogMass::of(parts.flat_map(|part| part.masses.iter().copied()));
                let valid = total.is_finite();
                Answer::NoSpeech(valid.then(|| total.probability(token)).ok_or(InvalidScores))
            }
        }
    }

    /// Answers from a whole row, to the bit what comes of a row that is projected in units.
    pub(crate) fn whole(&self, isa: Isa, scores: &[f32]) -> Answer {
        let Some(special) = self.special() else {
            return Answer::Raw(scores.to_vec());
        };
        let cut = Cut::new(special);
        let mut summary = Summary::default();
        let mut masked = Vec::new();
        for (first, unit) in cut.units(scores) {
            self.reduce(isa, cut, first, unit, &mut masked, &mut summary);
        }
        self.answer(std::iter::once(&summary))
    }
}

fn ids(offset: usize) -> std::ops::RangeFrom<u32> {
    u32::try_from(offset).expect("token id")..
}

/// The score that another one has to beat to get into `best`.
fn lowest(best: &[(f32, u32)], count: usize) -> f32 {
    if best.len() == count {
        best[count - 1].0
    } else {
        f32::NEG_INFINITY
    }
}

/// Adapted from oxinfer's top_k. See THIRD-PARTY-NOTICES.md.
/// Equal scores arrive with increasing ids. Inserting after equals preserves the
/// lower token id on a tie, including across a unit boundary.
fn extend_best(best: &mut Vec<(f32, u32)>, count: usize, scores: impl Iterator<Item = (f32, u32)>) {
    let mut least = lowest(best, count);
    for (score, id) in scores {
        if score > least {
            let at = best.partition_point(|&(other, _)| other >= score);
            best.insert(at, (score, id));
            best.truncate(count);
            least = lowest(best, count);
        }
    }
}

#[cfg(test)]
mod tests;
