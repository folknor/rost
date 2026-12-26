//! Projects rows onto the vocabulary and answers what was asked about them, one unit at a time.

use std::ops::Range;

use super::units::{Cut, Summary};
use super::{Answer, Selection};
use crate::kernels::{Compute, Epilogue, Isa, Linear, Rows, unwritten};

/// Something asked about one of the projected rows. Several can ask about the same row.
#[derive(Clone, Copy)]
pub(crate) struct Question<'a> {
    pub row: usize,
    pub selection: Selection<'a>,
}

/// What the scoring computes in.
#[derive(Default)]
pub(crate) struct Tiles {
    shares: Vec<Share>,
    /// Whole rows, for kernels that cannot stop inside one.
    rows: Vec<f32>,
}

/// What one thread computes in, for the units that follow each other in its share.
#[derive(Default)]
struct Share {
    /// One unit of every row.
    scores: Vec<f32>,
    /// A copy of one row of it.
    masked: Vec<f32>,
    /// One for each question.
    summaries: Vec<Summary>,
}

struct Task<'a> {
    units: Range<usize>,
    share: &'a mut Share,
    /// The places of its units in each of the raw answers.
    raw: Vec<&'a mut [f32]>,
}

impl std::fmt::Debug for Tiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tiles").finish_non_exhaustive()
    }
}

/// The first `len` values of a buffer that only grows, for the caller to write.
fn part(buffer: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
    unwritten(&mut buffer[..len])
}

impl Tiles {
    /// Projects every row of `input` with `layer`, and answers the questions in their order. Raw
    /// scores go into the allocations in `kept`, one for each question that asks for them, whatever
    /// those hold and however long they are.
    pub(crate) fn score(
        &mut self,
        compute: &Compute,
        layer: &Linear,
        input: Rows<'_>,
        questions: &[Question<'_>],
        mut kept: Vec<Vec<f32>>,
    ) -> Vec<Answer> {
        let vocab = layer.weight.rows();
        for row in &mut kept {
            row.resize(vocab, 0.0);
            unwritten(row);
        }
        let Some(product) = compute.vector_product(layer) else {
            let rows = part(&mut self.rows, input.count() * vocab);
            compute.linear(layer, input, rows, Epilogue::Store);
            let mut kept = kept.into_iter();
            let answer = |question: &Question<'_>| {
                let row = &rows[question.row * vocab..][..vocab];
                if let Selection::Raw = question.selection {
                    let mut raw = kept.next().expect("one for each raw question");
                    raw.copy_from_slice(row);
                    return Answer::Raw(raw);
                }
                question.selection.whole(compute.isa(), row)
            };
            return questions.iter().map(answer).collect();
        };
        let isa = Isa::Vector(product.reductions());

        let mut special = questions.iter().filter_map(|q| q.selection.special());
        let cut = special.next().map_or_else(|| Cut::plain(vocab), Cut::new);
        let ranks = || {
            questions.iter().map(|q| match &q.selection {
                Selection::Rank(rank) => Some(rank),
                _ => None,
            })
        };
        // After the end of a segment comes no word, and then no question needs the scores of any. What
        // is left is one unit for one thread. That is a few steps of a greedy search, and rare in a beam,
        // where all texts have to close a segment together.
        let closing = ranks().all(|rank| rank.is_some_and(|rank| !rank.progress.allows_words()));
        let first = if closing { cut.last() } else { 0 };
        // The last timestamp that may follow any of the texts, if nothing asks for all scores.
        let limit = |rank: &super::RankRequest<'_>| rank.rules.limit(&rank.progress);
        let end = ranks()
            .map(|rank| rank.map_or(vocab, limit))
            .max()
            .map_or(vocab, |limit| limit.min(vocab));

        let mut rest: Vec<&mut [f32]> = kept.iter_mut().map(Vec::as_mut_slice).collect();

        let shares: Vec<_> = cut.shares(first, end, product.pool().threads()).collect();
        if self.shares.len() < shares.len() {
            self.shares.resize_with(shares.len(), Share::default);
        }
        let mut tasks: Vec<_> = shares
            .into_iter()
            .zip(&mut self.shares)
            .map(|(units, share)| {
                share
                    .summaries
                    .resize_with(questions.len(), Summary::default);
                let width = cut.end(units.end - 1, end) - cut.start(units.start);
                let raw = rest.iter_mut().map(|row| {
                    let row = row.split_off_mut(..width);
                    row.expect("a raw row has all scores")
                });
                Task {
                    raw: raw.collect(),
                    units,
                    share,
                }
            })
            .collect();
        assert!(
            rest.iter().all(|row| row.is_empty()),
            "a raw row without all its scores"
        );
        product.logits(input, &mut tasks, |_, task, product| {
            let Task { units, share, raw } = task;
            let Share {
                scores,
                masked,
                summaries,
            } = &mut **share;
            summaries.iter_mut().for_each(Summary::clear);
            let start = cut.start(units.start);
            for unit in units.clone() {
                let first = cut.start(unit);
                let width = cut.end(unit, end) - first;
                let scores = part(scores, width * input.count());
                product(first, scores);
                let mut raw = raw.iter_mut();
                for (question, summary) in questions.iter().zip(&mut *summaries) {
                    let row = &scores[question.row * width..][..width];
                    if let Selection::Raw = question.selection {
                        let to = raw.next().expect("one for each raw question");
                        to[first - start..][..width].copy_from_slice(row);
                    } else {
                        let selection = &question.selection;
                        selection.reduce(isa, cut, first, row, masked, summary);
                    }
                }
            }
        });

        let used = tasks.len();
        drop(tasks);
        let shares = &self.shares[..used];
        let mut kept = kept.into_iter();
        let answer = |(i, question): (usize, &Question<'_>)| match question.selection {
            Selection::Raw => Answer::Raw(kept.next().expect("one for each raw question")),
            selection => selection.answer(shares.iter().map(|share| &share.summaries[i])),
        };
        questions.iter().enumerate().map(answer).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::tests::{bits, compute, floats};
    use crate::token_model::scoring::{Last, Progress, RankRequest, Rules};
    use crate::token_model::{Ranked, Window};
    use crate::vocab::{SpecialTokens, Vocab};
    use crate::{BeamWidth, ContextLength, Frames};

    fn full_window() -> Window {
        Window {
            start: Frames::ZERO,
            length: ContextLength::FULL,
            remaining: Frames::new(3000),
        }
    }

    /// Gives every row the same scores.
    fn constant(compute: &Compute, scores: Vec<f32>) -> Linear {
        let zeros = vec![0.0; scores.len()];
        Linear {
            weight: compute.matrix_f32(zeros.len(), 1, &zeros).expect("matrix"),
            bias: Some(scores),
        }
    }

    /// One question about each of the rows, which are one value wide.
    fn score(
        compute: &Compute,
        layer: &Linear,
        x: &[f32],
        selections: &[Selection<'_>],
    ) -> Vec<Answer> {
        let questions: Vec<_> = (0..)
            .zip(selections)
            .map(|(row, &selection)| Question { row, selection })
            .collect();
        let input = Rows::dense(x, 1);
        Tiles::default().score(compute, layer, input, &questions, Vec::new())
    }

    #[test]
    fn timestamp_mass_beats_the_best_word_on_whole_and_tiled_rows() {
        let size = 51_865;
        let special = SpecialTokens::for_vocab_size(size).expect("vocab");
        let vocab = Vocab::scripted(Vec::new(), special);
        let rules = Rules::new(&vocab, full_window(), true, false);
        let request = RankRequest {
            rules: &rules,
            progress: Progress {
                last: Last::Words,
                ..Progress::default()
            },
            beam: BeamWidth::GREEDY,
        };
        let first = rules.timestamps(0) + 1;
        for isa in Isa::all() {
            let compute = compute(isa, 2);
            let check = |scores: Vec<f32>, winner: usize, expected: f64| {
                let verify = |ranked: &Ranked| {
                    let (score, token) = ranked.best[0];
                    assert_eq!(token, u32::try_from(winner).expect("id"));
                    assert!((ranked.total.log_probability(score) - expected).abs() < 1e-7);
                };
                verify(&request.whole(isa, &scores).expect("valid"));
                let layer = constant(&compute, scores);
                let answers = score(&compute, &layer, &[1.0], &[Selection::Rank(request)]);
                verify(answers[0].ranked().expect("valid"));
            };

            let mut scores = vec![-100.0_f32; size];
            scores[1] = 0.000_003;
            let times = 1.0 + 187.0 * (-17.0_f64).exp();
            let word = f64::from(scores[1]).exp();
            assert!(times > word);
            for j in 0..=187 {
                scores[first + 8 * j] = -17.0;
            }
            for winner in [first, first + 8 * 187] {
                scores[winner] = 0.0;
                check(scores.clone(), winner, -(word + times).ln());
                scores[winner] = -17.0;
            }
            for offset in [0.0, 16_777_216.0, f32::MAX, f32::MIN] {
                let mut scores = vec![f32::NEG_INFINITY; size];
                scores[1] = offset;
                scores[first..=first + 1].fill(offset);
                check(scores, first, -3.0_f64.ln());
            }
        }
    }

    /// Several questions about one row, in any order, and each row with scores of its own.
    #[test]
    fn questions_get_the_answers_of_their_own_row() {
        let size = 51865;
        let special = SpecialTokens::for_vocab_size(size).expect("vocab");
        let vocab = Vocab::scripted(vec![b"a".to_vec(); 10], special);
        let rules = Rules::new(&vocab, full_window(), true, false);
        let rank = |last| {
            Selection::Rank(RankRequest {
                rules: &rules,
                progress: Progress {
                    last,
                    ..Progress::default()
                },
                beam: BeamWidth::new(3).expect("width"),
            })
        };
        let (words, closing) = (rank(Last::Words), rank(Last::Closing));
        let silence = Selection::NoSpeech(&special);
        let question = |(row, selection)| Question { row, selection };
        let questions = [
            (2, words),
            (0, closing),
            (0, silence),
            (0, Selection::Raw),
            (0, words),
            (3, Selection::Raw),
            (1, closing),
            (4, silence),
        ]
        .map(question);
        let x = [1.0, 2.0, -3.0, -4.0, 5.0];
        for (isa, threads) in Isa::all().flat_map(|isa| [1, 3, 16].map(|n| (isa, n))) {
            let compute = compute(isa, threads);
            let layer = floats(&compute, size, 1);
            let input = Rows::dense(&x, 1);
            let mut rows = vec![0.0; size * x.len()];
            compute.linear(&layer, input, &mut rows, Epilogue::Store);
            let mut tiles = Tiles::default();
            // What is left from other questions says nothing about the next.
            for questions in [
                &questions[..],
                &questions[6..7],
                &questions[2..],
                &questions,
            ] {
                // Allocations that are empty, too long and too short.
                let raw = questions.iter().filter(|q| q.selection.special().is_none());
                let kept = raw.zip([0, size + 9, 3]).map(|(_, len)| vec![7.0; len]);
                let kept: Vec<_> = kept.collect();
                let run = || tiles.score(&compute, &layer, input, questions, kept);
                let answers = compute.pool().region(run);
                assert_eq!(answers.len(), questions.len());
                for (question, got) in questions.iter().zip(answers) {
                    let row = &rows[question.row * size..][..size];
                    let expected = question.selection.whole(isa, row);
                    match (expected, got) {
                        (Answer::Raw(expected), Answer::Raw(got)) => {
                            assert_eq!(bits(&expected), bits(&got));
                        }
                        (Answer::Ranked(Ok(expected)), Answer::Ranked(Ok(got))) => {
                            assert_eq!(got.total.to_bits(), expected.total.to_bits());
                            assert_eq!(got.best, expected.best);
                        }
                        (Answer::NoSpeech(Ok(expected)), Answer::NoSpeech(Ok(got))) => {
                            assert_eq!(got.to_bits(), expected.to_bits());
                        }
                        _ => panic!("another kind of answer"),
                    }
                }
            }
        }
    }

    /// A unit where nothing is a number must not pass for one where every word is masked, whatever
    /// the other units and the timestamps hold.
    #[test]
    fn a_unit_of_invalid_scores_is_an_error() {
        let size = 51865;
        let special = SpecialTokens::for_vocab_size(size).expect("vocab");
        let vocab = Vocab::scripted(vec![b"a".to_vec(); 10], special);
        let rules = Rules::new(&vocab, full_window(), true, false);
        let request = RankRequest {
            rules: &rules,
            progress: Progress {
                last: Last::Words,
                ..Progress::default()
            },
            beam: BeamWidth::GREEDY,
        };
        let times = rules.timestamps(0);
        for isa in Isa::all() {
            let compute = compute(isa, 2);
            for (invalid, others) in [
                (0..256, 0..0),
                (0..256, 768..1024),
                (768..1024, 0..256),
                (768..1024, times + 1..size),
                (times + 1..size, 0..256),
            ] {
                let mut bias = vec![f32::NEG_INFINITY; size];
                bias[others].fill(1.0);
                bias[invalid.clone()].fill(f32::NAN);
                assert!(request.whole(isa, &bias).is_err());
                let layer = constant(&compute, bias);
                let answers = score(&compute, &layer, &[1.0], &[Selection::Rank(request)]);
                assert!(answers[0].ranked().is_err(), "{isa:?}, {invalid:?}");
            }
        }
    }
}
