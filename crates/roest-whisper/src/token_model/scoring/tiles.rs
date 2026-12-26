//! The output product can consume word tiles as soon as they finish.
//! Only raw requests need to reassemble the full row.

use super::{Groups, Output, Selection, Words, extend_best, ids};
use crate::kernels::{Isa, PANEL, Rows, VectorProduct, unwritten};

/// Scores per tile, in whole panels of weights since the product cannot start inside one.
const WORDS: usize = 1024;
const _: () = assert!(WORDS > 0 && WORDS.is_multiple_of(PANEL));

#[derive(Default)]
pub(crate) struct Tiles(Vec<Tile>);

#[derive(Default)]
struct Tile {
    scores: Vec<f32>,
    rows: Vec<Summary>,
}

#[derive(Default)]
struct Summary {
    best: Vec<(f32, u32)>,
    groups: Groups,
}

impl std::fmt::Debug for Tiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tiles").finish_non_exhaustive()
    }
}

impl Tiles {
    /// Answers each request from the row of `input` with its number. A row that was asked for raw goes
    /// to its place in `logits`, which has room for all of them. What is in the places of the others
    /// means nothing.
    ///
    /// Returns None when all rows need raw logits. The ordinary product
    /// can then write them directly to the destination.
    pub(crate) fn score(
        &mut self,
        product: VectorProduct<'_>,
        input: Rows<'_>,
        requests: &[Selection<'_>],
        logits: &mut [f32],
    ) -> Option<Vec<Output>> {
        let rank = requests.iter().find_map(|request| match request {
            Selection::Raw => None,
            Selection::Rank(rank) => Some(rank),
        })?;
        assert_eq!(input.count(), requests.len());
        let isa = product.reductions();
        let vocab = product.rows();
        // Only the prefix has fixed-width tiles. The suffix starts in
        // the tile containing EOT and grows through the last timestamp.
        let last = rank.rules.end_token(0) / WORDS;
        let first = if requests
            .iter()
            .all(|r| matches!(r, Selection::Rank(rank) if !rank.progress.allows_words()))
        {
            last
        } else {
            0
        };
        let after = requests
            .iter()
            .map(|r| match r {
                Selection::Raw => vocab,
                Selection::Rank(rank) => rank.rules.limit(&rank.progress),
            })
            .max()?
            .min(vocab);
        self.0.resize_with(last + 1, Tile::default);
        let tiles = &mut self.0[first..=last];
        product.logits(input, tiles, |i, tile, product| {
            let offset = (first + i) * WORDS;
            let suffix = first + i == last;
            let size = if suffix { after - offset } else { WORDS };
            tile.scores.resize(size * requests.len(), 0.0);
            product(offset, unwritten(&mut tile.scores));
            tile.rows.resize_with(requests.len(), Summary::default);
            for ((scores, row), request) in tile
                .scores
                .chunks_exact_mut(size)
                .zip(&mut tile.rows)
                .zip(requests)
            {
                let Selection::Rank(rank) = request else {
                    continue;
                };
                if suffix {
                    row.groups =
                        rank.rules
                            .groups(Isa::Vector(isa), offset, scores, &rank.progress);
                } else {
                    rank.rules.mask_words(offset, scores, &rank.progress);
                    row.best.clear();
                    extend_best(
                        &mut row.best,
                        rank.count(),
                        scores.iter().copied().zip(ids(offset)),
                    );
                    row.groups.max = row.best.first().map_or(f32::NEG_INFINITY, |x| x.0);
                }
            }
        });

        // A sampling search sharing products with a beam search still needs its raw row for the
        // temperature draw. One such row is enough for the tiles to cover the whole vocabulary.
        for (i, request) in requests.iter().enumerate() {
            if !matches!(request, Selection::Raw) {
                continue;
            }
            let mut row = &mut logits[i * vocab..][..vocab];
            for tile in &*tiles {
                let width = tile.scores.len() / requests.len();
                let (out, rest) = row.split_at_mut(width);
                out.copy_from_slice(&tile.scores[i * width..][..width]);
                row = rest;
            }
            assert!(row.is_empty(), "a raw row without all its scores");
        }
        Some(finish(product, tiles, requests, last * WORDS))
    }
}

/// Ranks each row from its summaries and the scores of its tiles. Only the suffix of a ranked row
/// changes on the way, so raw rows stay as they are.
fn finish(
    product: VectorProduct<'_>,
    tiles: &mut [Tile],
    requests: &[Selection<'_>],
    offset: usize,
) -> Vec<Output> {
    let isa = Isa::Vector(product.reductions());
    let (suffix, words) = tiles.split_last_mut().expect("suffix");
    let words = &*words;
    let width = suffix.scores.len() / requests.len();
    let mut answers: Vec<_> = suffix
        .scores
        .chunks_exact_mut(width)
        .map(|tail| (tail, Output::Raw))
        .collect();
    product
        .pool()
        .for_each_chunk(&mut answers, 1, &|i, answer| {
            let Selection::Rank(rank) = requests[i] else {
                return;
            };
            let (tail, out) = &mut answer[0];
            let prefix = words.iter().map(|tile| Words {
                scores: &tile.scores[i * WORDS..][..WORDS],
                max: tile.rows[i].groups.max,
                best: &tile.rows[i].best,
            });
            let groups = &suffix.rows[i].groups;
            *out = Output::Ranked(rank.finish(isa, groups, offset, tail, prefix));
        });
    answers.into_iter().map(|(_, out)| out).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::tests::{bits, compute, floats};
    use crate::kernels::{Epilogue, Linear};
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

    #[test]
    fn timestamp_mass_beats_the_best_word_on_raw_and_tiled_rows() {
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
            let check = |mut scores: Vec<f32>, winner: usize, expected: f64| {
                let verify = |ranked: &Ranked| {
                    let (score, token) = ranked.best[0];
                    assert_eq!(token, u32::try_from(winner).expect("id"));
                    assert!((ranked.total.log_probability(score) - expected).abs() < 1e-7);
                };
                if let Isa::Vector(_) = isa {
                    let layer = Linear {
                        weight: compute
                            .matrix_f32(size, 1, &vec![0.; size])
                            .expect("matrix"),
                        bias: Some(scores.clone()),
                    };
                    let product = compute.vector_product(&layer).expect("vector kernel");
                    let input = Rows::dense(&[1.0], 1);
                    let answers = Tiles::default()
                        .score(product, input, &[Selection::Rank(request)], &mut [])
                        .expect("rank");
                    let Output::Ranked(answer) = &answers[0] else {
                        panic!("expected ranked scores");
                    };
                    verify(answer.as_ref().expect("valid"));
                }
                verify(&request.raw(isa, &mut scores).expect("valid"));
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

    #[test]
    fn rows_with_different_scores_keep_to_their_own_tiles() {
        let size = 51865;
        let special = SpecialTokens::for_vocab_size(size).expect("vocab");
        let vocab = Vocab::scripted(vec![b"a".to_vec(); 10], special);
        let rules = Rules::new(&vocab, full_window(), true, false);
        let rank = Selection::Rank(RankRequest {
            rules: &rules,
            progress: Progress {
                last: Last::Words,
                ..Progress::default()
            },
            beam: BeamWidth::GREEDY,
        });
        let requests = [rank, Selection::Raw, rank, Selection::Raw, rank];
        let x = [1.0, 2.0, -3.0, -4.0, 5.0];
        for isa in Isa::all().filter(|isa| matches!(isa, Isa::Vector(_))) {
            let compute = compute(isa, 3);
            let layer = floats(&compute, size, 1);
            let input = Rows::dense(&x, 1);
            let mut rows = vec![0.0; size * x.len()];
            compute.linear(&layer, input, &mut rows, Epilogue::Store);
            let product = compute.vector_product(&layer).expect("vector kernel");
            let mut logits = vec![0.0; rows.len()];
            let answers = Tiles::default()
                .score(product, input, &requests, &mut logits)
                .expect("ranks");
            for (i, (row, answer)) in rows.chunks_exact_mut(size).zip(answers).enumerate() {
                match (requests[i], answer) {
                    (Selection::Rank(rank), Output::Ranked(got)) => {
                        let expected = rank.raw(isa, row).expect("valid");
                        let got = got.expect("valid");
                        assert_eq!(got.total.to_bits(), expected.total.to_bits());
                        assert_eq!(got.best, expected.best);
                    }
                    (Selection::Raw, Output::Raw) => {
                        assert_eq!(bits(&logits[i * size..][..size]), bits(row));
                    }
                    _ => panic!("wrong row kind"),
                }
            }
        }
    }

    /// A tile where nothing is a number must not pass for one where every word is masked, whatever
    /// the other tiles and the timestamps hold.
    #[test]
    fn a_tile_of_invalid_scores_is_an_error() {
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
        for isa in Isa::all().filter(|isa| matches!(isa, Isa::Vector(_))) {
            let compute = compute(isa, 2);
            for (invalid, others) in [
                (0..WORDS, 0..0),
                (0..WORDS, 3 * WORDS..4 * WORDS),
                (3 * WORDS..4 * WORDS, 0..WORDS),
                (3 * WORDS..4 * WORDS, times + 1..size),
                (times + 1..size, 0..WORDS),
            ] {
                let mut bias = vec![f32::NEG_INFINITY; size];
                bias[others].fill(1.0);
                bias[invalid.clone()].fill(f32::NAN);
                let mut raw = bias.clone();
                let layer = Linear {
                    weight: compute
                        .matrix_f32(size, 1, &vec![0.0; size])
                        .expect("matrix"),
                    bias: Some(bias),
                };
                let product = compute.vector_product(&layer).expect("vector kernel");
                let answers = Tiles::default()
                    .score(
                        product,
                        Rows::dense(&[1.0], 1),
                        &[Selection::Rank(request)],
                        &mut [],
                    )
                    .expect("a ranked request");
                assert!(
                    matches!(answers[..], [Output::Ranked(Err(_))]),
                    "{isa:?}, {invalid:?}"
                );
                assert!(request.raw(isa, &mut raw).is_err());
            }
        }
    }
}
