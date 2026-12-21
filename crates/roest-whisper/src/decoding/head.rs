//! Fixed vocabulary tiles for greedy and beam search.

use super::rules::{InvalidScores, Last, Progress, Rules, index};
use super::search::extend_best;
use crate::kernels::{Compute, Isa, Linear, Rows, accumulate, relative, with_floats};

pub(super) struct Ranked {
    pub total: f32,
    pub best: Vec<(f32, u32)>,
}

/// Optional decoder work for one live row. Models that only supply
/// raw logits can use the default TokenModel implementation.
pub struct Selection<'a> {
    pub(super) rules: &'a Rules<'a>,
    pub(crate) isa: Isa,
    pub(super) progress: Progress,
    pub(super) width: usize,
    pub(super) answer: &'a mut Option<Result<Ranked, InvalidScores>>,
}

const WORDS: usize = 1024;

#[derive(Default, Debug)]
pub(crate) struct Tiles(Vec<Tile>);

#[derive(Default, Debug)]
struct Tile {
    scores: Vec<f32>,
    rows: Vec<Summary>,
}

#[derive(Default, Debug)]
struct Summary {
    best: Vec<(f32, u32)>,
    max: f32,
    times: f32,
}

impl Selection<'_> {
    fn count(&self) -> usize {
        if self.width == 1 { 1 } else { self.width + 1 }
    }

    pub(crate) fn sampling(&self) -> bool {
        self.width == 0
    }
}

impl Tiles {
    pub(crate) fn score(
        &mut self,
        compute: &Compute,
        layer: &Linear,
        input: Rows<'_>,
        requests: &mut [Selection<'_>],
    ) {
        assert_eq!(input.count(), requests.len());
        let isa = compute.isa();
        let vocab = layer.weight.rows();
        // One suffix contains the end token and every timestamp. They
        // must compete together after the timestamp rule has run.
        let last = index(requests[0].rules.end_of_text()) / WORDS;
        let first = if requests
            .iter()
            .all(|r| !r.sampling() && r.progress.last == Last::Closing)
        {
            last
        } else {
            0
        };
        let after = requests
            .iter()
            .map(|r| {
                if r.sampling() {
                    vocab
                } else {
                    r.rules.limit(&r.progress)
                }
            })
            .max()
            .expect("live rows")
            .min(vocab);
        self.0.resize_with(last + 1, Tile::default);
        let tiles = &mut self.0[first..=last];
        compute.logits(layer, input, tiles, |i, tile, product| {
            let offset = (first + i) * WORDS;
            let size = if first + i == last {
                after - offset
            } else {
                WORDS
            };
            tile.scores.resize(size * requests.len(), 0.0);
            product(offset, &mut tile.scores);
            tile.rows.resize_with(requests.len(), Summary::default);
            for ((scores, row), r) in tile
                .scores
                .chunks_exact_mut(size)
                .zip(&mut tile.rows)
                .zip(&*requests)
            {
                if r.sampling() {
                    continue;
                }
                if first + i == last {
                    let (words, times) = r.rules.mask_suffix(offset, scores, &r.progress);
                    row.times = isa.log_sum_exp(times);
                    row.max = words.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                } else {
                    r.rules.mask_words(offset, scores, &r.progress);
                    row.best.clear();
                    extend_best(
                        &mut row.best,
                        r.count(),
                        scores.iter().copied().zip(ids(offset)),
                    );
                    row.max = row.best.first().map_or(f32::NEG_INFINITY, |x| x.0);
                }
            }
        });

        let (suffix, words) = tiles.split_last_mut().expect("suffix");
        for (i, row) in suffix.rows.iter_mut().enumerate() {
            for tile in &*words {
                row.max = row.max.max(tile.rows[i].max);
            }
        }
        // Local log-sums cannot be rescaled and added exactly. Exponentiate
        // against the row maximum, then continue the original eight sums in
        // token order. The tile buffers become powers and are reused next step.
        compute.pool().for_each_chunk(words, 1, &|_, tile| {
            for ((scores, row), r) in tile[0]
                .scores
                .as_chunks_mut::<WORDS>()
                .0
                .iter_mut()
                .zip(&suffix.rows)
                .zip(&*requests)
            {
                if !r.sampling() && row.max.is_finite() {
                    relative(isa, scores, row.max);
                }
            }
        });
        let offset = last * WORDS;
        let width = after - offset;
        compute.pool().for_each_chunk(requests, 1, &|i, r| {
            let r = &mut r[0];
            if !r.sampling() {
                let tail = &suffix.scores[i * width..][..width];
                *r.answer = Some(r.finish(isa, i, words, &suffix.rows[i], offset, tail));
            }
        });
    }

    /// A sampling search sharing products with a beam search still
    /// needs its raw row for the temperature draw.
    pub(crate) fn raw(&self, i: usize, out: &mut [f32]) {
        for (n, tile) in self.0.iter().enumerate() {
            let width = tile.scores.len() / tile.rows.len();
            out[n * WORDS..][..width].copy_from_slice(&tile.scores[i * width..][..width]);
        }
    }
}

fn ids(offset: usize) -> std::ops::RangeFrom<u32> {
    u32::try_from(offset).expect("token id")..
}

impl Selection<'_> {
    fn finish(
        &self,
        isa: Isa,
        i: usize,
        tiles: &[Tile],
        row: &Summary,
        offset: usize,
        suffix: &[f32],
    ) -> Result<Ranked, InvalidScores> {
        let times = self.rules.timestamps() - offset;
        let mut best = Vec::with_capacity(self.count() + 1);
        let stamps_only = row.times > row.max;
        let mut lanes = [0.; 8];
        if row.max.is_finite() {
            for tile in tiles {
                accumulate(isa, &tile.scores[i * WORDS..][..WORDS], &mut lanes);
                if !stamps_only {
                    extend_best(&mut best, self.count(), tile.rows[i].best.iter().copied());
                }
            }
            with_floats(times, |end| {
                end.copy_from_slice(&suffix[..times]);
                relative(isa, end, row.max);
                accumulate(isa, end, &mut lanes);
            });
        }
        let words = if row.max.is_finite() {
            lanes.iter().sum::<f32>().ln() + row.max
        } else {
            row.max
        };
        let total = isa.log_sum_exp(&[words, row.times]);
        if !total.is_finite() {
            return Err(InvalidScores);
        }
        with_floats(suffix.len(), |tail| {
            tail.copy_from_slice(suffix);
            if stamps_only {
                tail[..times].fill(f32::NEG_INFINITY);
            }
            if self.width > 1 {
                self.rules.merge_endings(offset, tail, &self.progress);
            }
            extend_best(
                &mut best,
                self.count(),
                tail.iter().copied().zip(ids(offset)),
            );
        });
        Ok(Ranked { total, best })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TranscribeOptions;
    use crate::decoding::Window;
    use crate::kernels::{Epilogue, Level, Matrix};
    use crate::vocab::{SpecialTokens, Vocab};
    use std::num::NonZeroUsize;

    #[test]
    fn tiles_match_raw_probabilities_and_ties_including_mixed_draws() {
        const N: usize = 51865;
        let special = SpecialTokens::for_vocab_size(N).expect("vocab");
        let mut pieces = vec![b"a".to_vec(); 2050];
        pieces[1023] = b"(".to_vec();
        pieces[1024] = b" ".to_vec();
        let vocab = Vocab::new(pieces, special);
        let window = Window {
            start: 0,
            encoded: 2600,
            remaining: 2181,
        };
        let rules = Rules::new(
            &vocab,
            &TranscribeOptions::new(crate::Language::NORWEGIAN),
            window,
        );
        let mut bias: Vec<_> = (0..N)
            .map(|i| f32::from(u8::try_from(i % 193).expect("byte")) / 31.)
            .collect();
        for id in [
            1,
            1023,
            1024,
            2047,
            4096,
            index(special.end_of_text),
            index(special.timestamp_begin) + 1200,
        ] {
            bias[id] = 12.;
        }
        for isa in Isa::all().filter(|isa| isa.level() != Level::Scalar) {
            let layer = Linear {
                weight: Matrix::from_f32(isa, N, 1, &vec![0.; N]).expect("matrix"),
                bias: Some(bias.clone()),
            };
            for threads in [1, 6] {
                let c =
                    Compute::new(isa, NonZeroUsize::new(threads).expect("threads")).expect("pool");
                let mut tiles = Tiles::default();
                for cases in [
                    vec![
                        (Last::Words, 5),
                        (Last::Opening, 1),
                        (Last::Nothing, 5),
                        (Last::Closing, 5),
                        (Last::Words, 0),
                    ],
                    vec![(Last::Closing, 5)],
                    vec![(Last::Opening, 5), (Last::Words, 1)],
                ] {
                    let x = vec![1.; cases.len()];
                    let input = Rows::dense(&x, 1);
                    let mut raw = vec![0.; N * x.len()];
                    c.linear(&layer, input, &mut raw, Epilogue::Store);
                    let mut answers: Vec<_> = cases.iter().map(|_| None).collect();
                    let mut requests: Vec<_> = cases
                        .iter()
                        .zip(&mut answers)
                        .map(|(&(last, width), answer)| Selection {
                            rules: &rules,
                            isa,
                            progress: Progress {
                                last,
                                time: 10,
                                finished: None,
                            },
                            width,
                            answer,
                        })
                        .collect();
                    c.pool()
                        .region(|| tiles.score(&c, &layer, input, &mut requests));
                    for (i, (r, row)) in requests
                        .iter_mut()
                        .zip(raw.as_chunks_mut::<N>().0.iter_mut())
                        .enumerate()
                    {
                        if r.sampling() {
                            let mut got = vec![0.; N];
                            tiles.raw(i, &mut got);
                            assert_eq!(row.as_slice(), got);
                            continue;
                        }
                        let total = rules.restrict(isa, row, &r.progress).expect("total");
                        if r.width > 1 {
                            rules.merge_endings(0, row, &r.progress);
                        }
                        let mut best = Vec::new();
                        extend_best(&mut best, r.count(), row.iter().copied().zip(0..));
                        let got = r.answer.take().expect("ranked").expect("valid");
                        assert_eq!(total.to_bits(), got.total.to_bits());
                        assert_eq!(best, got.best);
                    }
                }
            }
        }
    }
}
