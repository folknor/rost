//! The output product can consume word tiles as soon as they finish.
//! Only raw requests need to reassemble the full row.

use super::{Groups, Output, Selection, extend_best, ids};
use crate::kernels::{Isa, Rows, VectorIsa, VectorProduct, with_floats};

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
    groups: Groups,
}

impl Tiles {
    /// Returns None when all rows need raw logits. The ordinary product
    /// can then write them directly to the destination.
    pub(crate) fn score(
        &mut self,
        product: VectorProduct<'_>,
        input: Rows<'_>,
        requests: &[Selection<'_>],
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
            product(offset, &mut tile.scores);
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
                        rank.ranking.count(),
                        scores.iter().copied().zip(ids(offset)),
                    );
                    row.groups.max = row.best.first().map_or(f32::NEG_INFINITY, |x| x.0);
                }
            }
        });

        Some(finish(product, tiles, requests, last * WORDS))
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

fn finish(
    product: VectorProduct<'_>,
    tiles: &mut [Tile],
    requests: &[Selection<'_>],
    offset: usize,
) -> Vec<Output> {
    let isa = product.reductions();
    let (suffix, words) = tiles.split_last_mut().expect("suffix");
    for (i, row) in suffix.rows.iter_mut().enumerate() {
        for tile in &*words {
            row.groups.max = row.groups.max.max(tile.rows[i].groups.max);
        }
    }
    product.pool().for_each_chunk(words, 1, &|_, tile| {
        for ((scores, row), request) in tile[0]
            .scores
            .as_chunks_mut::<WORDS>()
            .0
            .iter_mut()
            .zip(&suffix.rows)
            .zip(requests)
        {
            if matches!(request, Selection::Rank(_)) && row.groups.max.is_finite() {
                isa.relative(scores, row.groups.max);
            }
        }
    });
    let width = suffix.scores.len() / requests.len();
    let mut answers: Vec<_> = suffix
        .scores
        .chunks_exact_mut(width)
        .map(|tail| (tail, Output::Raw))
        .collect();
    product
        .pool()
        .for_each_chunk(&mut answers, 1, &|i, answer| {
            if let Selection::Rank(rank) = requests[i] {
                let (tail, out) = &mut answer[0];
                let groups = &suffix.rows[i].groups;
                let end = &mut tail[..rank.rules.timestamps(offset)];
                let sum = word_sum(isa, groups.max, words, i, end);
                let prefix = words
                    .iter()
                    .flat_map(|tile| tile.rows[i].best.iter().copied());
                let distribution = groups.normalise(Isa::Vector(isa), sum, end);
                *out = Output::Ranked(distribution.map(|d| rank.finish(d, offset, tail, prefix)));
            }
        });
    answers.into_iter().map(|(_, out)| out).collect()
}

/// Local log-sums cannot be added exactly. Continue the same eight
/// sums as log_sum_exp on a whole row, in token order.
fn word_sum(isa: VectorIsa, max: f32, tiles: &[Tile], i: usize, end: &[f32]) -> f32 {
    if !max.is_finite() {
        return max;
    }
    let mut lanes = [0.; 8];
    for tile in tiles {
        isa.accumulate(&tile.scores[i * WORDS..][..WORDS], &mut lanes);
    }
    with_floats(end.len(), |scores| {
        scores.copy_from_slice(end);
        isa.relative(scores, max);
        isa.accumulate(scores, &mut lanes);
    });
    lanes.iter().sum::<f32>().ln() + max
}
