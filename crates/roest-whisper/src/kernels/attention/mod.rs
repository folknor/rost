//! Scaled dot-product attention.

mod decoder;
mod encoder;
mod scalar;
mod wide;

use super::buffer::{self, LINE};
use super::key_values::{Seen, Shape, Source};
use super::micro::{
    Panel, Unit, exp, float_tiles, highest_lane, maximum, powers, scale_scores, score_tiles,
    softmax_body, softmax_scaled, store_part, total,
};
use super::simd::{LANES, Simd, entry};
use super::{Compute, Isa, RowLayout, Rows, Run, Schedule, VectorIsa, WindowHeads};
pub(super) use encoder::heads;

/// Queries that go over the same keys and values together, at most.
const ATTENTION_BLOCK: usize = Schedule::DEFAULT.decoder_queries;
#[cfg(test)]
pub(crate) use decoder::WHOLE;
pub(crate) use encoder::POSITIONS;

impl Compute {
    fn check_runs(&self, queries: Rows<'_>, runs: &[Run<'_>]) {
        let total = runs
            .iter()
            .fold(0usize, |sum, run| sum.saturating_add(run.queries));
        assert_eq!(total, queries.count(), "runs do not cover the queries");
        // So that the threads can divide the rows of all runs by heads.
        let heads = runs.first().map(|run| run.shape.heads);
        for run in runs {
            assert!(run.shape.accepts(self), "incompatible cache layout");
            assert_eq!(run.shape.state(), queries.width());
            assert_eq!(Some(run.shape.heads), heads);
        }
    }
}

/// The strips of one query in sums that are `[strip][query]`. The last one can be
/// longer than what is left of the value.
#[inline(always)]
fn strips_of(
    sums: &[[f32; LINE]],
    queries: usize,
    query: usize,
) -> impl Iterator<Item = &[f32; LINE]> {
    sums[query..].iter().step_by(queries)
}

/// What the scores of a head `width` wide are multiplied by.
fn scale_of(width: usize) -> f32 {
    // Model head widths are at most a few thousand.
    #[allow(clippy::cast_precision_loss)]
    let width = width as f32;
    1.0 / width.sqrt()
}

impl Compute {
    /// Multi-head scaled dot-product attention. Runs cover the query rows in order.
    /// Each specifies the keys and values seen by its rows, with the same head shape throughout.
    pub fn attention(&self, queries: Rows<'_>, runs: &[Run<'_>], out: &mut [f32]) {
        self.attention_blocks(
            queries,
            runs,
            out,
            queries.width(),
            |queries, runs, out| match self.isa() {
                Isa::Scalar => scalar::attention(self.pool(), queries, runs, out),
                Isa::Vector(isa) => decoder::compute(self, isa, queries, runs, out),
            },
        );
    }

    /// Keep the whole team on each query tile. Each head sees the same causal
    /// triangle, and a tile reads its audio together even for long prompts.
    /// Only attention needs the cut. Project its results in one product.
    fn attention_blocks<T>(
        &self,
        queries: Rows<'_>,
        runs: &[Run<'_>],
        out: &mut [T],
        width: usize,
        task: impl Fn(Rows<'_>, &[Run<'_>], &mut [T]),
    ) {
        assert_eq!(Some(out.len()), queries.count().checked_mul(width));
        self.check_runs(queries, runs);
        let limit = self.schedule.decoder_queries;
        for (i, tile) in out.chunks_mut(limit * width).enumerate() {
            let first = i * limit;
            let count = tile.len() / width;
            let mut block = [runs[0]; ATTENTION_BLOCK];
            let runs = Run::slice(runs, first, count, &mut block);
            task(queries.slice(first, count), runs, tile);
        }
    }

    pub(crate) fn add_attention(
        &self,
        queries: Rows<'_>,
        runs: &[Run<'_>],
        project: &super::Linear,
        rows: &mut [f32],
    ) {
        let state = queries.width();
        assert_eq!(project.weight.cols(), state);
        #[cfg(feature = "bench")]
        if self.experiment.blocks {
            self.check_runs(queries, runs);
            assert_eq!(rows.len(), state * queries.count());
            self.for_blocks(
                rows,
                state,
                self.schedule.decoder_queries,
                &|first, rows| {
                    let count = rows.len() / state;
                    let mut block = [runs[0]; ATTENTION_BLOCK];
                    let runs = Run::slice(runs, first, count, &mut block);
                    let queries = queries.slice(first, count);
                    if runs[0].shape.head_width.is_multiple_of(super::Q5_0_BLOCK)
                        && let Some(product) = self.block_product(project)
                    {
                        product.add_blocks(count, rows, |out| {
                            decoder::blocks(self, product.isa(), queries, runs, out);
                        });
                    } else {
                        buffer::with_floats(rows.len(), |found| {
                            self.attention(queries, runs, found);
                            self.product(
                                project,
                                Rows::dense(found, state),
                                rows,
                                super::Epilogue::Add,
                            );
                        });
                    }
                },
            );
            return;
        }
        if runs[0].shape.head_width.is_multiple_of(super::Q5_0_BLOCK)
            && let Some(product) = self.block_product(project)
        {
            product.add_blocks(queries.count(), rows, |out| {
                self.attention_blocks(
                    queries,
                    runs,
                    out,
                    state / super::Q5_0_BLOCK,
                    |queries, runs, out| {
                        decoder::blocks(self, product.isa(), queries, runs, out);
                    },
                );
            });
        } else {
            buffer::with_floats(rows.len(), |found| {
                self.attention(queries, runs, found);
                let input = Rows::dense(found, state);
                if self.wide_pass(queries.count()) {
                    self.window_linear(project, input, rows, super::Epilogue::Add);
                } else {
                    self.product(project, input, rows, super::Epilogue::Add);
                }
            });
        }
    }
}
