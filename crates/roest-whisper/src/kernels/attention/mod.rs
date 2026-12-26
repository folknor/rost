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

/// Queries and visibility sliced together to fit the decoder's fixed arrays.
pub(crate) struct Block<'a> {
    compute: &'a Compute,
    queries: Rows<'a>,
    runs: &'a [Run<'a>],
}

impl Compute {
    /// Multi-head scaled dot-product attention.
    ///
    /// `queries` and `out` are `[rows][state]`. The query rows are divided among `runs` in order,
    /// and each run says which keys and values its rows look at. All of those have equally many heads.
    #[cfg(any(test, feature = "bench"))]
    pub fn attention(&self, queries: Rows<'_>, runs: &[Run<'_>], out: &mut [f32]) {
        // A method item fixes one lifetime, but each block borrows a fresh run slice.
        #[expect(clippy::redundant_closure_for_method_calls)]
        self.attention_blocks(queries, runs, out, |block, out| block.write(out));
    }

    /// Slice queries and their visibility together, including when a projection
    /// consumes one block of attention at a time.
    pub(crate) fn attention_blocks(
        &self,
        queries: Rows<'_>,
        runs: &[Run<'_>],
        out: &mut [f32],
        task: impl Fn(Block<'_>, &mut [f32]) + Sync,
    ) {
        let state = queries.width();
        assert_eq!(Some(out.len()), queries.count().checked_mul(state));
        self.check_runs(queries, runs);
        let limit = self.schedule.decoder_queries;
        self.for_blocks(out, state, limit, &|first, out| {
            let count = out.len() / state;
            let mut block = [runs[0]; ATTENTION_BLOCK];
            let runs = Run::slice(runs, first, count, &mut block);
            task(
                Block {
                    compute: self,
                    queries: queries.slice(first, count),
                    runs,
                },
                out,
            );
        });
    }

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

impl Block<'_> {
    /// Feed the output projection in its own layout. A block spanning heads
    /// needs the completed float rows, just as in encoder attention.
    pub(crate) fn add(self, project: &super::Linear, rows: &mut [f32]) {
        let compute = self.compute;
        let state = self.queries.width();
        assert_eq!(project.weight.cols(), state);
        if self.runs[0]
            .shape
            .head_width
            .is_multiple_of(super::Q5_0_BLOCK)
            && let Some(product) = compute.block_product(project)
        {
            product.add_blocks(self.queries.count(), rows, |out| {
                decoder::blocks(compute, product.isa(), self.queries, self.runs, out);
            });
        } else {
            buffer::with_floats(rows.len(), |found| {
                self.write(found);
                compute.product(
                    project,
                    Rows::dense(found, state),
                    rows,
                    super::Epilogue::Add,
                );
            });
        }
    }

    pub(crate) fn write(self, out: &mut [f32]) {
        let Self {
            compute,
            queries,
            runs,
        } = self;
        assert_eq!(out.len(), queries.count() * queries.width());
        match compute.isa() {
            Isa::Scalar => scalar::attention(compute.pool(), queries, runs, out),
            Isa::Vector(isa) => decoder::compute(compute, isa, queries, runs, out),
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
