//! Scaled dot-product attention and the shared weighted sum of cache values.

mod decoder;
mod encoder;
mod scalar;

use super::buffer::{self, LINE};
use super::key_values::{Seen, Shape, Source};
use super::micro::{
    Panel, Unit, exp, float_tiles, powers, scale_scores, softmax_body, store_part, total,
};
use super::simd::{Simd, entry};
use super::{Compute, Isa, RowLayout, Rows, Run, VectorIsa, WindowCache};
pub(super) use encoder::heads;

/// Queries that go over the same keys and values together.
const ATTENTION_BLOCK: usize = 24;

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
        Self::check_runs(queries, runs);
        self.for_blocks(out, state, ATTENTION_BLOCK, &|first, out| {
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

    fn check_runs(queries: Rows<'_>, runs: &[Run<'_>]) {
        let total = runs
            .iter()
            .fold(0usize, |sum, run| sum.saturating_add(run.queries));
        assert_eq!(total, queries.count(), "runs do not cover the queries");
        // So that the threads can divide the rows of all runs by heads.
        let heads = runs.first().map(|run| run.shape.heads);
        for run in runs {
            assert_eq!(run.shape.state(), queries.width());
            assert_eq!(Some(run.shape.heads), heads);
        }
    }
}

impl Block<'_> {
    pub(crate) fn write(self, out: &mut [f32]) {
        let Self {
            compute,
            queries,
            runs,
        } = self;
        assert_eq!(out.len(), queries.count() * queries.width());
        match compute.isa() {
            Isa::Scalar => scalar::attention(compute.pool(), queries, runs, out),
            Isa::Vector(isa) => decoder::compute(compute.pool(), isa, queries, runs, out),
        }
    }
}

/// The sums of the values of `seen` positions, weighted with `scores`, which has `stride` of them for
/// each query. Accumulates into `[lines of a value][queries]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sum_values<S: Simd, U: Unit>(
    s: S,
    scores: &[f32],
    stride: usize,
    source: &Shape,
    lines_of: &[U],
    head: usize,
    seen: usize,
    sums: &mut [[f32; LINE]],
) {
    /// Positions whose values stay in the first-level cache while all queries go over them. Chunks of
    /// the cache can be whole pages apart, so each takes the same places in a cache with 8 ways.
    const TOGETHER: usize = 4 * LINE;

    let count = scores.len() / stride;
    let step = source.value_stride();
    for first in (0..seen).step_by(TOGETHER) {
        let some = (seen - first).min(TOGETHER);
        let whole = some / LINE;
        // Whole chunks of the cache, then what is seen of the last one.
        let parts = [(0, LINE, whole), (whole * LINE, some % LINE, 1)];
        for (skip, depth, segments) in parts {
            if depth * segments == 0 {
                continue;
            }
            let at = first + skip;
            let scores = Rows::strided(
                &scores[at..],
                RowLayout {
                    count,
                    width: depth * segments,
                    stride,
                },
            );
            for (strip, sums) in sums.chunks_exact_mut(count).enumerate() {
                let panel = Panel {
                    data: &lines_of[source.value_line(head, at, strip)..],
                    depth,
                    step,
                    segments,
                    stride: source.chunk_lines(),
                };
                float_tiles(s, scores, panel, sums);
            }
        }
    }
}
