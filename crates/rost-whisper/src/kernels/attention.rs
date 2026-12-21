//! Scheduling for decoder attention. A query's partition depends only on
//! how many positions it sees, even when it shares part of a beam history.

use super::buffer::{self, LINE};
use super::{Compute, Rows, Run, vector};
use crate::pool::Tile;

/// Three nearly equal pieces give an integral number of tasks per core
/// for both 16 and 20 heads on six cores. Leave short histories whole.
const PIECES: usize = 3;
const WHOLE: usize = 256;

struct Batch<'a> {
    queries: Rows<'a>,
    groups: &'a [(usize, Run<'a>)],
    width: usize,
    /// One line for max and denominator, then one per strip of the value.
    lines: usize,
}

pub(super) fn compute(
    compute: &Compute,
    queries: Rows<'_>,
    groups: &[(usize, Run<'_>)],
    out: &mut [f32],
) {
    let heads = groups[0].1.prefix().heads();
    let width = queries.width() / heads;
    let batch = Batch {
        queries,
        groups,
        width,
        lines: 1 + width.div_ceil(LINE),
    };
    let rows = queries.count();
    let size = batch.lines * rows;
    let pieces = if groups.iter().any(|(_, run)| run.seen(0) > WHOLE) {
        PIECES
    } else {
        1
    };
    let tile = (rows, width);
    let pool = compute.pool();
    let isa = compute.isa();
    if pieces == 1 || heads.is_multiple_of(pool.threads()) {
        // When heads already divide evenly, keep the same partial sums
        // local to a worker and spare the second trip through the pool.
        pool.for_each_tile(out, queries.width(), tile, &|_, col, out| {
            buffer::with_floats(pieces * size * LINE, |scratch| {
                let parts = scratch.as_chunks_mut().0;
                for (i, part) in parts.chunks_exact_mut(size).enumerate() {
                    batch.part(isa, col / width, i, part);
                }
                batch.finish(isa, parts, out);
            });
        });
    } else {
        buffer::with_floats(heads * pieces * size * LINE, |scratch| {
            let parts = scratch.as_chunks_mut().0;
            pool.for_each_chunk(parts, size, &|i, part| {
                batch.part(isa, i / pieces, i % pieces, part);
            });
            pool.for_each_tile(out, queries.width(), tile, &|_, col, out| {
                let first = col / width * pieces * size;
                batch.finish(isa, &parts[first..][..pieces * size], out);
            });
        });
    }
}

impl Batch<'_> {
    /// Each task owns one head and one piece, including all queries that
    /// share the same cache. Result layout per group is [strip][query].
    fn part(&self, isa: super::Isa, head: usize, piece: usize, out: &mut [[f32; LINE]]) {
        let queries = self.queries.columns(head * self.width, self.width);
        for &(first, run) in self.groups {
            let seen = run.seen(0);
            let step = if seen > WHOLE {
                seen.div_ceil(PIECES).next_multiple_of(LINE)
            } else {
                seen
            };
            let start = piece * step;
            if start >= seen {
                continue;
            }
            let positions = start..seen.min(start + step);
            let count = run.queries;
            let sums = &mut out[first * self.lines..][..count * self.lines];
            buffer::with_floats(count * positions.len().next_multiple_of(LINE), |scores| {
                vector::attention(
                    isa,
                    queries.slice(first, count),
                    run,
                    head,
                    positions,
                    scores.as_chunks_mut().0,
                    sums,
                );
            });
        }
    }

    fn finish(&self, isa: super::Isa, parts: &[[f32; LINE]], out: &mut Tile<'_, f32>) {
        let stride = self.queries.count() * self.lines;
        for &(first, run) in self.groups {
            let count = run.queries;
            for i in 0..count {
                let at = first * self.lines + i;
                let row = out.row(first + i);
                if run.seen(0) > WHOLE {
                    vector::merge(isa, &parts[at..], stride, count, row);
                } else {
                    let found = parts[at + count..].iter().step_by(count).flatten();
                    for (to, &x) in row.iter_mut().zip(found) {
                        *to = x;
                    }
                }
            }
        }
    }
}
