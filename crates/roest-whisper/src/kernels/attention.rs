//! Scheduling for decoder attention. A query's partition depends only on
//! how many positions it sees, even when it shares part of a beam history.

use super::buffer::{self, LINE};
use super::{ATTENTION_BLOCK, Rows, Run, Seen, VectorIsa, vector};
use crate::pool::{Pool, Tile};

/// Three nearly equal pieces give an integral number of tasks per core
/// for both 16 and 20 heads on six cores. Leave short histories whole.
const PIECES: usize = 3;
const WHOLE: usize = 256;

// The batch describes the queries. The caller supplies the vector
// instructions for both the partial sums and their merge.
struct Batch<'a> {
    queries: Rows<'a>,
    groups: &'a [(usize, Run<'a>)],
    width: usize,
    /// One line for max and denominator, then one per strip of the value.
    lines: usize,
}

pub(super) fn compute(
    pool: &Pool,
    isa: VectorIsa,
    queries: Rows<'_>,
    runs: &[Run<'_>],
    out: &mut [f32],
) {
    // Causal rows can share a tile up to the next change in piece
    // boundaries. Only the last piece then has a different visible end.
    let mut groups = [(0, runs[0]); ATTENTION_BLOCK];
    let (mut n, mut row) = (0, 0);
    for &run in runs {
        let mut i = 0;
        while i < run.queries {
            let mut group = run;
            if let Seen::Causal { before } = run.seen {
                group.seen = Seen::Causal { before: before + i };
                let step = partition(run.seen(i));
                group.queries = 1;
                while i + group.queries < run.queries
                    && partition(run.seen(i + group.queries)) == step
                {
                    group.queries += 1;
                }
            }
            groups[n] = (row, group);
            n += 1;
            i += group.queries;
            row += group.queries;
        }
    }
    let groups = &groups[..n];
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

fn partition(seen: usize) -> Option<usize> {
    (seen > WHOLE).then(|| seen.div_ceil(PIECES).next_multiple_of(LINE))
}

impl Batch<'_> {
    /// Each task owns one head and one piece, including all queries that
    /// share the same cache. Result layout per group is [strip][query].
    fn part(&self, isa: VectorIsa, head: usize, piece: usize, out: &mut [[f32; LINE]]) {
        let queries = self.queries.columns(head * self.width, self.width);
        for &(first, run) in self.groups {
            let seen = run.most_seen();
            let step = partition(seen).unwrap_or(seen);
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

    fn finish(&self, isa: VectorIsa, parts: &[[f32; LINE]], out: &mut Tile<'_, f32>) {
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
