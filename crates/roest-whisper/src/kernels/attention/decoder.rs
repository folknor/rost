//! Scheduling for decoder attention. A query's partition depends only on
//! how many positions it sees, even when it shares part of a beam history.

use super::*;
use crate::beams::Branches;
use crate::kernels::TextCache;
use crate::kernels::buffer::Lines;
use crate::kernels::micro::float_tile;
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
    let heads = groups[0].1.shape.heads;
    let width = groups[0].1.shape.head_width;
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
                attention(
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
                    merge(isa, &parts[at..], stride, count, row);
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

entry! {
    /// One position range of one head. A full range is normalized here.
    attention => attention_body(
        queries: Rows<'_>, run: Run<'_>, head: usize, positions: std::ops::Range<usize>,
        scores: &mut [[f32; LINE]], result: &mut [[f32; LINE]]
    )
}
entry! {
    /// One query, with each piece's maximum and denominator followed by value strips.
    merge => merge_body(
        parts: &[[f32; LINE]], stride: usize, count: usize, out: &mut [f32]
    )
}

/// Rescale all three unnormalized value sums to the largest score, then
/// normalize once. Always accumulate in position order, even on one thread.
#[inline(always)]
fn merge_body<S: Simd>(s: S, parts: &[[f32; LINE]], stride: usize, count: usize, out: &mut [f32]) {
    let (a, b, c) = (parts[0], parts[stride], parts[2 * stride]);
    let max = a[0].max(b[0]).max(c[0]);
    let mut ratios = [0.0; 8];
    ratios[..3].copy_from_slice(&[a[0] - max, b[0] - max, c[0] - max]);
    s.store(exp(s, s.load(&ratios)), &mut ratios);
    let mut sum = a[1] * ratios[0];
    sum = s.mul_add_scalar(b[1], ratios[1], sum);
    sum = s.mul_add_scalar(c[1], ratios[2], sum);
    let inverse = s.splat(1.0 / sum);
    for (strip, row) in out.chunks_mut(LINE).enumerate() {
        let at = (strip + 1) * count;
        let a = parts[at].as_chunks().0;
        let b = parts[stride + at].as_chunks().0;
        let c = parts[2 * stride + at].as_chunks().0;
        for (i, to) in row.chunks_mut(8).enumerate() {
            let x = s.mul(s.load(&a[i]), s.splat(ratios[0]));
            let x = s.mul_add(s.load(&b[i]), s.splat(ratios[1]), x);
            let x = s.mul_add(s.load(&c[i]), s.splat(ratios[2]), x);
            store_part(s, s.mul(x, inverse), to);
        }
    }
}

#[inline(always)]
fn attention_body<S: Simd>(
    s: S,
    queries: Rows<'_>,
    run: Run<'_>,
    head: usize,
    positions: std::ops::Range<usize>,
    scores: &mut [[f32; LINE]],
    result: &mut [[f32; LINE]],
) {
    match run.source {
        Source::Rows(_) => panic!("incompatible cache layout"),
        Source::Floats(lines) => {
            attention_in(s, queries, run, lines, head, positions, scores, result);
        }
        Source::Bf16(lines) => {
            attention_in(s, queries, run, lines, head, positions, scores, result);
        }
    }
}

/// Score all pieces of history in this absolute range together, whether
/// the positions come from the prefix, ancestry panels or recent rows.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn attention_in<S: Simd, U: Unit>(
    s: S,
    queries: Rows<'_>,
    run: Run<'_>,
    lines_of: &[U],
    head: usize,
    positions: std::ops::Range<usize>,
    scores: &mut [[f32; LINE]],
    result: &mut [[f32; LINE]],
) {
    let source = run.shape;
    let start = positions.start;
    let len = positions.len();
    let seen = len.min(run.len.saturating_sub(start));
    let count = queries.count();
    let (stats, sums) = result.split_at_mut(count);
    let suffix = match run.seen {
        Seen::Branches(b) if seen < len => Some(b),
        _ => None,
    };
    let lines_of = if seen > 0 {
        &lines_of[source.chunk_line(start)..]
    } else {
        lines_of
    };
    let scale = source.attention_scale();
    // The last panel can have positions that are not seen. They get scores, which nothing reads.
    let lines = len.div_ceil(LINE);
    let tile = &mut sums[..count];
    let keys = (0..seen.div_ceil(LINE)).map(|line| &lines_of[source.key_lines(head, line * LINE)]);
    score_keys(s, queries, keys, lines, scores, tile);
    let scores = scores.as_flattened_mut();
    let stride = lines * LINE;
    let recent = if let Some(branches) = suffix {
        score_panels(s, branches, head, queries, start, scores, stride, tile, len)
    } else {
        seen
    };
    for (i, scores) in scores.chunks_exact_mut(stride).enumerate() {
        if let Some(branches) = suffix {
            let query = queries.row(i);
            for (j, score) in scores[recent..len].iter_mut().enumerate() {
                let (key, _) = branches.row(head, i, start + recent - run.len + j);
                let mut dot = 0.0;
                for (&q, &k) in query.iter().zip(key) {
                    dot = s.mul_add_scalar(q, k, dot);
                }
                *score = dot;
            }
        }
        let visible = run.seen(i);
        let row = &mut scores[..len.min(visible - start)];
        if row.len() == visible {
            softmax_body(s, row, scale);
        } else {
            let max = scale_scores(s, row, scale);
            stats[i][0] = max;
            stats[i][1] = total(s, powers(s, row, max, s.splat(0.0)));
        }
    }
    sums.fill([0.0; LINE]);
    let common = seen.min(run.seen(0) - start);
    sum_values(s, scores, stride, source, lines_of, head, common, sums);
    if common < seen {
        causal_values(
            s,
            source,
            head,
            lines_of,
            Rows::dense(scores, stride).columns(0, seen),
            common,
            sums,
        );
    }
    if let Some(branches) = suffix {
        sum_panels(
            s,
            branches,
            head,
            Rows::dense(scores, stride).columns(0, len),
            start,
            sums,
        );
        for (i, scores) in scores.chunks_exact(stride).enumerate() {
            for (j, &weight) in scores[recent..len].iter().enumerate() {
                let (_, value) = branches.row(head, i, start + recent - run.len + j);
                for (sum, value) in sums[i..].iter_mut().step_by(count).zip(value.chunks(LINE)) {
                    let (chunks, tail) = value.as_chunks::<8>();
                    for (sum, chunk) in sum.as_chunks_mut().0.iter_mut().zip(chunks) {
                        s.store(s.mul_add(s.splat(weight), s.load(chunk), s.load(sum)), sum);
                    }
                    for (sum, &x) in sum[chunks.len() * 8..].iter_mut().zip(tail) {
                        *sum = s.mul_add_scalar(weight, x, *sum);
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn score_keys<'a, S: Simd, U: Unit + 'a>(
    s: S,
    queries: Rows<'_>,
    keys: impl ExactSizeIterator<Item = &'a [U]>,
    lines: usize,
    scores: &mut [[f32; LINE]],
    tile: &mut [[f32; LINE]],
) {
    // Pack the usual five beams once per piece. Fixed row offsets keep the query
    // stride out of the key product, and one tile covers all five scores.
    if queries.count() == 5 && queries.width() == 64 && keys.len() > 1 {
        let mut packed = [[0.0; 64]; 5];
        for (i, row) in packed.iter_mut().enumerate() {
            row.copy_from_slice(queries.row(i));
        }
        let queries = Rows::dense(packed.as_flattened(), 64);
        for (line, keys) in keys.enumerate() {
            let mut dots = [[0.0; LINE]; 5];
            float_tile::<S, U, 5>(s, queries, 0, Panel::dense(keys), &mut dots);
            for (i, dot) in dots.into_iter().enumerate() {
                scores[i * lines + line] = dot;
            }
        }
    } else {
        for (line, keys) in keys.enumerate() {
            tile.fill([0.0; LINE]);
            float_tiles(s, queries, Panel::dense(keys), tile);
            for (scores, tile) in scores[line..].iter_mut().step_by(lines).zip(&*tile) {
                *scores = *tile;
            }
        }
    }
}

#[inline(always)]
fn causal_values<S: Simd, U: Unit>(
    s: S,
    source: &Shape,
    head: usize,
    lines_of: &[U],
    scores: Rows<'_>,
    common: usize,
    sums: &mut [[f32; LINE]],
) {
    let count = scores.count();
    // Never multiply a masked weight by a future value, even by zero.
    // Continue the same dot product over the short triangular fringe.

    let step = source.value_stride();
    for i in 1..count {
        let mut at = common;
        let end = scores.width().min(common + i);
        while at < end {
            let lane = at % LINE;
            let depth = (end - at).min(LINE - lane);
            let row = Rows::dense(&scores.row(i)[at..][..depth], depth);
            for (strip, sum) in sums[i..].iter_mut().step_by(count).enumerate() {
                let base = source.value_line(head, at, strip);
                let panel = Panel {
                    data: &lines_of[base..],
                    depth,
                    step,
                    segments: 1,
                    stride: Lines(0),
                };
                float_tile::<S, U, 1>(s, row, 0, panel, std::slice::from_mut(sum));
            }
            at += depth;
        }
    }
}

/// Panels begin immediately after the shared prefix, which need not end
/// at a multiple of LINE. A position range may cut either end of a panel.
struct Panels {
    offset: usize,
    end: usize,
}

impl Panels {
    #[inline(always)]
    fn new(branches: Branches<'_>, start: usize, len: usize) -> Self {
        Self {
            offset: start.saturating_sub(branches.prefix_len),
            end: (start + len - branches.prefix_len).min(branches.panels.len() * LINE),
        }
    }

    #[inline(always)]
    fn blocks(&self) -> std::ops::Range<usize> {
        self.offset / LINE..self.end.div_ceil(LINE)
    }

    #[inline(always)]
    fn lanes(&self, block: usize) -> (usize, usize) {
        (
            self.offset.saturating_sub(block * LINE),
            LINE.min(self.end - block * LINE),
        )
    }
}

/// Returns the first score to fill from recent rows.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn score_panels<S: Simd>(
    s: S,
    branches: Branches<'_>,
    head: usize,
    queries: Rows<'_>,
    start: usize,
    scores: &mut [f32],
    stride: usize,
    tile: &mut [[f32; LINE]],
    len: usize,
) -> usize {
    let count = queries.count();
    let mut recent = branches.prefix_len.saturating_sub(start);
    let panels = Panels::new(branches, start, len);
    for block in panels.blocks() {
        let (lo, hi) = panels.lanes(block);
        let mut first = 0;
        while first < count {
            let (panel, stop) = panel_group(branches, block, first, count);
            let data = panel.lines();
            let keys = &data[panel.shape().key_lines(head, 0)];
            let local = &mut tile[..stop - first];
            local.fill([0.; LINE]);
            float_tiles(
                s,
                queries.slice(first, stop - first),
                Panel::dense(keys),
                local,
            );
            for (i, t) in local.iter().enumerate() {
                let at = (first + i) * stride + recent;
                scores[at..][..hi - lo].copy_from_slice(&t[lo..hi]);
            }
            first = stop;
        }
        recent += hi - lo;
    }
    recent
}

/// Continue the sums in order, one packed block per ancestry group.
#[inline(always)]
fn sum_panels<S: Simd>(
    s: S,
    branches: Branches<'_>,
    head: usize,
    scores: Rows<'_>,
    start: usize,
    sums: &mut [[f32; LINE]],
) {
    let count = scores.count();
    let panels = Panels::new(branches, start, scores.width());
    for block in panels.blocks() {
        let (lo, hi) = panels.lanes(block);
        let mut first = 0;
        while first < count {
            let (panel, end) = panel_group(branches, block, first, count);
            let data = panel.lines();
            let weights = scores
                .slice(first, end - first)
                .columns(branches.prefix_len + block * LINE + lo - start, hi - lo);
            let step = panel.shape().value_stride();
            for (strip, out) in sums.chunks_exact_mut(count).enumerate() {
                let values = Panel {
                    data: &data[panel.shape().value_line(head, lo, strip)..],
                    depth: hi - lo,
                    step,
                    segments: 1,
                    stride: Lines(0),
                };
                float_tiles(s, weights, values, &mut out[first..end]);
            }
            first = end;
        }
    }
}

/// Adjacent paths through this panel can use one product tile.
#[inline(always)]
fn panel_group(
    branches: Branches<'_>,
    block: usize,
    first: usize,
    count: usize,
) -> (&TextCache, usize) {
    let panel = branches.panel(first, block);
    let mut end = first + 1;
    while end < count && std::ptr::eq(branches.panel(end, block), panel) {
        end += 1;
    }
    (panel, end)
}
