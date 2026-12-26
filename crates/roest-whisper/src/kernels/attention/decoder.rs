//! Scheduling for decoder attention. A query's partition depends only on
//! how many positions it sees, even when it shares part of a beam history.

use super::*;
use crate::beams::Branches;
use crate::kernels::buffer::Lines;
use crate::kernels::micro::float_tile;
use crate::kernels::{HISTORY, TextCache};
use crate::pool::Tile;
use std::ops::Range;

/// Three nearly equal pieces give an integral number of tasks per core
/// for both 16 and 20 heads on six cores. Leave short histories whole.
/// Changing this or `WHOLE` changes how the result is rounded. Neither may
/// follow the thread count, which must not change the text.
const PIECES: usize = 3;
pub(crate) const WHOLE: usize = 256;

// The ratios of the pieces share a vector.
const _: () = assert!(PIECES >= 2 && PIECES <= LANES);
// No piece of a split history is empty, so a merge can read all of them. With steps of k lines, only
// k < PIECES can leave the last one empty, and then at most (PIECES - 1) * k lines are seen.
const _: () = assert!(WHOLE >= (PIECES - 1) * (PIECES - 1) * LINE);

/// How the positions that a query sees are cut. It depends on nothing but their number, so
/// that neither the threads nor the other queries can change the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Split {
    /// One softmax over all of them.
    Whole,
    /// [`PIECES`] unnormalized sums, each with its maximum and denominator, that are merged. All
    /// pieces but the last have `step` positions.
    Pieces { step: usize },
}

impl Split {
    fn of(seen: usize) -> Self {
        if seen > WHOLE {
            Self::Pieces {
                step: seen.div_ceil(PIECES).next_multiple_of(LINE),
            }
        } else {
            Self::Whole
        }
    }

    /// The positions of a piece, if there is such a piece.
    fn positions(self, piece: usize, seen: usize) -> Option<Range<usize>> {
        match self {
            Self::Whole => (piece == 0).then_some(0..seen),
            Self::Pieces { step } => {
                (piece < PIECES).then(|| piece * step..seen.min((piece + 1) * step))
            }
        }
    }
}

/// Queries of a batch, from row `first` on, that share a source and a split. Their pieces start at
/// the same positions, and only the last one can end elsewhere for each query.
#[derive(Clone, Copy)]
pub(super) struct Group<'a> {
    first: usize,
    run: Run<'a>,
    split: Split,
    together: usize,
}

impl<'a> Group<'a> {
    /// The longest group that starts at query `skip` of `run`.
    fn starting_at(run: Run<'a>, skip: usize, first: usize, together: usize) -> Self {
        let split = Split::of(run.seen(skip));
        let mut group = Self {
            first,
            run,
            split,
            together,
        };
        if let Seen::Causal { before } = run.seen {
            group.run.seen = Seen::Causal {
                before: before + skip,
            };
            group.run.queries = (skip..run.queries)
                .take_while(|&i| Split::of(run.seen(i)) == split)
                .count();
        }
        group
    }

    fn positions(&self, piece: usize) -> Option<Range<usize>> {
        self.split.positions(piece, self.run.most_seen())
    }
}

// The batch describes the queries. The caller supplies the vector
// instructions for both the partial sums and their merge.
struct Batch<'a> {
    queries: Rows<'a>,
    groups: &'a [Group<'a>],
    width: usize,
    /// One line for max and denominator, then one per strip of the value.
    lines: usize,
}

pub(super) fn compute(
    compute: &Compute,
    isa: VectorIsa,
    queries: Rows<'_>,
    runs: &[Run<'_>],
    out: &mut [f32],
) {
    let pool = compute.pool();
    let together = compute.schedule.value_positions;
    let rows = queries.count();
    // Every group has a row, so there are never more groups than a block has rows.
    assert!(rows <= ATTENTION_BLOCK);
    let unused = Group {
        first: 0,
        run: runs[0],
        split: Split::Whole,
        together,
    };
    let mut groups = [unused; ATTENTION_BLOCK];
    let (mut n, mut row) = (0, 0);
    for &run in runs {
        let mut skip = 0;
        while skip < run.queries {
            let group = Group::starting_at(run, skip, row, together);
            groups[n] = group;
            n += 1;
            skip += group.run.queries;
            row += group.run.queries;
        }
    }
    let groups = &groups[..n];
    let heads = runs[0].shape.heads;
    let width = runs[0].shape.head_width;
    let batch = Batch {
        queries,
        groups,
        width,
        lines: 1 + width.div_ceil(LINE),
    };
    let size = batch.lines * rows;
    let pieces = if groups.iter().all(|group| group.split == Split::Whole) {
        1
    } else {
        PIECES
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
                batch.finish(isa, col / width, parts, out);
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
                batch.finish(isa, col / width, &parts[first..][..pieces * size], out);
            });
        });
    }
}

impl Batch<'_> {
    /// Each task owns one head and one piece, including all queries that
    /// share the same cache. Result layout per group is [strip][query].
    /// What belongs to a whole group stays unwritten in all pieces but the first.
    fn part(&self, isa: VectorIsa, head: usize, piece: usize, out: &mut [[f32; LINE]]) {
        let queries = self.queries.columns(head * self.width, self.width);
        for group in self.groups {
            let Some(positions) = group.positions(piece) else {
                continue;
            };
            let first = group.first;
            let count = group.run.queries;
            let sums = &mut out[first * self.lines..][..count * self.lines];
            buffer::with_floats(count * positions.len().next_multiple_of(LINE), |scores| {
                attention(
                    isa,
                    queries.slice(first, count),
                    *group,
                    head,
                    positions,
                    scores.as_chunks_mut().0,
                    sums,
                );
            });
        }
    }

    fn finish(&self, isa: VectorIsa, head: usize, parts: &[[f32; LINE]], out: &mut Tile<'_, f32>) {
        let stride = self.queries.count() * self.lines;
        for &Group {
            first, run, split, ..
        } in self.groups
        {
            let count = run.queries;
            for i in 0..count {
                let at = first * self.lines + i;
                let row = out.row(first + i);
                match split {
                    Split::Whole => {
                        let found = parts[at + count..].iter().step_by(count).flatten();
                        for (to, &x) in row.iter_mut().zip(found) {
                            *to = x;
                        }
                    }
                    Split::Pieces { .. } => {
                        let pieces =
                            std::array::from_fn(|piece| &parts[piece * stride..][..stride][at..]);
                        merge(isa, pieces, count, row);
                    }
                }
                if row.iter().any(|x| !x.is_finite()) {
                    let query = &self.queries.row(first + i)[head * self.width..][..self.width];
                    wide::retry(isa, run, i, head, query, row);
                }
            }
        }
    }
}

entry! {
    /// One position range of one head. The sums of a whole range are normalized here, and those of a
    /// piece come with what [`merge`] needs to do so.
    attention => attention_body(
        queries: Rows<'_>, group: Group<'_>, head: usize, positions: Range<usize>,
        scores: &mut [[f32; LINE]], result: &mut [[f32; LINE]]
    )
}
entry! {
    /// One query, with each piece's maximum and denominator followed by value strips.
    merge => merge_body(
        pieces: [&[[f32; LINE]]; PIECES], count: usize, out: &mut [f32]
    )
}

/// Rescale the unnormalized value sums of all pieces to the largest score, then
/// normalize once. Always accumulate in position order, even on one thread.
#[inline(always)]
fn merge_body<S: Simd>(s: S, pieces: [&[[f32; LINE]]; PIECES], count: usize, out: &mut [f32]) {
    let mut max = pieces[0][0][0];
    for piece in &pieces[1..] {
        max = max.max(piece[0][0]);
    }
    let mut ratios = [0.0; LANES];
    for (ratio, piece) in ratios.iter_mut().zip(pieces) {
        *ratio = piece[0][0] - max;
    }
    s.store(exp(s, s.load(&ratios)), &mut ratios);
    let mut sum = pieces[0][0][1] * ratios[0];
    for (piece, &ratio) in pieces[1..].iter().zip(&ratios[1..PIECES]) {
        sum = s.mul_add_scalar(piece[0][1], ratio, sum);
    }
    let inverse = s.splat(1.0 / sum);
    for (strip, row) in out.chunks_mut(LINE).enumerate() {
        let at = (strip + 1) * count;
        let lines = pieces.map(|piece| piece[at].as_chunks::<LANES>().0);
        for (i, to) in row.chunks_mut(LANES).enumerate() {
            let mut x = s.mul(s.load(&lines[0][i]), s.splat(ratios[0]));
            // Plain slices rather than `skip`, whose state would stay in the loop.
            for (line, &ratio) in lines[1..].iter().zip(&ratios[1..PIECES]) {
                x = s.mul_add(s.load(&line[i]), s.splat(ratio), x);
            }
            store_part(s, s.mul(x, inverse), to);
        }
    }
}

#[inline(always)]
fn attention_body<S: Simd>(
    s: S,
    queries: Rows<'_>,
    group: Group<'_>,
    head: usize,
    positions: Range<usize>,
    scores: &mut [[f32; LINE]],
    result: &mut [[f32; LINE]],
) {
    match group.run.source {
        Source::Rows(_) => panic!("incompatible cache layout"),
        Source::Floats(lines) => {
            attention_in(s, queries, group, lines, head, positions, scores, result);
        }
        Source::Bf16(lines) => {
            attention_in(s, queries, group, lines, head, positions, scores, result);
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
    Group {
        run,
        split,
        together,
        ..
    }: Group<'_>,
    lines_of: &[U],
    head: usize,
    positions: Range<usize>,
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
        match split {
            Split::Whole => softmax_body(s, row, scale),
            Split::Pieces { .. } => {
                let max = scale_scores(s, row, scale);
                stats[i][0] = max;
                stats[i][1] = total(s, powers(s, row, max, s.splat(0.0)));
            }
        }
    }
    sums.fill([0.0; LINE]);
    let common = seen.min(run.seen(0) - start);
    sum_values(
        s, scores, stride, source, lines_of, head, common, together, sums,
    );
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
                    let (chunks, tail) = value.as_chunks::<LANES>();
                    for (sum, chunk) in sum.as_chunks_mut().0.iter_mut().zip(chunks) {
                        s.store(s.mul_add(s.splat(weight), s.load(chunk), s.load(sum)), sum);
                    }
                    for (sum, &x) in sum[chunks.len() * LANES..].iter_mut().zip(tail) {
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
    /// The usual search, and the usual head width of a Whisper model.
    const BEAMS: usize = 5;
    const WIDTH: usize = 64;

    // Pack the usual beams once per piece. Fixed row offsets keep the query
    // stride out of the key product, and one tile covers all their scores.
    if queries.count() == BEAMS && queries.width() == WIDTH && keys.len() > 1 {
        let mut packed = [[0.0; WIDTH]; BEAMS];
        for (i, row) in packed.iter_mut().enumerate() {
            row.copy_from_slice(queries.row(i));
        }
        let queries = Rows::dense(packed.as_flattened(), WIDTH);
        for (line, keys) in keys.enumerate() {
            let mut dots = [[0.0; LINE]; BEAMS];
            float_tile::<S, U, BEAMS>(s, queries, 0, Panel::dense(keys), &mut dots);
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
            end: (start + len - branches.prefix_len).min(branches.panels.len() * HISTORY),
        }
    }

    #[inline(always)]
    fn blocks(&self) -> Range<usize> {
        self.offset / HISTORY..self.end.div_ceil(HISTORY)
    }

    #[inline(always)]
    fn lanes(&self, block: usize) -> (usize, usize) {
        (
            self.offset.saturating_sub(block * HISTORY),
            HISTORY.min(self.end - block * HISTORY),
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
                .columns(branches.prefix_len + block * HISTORY + lo - start, hi - lo);
            for (strip, out) in sums.chunks_exact_mut(count).enumerate() {
                let values = Panel {
                    data: &data[panel.shape().value_line(head, lo, strip)..],
                    depth: hi - lo,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_cover_every_position_in_order_and_none_is_empty() {
        for seen in 1..=3000.max(WHOLE + PIECES * LINE) {
            let split = Split::of(seen);
            assert_eq!(split == Split::Whole, seen <= WHOLE);
            let mut next = 0;
            let mut count = 0;
            while let Some(piece) = split.positions(count, seen) {
                assert_eq!(piece.start, next);
                assert!(!piece.is_empty() && piece.start.is_multiple_of(LINE));
                next = piece.end;
                count += 1;
            }
            assert_eq!(next, seen);
            assert_eq!(count, if seen > WHOLE { PIECES } else { 1 });
        }
    }
}
