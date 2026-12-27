//! Scheduling for decoder attention. A query's partition depends only on
//! how many positions it sees, even when it shares part of a beam history.

use super::*;
use crate::beams::Branches;
use crate::kernels::HISTORY;
use crate::kernels::Q5_0_BLOCK;
use crate::kernels::buffer::Lines;
use crate::kernels::gemm::InputBlock;
use crate::kernels::micro::{float_tile, quantize};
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
}

/// What one piece of one head has for the queries of a group: a line of statistics for each query,
/// then for each strip of the value a line for each query. Written through `&mut` lines and read
/// through `&` lines, both made here.
///
/// Only the pieces of a split history have statistics. A whole one leaves those lines unwritten.
#[derive(Clone, Copy)]
pub(super) struct GroupSums<T> {
    stats: T,
    /// `[strip][query]`
    strips: T,
}

type Sums<'a> = GroupSums<&'a [[f32; LINE]]>;
type SumsMut<'a> = GroupSums<&'a mut [[f32; LINE]]>;

/// Where a line of statistics has the largest score and the denominator.
const MAX: usize = 0;
const DENOMINATOR: usize = 1;

/// Lines for each query of a group when the value has `width` columns.
fn lines_per_query(width: usize) -> usize {
    1 + width.div_ceil(LINE)
}

impl<'a> Sums<'a> {
    #[inline(always)]
    fn new(lines: &'a [[f32; LINE]], queries: usize) -> Self {
        let (stats, strips) = lines.split_at(queries);
        Self { stats, strips }
    }
}

impl<'a> SumsMut<'a> {
    #[inline(always)]
    fn new(lines: &'a mut [[f32; LINE]], queries: usize) -> Self {
        let (stats, strips) = lines.split_at_mut(queries);
        Self { stats, strips }
    }
}

pub(super) fn compute(
    compute: &Compute,
    isa: VectorIsa,
    queries: Rows<'_>,
    runs: &[Run<'_>],
    out: &mut [f32],
) {
    heads(
        compute,
        isa,
        queries,
        runs,
        out,
        runs[0].shape.head_width,
        |batch, head, parts, tile| {
            batch.finish(isa, head, parts, tile);
        },
    );
}

/// Finish a whole head, including any wide retry, before quantizing its rows.
pub(super) fn blocks(
    compute: &Compute,
    isa: VectorIsa,
    queries: Rows<'_>,
    runs: &[Run<'_>],
    out: &mut [InputBlock],
) {
    let width = runs[0].shape.head_width;
    heads(
        compute,
        isa,
        queries,
        runs,
        out,
        width / Q5_0_BLOCK,
        |batch, head, parts, tile| {
            buffer::with_floats(queries.count() * width, |values| {
                batch.finish(isa, head, parts, &mut Tile::dense(values, width));
                for (i, row) in values.chunks_exact(width).enumerate() {
                    quantize(isa, row, tile.row(i));
                }
            });
        },
    );
}

fn heads<T: Send>(
    compute: &Compute,
    isa: VectorIsa,
    queries: Rows<'_>,
    runs: &[Run<'_>],
    out: &mut [T],
    columns: usize,
    finish: impl Fn(&Batch<'_>, usize, &[[f32; LINE]], &mut Tile<'_, T>) + Sync,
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
    };
    let size = batch.size();
    let pieces = if groups.iter().all(|group| group.split == Split::Whole) {
        1
    } else {
        PIECES
    };
    let tile = (rows, columns);
    if pieces == 1 || heads.is_multiple_of(pool.threads()) {
        // When heads already divide evenly, keep the same partial sums
        // local to a worker and spare the second trip through the pool.
        pool.for_each_tile(out, heads * columns, tile, &|_, col, out| {
            buffer::with_floats(pieces * size * LINE, |scratch| {
                let parts = scratch.as_chunks_mut().0;
                for (i, part) in parts.chunks_exact_mut(size).enumerate() {
                    batch.part(isa, col / columns, i, part);
                }
                finish(&batch, col / columns, parts, out);
            });
        });
    } else {
        buffer::with_floats(heads * pieces * size * LINE, |scratch| {
            let parts = scratch.as_chunks_mut().0;
            pool.for_each_chunk(parts, size, &|i, part| {
                batch.part(isa, i / pieces, i % pieces, part);
            });
            pool.for_each_tile(out, heads * columns, tile, &|_, col, out| {
                let first = col / columns * pieces * size;
                finish(&batch, col / columns, &parts[first..][..pieces * size], out);
            });
        });
    }
}

impl Batch<'_> {
    /// Lines that one piece of one head takes.
    fn size(&self) -> usize {
        self.queries.count() * lines_per_query(self.width)
    }

    /// The lines of `group` among those of a piece.
    fn lines(&self, group: &Group<'_>) -> Range<usize> {
        let each = lines_per_query(self.width);
        group.first * each..(group.first + group.run.queries) * each
    }

    /// Each task owns one head and one piece, including all queries that
    /// share the same cache.
    /// What belongs to a whole group stays unwritten in all pieces but the first.
    fn part(&self, isa: VectorIsa, head: usize, piece: usize, out: &mut [[f32; LINE]]) {
        let queries = self.queries.columns(head * self.width, self.width);
        for group in self.groups {
            let Some(positions) = group.positions(piece) else {
                continue;
            };
            let count = group.run.queries;
            let sums = &mut out[self.lines(group)];
            // Every piece uses the same ancestry order, even a piece entirely
            // in the prefix. Scatter only after merging, before any wide retry.
            let order = match group.run.seen {
                Seen::Branches(b) => b.order(),
                _ => &[],
            };
            let extra = order.len() * self.width;
            buffer::with_floats(
                extra + count * positions.len().next_multiple_of(LINE),
                |scratch| {
                    let (ordered, scores) = scratch.split_at_mut(extra);
                    let rows = queries.slice(group.first, count);
                    let rows = if order.is_empty() {
                        rows
                    } else {
                        for (dst, &i) in ordered.chunks_exact_mut(self.width).zip(order) {
                            dst.copy_from_slice(rows.row(i));
                        }
                        Rows::dense(ordered, self.width)
                    };
                    attention(
                        isa,
                        rows,
                        *group,
                        head,
                        positions,
                        scores.as_chunks_mut().0,
                        sums,
                    );
                },
            );
        }
    }

    /// `parts` holds the pieces of one head, one after another.
    fn finish(&self, isa: VectorIsa, head: usize, parts: &[[f32; LINE]], out: &mut Tile<'_, f32>) {
        for group in self.groups {
            let &Group {
                first, run, split, ..
            } = group;
            let queries = run.queries;
            let destination = |i| match run.seen {
                Seen::Branches(b) => first + b.original(i),
                _ => first + i,
            };
            let of_piece =
                |piece: usize| Sums::new(&parts[piece * self.size()..][self.lines(group)], queries);
            match split {
                Split::Whole => {
                    let Sums { strips, .. } = of_piece(0);
                    for query in 0..queries {
                        let found = strips_of(strips, queries, query).flatten();
                        for (to, &x) in out.row(destination(query)).iter_mut().zip(found) {
                            *to = x;
                        }
                    }
                }
                Split::Pieces { .. } => {
                    let pieces = std::array::from_fn(of_piece);
                    for query in 0..queries {
                        merge(isa, &pieces, queries, query, out.row(destination(query)));
                    }
                }
            }
            for query in 0..queries {
                let row = out.row(first + query);
                if row.iter().any(|x| !x.is_finite()) {
                    let all = self.queries.row(first + query);
                    let own = &all[head * self.width..][..self.width];
                    wide::retry(isa, run, query, head, own, row);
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
    /// One query over all pieces of its history.
    merge => merge_body(
        pieces: &[Sums<'_>; PIECES], queries: usize, query: usize, out: &mut [f32]
    )
}

/// Rescale the unnormalized value sums of all pieces to the largest score, then
/// normalize once. Always accumulate in position order, even on one thread.
#[inline(always)]
fn merge_body<S: Simd>(
    s: S,
    pieces: &[Sums<'_>; PIECES],
    queries: usize,
    query: usize,
    out: &mut [f32],
) {
    let mut max = pieces[0].stats[query][MAX];
    for piece in &pieces[1..] {
        max = max.max(piece.stats[query][MAX]);
    }
    let mut ratios = [0.0; LANES];
    for (ratio, piece) in ratios.iter_mut().zip(pieces) {
        *ratio = piece.stats[query][MAX] - max;
    }
    s.store(exp(s, s.load(&ratios)), &mut ratios);
    let mut sum = pieces[0].stats[query][DENOMINATOR] * ratios[0];
    for (piece, &ratio) in pieces[1..].iter().zip(&ratios[1..PIECES]) {
        sum = s.mul_add_scalar(piece.stats[query][DENOMINATOR], ratio, sum);
    }
    let inverse = s.splat(1.0 / sum);
    for (strip, row) in out.chunks_mut(LINE).enumerate() {
        let at = strip * queries + query;
        let lines = pieces
            .each_ref()
            .map(|piece| piece.strips[at].as_chunks::<LANES>().0);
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
        Source::Audio(heads) => {
            audio(
                s,
                queries,
                group,
                heads.head(head),
                positions,
                scores,
                result,
            );
        }
        #[cfg(feature = "bench")]
        Source::Adjacent(heads) => {
            audio(
                s,
                queries,
                group,
                heads.head(head),
                positions,
                scores,
                result,
            );
        }
        Source::Bf16(heads) => {
            audio(
                s,
                queries,
                group,
                heads.head(head),
                positions,
                scores,
                result,
            );
        }
    }
}

/// A piece sees a dense interval of every value strip. Keep the same
/// position order and one softmax per piece as for a text prefix. Online
/// rescaling within the piece would change the rounding and can change text.
#[inline(always)]
fn audio<S: Simd, U: Unit>(
    s: S,
    queries: Rows<'_>,
    group: Group<'_>,
    view: crate::kernels::key_values::View<'_, U>,
    positions: Range<usize>,
    scores: &mut [[f32; LINE]],
    result: &mut [[f32; LINE]],
) {
    let count = queries.count();
    let width = queries.width();
    let result = SumsMut::new(result, count);
    let lines = positions.len().div_ceil(LINE);
    let scale = scale_of(width);
    let keys = positions.clone().step_by(LINE).map(|at| view.keys(at));
    score_keys(s, queries, keys, lines, scores, &mut result.strips[..count]);
    let scores = scores.as_flattened_mut();
    let stride = lines * LINE;
    for (i, row) in scores.chunks_exact_mut(stride).enumerate() {
        weights(
            s,
            &mut row[..positions.len()],
            scale,
            group.split,
            &mut result.stats[i],
        );
    }
    let weights = Rows::dense(scores, stride).columns(0, positions.len());
    result.strips.fill([0.0; LINE]);
    for (strip, sums) in result.strips.chunks_exact_mut(count).enumerate() {
        float_tiles(
            s,
            weights,
            Panel::dense(&view.strip(strip)[positions.clone()]),
            sums,
        );
    }
}

#[inline(always)]
fn weights<S: Simd>(s: S, row: &mut [f32], scale: f32, split: Split, stats: &mut [f32; LINE]) {
    match split {
        Split::Whole => softmax_body(s, row, scale),
        Split::Pieces { .. } => {
            let max = scale_scores(s, row, scale);
            stats[MAX] = max;
            stats[DENOMINATOR] = total(s, powers(s, row, max, s.splat(0.0)));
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
    let result = SumsMut::new(result, count);
    let suffix = match run.seen {
        Seen::Branches(b) if seen < len => Some(Panels::new(b, run.len, start, len)),
        _ => None,
    };
    let lines_of = if seen > 0 {
        &lines_of[source.chunk_line(start)..]
    } else {
        lines_of
    };
    let scale = scale_of(source.head_width);
    // The last panel can have positions that are not seen. They get scores, which nothing reads.
    let lines = len.div_ceil(LINE);
    // The first strip is also where scores are made, until the sums begin.
    let tile = &mut result.strips[..count];
    let keys = (0..seen.div_ceil(LINE)).map(|line| &lines_of[source.key_lines(head, line * LINE)]);
    score_keys(s, queries, keys, lines, scores, tile);
    let scores = scores.as_flattened_mut();
    let stride = lines * LINE;
    let recent = if let Some(panels) = &suffix {
        score_panels(s, panels, head, queries, scores, stride, tile);
        panels.recent()
    } else {
        seen
    };
    for (i, scores) in scores.chunks_exact_mut(stride).enumerate() {
        if let Some(Panels { branches, .. }) = suffix {
            let first = start + recent - run.len;
            score_recent(s, queries.row(i), &mut scores[recent..len], |j| {
                branches.row(head, branches.original(i), first + j).0
            });
        }
        let visible = run.seen(i);
        let row = &mut scores[..len.min(visible - start)];
        weights(s, row, scale, split, &mut result.stats[i]);
    }
    let sums = result.strips;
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
    if let Some(panels) = &suffix {
        let branches = panels.branches;
        let seen = Rows::dense(scores, stride).columns(0, len);
        sum_panels(s, panels, head, seen, sums);
        for (i, scores) in scores.chunks_exact(stride).enumerate() {
            for (j, &weight) in scores[recent..len].iter().enumerate() {
                let (_, value) =
                    branches.row(head, branches.original(i), start + recent - run.len + j);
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

/// A lane is a position, just as in a packed panel. Reducing across channels
/// instead would change the rounding when the same row moves to the prefix.
#[inline(always)]
fn score_recent<'a, S: Simd>(
    s: S,
    query: &[f32],
    scores: &mut [f32],
    key: impl Fn(usize) -> &'a [f32],
) {
    for (block, out) in scores.chunks_mut(LANES).enumerate() {
        let first = block * LANES;
        if query.len() == 64 && out.len() >= LANES / 2 {
            // Repeat a valid row in unused lanes. Only the live scores leave here.
            let mut keys = [key(first).as_chunks::<LANES>().0; LANES];
            for (i, row) in keys[1..out.len()].iter_mut().enumerate() {
                *row = key(first + i + 1).as_chunks().0;
            }
            let mut dot = s.splat(0.);
            for (i, q) in query.as_chunks::<LANES>().0.iter().enumerate() {
                let columns = s.transpose(keys.map(|k| s.load(&k[i])));
                for (&q, column) in q.iter().zip(columns) {
                    dot = s.mul_add(s.splat(q), column, dot);
                }
            }
            let mut result = [0.; LANES];
            s.store(dot, &mut result);
            out.copy_from_slice(&result[..out.len()]);
        } else {
            for (j, score) in out.iter_mut().enumerate() {
                let mut dot = 0.0;
                for (&q, &k) in query.iter().zip(key(first + j)) {
                    dot = s.mul_add_scalar(q, k, dot);
                }
                *score = dot;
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
    together: usize,
    sums: &mut [[f32; LINE]],
) {
    let count = scores.len() / stride;
    for first in (0..seen).step_by(together) {
        let some = (seen - first).min(together);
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
                    segments,
                    stride: source.chunk_lines(),
                };
                float_tiles(s, scores, panel, sums);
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

/// The part of a range of positions that is in packed panels, and where its scores go. Panels begin
/// immediately after the shared prefix, which need not end at a multiple of `LINE`. The
/// range may cut either end of a panel, and goes on into the recent rows.
struct Panels<'a> {
    branches: Branches<'a>,
    /// Positions before the first panel.
    prefix: usize,
    start: usize,
    len: usize,
    offset: usize,
    end: usize,
}

impl<'a> Panels<'a> {
    #[inline(always)]
    fn new(branches: Branches<'a>, prefix: usize, start: usize, len: usize) -> Self {
        Self {
            branches,
            prefix,
            start,
            len,
            offset: start.saturating_sub(prefix),
            end: (start + len - prefix).min(branches.panel_count() * HISTORY),
        }
    }

    #[inline(always)]
    fn blocks(&self) -> Range<usize> {
        self.offset / HISTORY..self.end.div_ceil(HISTORY)
    }

    /// The lanes of a block, from the first to before the second, and which score the first one has.
    #[inline(always)]
    fn lanes(&self, block: usize) -> (usize, usize, usize) {
        let first = self.offset.saturating_sub(block * HISTORY);
        (
            first,
            HISTORY.min(self.end - block * HISTORY),
            self.prefix + block * HISTORY + first - self.start,
        )
    }

    /// The first score to fill from recent rows.
    #[inline(always)]
    fn recent(&self) -> usize {
        let packed = self.prefix + self.branches.panel_count() * HISTORY;
        packed.saturating_sub(self.start).min(self.len)
    }
}

#[inline(always)]
fn score_panels<S: Simd>(
    s: S,
    panels: &Panels<'_>,
    head: usize,
    queries: Rows<'_>,
    scores: &mut [f32],
    stride: usize,
    tile: &mut [[f32; LINE]],
) {
    let count = queries.count();
    for block in panels.blocks() {
        let (lo, hi, at) = panels.lanes(block);
        let mut first = 0;
        while first < count {
            let (panel, stop) = panels.branches.group(block, first);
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
                let at = (first + i) * stride + at;
                scores[at..][..hi - lo].copy_from_slice(&t[lo..hi]);
            }
            first = stop;
        }
    }
}

/// Continue the sums in order, one packed block per ancestry group.
#[inline(always)]
fn sum_panels<S: Simd>(
    s: S,
    panels: &Panels<'_>,
    head: usize,
    scores: Rows<'_>,
    sums: &mut [[f32; LINE]],
) {
    let count = scores.count();
    for block in panels.blocks() {
        let (lo, hi, at) = panels.lanes(block);
        let mut first = 0;
        while first < count {
            let (panel, end) = panels.branches.group(block, first);
            let data = panel.lines();
            let weights = scores.slice(first, end - first).columns(at, hi - lo);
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
