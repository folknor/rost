//! Partial softmax for decoder self-attention and cross-attention.

use super::super::{Run, Seen};
use super::*;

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
    match run.prefix().lines() {
        Lines::Floats(lines) => {
            attention_in(s, queries, run, lines, head, positions, scores, result);
        }
        Lines::Halves(lines) => {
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
    let source = run.prefix();
    let start = positions.start;
    let len = positions.len();
    let seen = len.min(source.len().saturating_sub(start));
    let count = queries.count();
    let (stats, sums) = result.split_at_mut(count);
    let suffix = match run.seen {
        Seen::Branches(b) if seen < len => Some(b),
        _ => None,
    };
    let lines_of = if seen > 0 {
        &lines_of[start / LINE * source.chunk_lines()..]
    } else {
        lines_of
    };
    // At most a few thousand, so the conversion is exact.
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / (queries.width() as f32).sqrt();
    // The last panel can have positions that are not seen. They get scores, which nothing reads.
    let lines = len.div_ceil(LINE);
    let tile = &mut sums[..count];
    for line in 0..seen.div_ceil(LINE) {
        tile.fill([0.0; LINE]);
        let keys = &lines_of[source.line(head, line * LINE)..][..source.width()];
        float_tiles(s, queries, Panel::dense(keys), tile);
        for (scores, tile) in scores[line..].iter_mut().step_by(lines).zip(&*tile) {
            *scores = *tile;
        }
    }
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
                let (key, _) = branches.row(run.source, head, i, start + recent - source.len() + j);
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
            Rows::new(scores, count, seen, stride),
            common,
            sums,
        );
    }
    if let Some(branches) = suffix {
        sum_panels(
            s,
            branches,
            head,
            Rows::new(scores, count, len, stride),
            start,
            sums,
        );
        for (i, scores) in scores.chunks_exact(stride).enumerate() {
            for (j, &weight) in scores[recent..len].iter().enumerate() {
                let (_, value) =
                    branches.row(run.source, head, i, start + recent - source.len() + j);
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
fn causal_values<S: Simd, U: Unit>(
    s: S,
    source: &KeyValues,
    head: usize,
    lines_of: &[U],
    scores: Rows<'_>,
    common: usize,
    sums: &mut [[f32; LINE]],
) {
    let count = scores.count();
    // Never multiply a masked weight by a future value, even by zero.
    // Continue the same dot product over the short triangular fringe.

    let step = source.padded_width() / LINE;
    for i in 1..count {
        let mut at = common;
        let end = scores.width().min(common + i);
        while at < end {
            let lane = at % LINE;
            let depth = (end - at).min(LINE - lane);
            let row = Rows::dense(&scores.row(i)[at..][..depth], depth);
            for (strip, sum) in sums[i..].iter_mut().step_by(count).enumerate() {
                let base = source.line(head, at - lane) + source.width() + lane * step + strip;
                let panel = Panel {
                    data: &lines_of[base..],
                    depth,
                    step,
                    segments: 1,
                    stride: 0,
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
            offset: start.saturating_sub(branches.prefix.len()),
            end: (start + len - branches.prefix.len()).min(branches.panels.len() * LINE),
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
    let source = branches.prefix;
    let mut recent = source.len().saturating_sub(start);
    let panels = Panels::new(branches, start, len);
    for block in panels.blocks() {
        let (lo, hi) = panels.lanes(block);
        let mut first = 0;
        while first < count {
            let (panel, stop) = panel_group(branches, block, first, count);
            let Lines::Floats(data) = panel.lines() else {
                unreachable!()
            };
            let keys = &data[panel.line(head, 0)..][..source.width()];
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
            let Lines::Floats(data) = panel.lines() else {
                unreachable!()
            };
            let weights = scores
                .slice(first, end - first)
                .columns(branches.prefix.len() + block * LINE + lo - start, hi - lo);
            let step = panel.padded_width() / LINE;
            for (strip, out) in sums.chunks_exact_mut(count).enumerate() {
                let values = Panel {
                    data: &data[panel.line(head, 0) + panel.width() + lo * step + strip..],
                    depth: hi - lo,
                    step,
                    segments: 1,
                    stride: 0,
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
) -> (&KeyValues, usize) {
    let panel = branches.panel(first, block);
    let mut end = first + 1;
    while end < count && std::ptr::eq(branches.panel(end, block), panel) {
        end += 1;
    }
    (panel, end)
}
