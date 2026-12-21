//! Encoder self-attention. Queries in a task see the same audio, in the
//! same fixed tiles regardless of how many workers are taking tasks.

use super::*;

pub(in crate::kernels) const QUERIES: usize = 24;
const POSITIONS: usize = 64;

entry! {
    /// One head, with the result in strips of 16 columns, all queries per strip.
    flash => flash_body(
        queries: Rows<'_>, source: &KeyValues, head: usize, sums: &mut [[f32; LINE]]
    )
}

#[inline(always)]
fn flash_body<S: Simd>(
    s: S,
    queries: Rows<'_>,
    source: &KeyValues,
    head: usize,
    sums: &mut [[f32; LINE]],
) {
    let Lines::Floats(data) = source.lines() else {
        unreachable!("encoder self-attention uses f32")
    };
    let count = queries.count();
    assert!(count <= QUERIES);
    sums.fill([0.0; LINE]);
    let mut maxima = [f32::NEG_INFINITY; QUERIES];
    // Keep the eight running sums in the same position order as softmax.
    let mut totals = [s.splat(0.0); QUERIES];
    // 6 KiB of scores even at full context. The last panel may read
    // stale lanes, which are excluded from both softmax and the product.
    let mut scores = [[0.0; LINE]; QUERIES * POSITIONS / LINE];
    let mut dots = [[0.0; LINE]; QUERIES];
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / (queries.width() as f32).sqrt();
    for first in (0..source.len()).step_by(POSITIONS) {
        let seen = POSITIONS.min(source.len() - first);
        let panels = seen.div_ceil(LINE);
        let data = &data[first / LINE * source.chunk_lines()..];
        let scores = &mut scores[..count * panels];
        for panel in 0..panels {
            let keys = &data[source.line(head, panel * LINE)..][..source.width()];
            let dots = &mut dots[..count];
            dots.fill([0.0; LINE]);
            float_tiles(s, queries, Panel::dense(keys), dots);
            for (row, dot) in scores.chunks_exact_mut(panels).zip(dots) {
                row[panel] = *dot;
            }
        }
        let stride = panels * LINE;
        let scores = scores.as_flattened_mut();
        for (i, row) in scores.chunks_exact_mut(stride).enumerate() {
            let row = &mut row[..seen];
            if source.len() <= POSITIONS {
                softmax_body(s, row, scale);
                continue;
            }
            // Both the denominator and the unnormalized value sum
            // are relative to this query's largest score so far.
            // A larger score changes the unit of both by exp(old - max).
            let old = maxima[i];
            let max = old.max(scale_scores(s, row, scale));
            if max > old && first != 0 {
                let ratio = exp(s, s.splat(old - max));
                totals[i] = s.mul(totals[i], ratio);
                rescale(s, &mut sums[i..], count, ratio);
            }
            maxima[i] = max;
            totals[i] = powers(s, row, max, totals[i]);
        }
        sum_values(s, scores, stride, source, data, head, seen, sums);
    }
    if source.len() > POSITIONS {
        for i in 0..count {
            rescale(s, &mut sums[i..], count, s.splat(1.0 / total(s, totals[i])));
        }
    }
}

#[inline(always)]
fn rescale<S: Simd>(s: S, sums: &mut [[f32; LINE]], count: usize, factor: S::F) {
    for line in sums.iter_mut().step_by(count) {
        for x in line.as_chunks_mut().0 {
            s.store(s.mul(s.load(x), factor), x);
        }
    }
}
