//! Encoder self-attention. Queries in a task see the same audio, in the
//! same fixed tiles regardless of how many workers are taking tasks.

use super::*;

impl Compute {
    /// Encoder self-attention with f32 output. Every query sees the entire window.
    pub fn window_attention(&self, queries: Rows<'_>, source: &WindowCache, out: &mut [f32]) {
        assert_eq!(
            Some(out.len()),
            queries.count().checked_mul(queries.width())
        );
        match self.isa() {
            Isa::Scalar => self.attention(queries, &[source.all(queries.count())], out),
            Isa::Vector(isa) => heads(
                self,
                isa,
                queries,
                source,
                out,
                source.shape().head_width,
                |row, dst| dst.copy_from_slice(row),
            ),
        }
    }
}

/// A task owns a head of a block of queries. Give out every block
/// of one head before starting the next, so workers reuse its K/V.
#[inline(always)]
pub(in crate::kernels) fn heads<T: Send>(
    compute: &Compute,
    isa: VectorIsa,
    queries: Rows<'_>,
    source: &WindowCache,
    out: &mut [T],
    per_head: usize,
    emit: impl Fn(&[f32], &mut [T]) + Sync,
) {
    let count = queries.count();
    let shape = source.shape();
    assert_eq!(shape.state(), queries.width());
    assert!(source.len() > 0);
    assert!(shape.accepts(compute));
    let width = shape.head_width;
    let block = compute.schedule.window_queries;
    let padded = count.next_multiple_of(block);
    // Transpose just the row references. Each task can then write directly
    // to its disjoint columns in the row-major input of the next GEMM.
    let mut rows: Vec<&mut [T]> = Vec::new();
    rows.resize_with(shape.heads * padded, || &mut []);
    for (i, row) in out.chunks_exact_mut(per_head * shape.heads).enumerate() {
        for (h, dst) in row.chunks_exact_mut(per_head).enumerate() {
            rows[h * padded + i] = dst;
        }
    }
    compute
        .pool()
        .for_each_chunk(&mut rows, block, &|task, out| {
            let head = task * block / padded;
            let first = task * block % padded;
            let n = block.min(count - first);
            let q = queries.slice(first, n).columns(head * width, width);
            buffer::with_floats(n * shape.padded + width, |scratch| {
                let (sums, row) = scratch.split_at_mut(n * shape.padded);
                let sums = sums.as_chunks_mut().0;
                flash(isa, q, source, head, compute.schedule.value_positions, sums);
                for (i, dst) in out[..n].iter_mut().enumerate() {
                    for (to, from) in row
                        .chunks_mut(buffer::LINE)
                        .zip(sums[i..].iter().step_by(n))
                    {
                        to.copy_from_slice(&from[..to.len()]);
                    }
                    if row.iter().any(|x| !x.is_finite()) {
                        wide::retry(isa, source.all(n), i, head, q.row(i), row);
                    }
                    emit(row, dst);
                }
            });
        });
}

/// Capacity of the stack scratch, also when tests schedule smaller batches.
const QUERIES: usize = Schedule::DEFAULT.window_queries;

/// Positions between updates of the sums, which have to be whole panels of the cache. The scores of
/// a tile take 6 KiB, whatever the length of the window.
pub(crate) const POSITIONS: usize = 64;
const _: () = assert!(POSITIONS > 0 && POSITIONS.is_multiple_of(LINE));

entry! {
    /// One head, with the result in strips of 16 columns, all queries per strip.
    flash => flash_body(
        queries: Rows<'_>, source: &WindowCache, head: usize, together: usize,
        sums: &mut [[f32; LINE]]
    )
}

#[inline(always)]
fn flash_body<S: Simd>(
    s: S,
    queries: Rows<'_>,
    source: &WindowCache,
    head: usize,
    together: usize,
    sums: &mut [[f32; LINE]],
) {
    let data = source.lines();
    let shape = source.shape();
    let count = queries.count();
    assert!(count <= QUERIES);
    sums.fill([0.0; LINE]);
    let mut maxima = [f32::NEG_INFINITY; QUERIES];
    // Keep the eight running sums in the same position order as softmax.
    let mut totals = [s.splat(0.0); QUERIES];
    // The last panel may read stale lanes, which are excluded from both softmax and the product.
    let mut scores = [[0.0; LINE]; QUERIES * POSITIONS / LINE];
    let mut dots = [[0.0; LINE]; QUERIES];
    let scale = shape.attention_scale();
    for first in (0..source.len()).step_by(POSITIONS) {
        let seen = POSITIONS.min(source.len() - first);
        let panels = seen.div_ceil(LINE);
        let data = &data[shape.chunk_line(first)..];
        let scores = &mut scores[..count * panels];
        for panel in 0..panels {
            let keys = &data[shape.key_lines(head, panel * LINE)];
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
        sum_values(s, scores, stride, &shape, data, head, seen, together, sums);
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
