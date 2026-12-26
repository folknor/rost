//! Encoder self-attention. Queries in a task see the same audio, in the
//! same fixed tiles regardless of how many workers are taking tasks.

use super::*;

impl Compute {
    /// Encoder self-attention with f32 output. Every position sees the entire window.
    pub fn window_attention(&self, window: &WindowHeads, out: &mut [f32]) {
        assert!(window.len() > 0 && window.accepts(self));
        assert_eq!(out.len(), window.len() * window.state());
        match self.isa() {
            Isa::Scalar => scalar::window(self, window, out),
            Isa::Vector(isa) => heads(self, isa, window, out, window.width(), |row, dst| {
                dst.copy_from_slice(row);
            }),
        }
    }
}

/// A task owns a head of a block of positions, and writes it straight to its columns in the row-major
/// input of the next product.
#[inline(always)]
pub(in crate::kernels) fn heads<T: Send>(
    compute: &Compute,
    isa: VectorIsa,
    window: &WindowHeads,
    out: &mut [T],
    per_head: usize,
    emit: impl Fn(&[f32], &mut [T]) + Sync,
) {
    assert!(window.len() > 0 && window.accepts(compute));
    assert_eq!(out.len(), window.len() * window.heads() * per_head);
    let width = window.width();
    let padded = width.next_multiple_of(LINE);
    let tile = (compute.schedule.window_queries, per_head);
    compute
        .pool()
        .for_each_tile(out, window.heads() * per_head, tile, &|first, col, out| {
            let head = col / per_head;
            let n = out.rows();
            let q = window.queries(head).slice(first, n);
            buffer::with_floats(n * padded + width, |scratch| {
                let (sums, row) = scratch.split_at_mut(n * padded);
                let sums = sums.as_chunks_mut().0;
                flash(isa, q, window, head, sums);
                for i in 0..n {
                    for (to, from) in row.chunks_mut(LINE).zip(strips_of(sums, n, i)) {
                        to.copy_from_slice(&from[..to.len()]);
                    }
                    if row.iter().any(|x| !x.is_finite()) {
                        wide::retry_window(isa, window, head, q.row(i), row);
                    }
                    emit(row, out.row(i));
                }
            });
        });
}

/// Capacity of the stack scratch, also when tests schedule smaller batches.
const QUERIES: usize = Schedule::DEFAULT.window_queries;

/// Positions between updates of the sums, which have to be whole panels of keys. The scores of
/// a tile take 6 KiB, whatever the length of the window.
pub(crate) const POSITIONS: usize = 64;
const _: () = assert!(POSITIONS > 0 && POSITIONS.is_multiple_of(LINE));

entry! {
    /// One head, with the result in strips of 16 columns, all queries per strip.
    flash => flash_body(
        queries: Rows<'_>, window: &WindowHeads, head: usize, sums: &mut [[f32; LINE]]
    )
}

#[inline(always)]
fn flash_body<S: Simd>(
    s: S,
    queries: Rows<'_>,
    window: &WindowHeads,
    head: usize,
    sums: &mut [[f32; LINE]],
) {
    let len = window.len();
    let count = queries.count();
    assert!(count <= QUERIES);
    sums.fill([0.0; LINE]);
    let mut maxima = [f32::NEG_INFINITY; QUERIES];
    // Resuming old queries in a growing preview would need the maxima,
    // totals and unnormalized sums at a whole tile boundary. Only the
    // first layer could use them, for less than 1% of preview time in
    // the measurements under "Growing previews" in reference/performance.md.
    // Keep the eight running sums in the same position order as softmax.
    let mut totals = [s.splat(0.0); QUERIES];
    // The last panel has lanes after the window that hold anything. They get scores like the others, but
    // are excluded from both softmax and the product.
    let mut scores = [[[0.0; LINE]; POSITIONS / LINE]; QUERIES];
    let scores = &mut scores[..count];
    let scale = s.splat(scale_of(window.width()));
    for first in (0..len).step_by(POSITIONS) {
        let seen = POSITIONS.min(len - first);
        let tile = window.tile(head, first / POSITIONS);
        let mut highest = [s.splat(f32::NEG_INFINITY); QUERIES];
        for panel in 0..seen.div_ceil(LINE) {
            let highest = &mut highest[..count];
            score_tiles(s, queries, tile.keys(panel), panel, scale, highest, scores);
        }
        for (i, row) in scores.iter_mut().enumerate() {
            let row = &mut row.as_flattened_mut()[..seen];
            if seen < POSITIONS {
                highest[i] = maximum(s, row);
            }
            let new = highest_lane(s, highest[i]);
            if len <= POSITIONS {
                softmax_scaled(s, row, new);
                continue;
            }
            // Both the denominator and the unnormalized value sum
            // are relative to this query's largest score so far.
            // A larger score changes the unit of both by exp(old - max).
            let old = maxima[i];
            let max = old.max(new);
            if max > old && first != 0 {
                let ratio = exp(s, s.splat(old - max));
                totals[i] = s.mul(totals[i], ratio);
                rescale(s, &mut sums[i..], count, ratio);
            }
            maxima[i] = max;
            totals[i] = powers(s, row, max, totals[i]);
        }
        let weights = Rows::strided(
            scores.as_flattened().as_flattened(),
            RowLayout {
                count,
                width: seen,
                stride: POSITIONS,
            },
        );
        for (values, sums) in tile.strips().iter().zip(sums.chunks_exact_mut(count)) {
            float_tiles(s, weights, Panel::dense(&values[..seen]), sums);
        }
    }
    if len > POSITIONS {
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
