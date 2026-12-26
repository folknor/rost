use super::{Compute, Rows, Run, WindowHeads, scale_of};
use crate::kernels::scalar::{dot, softmax};
use crate::pool::Pool;

pub(super) fn attention(pool: &Pool, queries: Rows<'_>, runs: &[Run<'_>], out: &mut [f32]) {
    let rows: Vec<_> = runs
        .iter()
        .flat_map(|run| (0..run.queries).map(move |i| (run, i, run.seen(i))))
        .collect();
    pool.for_each_chunk(out, queries.width(), &|i, out| {
        let (run, index, seen) = rows[i];
        let width = run.shape.head_width;
        let row = run.rows(index);
        let query = queries.row(i);
        for (head, out) in out.chunks_exact_mut(width).enumerate() {
            one_head(
                &query[head * width..][..width],
                seen,
                |at| row(head, at),
                out,
            );
        }
    });
}

/// Every position of the window sees all of it.
pub(super) fn window(compute: &Compute, window: &WindowHeads, out: &mut [f32]) {
    let each = &|i: usize, out: &mut [f32]| {
        for (head, out) in out.chunks_exact_mut(window.width()).enumerate() {
            let query = window.queries(head).row(i);
            one_head(query, window.len(), |at| window.row(head, at), out);
        }
    };
    compute.pool().for_each_chunk(out, window.state(), each);
}

/// `row` has the key and the value of each of the `seen` positions.
fn one_head<'a>(
    query: &[f32],
    seen: usize,
    row: impl Fn(usize) -> (&'a [f32], &'a [f32]),
    out: &mut [f32],
) {
    let scale = scale_of(query.len());
    let mut scores: Vec<f32> = (0..seen).map(|at| dot(query, row(at).0) * scale).collect();
    softmax(&mut scores);
    out.fill(0.0);
    for (at, score) in scores.iter().enumerate() {
        for (out, value) in out.iter_mut().zip(row(at).1) {
            *out += score * value;
        }
    }
    if out.iter().any(|x| !x.is_finite()) {
        let mut mean = super::wide::Mean::new(query.len());
        for at in 0..seen {
            let (key, value) = row(at);
            mean.add(dot(query, key), value);
        }
        mean.finish(out);
    }
}
