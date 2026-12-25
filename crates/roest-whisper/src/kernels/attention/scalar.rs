use super::{Rows, Run};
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
        let scale = run.shape.attention_scale();
        let row = run.rows(index);
        let query = queries.row(i);
        for (head, out) in out.chunks_exact_mut(width).enumerate() {
            let query = &query[head * width..][..width];
            let mut scores: Vec<f32> = (0..seen)
                .map(|at| dot(query, row(head, at).0) * scale)
                .collect();
            softmax(&mut scores);
            out.fill(0.0);
            for (at, score) in scores.iter().enumerate() {
                for (out, value) in out.iter_mut().zip(row(head, at).1) {
                    *out += score * value;
                }
            }
            if out.iter().any(|x| !x.is_finite()) {
                let mut mean = super::wide::Mean::new(run.shape);
                for at in 0..seen {
                    let (key, value) = row(head, at);
                    mean.add(dot(query, key), value);
                }
                mean.finish(out);
            }
        }
    });
}
