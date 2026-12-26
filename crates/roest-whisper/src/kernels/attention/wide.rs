//! An overflowing value sum stays nonfinite through rescaling (even by zero),
//! merging and division. Check the finished head once and replay just that
//! query in position order, with the same f32 scores but wider sums. Even
//! normalized weights can round up enough to overflow near f32::MAX.

use super::*;
use crate::kernels::HISTORY;
use crate::kernels::micro::float_tile;

entry! {
    #[cold]
    retry => retry_body(run: Run<'_>, index: usize, head: usize, query: &[f32], out: &mut [f32])
}

#[inline(always)]
fn retry_body<S: Simd>(
    s: S,
    run: Run<'_>,
    index: usize,
    head: usize,
    query: &[f32],
    out: &mut [f32],
) {
    let mut mean = Mean::new(run.shape);

    let seen = run.seen(index).min(run.len);
    match run.source {
        Source::Rows(_) => panic!("incompatible cache layout"),
        Source::Floats(lines) => packed(s, run.shape, lines, head, query, seen, &mut mean),
        Source::Bf16(lines) => packed(s, run.shape, lines, head, query, seen, &mut mean),
    }
    if let Seen::Branches(branches) = run.seen {
        for block in 0..branches.panel_count() {
            let panel = branches.panel(index, block);
            packed(s, run.shape, panel.lines(), head, query, HISTORY, &mut mean);
        }
        for at in branches.panel_count() * HISTORY..branches.len() {
            let (key, value) = branches.row(head, index, at);
            let mut dot = 0.0;
            for (&q, &k) in query.iter().zip(key) {
                dot = s.mul_add_scalar(q, k, dot);
            }
            mean.add(dot, value);
        }
    }
    mean.finish(out);
}

#[inline(always)]
fn packed<S: Simd, U: Unit>(
    s: S,
    shape: &Shape,
    lines: &[U],
    head: usize,
    query: &[f32],
    seen: usize,
    mean: &mut Mean,
) {
    let query = Rows::dense(query, shape.head_width);
    let mut value = vec![0.0; shape.padded];
    for first in (0..seen).step_by(LINE) {
        let keys = Panel::dense(&lines[shape.key_lines(head, first)]);
        let mut dots = [[0.0; LINE]];
        float_tile::<S, U, 1>(s, query, 0, keys, &mut dots);
        for (lane, &dot) in dots[0].iter().take(seen - first).enumerate() {
            for (strip, dst) in value.as_chunks_mut::<LINE>().0.iter_mut().enumerate() {
                let line = lines[shape.value_line(head, first + lane, strip)];
                for (dst, half) in dst.as_chunks_mut().0.iter_mut().zip(line.load(s)) {
                    s.store(half, dst);
                }
            }
            mean.add(dot, &value);
        }
    }
}

pub(super) struct Mean {
    scale: f32,
    max: f64,
    total: f64,
    sums: Vec<f64>,
}

impl Mean {
    pub(super) fn new(shape: &Shape) -> Self {
        Self {
            scale: shape.attention_scale(),
            // Below every finite f32 score, but finite so leading negative infinities
            // have weight zero. If no finite score follows, division still gives NaN.
            max: f64::MIN,
            total: 0.0,
            sums: vec![0.0; shape.head_width],
        }
    }

    pub(super) fn add(&mut self, dot: f32, value: &[f32]) {
        let score = f64::from(dot * self.scale);
        if score > self.max {
            let ratio = (self.max - score).exp();
            self.total *= ratio;
            for sum in &mut self.sums {
                *sum *= ratio;
            }
            self.max = score;
        }
        let weight = (score - self.max).exp();
        self.total += weight;
        for (sum, &x) in self.sums.iter_mut().zip(value) {
            *sum += weight * f64::from(x);
        }
    }

    // The weighted mean of finite values fits back into their format.
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn finish(self, out: &mut [f32]) {
        for (dst, sum) in out.iter_mut().zip(self.sums) {
            *dst = (sum / self.total) as f32;
        }
    }
}
