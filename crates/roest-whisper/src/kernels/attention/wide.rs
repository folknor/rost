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
entry! {
    /// The same for a position of an encoder window, which sees all of it.
    #[cold]
    retry_window => retry_window_body(
        window: &WindowHeads, head: usize, query: &[f32], out: &mut [f32]
    )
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
    let mut mean = Mean::new(query.len());

    let seen = run.seen(index).min(run.len);
    match run.source {
        Source::Rows(_) => panic!("incompatible cache layout"),
        Source::Floats(lines) => packed(s, run.shape, lines, head, query, seen, &mut mean),
        Source::Audio(heads) => audio(s, heads.head(head), query, seen, &mut mean),
        #[cfg(feature = "bench")]
        Source::Adjacent(heads) => audio(s, heads.head(head), query, seen, &mut mean),
        Source::Bf16(heads) => audio(s, heads.head(head), query, seen, &mut mean),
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
fn retry_window_body<S: Simd>(
    s: S,
    window: &WindowHeads,
    head: usize,
    query: &[f32],
    out: &mut [f32],
) {
    let mut mean = Mean::new(query.len());
    for first in (0..window.len()).step_by(LINE) {
        let tile = window.tile(head, first / POSITIONS);
        let seen = LINE.min(window.len() - first);
        let at = first % POSITIONS;
        let value = |lane: usize, strip: usize| tile.strips()[strip][at + lane];
        panel(s, query, tile.keys(at / LINE), seen, value, &mut mean);
    }
    mean.finish(out);
}

#[inline(always)]
fn audio<S: Simd, U: Unit>(
    s: S,
    view: crate::kernels::key_values::View<'_, U>,
    query: &[f32],
    seen: usize,
    mean: &mut Mean,
) {
    for first in (0..seen).step_by(LINE) {
        let value = |lane: usize, strip: usize| view.strip(strip)[first + lane];
        panel(
            s,
            query,
            view.keys(first),
            LINE.min(seen - first),
            value,
            mean,
        );
    }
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
    for first in (0..seen).step_by(LINE) {
        let keys = &lines[shape.key_lines(head, first)];
        let value = |lane: usize, strip: usize| lines[shape.value_line(head, first + lane, strip)];
        panel(s, query, keys, LINE.min(seen - first), value, mean);
    }
}

/// The first `seen` positions of one panel of keys. `value` has a line for a position and a strip.
#[inline(always)]
fn panel<S: Simd, U: Unit>(
    s: S,
    query: &[f32],
    keys: &[U],
    seen: usize,
    value_line: impl Fn(usize, usize) -> U,
    mean: &mut Mean,
) {
    let mut value = vec![0.0; query.len().next_multiple_of(LINE)];
    let mut dots = [[0.0; LINE]];
    let query = Rows::dense(query, query.len());
    float_tile::<S, U, 1>(s, query, 0, Panel::dense(keys), &mut dots);
    for (lane, &dot) in dots[0].iter().take(seen).enumerate() {
        for (strip, dst) in value.as_chunks_mut::<LINE>().0.iter_mut().enumerate() {
            for (dst, half) in dst
                .as_chunks_mut()
                .0
                .iter_mut()
                .zip(value_line(lane, strip).load(s))
            {
                s.store(half, dst);
            }
        }
        mean.add(dot, &value);
    }
}

pub(super) struct Mean {
    scale: f32,
    max: f64,
    total: f64,
    sums: Vec<f64>,
}

impl Mean {
    /// For a head `width` wide.
    pub(super) fn new(width: usize) -> Self {
        Self {
            scale: scale_of(width),
            // Below every finite f32 score, but finite so leading negative infinities
            // have weight zero. If no finite score follows, division still gives NaN.
            max: f64::MIN,
            total: 0.0,
            sums: vec![0.0; width],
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
