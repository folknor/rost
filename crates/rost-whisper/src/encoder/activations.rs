//! What the layers of the encoder and the decoder have in common.

use crate::beams::Tail;
use crate::kernels::{Compute, Epilogue, KeyValues, LayerNorm, Linear, Rows, Run, Seen};
use crate::model::{CrossAttention, FeedForward, SelfAttention};

/// The rows that travel through the layers, with buffers to reuse. Every part of a layer reads them
/// normalized and adds its result to them.
#[derive(Debug, Default)]
pub struct Activations {
    /// `[count][state]`
    rows: Vec<f32>,
    /// `[count][state]`, first the normalized rows, then what attention makes of them.
    normed: Vec<f32>,
    /// `[count][several times state]`, for products that are wider than the rows.
    wide: Vec<f32>,
}

/// The first `len` values of a buffer that only grows. They hold whatever was there before.
fn part(buffer: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
    &mut buffer[..len]
}

impl Activations {
    /// Replaces the rows with `len` values in all, for the caller to write. They hold whatever was
    /// there before.
    pub fn start(&mut self, len: usize) -> &mut [f32] {
        self.rows.resize(len, 0.0);
        &mut self.rows
    }

    /// Self-attention. The rows are divided equally among `tails`, in order. Each group is added to
    /// its own tail, and then looks at the cache behind it as `seen` says.
    pub fn self_attention(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        weights: &SelfAttention,
        tails: Vec<Tail<'_>>,
        seen: Seen,
    ) {
        let state = norm.gain.len();
        let count = self.rows.len() / state;
        let each = count / tails.len();
        let normed = part(&mut self.normed, self.rows.len());
        compute.layer_norm(norm, &self.rows, normed);

        // Each row is a query, then its key and value.
        let width = 3 * state;
        let wide = part(&mut self.wide, count * width);
        let input = Rows::dense(normed, state);
        compute.linear(&weights.query_key_value, input, wide, Epilogue::Store);
        let wide = &*wide;
        let runs: Vec<Run<'_>> = tails
            .into_iter()
            .enumerate()
            .map(|(i, tail)| {
                let rows = &wide[i * each * width + state..];
                Run {
                    source: tail.write(Rows::new(rows, each, 2 * state, width)),
                    queries: each,
                    seen,
                }
            })
            .collect();
        compute.attention(Rows::new(wide, count, state, width), &runs, normed);
        let input = Rows::dense(normed, state);
        compute.linear(&weights.out, input, &mut self.rows, Epilogue::Add);
    }

    /// Attention from every row to all of `audio`. It is a single run whatever texts the rows
    /// belong to, so that a kernel can go through the audio once for all of them.
    pub fn cross_attention(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        weights: &CrossAttention,
        audio: &KeyValues,
    ) {
        let state = norm.gain.len();
        let normed = part(&mut self.normed, self.rows.len());
        compute.layer_norm(norm, &self.rows, normed);
        let queries = part(&mut self.wide, self.rows.len());
        let input = Rows::dense(normed, state);
        compute.linear(&weights.query, input, queries, Epilogue::Store);
        let queries = Rows::dense(queries, state);
        let run = Run {
            source: audio,
            queries: queries.count(),
            seen: Seen::First(audio.len()),
        };
        compute.attention(queries, &[run], normed);
        let input = Rows::dense(normed, state);
        compute.linear(&weights.out, input, &mut self.rows, Epilogue::Add);
    }

    pub fn feed_forward(&mut self, compute: &Compute, norm: &LayerNorm, weights: &FeedForward) {
        let state = norm.gain.len();
        let hidden = weights.expand.weight.rows();
        let normed = part(&mut self.normed, self.rows.len());
        compute.layer_norm(norm, &self.rows, normed);
        let wide = part(&mut self.wide, self.rows.len() / state * hidden);
        let input = Rows::dense(normed, state);
        compute.linear(&weights.expand, input, wide, Epilogue::Gelu);
        let input = Rows::dense(wide, hidden);
        compute.linear(&weights.contract, input, &mut self.rows, Epilogue::Add);
    }

    /// Writes every row, normalized, to `out`.
    pub fn finish(&self, compute: &Compute, norm: &LayerNorm, out: &mut [f32]) {
        compute.layer_norm(norm, &self.rows, out);
    }

    /// The rows numbered in `want`, normalized. They can come in any order and repeat.
    pub fn finish_some(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        want: impl ExactSizeIterator<Item = usize>,
    ) -> &[f32] {
        let state = norm.gain.len();
        let len = want.len() * state;
        let wanted = part(&mut self.wide, len);
        for (out, row) in wanted.chunks_exact_mut(state).zip(want) {
            out.copy_from_slice(&self.rows[row * state..][..state]);
        }
        let normed = part(&mut self.normed, len);
        compute.layer_norm(norm, wanted, normed);
        normed
    }

    /// The product of `input` with `weights`, in a buffer that the next use of `self` overwrites.
    pub fn product(&mut self, compute: &Compute, weights: &Linear, input: Rows<'_>) -> Rows<'_> {
        let width = weights.weight.rows();
        let out = part(&mut self.wide, input.count() * width);
        compute.linear(weights, input, out, Epilogue::Store);
        Rows::dense(out, width)
    }
}
