//! What the layers of the encoder and the decoder have in common.

use crate::beams::Tail;
use crate::kernels::{Compute, Epilogue, KeyValues, LayerNorm, Rows, Run, Seen};
use crate::model::{CrossAttention, FeedForward, SelfAttention};

/// The rows that travel through the layers, with buffers to reuse. Every part of a layer reads them
/// normalized and adds its result to them.
#[derive(Debug, Default)]
pub struct Activations {
    /// `[count][state]`
    rows: Vec<f32>,
    /// `[count][state]`
    queries: Vec<f32>,
    /// `[count][state]`
    normed: Vec<f32>,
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
        let each = self.rows.len() / state / tails.len();
        let queries = part(&mut self.queries, self.rows.len());
        let mut tails = tails;
        let parts = tails.iter_mut().flat_map(|tail| tail.parts(each)).collect();
        let input = Rows::dense(&self.rows, state);
        // Each row of the product is a query, then its key and value.
        compute.project(Some(norm), &weights.query_key_value, input, queries, parts);
        let runs: Vec<Run<'_>> = tails
            .into_iter()
            .map(|tail| Run {
                source: tail.finish(each),
                queries: each,
                seen,
            })
            .collect();
        let queries = Rows::dense(queries, state);
        compute.add_attention(queries, &runs, &weights.out, &mut self.rows);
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
        let queries = part(&mut self.queries, self.rows.len());
        let input = Rows::dense(normed, state);
        compute.linear(&weights.query, input, queries, Epilogue::Store);
        let queries = Rows::dense(queries, state);
        let run = Run {
            source: audio,
            queries: queries.count(),
            seen: Seen::First(audio.len()),
        };
        compute.add_attention(queries, &[run], &weights.out, &mut self.rows);
    }

    pub fn feed_forward(&mut self, compute: &Compute, norm: &LayerNorm, weights: &FeedForward) {
        compute.feed_forward(norm, &weights.expand, &weights.contract, &mut self.rows);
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
        let wanted = part(&mut self.queries, len);
        for (out, row) in wanted.chunks_exact_mut(state).zip(want) {
            out.copy_from_slice(&self.rows[row * state..][..state]);
        }
        let normed = part(&mut self.normed, len);
        compute.layer_norm(norm, wanted, normed);
        normed
    }
}
