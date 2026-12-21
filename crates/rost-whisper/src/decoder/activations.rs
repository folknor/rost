//! The rows of a prompt or a decoding step.

use super::Decoder;
use crate::beams::Tail;
use crate::kernels::{Compute, Epilogue, LayerNorm, Rows, Run, Seen};
use crate::model::{CrossAttention, DecoderWeights, FeedForward, SelfAttention};
use crate::{Cancel, Result};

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

/// One search or the two halves of a recovery fit on the stack.
fn with_streams<T>(mut items: impl Iterator<Item = T>, use_all: impl FnOnce(&mut [T])) {
    let first = items.next().expect("a live stream");
    let Some(second) = items.next() else {
        return use_all(&mut [first]);
    };
    let Some(third) = items.next() else {
        return use_all(&mut [first, second]);
    };
    let mut all = vec![first, second, third];
    all.extend(items);
    use_all(&mut all);
}

impl Activations {
    /// Replaces the rows with `len` values in all, for the caller to write. They hold whatever was
    /// there before.
    pub fn start(&mut self, len: usize) -> &mut [f32] {
        self.rows.resize(len, 0.0);
        &mut self.rows
    }

    pub(super) fn forward(
        &mut self,
        weights: &DecoderWeights,
        compute: &Compute,
        models: &mut [Decoder<'_>],
        inputs: &[&[u32]],
        cancel: Cancel<'_>,
    ) -> Result<()> {
        let state = weights.norm.gain.len();
        let count: usize = inputs.iter().map(|t| t.len()).sum();
        let mut rows = self.start(count * state).chunks_exact_mut(state);
        for (model, tokens) in models.iter().zip(inputs) {
            assert!(std::ptr::eq(model.weights, weights));
            let text = model.text_ref();
            let each = tokens.len() / text.beams();
            for (i, &token) in tokens.iter().enumerate() {
                let row = rows.next().expect("one row per token");
                weights.embedding.weight.read_row(token as usize, row);
                let position = &weights.positions[(text.len() + i % each) * state..][..state];
                for (x, position) in row.iter_mut().zip(position) {
                    *x += position;
                }
            }
        }
        for (i, layer) in weights.layers.iter().enumerate() {
            cancel.check()?;
            let tails = models
                .iter_mut()
                .zip(inputs)
                .filter(|(_, tokens)| !tokens.is_empty())
                .map(|(model, tokens)| {
                    let (tail, seen) = model.text().layer(i);
                    (Some(tail), seen, tokens.len())
                });
            with_streams(tails, |tails| {
                self.self_attention(
                    compute,
                    &layer.self_attention_norm,
                    &layer.self_attention,
                    tails,
                );
            });
            let audio = models
                .iter()
                .zip(inputs)
                .filter(|(_, tokens)| !tokens.is_empty())
                .map(|(model, tokens)| {
                    let source = &model.storage.cross.layers[i];
                    Run {
                        source,
                        queries: tokens.len(),
                        seen: Seen::First(source.len()),
                    }
                });
            with_streams(audio, |audio| {
                self.cross_attention(
                    compute,
                    &layer.cross_attention_norm,
                    &layer.cross_attention,
                    audio,
                );
            });
            self.feed_forward(compute, &layer.feed_forward_norm, &layer.feed_forward);
        }
        Ok(())
    }

    /// Each stream writes and reads only its own history.
    fn self_attention(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        weights: &SelfAttention,
        tails: &mut [(Option<Tail<'_>>, Seen<'_>, usize)],
    ) {
        let state = norm.gain.len();
        let queries = part(&mut self.queries, self.rows.len());
        let parts = tails
            .iter_mut()
            .flat_map(|(tail, _, count)| tail.as_mut().expect("open").parts(*count));
        let input = Rows::dense(&self.rows, state);
        // Each row of the product is a query, then its key and value.
        compute.project(norm, &weights.query_key_value, input, queries, parts);
        let runs = tails.iter_mut().map(|(tail, seen, each)| Run {
            source: tail.take().expect("open").finish(*each),
            queries: *each,
            seen: *seen,
        });
        let queries = Rows::dense(queries, state);
        with_streams(runs, |runs| {
            compute.add_attention(queries, runs, &weights.out, &mut self.rows);
        });
    }

    /// A single run per audio, however many texts share it.
    fn cross_attention(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        weights: &CrossAttention,
        audio: &[Run<'_>],
    ) {
        let state = norm.gain.len();
        let normed = part(&mut self.normed, self.rows.len());
        compute.layer_norm(norm, &self.rows, normed);
        let queries = part(&mut self.queries, self.rows.len());
        let input = Rows::dense(normed, state);
        compute.linear(&weights.query, input, queries, Epilogue::Store);
        let queries = Rows::dense(queries, state);
        compute.add_attention(queries, audio, &weights.out, &mut self.rows);
    }

    pub fn feed_forward(&mut self, compute: &Compute, norm: &LayerNorm, weights: &FeedForward) {
        compute.feed_forward(norm, &weights.expand, &weights.contract, &mut self.rows);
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
