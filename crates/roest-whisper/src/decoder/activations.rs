//! The rows of a prompt or a decoding step.

use std::ops::Range;

use super::Decoder;
use crate::beams::BeamCache;
use crate::kernels::{BlockShape, Compute, Epilogue, LayerNorm, Rows, Run};
use crate::layers;
use crate::model::{CrossAttention, DecoderWeights, SelfAttention};
use crate::{Cancel, Result};

/// The rows that travel through the layers, with buffers to reuse. Every part of a layer reads them
/// normalized and adds its result to them.
#[derive(Default)]
pub struct Activations {
    /// `[count][state]`
    rows: Vec<f32>,
    /// `[count][state]`
    queries: Vec<f32>,
    /// `[count][state]`
    normed: Vec<f32>,
}

impl std::fmt::Debug for Activations {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Activations").finish_non_exhaustive()
    }
}

/// The first `len` values of a buffer that only grows. They hold whatever was there before.
fn part(buffer: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
    &mut buffer[..len]
}

/// One search or the two halves of a recovery fit on the stack.
enum Streams<T> {
    One([T; 1]),
    Two([T; 2]),
    // The batch API accepts arbitrary slices. Keep larger batches working
    // when callers group more than one recovery pair.
    Many(Vec<T>),
}

impl<T> Streams<T> {
    fn collect(mut items: impl Iterator<Item = T>) -> Self {
        let first = items.next().expect("a live stream");
        let Some(second) = items.next() else {
            return Self::One([first]);
        };
        let Some(third) = items.next() else {
            return Self::Two([first, second]);
        };
        let mut all = vec![first, second, third];
        all.extend(items);
        Self::Many(all)
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::One(one) => one,
            Self::Two(two) => two,
            Self::Many(all) => all,
        }
    }
}

#[test]
fn batches_keep_stream_order_across_the_stack_limit() {
    for n in 1..=4 {
        let streams = Streams::collect(0..n);
        assert_eq!(streams.as_slice(), (0..n).collect::<Vec<_>>());
    }
}

impl Activations {
    /// Replaces the rows with `len` values in all, for the caller to write. They hold whatever was
    /// there before.
    pub fn start(&mut self, len: usize) -> &mut [f32] {
        self.rows.resize(len, 0.0);
        &mut self.rows
    }

    /// Reads the tokens and takes them through every layer, asking between groups of layers
    /// whether to stop.
    pub(super) fn forward(
        &mut self,
        weights: &DecoderWeights,
        compute: &Compute,
        shape: BlockShape,
        models: &mut [Decoder<'_>],
        inputs: &[&[u32]],
        cancel: Cancel<'_>,
    ) -> Result<()> {
        let BlockShape { count, state, .. } = shape;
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
        let layers = weights.layers.len();
        let together = compute.layers_per_region(count);
        for first in (0..layers).step_by(together) {
            // Nothing of the pool is held here. The histories stay open until the end of the pass.
            cancel.check()?;
            let some = first..layers.min(first + together);
            compute
                .pool()
                .region(|| self.layers(weights, compute, shape, models, inputs, some));
        }
        Ok(())
    }

    /// Takes the rows through the layers numbered in `some`, on one team.
    fn layers(
        &mut self,
        weights: &DecoderWeights,
        compute: &Compute,
        shape: BlockShape,
        models: &mut [Decoder<'_>],
        inputs: &[&[u32]],
        some: Range<usize>,
    ) {
        for i in some {
            let layer = &weights.layers[i];
            let texts = models
                .iter_mut()
                .zip(inputs)
                .filter(|(_, tokens)| !tokens.is_empty())
                .map(|(model, tokens)| (model.text(), tokens.len()));
            self.self_attention(
                compute,
                &layer.self_attention_norm,
                shape,
                &layer.self_attention,
                i,
                texts,
            );
            let audio = Streams::collect(
                models
                    .iter()
                    .zip(inputs)
                    .filter(|(_, tokens)| !tokens.is_empty())
                    .map(|(model, tokens)| model.storage.cross.layer(i).all(tokens.len())),
            );
            self.cross_attention(
                compute,
                &layer.cross_attention_norm,
                shape,
                &layer.cross_attention,
                audio.as_slice(),
            );
            layers::feed_forward(
                compute,
                &layer.feed_forward_norm,
                shape,
                &layer.feed_forward,
                &mut self.rows,
            );
        }
    }

    /// Each stream writes and reads only its own history.
    fn self_attention<'a>(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        shape: BlockShape,
        weights: &SelfAttention,
        layer: usize,
        texts: impl Iterator<Item = (&'a mut BeamCache, usize)>,
    ) {
        let state = shape.state;
        let queries = part(&mut self.queries, self.rows.len());
        let runs = layers::project(
            compute,
            norm,
            shape,
            &weights.query_key_value,
            &self.rows,
            queries,
            |rows| {
                let mut first = 0;
                let runs = Streams::collect(texts.map(|(text, count)| {
                    let run = text.layer(layer, rows.slice(first, count));
                    first += count;
                    run
                }));
                assert_eq!(first, rows.count());
                runs
            },
        );
        let queries = Rows::dense(queries, state);
        layers::add_attention(
            compute,
            queries,
            runs.as_slice(),
            &weights.out,
            &mut self.rows,
        );
    }

    /// A single run per audio, however many texts share it.
    fn cross_attention(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        shape: BlockShape,
        weights: &CrossAttention,
        audio: &[Run<'_>],
    ) {
        let state = shape.state;
        let normed = part(&mut self.normed, self.rows.len());
        compute.layer_norm(norm, shape, &self.rows, normed);
        let queries = part(&mut self.queries, self.rows.len());
        let input = Rows::dense(normed, state);
        compute.linear(&weights.query, input, queries, Epilogue::Store);
        let queries = Rows::dense(queries, state);
        layers::add_attention(compute, queries, audio, &weights.out, &mut self.rows);
    }

    /// The rows numbered in `want`, normalized. They can come in any order and repeat.
    pub fn finish_some(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        shape: BlockShape,
        want: impl ExactSizeIterator<Item = usize>,
    ) -> &[f32] {
        let state = shape.state;
        let shape = BlockShape {
            count: want.len(),
            ..shape
        };
        let len = shape.count * state;
        let wanted = part(&mut self.queries, len);
        for (out, row) in wanted.chunks_exact_mut(state).zip(want) {
            out.copy_from_slice(&self.rows[row * state..][..state]);
        }
        let normed = part(&mut self.normed, len);
        compute.layer_norm(norm, shape, wanted, normed);
        normed
    }
}
