//! Whole-window operations for the encoder. Quantize at the producer, in
//! small scratch, only when the next matrix wants blocks. GGML can mix
//! float and quantized matrices within a layer.

use super::buffer::{self, Buffer};
use super::gemm::{Gemm, Input, takes_blocks};
use super::products::InputBlock;
use super::q5_0::BLOCK;
use super::{Compute, Epilogue, KeyValues, LayerNorm, Level, Linear, Rows, Run, Seen, vector};
use crate::model::{FeedForward, SelfAttention};

/// Storage for one product's inputs, reused across layers and windows.
#[derive(Debug, Default)]
pub(crate) struct Inputs {
    floats: Buffer,
    blocks: Vec<InputBlock>,
}

impl Inputs {
    fn floats(&mut self, len: usize) -> &mut [f32] {
        self.floats.grow(len);
        &mut self.floats[..len]
    }

    fn blocks(&mut self, len: usize) -> &mut [InputBlock] {
        assert!(len.is_multiple_of(BLOCK));
        let count = len / BLOCK;
        if self.blocks.len() < count {
            self.blocks.resize(count, InputBlock::default());
        }
        &mut self.blocks[..count]
    }

    fn normalize(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        rows: &[f32],
        next: &Linear,
    ) -> Input<'_> {
        let state = norm.gain.len();
        assert_eq!(state, next.weight.cols());
        assert!(rows.len().is_multiple_of(state));
        if takes_blocks(next) {
            let out = self.blocks(rows.len());
            let stride = state / BLOCK;
            compute.pool().for_each_chunk(out, 4 * stride, &|i, chunk| {
                buffer::with_floats(state, |row| {
                    let input = rows[4 * i * state..].chunks_exact(state);
                    for (x, blocks) in input.zip(chunk.chunks_exact_mut(stride)) {
                        vector::layer_norm(compute.isa(), norm, x, row);
                        vector::quantize(compute.isa(), row, blocks);
                    }
                });
            });
            Input::Blocks(out)
        } else {
            let out = self.floats(rows.len());
            compute.layer_norm(norm, rows, out);
            Input::Floats(Rows::dense(out, state))
        }
    }

    /// The final norm feeds all decoder layers. Keep both representations
    /// only if the file mixes float and quantized cross-attention weights.
    pub(crate) fn audio(
        &mut self,
        compute: &Compute,
        projection: &crate::model::AudioProjection,
        rows: &[f32],
        mut caches: &mut [KeyValues],
    ) {
        let state = projection.norm.gain.len();
        let stacks = &projection.stacks;
        let blocks = stacks.iter().any(takes_blocks);
        if blocks && stacks.iter().all(takes_blocks) {
            self.normalize(compute, &projection.norm, rows, &stacks[0]);
        } else {
            compute.layer_norm(&projection.norm, rows, self.floats(rows.len()));
            if blocks {
                self.quantize(compute, rows.len());
            }
        }
        for stack in stacks {
            let layers = stack.weight.rows() / (2 * state);
            let (group, rest) = caches.split_at_mut(layers);
            caches = rest;
            let input = if takes_blocks(stack) {
                Input::Blocks(&self.blocks[..rows.len() / BLOCK])
            } else {
                Input::Floats(Rows::dense(&self.floats[..rows.len()], state))
            };
            Gemm::new(compute, stack, input).audio(group);
        }
        assert!(caches.is_empty());
    }

    fn quantize(&mut self, compute: &Compute, len: usize) {
        self.blocks(len);
        vector::quantize(
            compute.isa(),
            &self.floats[..len],
            &mut self.blocks[..len / BLOCK],
        );
    }

    /// A task owns a head of a block of queries. Give out every block
    /// of one head before starting the next, so workers reuse its K/V.
    pub(super) fn attend(
        &mut self,
        compute: &Compute,
        queries: Rows<'_>,
        source: &KeyValues,
        next: &Linear,
    ) -> Input<'_> {
        let state = queries.width();
        assert_eq!(state, next.weight.cols());
        assert_eq!(state, source.state());
        assert_eq!(compute.isa(), source.isa());
        let len = queries.count() * state;
        let width = source.width();
        if takes_blocks(next) && width.is_multiple_of(BLOCK) {
            let out = self.blocks(len);
            heads(compute, queries, source, out, width / BLOCK, |row, dst| {
                vector::quantize(compute.isa(), row, dst);
            });
            return Input::Blocks(out);
        }
        self.floats.grow(len);
        let out = &mut self.floats[..len];
        if compute.isa().level() == Level::Scalar {
            let run = Run {
                source,
                queries: queries.count(),
                seen: Seen::First(source.len()),
            };
            compute.attention(queries, &[run], out);
        } else {
            heads(compute, queries, source, out, width, |row, dst| {
                dst.copy_from_slice(row);
            });
        }
        if takes_blocks(next) {
            // A quantization block can span several unusually narrow heads.
            self.quantize(compute, len);
            Input::Blocks(&self.blocks[..len / BLOCK])
        } else {
            Input::Floats(Rows::dense(&self.floats[..len], state))
        }
    }
}

#[inline(always)]
fn heads<T: Send>(
    compute: &Compute,
    queries: Rows<'_>,
    source: &KeyValues,
    out: &mut [T],
    per_head: usize,
    emit: impl Fn(&[f32], &mut [T]) + Sync,
) {
    use vector::flash::{QUERIES, flash};
    let count = queries.count();
    let width = source.width();
    let padded = count.next_multiple_of(QUERIES);
    // Transpose just the row references. Each task can then write directly
    // to its disjoint columns in the row-major input of the next GEMM.
    let mut rows: Vec<&mut [T]> = Vec::new();
    rows.resize_with(source.heads() * padded, || &mut []);
    for (i, row) in out.chunks_exact_mut(per_head * source.heads()).enumerate() {
        for (h, dst) in row.chunks_exact_mut(per_head).enumerate() {
            rows[h * padded + i] = dst;
        }
    }
    compute
        .pool()
        .for_each_chunk(&mut rows, QUERIES, &|task, out| {
            let head = task * QUERIES / padded;
            let first = task * QUERIES % padded;
            let n = QUERIES.min(count - first);
            let q = queries.slice(first, n).columns(head * width, width);
            buffer::with_floats(n * source.padded_width() + width, |scratch| {
                let (sums, row) = scratch.split_at_mut(n * source.padded_width());
                let sums = sums.as_chunks_mut().0;
                flash(compute.isa(), q, source, head, sums);
                for (i, dst) in out[..n].iter_mut().enumerate() {
                    for (to, from) in row
                        .chunks_mut(buffer::LINE)
                        .zip(sums[i..].iter().step_by(n))
                    {
                        to.copy_from_slice(&from[..to.len()]);
                    }
                    emit(row, dst);
                }
            });
        });
}

/// A layer needs two inputs at once. The wider one holds QKV first, then
/// the hidden activations. The residual stream stays in f32 throughout.
#[derive(Debug, Default)]
pub(crate) struct Window {
    narrow: Inputs,
    wide: Inputs,
}

impl Window {
    pub(crate) fn self_attention(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        layer: &SelfAttention,
        rows: &mut [f32],
        cache: &mut KeyValues,
    ) {
        let state = norm.gain.len();
        let qkv = &layer.query_key_value;
        let x = self.narrow.normalize(compute, norm, rows, qkv);
        let products = self.wide.floats(3 * rows.len());
        Gemm::new(compute, qkv, x).write(products, Epilogue::Store);
        let products = Rows::dense(products, 3 * state);
        compute.store_window(cache, products.columns(state, 2 * state));
        let queries = products.columns(0, state);
        let found = self.narrow.attend(compute, queries, cache, &layer.out);
        Gemm::new(compute, &layer.out, found).write(rows, Epilogue::Add);
    }

    pub(crate) fn feed_forward(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        layer: &FeedForward,
        rows: &mut [f32],
    ) {
        let FeedForward { expand, contract } = layer;
        let x = self.narrow.normalize(compute, norm, rows, expand);
        let product = Gemm::new(compute, expand, x);
        let hidden = expand.weight.rows();
        assert_eq!(hidden, contract.weight.cols());
        let len = rows.len() / norm.gain.len() * hidden;
        let wide = if takes_blocks(contract) {
            let out = self.wide.blocks(len);
            product.gelu_blocks(out);
            Input::Blocks(out)
        } else {
            let out = self.wide.floats(len);
            product.write(out, Epilogue::Gelu);
            Input::Floats(Rows::dense(out, hidden))
        };
        Gemm::new(compute, contract, wide).write(rows, Epilogue::Add);
    }
}

impl Compute {
    /// Loaded convolutions use floats and read overlapping windows directly.
    /// A model built by hand can also use q5_0, as the reference tests do.
    pub(crate) fn convolve(&self, layer: &Linear, input: Rows<'_>, out: &mut [f32]) {
        if takes_blocks(layer) {
            assert_eq!(input.width(), layer.weight.cols());
            let stride = input.width() / BLOCK;
            buffer::with_inputs(input.count() * stride, |blocks| {
                for (i, row) in blocks.chunks_exact_mut(stride).enumerate() {
                    vector::quantize(self.isa(), input.row(i), row);
                }
                Gemm::new(self, layer, Input::Blocks(blocks)).write(out, Epilogue::Gelu);
            });
        } else {
            Gemm::new(self, layer, Input::Floats(input)).write(out, Epilogue::Gelu);
        }
    }

    /// Scatter by cache chunk, leaving the queries in the product buffer.
    /// No chunk is visible to attention until every task has finished.
    fn store_window(&self, cache: &mut KeyValues, rows: Rows<'_>) {
        let mut first = 0;
        let mut chunks: Vec<_> = cache
            .parts(0, rows.count())
            .map(|part| {
                let chunk = rows.slice(first, part.count());
                first += part.count();
                Some((part, chunk))
            })
            .collect();
        self.pool.for_each_chunk(&mut chunks, 1, &|_, chunk| {
            let (part, rows) = chunk[0].take().expect("one write per chunk");
            part.write(rows);
        });
        cache.finish(rows.count());
    }
}
