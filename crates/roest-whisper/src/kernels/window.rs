//! Whole-window operations for the encoder. Quantize at the producer, in
//! small scratch, only when the next matrix wants blocks. GGML can mix
//! float and quantized matrices within a layer.

use super::buffer::{self, Buffer};
use super::gemm::{Consumer, Gemm};
use super::products::InputBlock;
use super::q5_0::BLOCK;
use super::stacked::{Kv, Qkv};
use super::{
    AudioCache, Compute, Epilogue, Isa, LayerNorm, Linear, Rows, VectorIsa, WindowCache, vector,
};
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

    fn normalize<'a>(
        &'a mut self,
        compute: &Compute,
        norm: &LayerNorm,
        rows: &[f32],
        next: Consumer<'a>,
    ) -> Gemm<'a> {
        let state = norm.gain.len();
        assert!(rows.len().is_multiple_of(state));
        match next {
            Consumer::Floats(w) => {
                let out = self.floats(rows.len());
                compute.layer_norm(norm, rows, out);
                w.with(Rows::dense(out, state))
            }
            Consumer::Blocks(w) => {
                let isa = w.isa();
                let out = self.blocks(rows.len());
                let stride = state / BLOCK;
                compute.pool().for_each_chunk(out, 4 * stride, &|i, chunk| {
                    buffer::with_floats(state, |row| {
                        let input = rows[4 * i * state..].chunks_exact(state);
                        for (x, blocks) in input.zip(chunk.chunks_exact_mut(stride)) {
                            vector::layer_norm(isa, norm, x, row);
                            vector::quantize(isa, row, blocks);
                        }
                    });
                });
                w.with(out, state)
            }
        }
    }

    /// The final norm feeds all decoder layers. The usual single stack
    /// can consume blocks directly. For mixed stacks normalize once and
    /// quantize at most once, on the first request for blocks.
    pub(crate) fn audio(
        &mut self,
        compute: &Compute,
        projection: &crate::model::AudioProjection,
        rows: &[f32],
        mut caches: &mut [AudioCache],
    ) {
        let norm = &projection.norm;
        let state = norm.gain.len();
        if let [stack] = projection.stacks.as_slice() {
            self.normalize(compute, norm, rows, compute.consumer(stack))
                .audio(caches);
            return;
        }
        compute.layer_norm(norm, rows, self.floats(rows.len()));
        let mut quantized = false;
        for stack in &projection.stacks {
            let layers = Kv(state).layers(stack.weight.rows());
            let (group, rest) = caches.split_at_mut(layers);
            caches = rest;
            match compute.consumer(stack) {
                Consumer::Floats(w) => w.with(Rows::dense(&self.floats[..rows.len()], state)),
                Consumer::Blocks(w) => {
                    if !quantized {
                        self.quantize(w.isa(), rows.len());
                        quantized = true;
                    }
                    w.with(&self.blocks[..rows.len() / BLOCK], state)
                }
            }
            .audio(group);
        }
        assert!(caches.is_empty());
    }

    fn quantize(&mut self, isa: VectorIsa, len: usize) {
        self.blocks(len);
        vector::quantize(isa, &self.floats[..len], &mut self.blocks[..len / BLOCK]);
    }

    fn attend<'a>(
        &'a mut self,
        compute: &Compute,
        queries: Rows<'_>,
        source: &WindowCache,
        next: Consumer<'a>,
    ) -> Gemm<'a> {
        let state = queries.width();
        let len = queries.count() * state;
        let width = source.shape().width;
        match next {
            Consumer::Floats(w) => {
                let out = self.floats(len);
                compute.window_attention(queries, source, out);
                w.with(Rows::dense(out, state))
            }
            Consumer::Blocks(w) if width.is_multiple_of(BLOCK) => {
                let out = self.blocks(len);
                heads(
                    compute,
                    w.isa(),
                    queries,
                    source,
                    out,
                    width / BLOCK,
                    |row, dst| vector::quantize(w.isa(), row, dst),
                );
                w.with(out, state)
            }
            Consumer::Blocks(w) => {
                // A block can span several unusually narrow heads.
                compute.window_attention(queries, source, self.floats(len));
                self.quantize(w.isa(), len);
                w.with(&self.blocks[..len / BLOCK], state)
            }
        }
    }

    /// Fuse GELU and quantization when the next product consumes blocks.
    fn contract(
        &mut self,
        expanded: &Gemm<'_>,
        next: Consumer<'_>,
        hidden: usize,
        len: usize,
        rows: &mut [f32],
    ) {
        if let (Gemm::Vector(product), Consumer::Blocks(w)) = (expanded, next) {
            let out = self.blocks(len);
            product.gelu_blocks(out);
            w.with(out, hidden).write(rows, Epilogue::Add);
        } else {
            let out = self.floats(len);
            expanded.write(out, Epilogue::Gelu);
            next.write_rows(Rows::dense(out, hidden), rows, Epilogue::Add);
        }
    }
}

impl Compute {
    /// Encoder self-attention with f32 output. Every query sees the entire window.
    pub fn window_attention(&self, queries: Rows<'_>, source: &WindowCache, out: &mut [f32]) {
        assert_eq!(
            Some(out.len()),
            queries.count().checked_mul(queries.width())
        );
        match self.isa() {
            Isa::Scalar => self.attention(queries, &[source.all(queries.count())], out),
            Isa::Vector(isa) => heads(
                self,
                isa,
                queries,
                source,
                out,
                source.shape().width,
                |row, dst| dst.copy_from_slice(row),
            ),
        }
    }
}

/// A task owns a head of a block of queries. Give out every block
/// of one head before starting the next, so workers reuse its K/V.
#[inline(always)]
fn heads<T: Send>(
    compute: &Compute,
    isa: VectorIsa,
    queries: Rows<'_>,
    source: &WindowCache,
    out: &mut [T],
    per_head: usize,
    emit: impl Fn(&[f32], &mut [T]) + Sync,
) {
    use vector::flash::{QUERIES, flash};
    let count = queries.count();
    let shape = source.shape();
    assert_eq!(shape.state(), queries.width());
    assert!(source.len() > 0);
    assert!(shape.accepts(compute));
    let width = shape.width;
    let padded = count.next_multiple_of(QUERIES);
    // Transpose just the row references. Each task can then write directly
    // to its disjoint columns in the row-major input of the next GEMM.
    let mut rows: Vec<&mut [T]> = Vec::new();
    rows.resize_with(shape.heads * padded, || &mut []);
    for (i, row) in out.chunks_exact_mut(per_head * shape.heads).enumerate() {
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
            buffer::with_floats(n * shape.padded + width, |scratch| {
                let (sums, row) = scratch.split_at_mut(n * shape.padded);
                let sums = sums.as_chunks_mut().0;
                flash(isa, q, source, head, sums);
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
        cache: &mut WindowCache,
    ) {
        let state = norm.gain.len();
        let qkv = &layer.query_key_value;
        let x = self
            .narrow
            .normalize(compute, norm, rows, compute.consumer(qkv));
        let products = self.wide.floats(Qkv::width(state) * (rows.len() / state));
        x.write(products, Epilogue::Store);
        let Qkv {
            queries,
            keys_values,
        } = Qkv::new(products, state);
        cache.store(compute.pool(), keys_values);
        self.narrow
            .attend(compute, queries, cache, compute.consumer(&layer.out))
            .write(rows, Epilogue::Add);
    }

    pub(crate) fn feed_forward(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        layer: &FeedForward,
        rows: &mut [f32],
    ) {
        let FeedForward { expand, contract } = layer;
        let product = self
            .narrow
            .normalize(compute, norm, rows, compute.consumer(expand));
        let hidden = expand.weight.rows();
        assert_eq!(hidden, contract.weight.cols());
        let len = rows.len() / norm.gain.len() * hidden;
        self.wide
            .contract(&product, compute.consumer(contract), hidden, len, rows);
    }
}

impl Compute {
    /// Loaded convolutions use floats and read overlapping windows directly.
    /// A model built by hand can also use q5_0, as the reference tests do.
    pub(crate) fn convolve(&self, layer: &Linear, input: Rows<'_>, out: &mut [f32]) {
        self.consumer(layer).write_rows(input, out, Epilogue::Gelu);
    }
}
