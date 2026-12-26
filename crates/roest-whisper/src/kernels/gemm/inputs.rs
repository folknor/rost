//! Inputs for encoder bands and wide decoder passes. Quantize at the producer, in
//! small scratch, only when the next matrix wants blocks. GGML can mix
//! float and quantized matrices within a layer.

use super::*;
use crate::kernels::{BlockShape, LayerNorm, WindowHeads, attention};
use buffer::Buffer;

/// Storage for one product's inputs, reused across layers and windows.
#[derive(Debug, Default)]
pub(crate) struct Inputs {
    floats: Buffer,
    blocks: Vec<InputBlock>,
}

impl Inputs {
    pub(crate) fn floats(&mut self, len: usize) -> &mut [f32] {
        self.floats.grow(len);
        buffer::unwritten(&mut self.floats[..len])
    }

    fn blocks(&mut self, Blocks(count): Blocks) -> &mut [InputBlock] {
        if self.blocks.len() < count {
            self.blocks.resize(count, InputBlock::default());
        }
        buffer::unwritten(&mut self.blocks[..count])
    }

    pub(crate) fn normalize<'a>(
        &'a mut self,
        compute: &'a Compute,
        norm: &LayerNorm,
        shape: BlockShape,
        rows: &[f32],
        next: &'a Linear,
    ) -> Gemm<'a> {
        let state = shape.state;
        assert_eq!(norm.gain.len(), state);
        assert_eq!(norm.bias.len(), state);
        match compute.consumer(next) {
            Consumer::Floats(w) => {
                let out = self.floats(rows.len());
                compute.layer_norm(norm, shape, rows, out);
                w.with(Rows::dense(out, state))
            }
            Consumer::Blocks(w) => {
                let isa = w.isa();
                let out = self.blocks(Blocks::covering(rows.len()));
                let blocks_per_row = Blocks::covering(state).count();
                compute.normalize_rows(rows, shape, out, blocks_per_row, &|rows, out| {
                    buffer::with_floats(state, |row| {
                        let out = out.chunks_exact_mut(blocks_per_row);
                        for (x, blocks) in rows.chunks_exact(state).zip(out) {
                            micro::layer_norm(isa, norm, x, row);
                            micro::quantize(isa, row, blocks);
                        }
                    });
                });
                w.with(out, state)
            }
        }
    }

    /// Materialize once for several products with potentially different layouts.
    /// Both passes use parallel row tasks. Delay the second until a stack actually
    /// asks for blocks, since even a multi-stack projection can be all floats.
    pub(crate) fn shared<'a>(
        &'a mut self,
        compute: &'a Compute,
        norm: &LayerNorm,
        shape: BlockShape,
        rows: &[f32],
    ) -> Shared<'a> {
        compute.layer_norm(norm, shape, rows, self.floats(rows.len()));
        Shared {
            compute,
            inputs: self,
            len: rows.len(),
            shape,
            quantized: false,
        }
    }

    fn quantize(&mut self, isa: VectorIsa, len: usize) {
        self.blocks(Blocks::covering(len));
        micro::quantize(
            isa,
            &self.floats[..len],
            &mut self.blocks[..Blocks::covering(len).count()],
        );
    }

    pub(crate) fn attend<'a>(
        &'a mut self,
        compute: &'a Compute,
        window: &WindowHeads,
        next: &'a Linear,
    ) -> Gemm<'a> {
        let state = window.state();
        let len = window.len() * state;
        let width = window.width();
        match compute.consumer(next) {
            Consumer::Floats(w) => {
                let out = self.floats(len);
                compute.window_attention(window, out);
                w.with(Rows::dense(out, state))
            }
            Consumer::Blocks(w) if width.is_multiple_of(BLOCK) => {
                let out = self.blocks(Blocks::covering(len));
                attention::heads(
                    compute,
                    w.isa(),
                    window,
                    out,
                    Blocks::covering(width).count(),
                    |row, dst| micro::quantize(w.isa(), row, dst),
                );
                w.with(out, state)
            }
            Consumer::Blocks(w) => {
                // A block can span several unusually narrow heads.
                compute.window_attention(window, self.floats(len));
                self.quantize(w.isa(), len);
                w.with(&self.blocks[..Blocks::covering(len).count()], state)
            }
        }
    }

    /// Fuse GELU and quantization when the next product consumes blocks.
    pub(crate) fn gelu<'a>(
        &'a mut self,
        compute: &'a Compute,
        expanded: &Gemm<'_>,
        next: &'a Linear,
        shape: BlockShape,
    ) -> Gemm<'a> {
        let BlockShape { hidden, count, .. } = shape;
        let len = count * hidden;
        match compute.consumer(next) {
            Consumer::Floats(w) => {
                let out = self.floats(len);
                expanded.write(out, Epilogue::Gelu);
                w.with(Rows::dense(out, hidden))
            }
            Consumer::Blocks(w) => {
                let Gemm::Vector(product) = expanded else {
                    unreachable!("both products use the same compute layout")
                };
                let out = self.blocks(Blocks::covering(len));
                product.gelu_blocks(out);
                w.with(out, hidden)
            }
        }
    }
}

pub(crate) struct Shared<'a> {
    compute: &'a Compute,
    inputs: &'a mut Inputs,
    shape: BlockShape,
    len: usize,
    quantized: bool,
}

impl Shared<'_> {
    pub(crate) fn product<'a>(&'a mut self, layer: &'a Linear) -> Gemm<'a> {
        match self.compute.consumer(layer) {
            Consumer::Floats(w) => w.with(Rows::dense(
                &self.inputs.floats[..self.len],
                self.shape.state,
            )),
            Consumer::Blocks(w) => {
                if !self.quantized {
                    let blocks = Blocks::covering(self.len);
                    self.inputs.blocks(blocks);
                    self.compute.normalize_rows(
                        &self.inputs.floats[..self.len],
                        self.shape,
                        &mut self.inputs.blocks[..blocks.count()],
                        Blocks::covering(self.shape.state).count(),
                        &|rows, dst| micro::quantize(w.isa(), rows, dst),
                    );
                    self.quantized = true;
                }
                w.with(
                    &self.inputs.blocks[..Blocks::covering(self.len).count()],
                    self.shape.state,
                )
            }
        }
    }
}
