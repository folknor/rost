//! Compose the same kernel operations for encoder windows and decoder steps.
mod decoder;
mod encoder;
#[cfg(test)]
mod tests;
pub use encoder::EncoderScratch;
pub(crate) use encoder::{WindowContext, audio, convolve};

use crate::kernels::{BlockShape, Compute, Epilogue, Inputs, LayerNorm};
use crate::model::FeedForward;

/// A product needs its input while the next one's is written. The wider one holds
/// the hidden activations of one encoder band or the whole decoder pass.
#[derive(Debug, Default)]
pub(crate) struct ProductScratch {
    narrow: Inputs,
    wide: Inputs,
}

impl ProductScratch {
    fn expand_contract(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        shape: BlockShape,
        layer: &FeedForward,
        rows: &mut [f32],
    ) {
        let FeedForward { expand, contract } = layer;
        let input = self.narrow.normalize(compute, norm, shape, rows, expand);
        let hidden = self.wide.gelu(compute, &input, contract, shape);
        hidden.write(rows, Epilogue::Add);
    }
}
