//! Keep both product inputs across layers, including quantized activations.
use crate::kernels::{
    AudioWrite, BlockShape, Compute, Epilogue, Inputs, LayerNorm, Linear, Qkv, Rows, WindowCache,
};
use crate::model::{AudioProjection, FeedForward, SelfAttention};
use crate::{Cancel, Result};

/// What every operation over one encoder window has in common.
///
/// Each asks the caller whether to stop between its own products. The products are loops of their
/// own, so nothing of the pool is held then. After an error the rows
/// that the operation writes hold parts of a window.
#[derive(Clone, Copy)]
pub(crate) struct WindowContext<'a> {
    pub compute: &'a Compute,
    pub shape: BlockShape,
    pub cancel: Cancel<'a>,
}

/// The final norm feeds all decoder layers. The usual single stack
/// can consume blocks directly. For mixed stacks normalize once and
/// reuse quantized blocks on vector paths. Scalar products quantize per stack.
pub(crate) fn audio(
    inputs: &mut Inputs,
    window: WindowContext<'_>,
    projection: &AudioProjection,
    rows: &[f32],
    to: &mut AudioWrite<'_>,
) -> Result<()> {
    let WindowContext {
        compute,
        shape,
        cancel,
    } = window;
    let norm = &projection.norm;
    if let [stack] = projection.stacks.as_slice() {
        return inputs
            .normalize(compute, norm, shape, rows, &stack.projection)
            .audio(&mut to.next(stack.layers), cancel);
    }
    let mut shared = inputs.shared(compute, norm, shape, rows);
    for stack in &projection.stacks {
        shared
            .product(&stack.projection)
            .audio(&mut to.next(stack.layers), cancel)?;
    }
    Ok(())
}

/// A layer needs two inputs at once. The wider one holds QKV first, then
/// the hidden activations. The residual stream stays in f32 throughout.
#[derive(Debug, Default)]
pub struct EncoderScratch {
    narrow: Inputs,
    wide: Inputs,
}

impl EncoderScratch {
    pub(crate) fn self_attention(
        &mut self,
        window: WindowContext<'_>,
        norm: &LayerNorm,
        layer: &SelfAttention,
        rows: &mut [f32],
        cache: &mut WindowCache,
    ) -> Result<()> {
        let WindowContext {
            compute,
            shape,
            cancel,
        } = window;
        let state = shape.state;
        let qkv = &layer.query_key_value;
        let x = self.narrow.normalize(compute, norm, shape, rows, qkv);
        let products = self.wide.floats(Qkv::width(state) * shape.count);
        x.write(products, Epilogue::Store);
        let Qkv {
            queries,
            keys_values,
        } = Qkv::new(products, state);
        cache.store(compute, keys_values);
        cancel.check()?;
        let found = self.narrow.attend(compute, queries, cache, &layer.out);
        cancel.check()?;
        found.write(rows, Epilogue::Add);
        Ok(())
    }

    /// Normalize the window, expand with GELU, then add the contracted
    /// activations back to `rows`.
    /// Scratch grows on demand and can be reused across layers and windows.
    pub(crate) fn feed_forward(
        &mut self,
        window: WindowContext<'_>,
        norm: &LayerNorm,
        layer: &FeedForward,
        rows: &mut [f32],
    ) -> Result<()> {
        let WindowContext {
            compute,
            shape,
            cancel,
        } = window;
        let FeedForward { expand, contract } = layer;
        let product = self.narrow.normalize(compute, norm, shape, rows, expand);
        let hidden = self.wide.gelu(compute, &product, contract, shape);
        cancel.check()?;
        hidden.write(rows, Epilogue::Add);
        Ok(())
    }
}

/// Both convolutions use float weights and read overlapping windows directly.
pub(crate) fn convolve(compute: &Compute, layer: &Linear, input: Rows<'_>, out: &mut [f32]) {
    compute.window_linear(layer, input, out, Epilogue::Gelu);
}
