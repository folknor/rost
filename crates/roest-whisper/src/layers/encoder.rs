//! Keep both product inputs across layers, including quantized activations.
use crate::kernels::{
    AudioCache, Compute, Epilogue, Inputs, Kv, LayerNorm, Linear, Qkv, Rows, WindowCache,
};
use crate::model::{AudioProjection, FeedForward, SelfAttention};

/// The final norm feeds all decoder layers. The usual single stack
/// can consume blocks directly. For mixed stacks normalize once and
/// quantize at most once, on the first request for blocks.
/// On false, discard the partial projection. The caches can be reused.
#[must_use]
pub(crate) fn audio(
    inputs: &mut Inputs,
    compute: &Compute,
    projection: &AudioProjection,
    rows: &[f32],
    mut caches: &mut [AudioCache],
) -> bool {
    let norm = &projection.norm;
    let state = norm.gain.len();
    if let [stack] = projection.stacks.as_slice() {
        return inputs.normalize(compute, norm, rows, stack).audio(caches);
    }
    let mut shared = inputs.shared(compute, norm, rows);
    for stack in &projection.stacks {
        let layers = Kv(state).layers(stack.weight.rows());
        let (group, rest) = caches.split_at_mut(layers);
        caches = rest;
        if !shared.product(stack).audio(group) {
            return false;
        }
    }
    assert!(caches.is_empty());
    true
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
        compute: &Compute,
        norm: &LayerNorm,
        layer: &SelfAttention,
        rows: &mut [f32],
        cache: &mut WindowCache,
    ) {
        let state = norm.gain.len();
        let qkv = &layer.query_key_value;
        let x = self.narrow.normalize(compute, norm, rows, qkv);
        let products = self.wide.floats(Qkv::width(state) * (rows.len() / state));
        x.write(products, Epilogue::Store);
        let Qkv {
            queries,
            keys_values,
        } = Qkv::new(products, state);
        cache.store(compute, keys_values);
        self.narrow
            .attend(compute, queries, cache, &layer.out)
            .write(rows, Epilogue::Add);
    }

    /// Normalize the window, expand with GELU, then add the contracted
    /// activations back to `rows`. Each row has `norm.gain.len()` values.
    /// Scratch grows on demand and can be reused across layers and windows.
    pub fn feed_forward(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        layer: &FeedForward,
        rows: &mut [f32],
    ) {
        let FeedForward { expand, contract } = layer;
        let product = self.narrow.normalize(compute, norm, rows, expand);
        let hidden = expand.weight.rows();
        assert_eq!(hidden, contract.weight.cols());
        let count = rows.len() / norm.gain.len();
        self.wide
            .gelu(compute, &product, contract, count)
            .write(rows, Epilogue::Add);
    }
}

/// Loaded convolutions use floats and read overlapping windows directly.
/// A model built by hand can also use q5_0, as the reference tests do.
pub(crate) fn convolve(compute: &Compute, layer: &Linear, input: Rows<'_>, out: &mut [f32]) {
    compute.window_linear(layer, input, out, Epilogue::Gelu);
}
