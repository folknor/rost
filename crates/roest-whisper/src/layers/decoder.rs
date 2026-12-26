//! Compose decoder operations a block at a time, reusing thread-local scratch.
use crate::kernels::{
    BlockShape, Compute, Epilogue, LayerNorm, Linear, Qkv, Rows, Run, with_floats,
};
use crate::model::FeedForward;

/// Adds to every row, `[rows][state]`, what a feed-forward block makes of it: the row is
/// normalized, then goes through `expand`, a GELU and `contract`.
pub(crate) fn feed_forward(
    compute: &Compute,
    norm: &LayerNorm,
    shape: BlockShape,
    weights: &FeedForward,
    rows: &mut [f32],
) {
    let FeedForward { expand, contract } = weights;
    assert_eq!(shape.hidden, expand.weight.rows());
    let BlockShape { state, count, .. } = shape;
    assert_eq!(rows.len(), count * state);
    compute.for_blocks(rows, state, compute.product_rows(), &|_, rows| {
        let block = BlockShape {
            count: rows.len() / state,
            ..shape
        };
        with_floats(rows.len(), |normed| {
            compute.layer_norm(norm, block, rows, normed);
            compute.add_hidden(expand, contract, Rows::dense(normed, state), rows);
        });
    });
}

/// Adds to `rows` what `project` makes of the attention that [`Compute::attention`] describes.
pub(crate) fn add_attention(
    compute: &Compute,
    queries: Rows<'_>,
    runs: &[Run<'_>],
    project: &Linear,
    rows: &mut [f32],
) {
    compute.attention_blocks(queries, runs, rows, |block, rows| block.add(project, rows));
}

/// Keep queries in the stacked product. Attention already accepts strided rows.
pub(crate) fn project<'a>(
    compute: &Compute,
    norm: &LayerNorm,
    shape: BlockShape,
    layer: &Linear,
    input: &[f32],
    products: &'a mut [f32],
) -> Qkv<'a> {
    let BlockShape { state, count, .. } = shape;
    assert_eq!(products.len(), count * Qkv::width(state));
    with_floats(count * state, |normed| {
        compute.layer_norm(norm, shape, input, normed);
        compute.linear(layer, Rows::dense(normed, state), products, Epilogue::Store);
    });
    Qkv::new(products, state)
}
