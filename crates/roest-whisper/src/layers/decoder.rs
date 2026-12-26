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
    let BlockShape {
        state,
        hidden,
        count,
    } = shape;
    assert_eq!(rows.len(), count * state);
    compute.for_blocks(rows, state, compute.product_rows(), &|_, rows| {
        let block = BlockShape {
            count: rows.len() / state,
            ..shape
        };
        with_floats(rows.len(), |normed| {
            compute.layer_norm(norm, block, rows, normed);
            with_floats(block.count * hidden, |wide| {
                compute.product(expand, Rows::dense(normed, state), wide, Epilogue::Gelu);
                compute.product(contract, Rows::dense(wide, hidden), rows, Epilogue::Add);
            });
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
    let state = queries.width();
    compute.attention_blocks(queries, runs, rows, |block, rows| {
        with_floats(rows.len(), |found| {
            block.write(found);
            compute.product(project, Rows::dense(found, state), rows, Epilogue::Add);
        });
    });
}

/// Normalizes and projects decoder self-attention rows into queries
/// and passes the corresponding key and value rows to the cache writers.
pub(crate) fn project<T>(
    compute: &Compute,
    norm: &LayerNorm,
    shape: BlockShape,
    layer: &Linear,
    input: &[f32],
    queries: &mut [f32],
    store: impl FnOnce(Rows<'_>) -> T,
) -> T {
    let BlockShape { state, count, .. } = shape;
    let wide = Qkv::width(state);
    assert_eq!(queries.len(), count * state);
    // The product already divides long prompts into row blocks. Keep
    // those boundaries independent of the cache's position chunks.
    with_floats(count * wide, |products| {
        with_floats(count * state, |normed| {
            compute.layer_norm(norm, shape, input, normed);
            compute.linear(layer, Rows::dense(normed, state), products, Epilogue::Store);
        });
        let qkv = Qkv::new(products, state);
        for (i, to) in queries.chunks_exact_mut(state).enumerate() {
            to.copy_from_slice(qkv.queries.row(i));
        }
        store(qkv.keys_values)
    })
}
