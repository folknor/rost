//! Small steps use the direct decoder products. For larger passes,
//! share the weights over all rows as in an encoder band.
use super::ProductScratch;
use crate::kernels::{BlockShape, Compute, Epilogue, LayerNorm, Linear, Qkv, Rows, with_floats};
use crate::model::FeedForward;

impl ProductScratch {
    pub(crate) fn feed_forward(
        &mut self,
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
        #[cfg(feature = "bench")]
        if compute.experiment.blocks {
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
            return;
        }
        if compute.wide_pass(count) {
            self.expand_contract(compute, norm, shape, weights, rows);
        } else {
            with_floats(rows.len(), |normed| {
                compute.layer_norm(norm, shape, rows, normed);
                compute.add_hidden(expand, contract, Rows::dense(normed, state), rows);
            });
        }
    }

    pub(crate) fn normalized_product(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        shape: BlockShape,
        layer: &Linear,
        input: &[f32],
        products: &mut [f32],
    ) {
        #[cfg(feature = "bench")]
        if compute.experiment.blocks {
            with_floats(input.len(), |normed| {
                compute.layer_norm(norm, shape, input, normed);
                compute.linear(
                    layer,
                    Rows::dense(normed, shape.state),
                    products,
                    Epilogue::Store,
                );
            });
            return;
        }
        if compute.wide_pass(shape.count) {
            self.narrow
                .normalize(compute, norm, shape, input, layer)
                .write(products, Epilogue::Store);
        } else {
            with_floats(input.len(), |normed| {
                compute.layer_norm(norm, shape, input, normed);
                compute.product(
                    layer,
                    Rows::dense(normed, shape.state),
                    products,
                    Epilogue::Store,
                );
            });
        }
    }

    /// Keep queries in the stacked product. Attention accepts strided rows.
    pub(crate) fn project<'a>(
        &mut self,
        compute: &Compute,
        norm: &LayerNorm,
        shape: BlockShape,
        layer: &Linear,
        input: &[f32],
        products: &'a mut [f32],
    ) -> Qkv<'a> {
        let BlockShape { state, count, .. } = shape;
        assert_eq!(products.len(), count * Qkv::width(state));
        self.normalized_product(compute, norm, shape, layer, input, products);
        Qkv::new(products, state)
    }
}
