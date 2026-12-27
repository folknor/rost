//! Products over a whole encoder window or a block of decoder rows.
mod decoder;
mod encoder;
mod inputs;

use super::buffer::{self, LINE, Line};
use super::matrix::{GROUP, Packed, Panels, Product, ScalarProduct, VectorProduct};
use super::q5_0::{BLOCK, QUAD};
use super::{Compute, Epilogue, Linear, Rows, Schedule, VectorIsa, micro};
use encoder::{Consumer, Gemm};
pub(crate) use inputs::Inputs;

/// A count of complete q5_0 blocks, each covering 32 activations.
#[derive(Clone, Copy)]
pub(super) struct Blocks(usize);

impl Blocks {
    fn covering(values: usize) -> Self {
        assert!(values.is_multiple_of(BLOCK));
        Self(values / BLOCK)
    }

    pub(super) fn count(self) -> usize {
        self.0
    }
}

/// A view starting at a block column, retaining the original row spacing.
#[derive(Clone, Copy)]
pub(super) struct BlockRows<'a> {
    data: &'a [InputBlock],
    per_row: Blocks,
}

impl<'a> BlockRows<'a> {
    fn new(data: &'a [InputBlock], width: usize) -> Self {
        let per_row = Blocks::covering(width);
        assert!(data.len().is_multiple_of(per_row.count()));
        Self { data, per_row }
    }

    fn starting_at(self, first_row: usize, block: Blocks) -> Self {
        Self {
            data: &self.row_start(first_row)[block.count()..],
            ..self
        }
    }

    pub(super) fn row_start(self, row: usize) -> &'a [InputBlock] {
        &self.data[row * self.per_row.count()..]
    }
}

/// 32 activations, quantized.
#[derive(Clone, Copy, Default)]
pub struct InputBlock {
    pub scale: f32,
    /// Corrections for the two 16-bit pair sums, ready to broadcast together.
    pub correction: i32,
    pub values: [[i8; QUAD]; BLOCK / QUAD],
}

impl std::fmt::Debug for InputBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InputBlock").finish_non_exhaustive()
    }
}

impl InputBlock {
    /// Quantize whole rows, including strided or overlapping views.
    fn with_rows<R>(isa: VectorIsa, input: Rows<'_>, task: impl FnOnce(&[Self]) -> R) -> R {
        let per_row = Blocks::covering(input.width());
        buffer::with_inputs(Blocks(input.count() * per_row.count()), |blocks| {
            for (i, row) in blocks.chunks_exact_mut(per_row.count()).enumerate() {
                micro::quantize(isa, input.row(i), row);
            }
            task(blocks)
        })
    }
}

impl Compute {
    /// Window product with an already materialized input.
    pub(crate) fn window_linear(
        &self,
        layer: &Linear,
        input: Rows<'_>,
        out: &mut [f32],
        op: Epilogue,
    ) {
        self.consumer(layer).write_rows(input, out, op);
    }
}

// Without the experiments this is just the original slice, including its ABI.
#[cfg_attr(not(feature = "bench"), repr(transparent))]
#[derive(Clone, Copy)]
enum IntegerPanels<'a> {
    Packed(&'a [Packed]),
    #[cfg(feature = "bench")]
    Four(&'a super::matrix::Fours),
}

#[cfg(feature = "bench")]
fn four(
    isa: VectorIsa,
    weights: &super::matrix::Fours,
    first: usize,
    inputs: BlockRows<'_>,
    sums: &mut [[f32; GROUP]],
) {
    use super::{matrix::Fours, simd};
    let width = inputs.per_row.count();
    let start = first / GROUP * width;
    match weights {
        Fours::Compact(w) => simd::compact(isa, inputs.data, &w[start..][..width], sums),
        Fours::Bytes(w) => simd::decoded(isa, inputs.data, &w[start..][..width], sums),
    }
}
