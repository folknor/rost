//! Products over a whole encoder window or a block of decoder rows.
mod decoder;
mod encoder;
mod inputs;

use super::buffer::{self, LINE, Line};
use super::matrix::{GROUP, Packed, Panels, Product, ScalarProduct, VectorProduct};
use super::q5_0::BLOCK;
use super::{AudioCache, Compute, Epilogue, Linear, Rows, VectorIsa, micro};
use encoder::{Consumer, Gemm};
pub(crate) use inputs::Inputs;

/// Columns of float weights worked through at a time: 16 KiB of a panel, which fits in the first-level
/// cache with room for the inputs. Sums go on from one slice to the next in column order, so this
/// does not change them.
const FLOAT_DEPTH: usize = 256;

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
#[derive(Clone, Copy, Debug, Default)]
pub struct InputBlock {
    pub scale: f32,
    /// Corrections for the two 16-bit pair sums, ready to broadcast together.
    pub correction: i32,
    pub values: [[i8; 4]; BLOCK / 4],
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
