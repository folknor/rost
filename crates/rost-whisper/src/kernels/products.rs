//! Products of the vector kernels with whole matrices.

use super::buffer::{self, LINE, Line};
use super::matrix::{GROUP, Packed, Weights};
use super::q5_0::BLOCK;
use super::vector;
use super::{Epilogue, Isa, Linear, Rows};
use crate::pool::{Pool, Tile};

/// Columns of float weights worked through at a time, so that a panel of them fits in the
/// first-level cache with room for the inputs.
const FLOAT_DEPTH: usize = 256;

/// The same for q5_0, in blocks of 32 columns.
const INTEGER_DEPTH: usize = 32;

/// 32 activations, quantized.
#[derive(Clone, Copy, Debug, Default)]
pub struct InputBlock {
    pub scale: f32,
    /// Corrections for the two 16-bit pair sums, ready to broadcast together.
    pub correction: i32,
    pub values: [[i8; 4]; BLOCK / 4],
}

/// The products of a few input rows. The threads divide the rows of the weights.
pub fn linear(
    pool: &Pool,
    isa: Isa,
    layer: &Linear,
    input: Rows<'_>,
    out: &mut [f32],
    epilogue: Epilogue,
) {
    let rows = layer.weight.rows();
    let spread = |panel: usize, out: &mut [f32], task: &Task<'_>| {
        let some = rows.div_ceil(panel).div_ceil(4 * pool.threads()) * panel;
        pool.for_each_tile(out, rows, (input.count(), some), &|_, first, out| {
            let finish = Finish {
                isa,
                layer,
                epilogue,
                first,
                out,
            };
            task(finish);
        });
    };
    match layer.weight.weights() {
        Weights::F32Panels(weights) => {
            spread(LINE, out, &|to| floats(weights.lines(), input, to));
        }
        Weights::Q5_0Panels(groups) => {
            let per_row = layer.weight.cols() / BLOCK;
            buffer::with_inputs(input.count() * per_row, |blocks| {
                for (i, blocks) in blocks.chunks_exact_mut(per_row).enumerate() {
                    vector::quantize(isa, input.row(i), blocks);
                }
                spread(GROUP, out, &|to| integers(groups, blocks, per_row, to));
            });
        }
        Weights::F32(_) | Weights::Q5_0(_) => unreachable!("weights for the scalar kernels"),
    }
}

type Task<'a> = dyn Fn(Finish<'_, '_>) + Sync + 'a;

/// Where the products of some rows of weights go, and what becomes of them.
struct Finish<'a, 'b> {
    isa: Isa,
    layer: &'a Linear,
    epilogue: Epilogue,
    /// The first of the rows of weights.
    first: usize,
    out: &'a mut Tile<'b, f32>,
}

impl Finish<'_, '_> {
    /// Takes the sums of one panel, which begins at row `at` of the weights.
    fn panel<const N: usize>(&mut self, at: usize, sums: &[[f32; N]]) {
        let skip = at - self.first;
        let count = N.min(self.out.cols() - skip);
        let bias = self.layer.bias.as_deref().map(|bias| &bias[at..][..count]);
        for (i, sums) in sums.iter().enumerate() {
            let out = &mut self.out.row(i)[skip..][..count];
            vector::finish(self.isa, &sums[..count], bias, self.epilogue, out);
        }
    }

    /// The first row of each panel.
    fn panels(&self, size: usize) -> impl Iterator<Item = usize> + use<> {
        (self.first..self.first + self.out.cols()).step_by(size)
    }
}

fn floats(weights: &[Line], input: Rows<'_>, mut to: Finish<'_, '_>) {
    let cols = input.width();
    buffer::with_floats(input.count() * LINE, |sums| {
        let (sums, _) = sums.as_chunks_mut::<LINE>();
        for at in to.panels(LINE) {
            let panel = &weights[at / LINE * cols..][..cols];
            sums.fill([0.0; LINE]);
            for (i, panel) in panel.chunks(FLOAT_DEPTH).enumerate() {
                let input = input.columns(i * FLOAT_DEPTH, panel.len());
                vector::float_products(to.isa, input, panel, sums);
            }
            to.panel(at, sums);
        }
    });
}

fn integers(groups: &[Packed], inputs: &[InputBlock], per_row: usize, mut to: Finish<'_, '_>) {
    buffer::with_floats(inputs.len() / per_row * GROUP, |sums| {
        let (sums, _) = sums.as_chunks_mut::<GROUP>();
        for at in to.panels(GROUP) {
            let panel = &groups[at / GROUP * per_row..][..per_row];
            if sums.len() <= 5 {
                vector::packed_products(to.isa, inputs, panel, sums);
                to.panel(at, sums);
                continue;
            }
            sums.fill([0.0; GROUP]);
            for (i, packed) in panel.chunks(INTEGER_DEPTH).enumerate() {
                let skip = i * INTEGER_DEPTH;
                buffer::with_groups(packed.len(), |groups| {
                    vector::unpack(to.isa, packed, groups);
                    vector::integer_products(to.isa, inputs, per_row, skip, groups, sums);
                });
            }
            to.panel(at, sums);
        }
    });
}
