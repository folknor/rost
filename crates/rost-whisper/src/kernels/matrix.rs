use super::isa::Isa;
use super::q5_0::{self, BLOCK, BLOCK_BYTES};
use crate::error::{Error, Result};

/// A weight matrix, packed for one [`Isa`].
///
/// Products with `f32` weights are ordinary sums of products.
///
/// With q5_0 weights the activations are quantized as well, as ggml does. Each 32 of them share the
/// scale `max(abs(x)) / 127`. They become the integers `x * (127 / max(abs(x)))`, calculated in
/// `f32` in that order and rounded to nearest with ties to even, so that every kernel gets the same
/// ones. The product is the sum over blocks of both scales times the integer product, which is
/// exact. Only the rounding of the scales and of the sum over the blocks may differ between kernels.
///
/// A block whose largest value is below [`Self::SMALLEST_ACTIVATION`] counts as zero, so that no
/// scale underflows. Activations above [`Self::LARGEST_ACTIVATION`], which no working model
/// produces, and those that are not numbers give an unspecified result.
#[derive(Debug)]
pub struct Matrix {
    isa: Isa,
    rows: usize,
    cols: usize,
    weights: Weights,
}

#[derive(Debug)]
pub(super) enum Weights {
    /// `[rows][cols]`
    F32(Vec<f32>),
    /// `[rows][cols / 32]`
    Q5_0(Vec<Block>),
}

#[derive(Clone, Debug)]
pub(super) struct Block {
    pub scale: f32,
    pub weights: [i8; BLOCK],
}

impl Matrix {
    /// See the note on q5_0 above.
    pub const SMALLEST_ACTIVATION: f32 = 1e-30;

    /// See the note on q5_0 above. Up to here nothing overflows, whatever the weights.
    pub const LARGEST_ACTIVATION: f32 = 1e25;

    /// From `rows` rows of `cols` floats.
    pub fn from_f32(isa: Isa, rows: usize, cols: usize, weights: &[f32]) -> Result<Self> {
        check(rows, cols, weights.len(), rows.checked_mul(cols))?;
        Ok(Self {
            isa,
            rows,
            cols,
            weights: Weights::F32(weights.to_vec()),
        })
    }

    /// From `rows` rows of q5_0 blocks, as they are in a file. Matrices with equal `cols` can be
    /// stacked by joining their bytes.
    pub fn from_q5_0(isa: Isa, rows: usize, cols: usize, blocks: &[u8]) -> Result<Self> {
        if !cols.is_multiple_of(BLOCK) {
            return Err(Error::Model(format!(
                "a q5_0 matrix with rows of {cols}, not whole blocks of {BLOCK}"
            )));
        }
        let bytes = rows
            .checked_mul(cols / BLOCK)
            .and_then(|n| n.checked_mul(BLOCK_BYTES));
        check(rows, cols, blocks.len(), bytes)?;
        let (blocks, _) = blocks.as_chunks::<BLOCK_BYTES>();
        let blocks = blocks
            .iter()
            .map(|block| {
                let (scale, weights) = q5_0::unpack(block);
                Block { scale, weights }
            })
            .collect();
        Ok(Self {
            isa,
            rows,
            cols,
            weights: Weights::Q5_0(blocks),
        })
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Writes row `row` to `out` as floats, whatever the layout.
    pub fn read_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.rows);
        assert_eq!(out.len(), self.cols);
        match &self.weights {
            Weights::F32(weights) => out.copy_from_slice(&weights[row * self.cols..][..self.cols]),
            Weights::Q5_0(blocks) => {
                let blocks = &blocks[row * (self.cols / BLOCK)..];
                for (out, block) in out.as_chunks_mut::<BLOCK>().0.iter_mut().zip(blocks) {
                    for (out, &weight) in out.iter_mut().zip(&block.weights) {
                        *out = f32::from(weight) * block.scale;
                    }
                }
            }
        }
    }

    pub(super) fn weights(&self) -> &Weights {
        &self.weights
    }
}

fn check(rows: usize, cols: usize, got: usize, expected: Option<usize>) -> Result<()> {
    if rows == 0 || cols == 0 || expected != Some(got) {
        return Err(Error::Model(format!(
            "a {rows} by {cols} matrix cannot have data of length {got}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrong_sizes_are_errors() {
        let isa = Isa::detect();
        assert!(Matrix::from_f32(isa, 2, 3, &[0.0; 6]).is_ok());
        assert!(Matrix::from_f32(isa, 2, 3, &[0.0; 5]).is_err());
        assert!(Matrix::from_f32(isa, usize::MAX, 3, &[0.0; 5]).is_err());
        assert!(Matrix::from_f32(isa, 0, 3, &[]).is_err());
        assert!(Matrix::from_q5_0(isa, 2, 64, &[0; 4 * BLOCK_BYTES]).is_ok());
        assert!(Matrix::from_q5_0(isa, 2, 64, &[0; 4 * BLOCK_BYTES + 1]).is_err());
        assert!(Matrix::from_q5_0(isa, 2, 33, &[0; 4 * BLOCK_BYTES]).is_err());
    }

    #[test]
    fn rows_read_back() {
        let isa = Isa::detect();
        let matrix = Matrix::from_f32(isa, 2, 2, &[1.0, 2.0, 3.0, 4.0]).expect("right size");
        let mut row = [0.0; 2];
        matrix.read_row(1, &mut row);
        assert_eq!(row.map(f32::to_bits), [3.0, 4.0].map(f32::to_bits));

        let bytes: Vec<u8> = (0..4 * BLOCK_BYTES)
            .map(|i| u8::try_from(i * 37 % 120).expect("small"))
            .collect();
        let matrix = Matrix::from_q5_0(isa, 2, 64, &bytes).expect("right size");
        let mut expected = [0.0; 64];
        q5_0::dequantize(&bytes[2 * BLOCK_BYTES..], &mut expected);
        let mut row = [0.0; 64];
        matrix.read_row(1, &mut row);
        assert_eq!(row.map(f32::to_bits), expected.map(f32::to_bits));
    }
}
