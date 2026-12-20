use super::buffer::{Buffer, LINE};
use super::isa::{Isa, Level};
use super::q5_0::{self, BLOCK, BLOCK_BYTES};
use crate::error::{Error, Result};

/// A weight matrix, packed for one [`Isa`]: in plain rows for the scalar kernels, and with several
/// rows side by side for the others.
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
    /// `[rows / 16][cols][16]`, with zeros for the rows that the last panel lacks.
    F32Panels(Buffer),
    /// `[rows / 8][cols / 32]`, filled up in the same way.
    Q5_0Panels(Vec<Packed>),
}

#[derive(Clone, Debug)]
pub(super) struct Block {
    pub scale: f32,
    pub weights: [i8; BLOCK],
}

/// Rows per [`Group`].
pub(super) const GROUP: usize = 8;

/// One block from each of eight rows, as the kernels read it.
#[derive(Clone, Debug, Default)]
#[repr(C, align(32))]
pub(super) struct Group {
    pub scales: [f32; GROUP],
    /// `[cols / 4][rows][4]`, and 16 more than the weights, so that none is negative.
    pub weights: [[u8; 4 * GROUP]; BLOCK / 4],
}

/// A [`Group`] in two thirds of the memory. The decoder reads all its weights from memory at every
/// step, which takes longer than unpacking them. With many rows of input the unpacking does not count.
#[derive(Clone, Debug, Default)]
#[repr(C, align(64))]
pub(super) struct Packed {
    pub scales: [f32; GROUP],
    /// Bit `i` is the fifth bit of the same byte in `weights[i]` of the group.
    pub high: [u8; 4 * GROUP],
    /// The other bits: of `weights[2 * i]` in the low half of a byte, of the next one in the high half.
    pub low: [[u8; 4 * GROUP]; BLOCK / 8],
}

impl Matrix {
    /// See the note on q5_0 above.
    pub const SMALLEST_ACTIVATION: f32 = 1e-30;

    /// See the note on q5_0 above. Up to here nothing overflows, whatever the weights.
    pub const LARGEST_ACTIVATION: f32 = 1e25;

    /// From `rows` rows of `cols` floats.
    pub fn from_f32(isa: Isa, rows: usize, cols: usize, weights: &[f32]) -> Result<Self> {
        check(rows, cols, weights.len(), rows.checked_mul(cols))?;
        let weights = if isa.level() == Level::Scalar {
            Weights::F32(weights.to_vec())
        } else {
            let mut panels = Buffer::zeros(rows.next_multiple_of(LINE) * cols);
            for (row, weights) in weights.chunks_exact(cols).enumerate() {
                let panel = &mut panels[row / LINE * LINE * cols..];
                for (to, &weight) in panel[row % LINE..].iter_mut().step_by(LINE).zip(weights) {
                    *to = weight;
                }
            }
            Weights::F32Panels(panels)
        };
        Ok(Self {
            isa,
            rows,
            cols,
            weights,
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
        let blocks = blocks.iter().map(|block| {
            let (scale, weights) = q5_0::unpack(block);
            Block { scale, weights }
        });
        let weights = if isa.level() == Level::Scalar {
            Weights::Q5_0(blocks.collect())
        } else {
            let per_row = cols / BLOCK;
            let mut groups = vec![Packed::default(); rows.div_ceil(GROUP) * per_row];
            for (i, block) in blocks.enumerate() {
                let (row, col) = (i / per_row, i % per_row);
                groups[row / GROUP * per_row + col].set(row % GROUP, &block);
            }
            Weights::Q5_0Panels(groups)
        };
        Ok(Self {
            isa,
            rows,
            cols,
            weights,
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
        let per_row = self.cols / BLOCK;
        let blocks = out.as_chunks_mut::<BLOCK>().0.iter_mut();
        match &self.weights {
            Weights::F32(weights) => {
                out.copy_from_slice(&weights[row * self.cols..][..self.cols]);
            }
            Weights::Q5_0(all) => {
                for (out, block) in blocks.zip(&all[row * per_row..]) {
                    block.read(out);
                }
            }
            Weights::F32Panels(panels) => {
                let panel = &panels[row / LINE * LINE * self.cols..];
                for (out, &weight) in out.iter_mut().zip(panel[row % LINE..].iter().step_by(LINE)) {
                    *out = weight;
                }
            }
            Weights::Q5_0Panels(groups) => {
                for (out, group) in blocks.zip(&groups[row / GROUP * per_row..]) {
                    group.get(row % GROUP).read(out);
                }
            }
        }
    }

    pub(super) fn weights(&self) -> &Weights {
        &self.weights
    }
}

impl Block {
    fn read(&self, out: &mut [f32; BLOCK]) {
        for (out, &weight) in out.iter_mut().zip(&self.weights) {
            *out = f32::from(weight) * self.scale;
        }
    }
}

impl Packed {
    fn set(&mut self, row: usize, block: &Block) {
        self.scales[row] = block.scale;
        for (i, weight) in block.weights.iter().enumerate() {
            let (quad, at) = (i / 4, 4 * row + i % 4);
            let weight = (weight + 16).cast_unsigned();
            self.high[at] |= weight >> 4 << quad;
            self.low[quad / 2][at] |= (weight & 15) << (4 * (quad % 2));
        }
    }

    fn get(&self, row: usize) -> Block {
        let mut weights = [0; BLOCK];
        for (i, weight) in weights.iter_mut().enumerate() {
            let (quad, at) = (i / 4, 4 * row + i % 4);
            let low = self.low[quad / 2][at] >> (4 * (quad % 2)) & 15;
            *weight = (low | (self.high[at] >> quad & 1) << 4).cast_signed() - 16;
        }
        Block {
            scale: self.scales[row],
            weights,
        }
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
    fn rows_read_back_from_every_layout() {
        for isa in Isa::all() {
            // One row more than a panel holds, then fewer.
            for rows in [17, 3] {
                let weights: Vec<f32> = (0..rows * 5u8).map(f32::from).collect();
                let rows = usize::from(rows);
                let matrix = Matrix::from_f32(isa, rows, 5, &weights).expect("right size");
                for (i, expected) in weights.as_chunks::<5>().0.iter().enumerate() {
                    let mut row = [0.5; 5];
                    matrix.read_row(i, &mut row);
                    assert_eq!(row.map(f32::to_bits).as_slice(), bits(expected));
                }

                let bytes: Vec<u8> = (0..rows * 2 * BLOCK_BYTES)
                    .map(|i| u8::try_from(i * 37 % 120).expect("small"))
                    .collect();
                let mut weights = vec![0.0; rows * 64];
                q5_0::dequantize(&bytes, &mut weights);
                let matrix = Matrix::from_q5_0(isa, rows, 64, &bytes).expect("right size");
                for (i, expected) in weights.as_chunks::<64>().0.iter().enumerate() {
                    let mut row = [0.5; 64];
                    matrix.read_row(i, &mut row);
                    assert_eq!(row.map(f32::to_bits).as_slice(), bits(expected));
                }
            }
        }
    }

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|x| x.to_bits()).collect()
    }
}
