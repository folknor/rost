use super::buffer::{Buffer, LINE, packing_space};
use super::isa::Layout;
use super::q5_0::{BLOCK, BLOCK_BYTES, F16, FileBlock, OFFSET, QUAD};
use super::simd::LANES;
use super::{Compute, Isa, Linear, VectorIsa};
use crate::pool::Pool;
use std::fmt;

/// Failure to pack a matrix. The file loader checks
/// tensor records separately, while it still has their names and offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixError {
    Allocation,
    /// Length in input elements, floats for f32 or bytes for q5_0.
    Shape {
        rows: usize,
        cols: usize,
        len: usize,
    },
    PartialBlock {
        cols: usize,
    },
    /// Zero-based block index in the original sequence of file blocks.
    NonFiniteScale {
        block: usize,
    },
}

impl fmt::Display for MatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Allocation => f.write_str("cannot reserve memory for packed weights"),
            Self::Shape { rows, cols, len } => write!(
                f,
                "a {rows} by {cols} matrix cannot have data of length {len}"
            ),
            Self::PartialBlock { cols } => write!(
                f,
                "a q5_0 row of {cols} values does not contain whole blocks of {BLOCK}"
            ),
            Self::NonFiniteScale { block } => write!(f, "nonfinite q5_0 scale in block {block}"),
        }
    }
}
impl std::error::Error for MatrixError {}

/// A weight matrix, packed by [`Compute`]: in plain rows for the scalar kernels, and with several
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
/// scale underflows. A nonfinite activation makes the block scale NaN. For finite activations
/// above `1e25` the result is unspecified. Even below that limit the sum must fit in f32.
#[derive(Debug)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    weights: Weights,
}

#[derive(Debug)]
enum Weights {
    Rows(Plain),
    Panels(Panels),
}

#[derive(Debug)]
pub(super) enum Plain {
    /// `[rows][cols]`
    F32(Vec<f32>),
    /// `[rows][cols / 32]`
    Q5_0(Vec<Block>),
}

#[derive(Debug)]
pub(super) enum Panels {
    /// `[rows / 16][cols][16]`, with zeros for the rows that the last panel lacks.
    F32(Buffer),
    /// `[rows / 8][cols / 32]`, filled up in the same way.
    Q5_0(Vec<Packed>),
    #[cfg(feature = "bench")]
    Four(Fours),
    #[cfg(feature = "bench")]
    Scratch(Vec<Packed>, crate::bench::EncoderPanel),
}

#[derive(Clone, Debug)]
pub(super) struct Block {
    pub scale: f32,
    pub weights: [i8; BLOCK],
}

/// Rows per [`Group`]: one vector holds a sum for each.
pub(super) const GROUP: usize = LANES;

/// One block from each of eight rows, as the kernels read it.
#[derive(Clone, Debug, Default)]
#[repr(C, align(32))]
pub(super) struct Group {
    pub scales: [f32; GROUP],
    /// `[cols / 4][rows][4]`, and 16 more than the weights, so that none is negative.
    pub weights: [[u8; QUAD * GROUP]; BLOCK / QUAD],
}

/// Two adjacent groups with each quad together for a shared activation broadcast.
#[derive(Clone, Default)]
#[repr(C, align(64))]
pub(super) struct GroupPair {
    pub scales: [[f32; GROUP]; 2],
    pub weights: [[[u8; QUAD * GROUP]; 2]; BLOCK / QUAD],
}

const _: () = assert!(size_of::<GroupPair>() == 2 * size_of::<Group>());

/// Eight file blocks, transposed without expanding even the binary16 scales.
/// Keep even the AVX2 encoder packed. Resident groups cost 64% more space
/// for only 2 to 4% less encoder time on a 5900X with medium. Expanding
/// to f32 roughly doubled feed-forward time (reference/performance.md).
/// Alignment above 16 would pad each 176-byte group back to 192 bytes.
#[derive(Clone, Debug, Default)]
#[repr(C, align(16))]
pub(super) struct Packed {
    pub scales: [F16; GROUP],
    /// Bit `i` is the fifth bit of the same byte in `weights[i]` of the group.
    pub high: [u8; QUAD * GROUP],
    /// The other bits: of `weights[2 * i]` in the low half of a byte, of the next one in the high half.
    pub low: [[u8; QUAD * GROUP]; BLOCK / (2 * QUAD)],
}

const _: () = assert!(align_of::<Group>() == GROUP * size_of::<f32>());
const _: () = assert!(align_of::<Packed>() == GROUP * size_of::<F16>());
const _: () = assert!(size_of::<Packed>() == GROUP * BLOCK_BYTES);

impl Matrix {
    // Maxima can skip NaNs and integer conversion loses them. Carry the failure
    // in the scale instead, even for a dot product with all zero weights.
    #[inline(always)]
    pub(super) fn finite_block(block: &[f32; BLOCK]) -> bool {
        block.iter().fold(true, |ok, x| ok & x.is_finite())
    }

    /// See the note on q5_0 above.
    pub const SMALLEST_ACTIVATION: f32 = 1e-30;

    /// See the note on q5_0 above. Test input for short products.
    /// Even at this magnitude a sufficiently wide sum can overflow.
    #[cfg(test)]
    pub const LARGEST_ACTIVATION: f32 = 1e25;
}

impl Compute {
    /// From `rows` rows of `cols` floats.
    pub fn matrix_f32(
        &self,
        rows: usize,
        cols: usize,
        weights: &[f32],
    ) -> Result<Matrix, MatrixError> {
        check(rows, cols, weights.len(), rows.checked_mul(cols))?;
        let weights = if self.isa().layout() == Layout::Rows {
            let mut rows = packing_space(weights.len())?;
            rows.extend_from_slice(weights);
            Weights::Rows(Plain::F32(rows))
        } else {
            // Count whole lines so padding cannot overflow the float count.
            let mut panels = Buffer::zeroed_lines(rows.div_ceil(LINE) * cols)?;
            for (row, weights) in weights.chunks_exact(cols).enumerate() {
                let panel = &mut panels[row / LINE * LINE * cols..];
                for (to, &weight) in panel[row % LINE..].iter_mut().step_by(LINE).zip(weights) {
                    *to = weight;
                }
            }
            Weights::Panels(Panels::F32(panels))
        };
        Ok(Matrix {
            rows,
            cols,
            weights,
        })
    }

    /// From `rows` rows of q5_0 blocks, as they are in a file. Matrices with equal `cols` can be
    /// stacked by joining their bytes. All scales must be finite.
    pub fn matrix_q5_0(
        &self,
        rows: usize,
        cols: usize,
        blocks: &[u8],
    ) -> Result<Matrix, MatrixError> {
        if !cols.is_multiple_of(BLOCK) {
            return Err(MatrixError::PartialBlock { cols });
        }
        let bytes = rows
            .checked_mul(cols / BLOCK)
            .and_then(|n| n.checked_mul(BLOCK_BYTES));
        check(rows, cols, blocks.len(), bytes)?;
        let (blocks, _) = blocks.as_chunks::<BLOCK_BYTES>();
        // The vector conversion uses the exponent range of finite binary16 scales.
        if let Some(block) = super::nonfinite_scale(blocks) {
            return Err(MatrixError::NonFiniteScale { block });
        }
        let weights = if self.isa().layout() == Layout::Rows {
            let mut rows = packing_space(blocks.len())?;
            for block in blocks {
                let (scale, weights) = FileBlock::new(block).unpack();
                rows.push(Block { scale, weights });
            }
            Weights::Rows(Plain::Q5_0(rows))
        } else {
            let per_row = cols / BLOCK;
            let count = rows.div_ceil(GROUP) * per_row;
            let mut groups = packing_space(count)?;
            groups.resize(count, Packed::default());
            for (row, blocks) in blocks.chunks_exact(per_row).enumerate() {
                let panel = &mut groups[row / GROUP * per_row..][..per_row];
                for (group, block) in panel.iter_mut().zip(blocks) {
                    group.set_file_block(row % GROUP, block);
                }
            }
            Weights::Panels(Panels::Q5_0(groups))
        };
        Ok(Matrix {
            rows,
            cols,
            weights,
        })
    }

    #[cfg(feature = "bench")]
    pub(crate) fn audio_matrix(
        &self,
        rows: usize,
        cols: usize,
        blocks: &[u8],
    ) -> Result<Matrix, MatrixError> {
        use crate::bench::EncoderPanel;
        let mut matrix = self.matrix_q5_0(rows, cols, blocks)?;
        match self.experiment.encoder {
            EncoderPanel::Standard => (),
            EncoderPanel::Permanent => {
                // The compact pass has already checked the shape and every scale.
                drop(matrix);
                let count = rows.checked_mul(cols).ok_or(MatrixError::Allocation)?;
                let mut weights = packing_space(count)?;
                weights.resize(count, 0.0);
                super::dequantize(blocks, &mut weights);
                return self.matrix_f32(rows, cols, &weights);
            }
            tile => {
                if let Weights::Panels(Panels::Q5_0(groups)) = &mut matrix.weights {
                    matrix.weights = Weights::Panels(Panels::Scratch(std::mem::take(groups), tile));
                }
            }
        }
        Ok(matrix)
    }

    #[cfg(feature = "bench")]
    pub(crate) fn token_matrix(
        &self,
        rows: usize,
        cols: usize,
        blocks: &[u8],
    ) -> Result<Matrix, MatrixError> {
        let mut matrix = self.matrix_q5_0(rows, cols, blocks)?;
        if let Weights::Panels(Panels::Q5_0(groups)) = &matrix.weights
            && let Some(panels) = Fours::pack(self.experiment.decoder, groups)?
        {
            matrix.weights = Weights::Panels(Panels::Four(panels));
        }
        Ok(matrix)
    }

    /// The public kernel API can receive a layer from another compute pool.
    /// Check layout and bias here for both the window and decoder products.
    pub(super) fn bind<'a>(&'a self, layer: &'a Linear) -> Product<'a> {
        if let Some(bias) = &layer.bias {
            assert_eq!(bias.len(), layer.weight.rows());
        }
        match (self.isa(), &layer.weight.weights) {
            (Isa::Scalar, Weights::Rows(rows)) => Product::Scalar(ScalarProduct {
                pool: self.pool(),
                schedule: self.schedule,
                layer,
                weights: rows,
            }),
            (Isa::Vector(isa), Weights::Panels(panels)) => Product::Vector(VectorProduct {
                pool: self.pool(),
                schedule: self.schedule,
                isa,
                layer,
                panels,
                #[cfg(feature = "bench")]
                independent: self.experiment.blocks,
            }),
            _ => panic!("weights packed for a different kernel layout"),
        }
    }
}

pub(super) enum Product<'a> {
    Scalar(ScalarProduct<'a>),
    Vector(VectorProduct<'a>),
}

#[derive(Clone, Copy)]
pub(crate) struct ScalarProduct<'a> {
    pub(super) pool: &'a Pool,
    pub(super) schedule: &'static super::Schedule,
    pub(super) layer: &'a Linear,
    pub(super) weights: &'a Plain,
}

#[derive(Clone, Copy)]
pub(crate) struct VectorProduct<'a> {
    #[cfg(feature = "bench")]
    pub(super) independent: bool,
    pub(super) pool: &'a Pool,
    pub(super) schedule: &'static super::Schedule,
    pub(super) isa: VectorIsa,
    pub(super) layer: &'a Linear,
    pub(super) panels: &'a Panels,
}

impl Matrix {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    #[cfg(test)]
    pub(crate) fn is_quantized(&self) -> bool {
        match self.weights {
            #[cfg(feature = "bench")]
            Weights::Panels(Panels::Four(_) | Panels::Scratch(..)) => true,
            Weights::Rows(Plain::Q5_0(_)) | Weights::Panels(Panels::Q5_0(_)) => true,
            Weights::Rows(Plain::F32(_)) | Weights::Panels(Panels::F32(_)) => false,
        }
    }

    /// Writes row `row` to `out` as floats, whatever the layout.
    /// Token embeddings also serve as output projection weights, so this reads
    /// the existing product layout without storing a second matrix.
    pub fn read_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.rows);
        assert_eq!(out.len(), self.cols);
        let per_row = self.cols / BLOCK;
        let blocks = out.as_chunks_mut::<BLOCK>().0.iter_mut();
        match &self.weights {
            Weights::Rows(Plain::F32(weights)) => {
                out.copy_from_slice(&weights[row * self.cols..][..self.cols]);
            }
            Weights::Rows(Plain::Q5_0(all)) => {
                for (out, block) in blocks.zip(&all[row * per_row..]) {
                    block.read(out);
                }
            }
            Weights::Panels(Panels::F32(panels)) => {
                let panel = &panels[row / LINE * LINE * self.cols..];
                for (out, &weight) in out.iter_mut().zip(panel[row % LINE..].iter().step_by(LINE)) {
                    *out = weight;
                }
            }
            #[cfg(feature = "bench")]
            Weights::Panels(Panels::Scratch(groups, _)) => {
                for (out, group) in blocks.zip(&groups[row / GROUP * per_row..]) {
                    group.get(row % GROUP).read(out);
                }
            }
            #[cfg(feature = "bench")]
            Weights::Panels(Panels::Four(groups)) => {
                for (i, out) in blocks.enumerate() {
                    groups.get(row / GROUP * per_row + i, row % GROUP).read(out);
                }
            }
            Weights::Panels(Panels::Q5_0(groups)) => {
                for (out, group) in blocks.zip(&groups[row / GROUP * per_row..]) {
                    group.get(row % GROUP).read(out);
                }
            }
        }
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
    fn set_file_block(&mut self, row: usize, block: &[u8; BLOCK_BYTES]) {
        let FileBlock { scale, high, low } = FileBlock::new(block);
        self.scales[row] = scale;
        for lane in 0..QUAD {
            let at = QUAD * row + lane;
            // Gather this lane's bit from each successive group of four weights.
            let bits = (high >> lane) & 0x1111_1111;
            let pairs = (bits | bits >> 3) & 0x0303_0303;
            let quads = (pairs | pairs >> 6) & 0x000f_000f;
            self.high[at] = (quads | quads >> 12).to_le_bytes()[0];

            // The file pairs weights 16 apart. The panel pairs weights four apart.
            let [a, b, c, d] = [low[lane], low[lane + 4], low[lane + 8], low[lane + 12]];
            self.low[0][at] = (a & 15) | (b << 4);
            self.low[1][at] = (c & 15) | (d << 4);
            self.low[2][at] = (a >> 4) | (b & 0xf0);
            self.low[3][at] = (c >> 4) | (d & 0xf0);
        }
    }

    #[cfg(test)]
    fn set(&mut self, row: usize, block: &Block) {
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
            let (quad, at) = (i / QUAD, QUAD * row + i % QUAD);
            let low = self.low[quad / 2][at] >> (4 * (quad % 2)) & 15;
            *weight = (low | (self.high[at] >> quad & 1) << 4).cast_signed() - OFFSET;
        }
        Block {
            scale: f32::from(self.scales[row]),
            weights,
        }
    }
}

fn check(rows: usize, cols: usize, got: usize, expected: Option<usize>) -> Result<(), MatrixError> {
    if rows == 0 || cols == 0 || expected != Some(got) {
        return Err(MatrixError::Shape {
            rows,
            cols,
            len: got,
        });
    }
    Ok(())
}

#[cfg(feature = "bench")]
#[path = "four.rs"]
mod four;
#[cfg(feature = "bench")]
pub(in crate::kernels) use four::{Compact, Decoded, Fours};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::q5_0;
    use crate::reference::bits;

    #[test]
    fn wrong_sizes_are_errors() {
        let compute = super::super::tests::compute(Isa::detect(), 1);
        assert!(compute.matrix_f32(2, 3, &[0.0; 6]).is_ok());
        assert_eq!(
            compute
                .matrix_f32(2, 3, &[0.0; 5])
                .expect_err("invalid matrix"),
            MatrixError::Shape {
                rows: 2,
                cols: 3,
                len: 5
            }
        );
        assert!(compute.matrix_f32(usize::MAX, 3, &[0.0; 5]).is_err());
        assert!(compute.matrix_f32(0, 3, &[]).is_err());
        assert!(compute.matrix_q5_0(2, 64, &[0; 4 * BLOCK_BYTES]).is_ok());
        assert!(
            compute
                .matrix_q5_0(2, 64, &[0; 4 * BLOCK_BYTES + 1])
                .is_err()
        );
        assert_eq!(
            compute
                .matrix_q5_0(2, 33, &[0; 4 * BLOCK_BYTES])
                .expect_err("invalid matrix"),
            MatrixError::PartialBlock { cols: 33 }
        );
    }

    #[test]
    fn nonfinite_scales_are_refused_in_every_layout() {
        for isa in Isa::all() {
            let compute = super::super::tests::compute(isa, 1);
            for bits in [0x7c00u16, 0xfc00, 0xfe01] {
                let mut block = [0; 4 * BLOCK_BYTES];
                block[3 * BLOCK_BYTES..][..2].copy_from_slice(&bits.to_le_bytes());
                assert_eq!(
                    compute
                        .matrix_q5_0(2, 2 * BLOCK, &block)
                        .expect_err("invalid matrix"),
                    MatrixError::NonFiniteScale { block: 3 }
                );
            }
        }
    }

    #[test]
    fn packed_file_blocks_match_unpack_then_pack_bit_for_bit() {
        for scale in 0..=u16::MAX {
            let mut group = Packed::default();
            let mut expected = Packed::default();
            let mut bytes = [0; BLOCK_BYTES];
            bytes[..2].copy_from_slice(&scale.to_le_bytes());
            for row in 0..GROUP {
                let high = u32::from(scale)
                    .wrapping_mul(0x9e37_79b9)
                    .rotate_left(u32::try_from(row).expect("panel row"));
                bytes[2..6].copy_from_slice(&high.to_le_bytes());
                for (i, byte) in bytes[6..].iter_mut().enumerate() {
                    *byte = scale
                        .wrapping_add(u16::try_from(i * 37 + row).expect("block index"))
                        .to_le_bytes()[0];
                }
                group.set_file_block(row, &bytes);
                let (scale, weights) = FileBlock::new(&bytes).unpack();
                expected.set(row, &Block { scale, weights });
                assert_eq!(group.get(row).scale.to_bits(), scale.to_bits());
                assert_eq!(group.high, expected.high);
                assert_eq!(group.low, expected.low);
            }
        }
    }

    #[test]
    fn rows_read_back_from_every_layout() {
        for isa in Isa::all() {
            let compute = super::super::tests::compute(isa, 1);
            // One row more than a panel holds, then fewer.
            for rows in [17, 3] {
                let weights: Vec<f32> = (0..rows * 5u8).map(f32::from).collect();
                let rows = usize::from(rows);
                let matrix = compute.matrix_f32(rows, 5, &weights).expect("right size");
                assert!(!matrix.is_quantized());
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
                let matrix = compute.matrix_q5_0(rows, 64, &bytes).expect("right size");
                assert!(matrix.is_quantized());
                for (i, expected) in weights.as_chunks::<64>().0.iter().enumerate() {
                    let mut row = [0.5; 64];
                    matrix.read_row(i, &mut row);
                    assert_eq!(row.map(f32::to_bits).as_slice(), bits(expected));
                }
            }
        }
    }
}
