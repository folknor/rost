//! The arithmetic: everything that gains from vector instructions goes through here.
//!
//! [`Compute`] has the operations that spread over threads, [`Isa`] the ones on a single slice.
//! Build weights ([`Matrix`]) and caches ([`TextCache`], [`AudioCache`]) through the same [`Compute`].
//! AVX and AVX2 share a panel layout. Scalar kernels require plain rows.
//! Dispatch on the checked enum at the operation boundary. Only the vector
//! arm can enter the SIMD kernels. A second dispatch trait would duplicate
//! that eligibility check. The instruction-level Simd trait already shares
//! the arithmetic across both vector implementations.
//!
//! The scalar kernels define the right result, and the vector ones are tested against them. Those may
//! round differently, but for any [`Isa`] the result must not depend on the number of threads.
//!
//! # How work spreads over threads
//!
//! In the encoder a task owns a strip of a matrix for the whole window.
//! The decoder usually has only a few input rows. Its threads divide each
//! product by weight rows and attention by heads and position ranges. With a long prompt the
//! threads take separate blocks of input rows through several operations,
//! since a loop of the pool inside a task runs in place.

mod attention;
mod buffer;
mod gemm;
mod isa;
mod key_values;
mod matrix;
mod micro;
mod q5_0;
mod rows;
mod scalar;
mod simd;
mod stacked;
#[cfg(test)]
pub(crate) mod tests;

pub use isa::{Isa, Level, VectorIsa};
pub use key_values::{AudioCache, CacheFormat, CacheShape, Run, TextCache, WindowCache};
pub use matrix::{Matrix, MatrixError};
pub use q5_0::{BLOCK as Q5_0_BLOCK, BLOCK_BYTES as Q5_0_BLOCK_BYTES, dequantize, f16_to_f32};
pub use rows::{RowLayout, Rows};
pub use stacked::Qkv;
use std::num::NonZeroUsize;

pub(crate) use buffer::{LINE as PANEL, with_floats};
pub(crate) use gemm::Inputs;
pub(crate) use key_values::StepTable;
pub(crate) use matrix::VectorProduct;
pub(crate) use stacked::Kv;

use crate::error::Result;
use crate::pool::Pool;

/// What layer norm adds to the variance.
pub const LAYER_NORM_EPSILON: f32 = 1e-5;

/// A matrix and what is added to its products.
#[derive(Debug)]
pub struct Linear {
    pub weight: Matrix,
    /// One value per row of `weight`.
    pub bias: Option<Vec<f32>>,
}

/// The weights of a layer normalization.
#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub gain: Vec<f32>,
    pub bias: Vec<f32>,
}

/// What happens to each product once its bias is added. Doing it in the same loop spares another
/// pass over the memory. It follows wavo's, see `THIRD-PARTY-NOTICES.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epilogue {
    /// It replaces the output.
    Store,
    /// Its GELU replaces the output.
    Gelu,
    /// It is added to the output.
    Add,
}

/// Rows that go through products together. With it, the 3072 values between the two products of a
/// feed-forward block in the small model take 150 KB.
pub(crate) const PRODUCT_BLOCK: usize = 12;

/// The instruction set and the threads to compute with.
pub struct Compute {
    isa: Isa,
    pool: Pool,
}

impl std::fmt::Display for Compute {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}, {} threads", self.isa().level(), self.threads())
    }
}

impl Compute {
    pub fn new(isa: Isa, threads: NonZeroUsize) -> Result<Self> {
        Ok(Self {
            isa,
            pool: Pool::new(threads)?,
        })
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// Calls `task` for blocks of at most `most` rows of `data`, with the number of the first row.
    /// With many rows the threads take different blocks, with few `task` has all threads to itself.
    pub(crate) fn for_blocks(
        &self,
        data: &mut [f32],
        width: usize,
        most: usize,
        task: &(dyn Fn(usize, &mut [f32]) + Sync),
    ) {
        /// Rows that the kernels take at once. Smaller blocks would read the weights more often.
        const FEWEST: usize = 4;

        // Two blocks or more for each thread, so that none waits long for the others at the end.
        let share = (data.len() / width).div_ceil(2 * self.threads());
        if share >= FEWEST {
            let rows = share.min(most) / FEWEST * FEWEST;
            self.pool
                .for_each_chunk(data, rows * width, &|i, block| task(i * rows, block));
        } else {
            for (i, block) in data.chunks_mut(most * width).enumerate() {
                task(i * most, block);
            }
        }
    }

    /// Normalizes every row of `input`, `[rows][state]`, into `out`.
    pub fn layer_norm(&self, norm: &LayerNorm, input: &[f32], out: &mut [f32]) {
        let state = norm.gain.len();
        assert_eq!(norm.bias.len(), state);
        assert_eq!(input.len(), out.len());
        assert!(state > 0 && input.len().is_multiple_of(state));
        let normalize = |input: &[f32], out: &mut [f32]| {
            for (input, out) in input.chunks_exact(state).zip(out.chunks_exact_mut(state)) {
                match self.isa {
                    Isa::Scalar => scalar::layer_norm(norm, input, out),
                    Isa::Vector(isa) => micro::layer_norm(isa, norm, input, out),
                }
            }
        };
        if input.len() / state <= PRODUCT_BLOCK {
            normalize(input, out);
        } else {
            self.pool.for_each_chunk(out, 4 * state, &|i, out| {
                normalize(&input[i * 4 * state..][..out.len()], out);
            });
        }
    }
}

impl Isa {
    /// The exact GELU, `x * (1 + erf(x / sqrt(2))) / 2`, which Whisper was trained with. ggml uses
    /// the `tanh` approximation instead, so its activations differ slightly.
    pub fn gelu(self, x: &mut [f32]) {
        match self {
            Self::Scalar => {
                for v in x {
                    *v = scalar::gelu(*v);
                }
            }
            Self::Vector(isa) => micro::gelu(isa, x),
        }
    }

    /// Turns scores into probabilities. At least one score must be finite, and the others can be
    /// negative infinity.
    pub fn softmax(self, x: &mut [f32]) {
        match self {
            Self::Scalar => scalar::softmax(x),
            Self::Vector(isa) => micro::softmax(isa, x, 1.0),
        }
    }

    /// The logarithm of the sum of `e^x`, without overflow. Negative infinity counts as nothing, and
    /// is the result if there is nothing else. If a score is positive infinity or not a number, the
    /// result is not finite.
    ///
    /// Subtracting it from every score gives log-probabilities.
    pub fn log_sum_exp(self, x: &[f32]) -> f32 {
        match self {
            Self::Scalar => scalar::log_sum_exp(x),
            Self::Vector(isa) => isa.log_sum_exp(x),
        }
    }
}

impl VectorIsa {
    pub(crate) fn relative(self, scores: &mut [f32], max: f32) {
        micro::relative(self, scores, max);
    }

    pub(crate) fn accumulate(self, scores: &[f32], lanes: &mut [f32; 8]) {
        micro::accumulate(self, scores, lanes);
    }

    pub(crate) fn log_sum_exp(self, scores: &[f32]) -> f32 {
        micro::log_sum_exp(self, scores)
    }
}
