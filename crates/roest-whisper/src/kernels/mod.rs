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
//!
//! # Sizes
//!
//! Each block, tile and depth is a constant beside the loop it shapes, since its reason is what that
//! loop keeps in the caches or registers. Loops that share the reason share the constant. The sizes
//! of vectors, lines, groups and blocks are the layout, and the code relies on them. The pieces and
//! position tiles of attention have a maximum each, so they are part of how its result is rounded.
//! The rest is tiling and scheduling, which can be tuned without changing a bit of any result. What
//! such a size still has to fit is asserted where it is defined or used.

// The generic vector bodies and the panel data they read have no callers
// where entry! has no instruction set to compile them for.
#![cfg_attr(not(target_arch = "x86_64"), expect(dead_code))]

mod attention;
mod buffer;
mod gemm;
mod isa;
mod key_values;
mod log_sum;
mod matrix;
mod micro;
mod q5_0;
mod rows;
mod scalar;
mod simd;
mod stacked;
#[cfg(test)]
pub(crate) mod tests;

pub use isa::{Isa, VectorIsa};
pub use key_values::{AudioCache, CacheFormat, CacheShape, Run, TextCache, WindowCache};
pub use matrix::Matrix;
#[cfg(feature = "bench")]
pub use matrix::MatrixError;
pub use q5_0::{BLOCK as Q5_0_BLOCK, BLOCK_BYTES as Q5_0_BLOCK_BYTES, dequantize, f16_to_f32};
pub use rows::{RowLayout, Rows};
pub use stacked::Qkv;
use std::num::NonZeroUsize;

pub(crate) use buffer::with_floats;
pub(crate) use gemm::Inputs;
pub(crate) use key_values::StepTable;
pub(crate) use log_sum::LogMass;
pub(crate) use matrix::VectorProduct;
pub(crate) use stacked::Kv;

use crate::error::Result;
use crate::pool::Pool;

/// Positions, or rows of weights, that the vector kernels keep side by side. Work that is cut at
/// multiples of it never splits a panel.
pub(crate) const PANEL: usize = buffer::LINE;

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

impl LayerNorm {
    /// What is added to the variance. Whisper was trained with it.
    const EPSILON: f32 = 1e-5;

    fn scale(variance: f32) -> f32 {
        // An overflowing sum of squares must not turn the entire row into the bias.
        if variance.is_finite() {
            1.0 / (variance + Self::EPSILON).sqrt()
        } else {
            f32::NAN
        }
    }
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

/// The instruction set and the threads to compute with. What it leaves open to the benchmarks is
/// `pub`, see the crate's `bench` module.
pub struct Compute {
    isa: Isa,
    pool: Pool,
}

impl Compute {
    pub(crate) fn new(isa: Isa, threads: NonZeroUsize) -> Result<Self> {
        Ok(Self {
            isa,
            pool: Pool::new(threads)?,
        })
    }

    #[inline]
    pub(crate) fn isa(&self) -> Isa {
        self.isa
    }

    pub(crate) fn pool(&self) -> &Pool {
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
        assert!(most >= FEWEST);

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
        self.normalize_rows(input, state, out, state, &|input, out| {
            for (input, out) in input.chunks_exact(state).zip(out.chunks_exact_mut(state)) {
                match self.isa {
                    Isa::Scalar => scalar::layer_norm(norm, input, out),
                    Isa::Vector(isa) => micro::layer_norm(isa, norm, input, out),
                }
            }
        });
    }

    /// Calls `task` for blocks of rows of `input` and the same rows of `out`, which has `per_row`
    /// elements for each.
    fn normalize_rows<T: Send>(
        &self,
        input: &[f32],
        state: usize,
        out: &mut [T],
        per_row: usize,
        task: &(dyn Fn(&[f32], &mut [T]) + Sync),
    ) {
        /// Rows per task.
        const ROWS: usize = 4;
        /// So few rows stay on the calling thread.
        const SERIAL: usize = 12;

        let count = input.len() / state;
        assert_eq!(input.len(), count * state);
        assert_eq!(out.len(), count * per_row);
        if count <= SERIAL {
            task(input, out);
        } else {
            self.pool.for_each_chunk(out, ROWS * per_row, &|i, out| {
                let count = out.len() / per_row;
                task(&input[i * ROWS * state..][..count * state], out);
            });
        }
    }
}

impl Isa {
    /// The exact GELU, `x * (1 + erf(x / sqrt(2))) / 2`, which Whisper was trained with. ggml uses
    /// the `tanh` approximation instead, so its activations differ slightly.
    ///
    /// The engine only applies it to products, as an [`Epilogue`].
    #[cfg(any(test, feature = "bench"))]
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
}
