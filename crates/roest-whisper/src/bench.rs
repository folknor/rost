//! Single stages of the engine, to measure them. Only this project's own benchmarks need this, and it
//! changes with the engine's internals: there is no promise that a later version has any of it.
//!
//! [`FirstWindow`] is a transcription up to its first token, and [`load`] reads a model without the
//! rest of an engine. Everything else is for the kernels: build matrices and caches with a
//! [`Compute`], and use them with one of the same kernel level. AVX and AVX2 can share them, while
//! the scalar kernels have a layout of their own.

use std::num::NonZeroUsize;

use crate::{KernelLevel, Result};

pub use crate::engine::FirstWindow;
pub use crate::kernels::{
    AudioCache, CacheShape, Compute, Epilogue, LayerNorm, Linear, Matrix, MatrixError, Q5_0_BLOCK,
    Q5_0_BLOCK_BYTES, Qkv, Rows, Run, TextCache, WindowCache,
};
pub use crate::layers::EncoderScratch;
pub use crate::loader::load;
pub use crate::model::{FeedForward, Model};

/// What the engine does through the instruction set of its [`Compute`]. The last three use the
/// calling thread alone.
impl Compute {
    /// Refuses a level that this CPU does not support.
    pub fn with_level(level: KernelLevel, threads: NonZeroUsize) -> Result<Self> {
        Self::new(crate::cpu::Isa::new(level)?, threads)
    }

    pub fn level(&self) -> KernelLevel {
        self.isa().level()
    }

    /// The exact GELU, `x * (1 + erf(x / sqrt(2))) / 2`.
    #[inline]
    pub fn gelu(&self, x: &mut [f32]) {
        self.isa().gelu(x);
    }

    /// Turns scores into probabilities. At least one score must be finite, and the others can be
    /// negative infinity.
    #[inline]
    pub fn softmax(&self, x: &mut [f32]) {
        self.isa().softmax(x);
    }

    /// The logarithm of the sum of `e^x`.
    #[inline]
    pub fn log_sum_exp(&self, x: &[f32]) -> f32 {
        self.isa().log_sum_exp(x)
    }
}
