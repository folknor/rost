//! Single stages of the engine, to measure them. Only this project's own benchmarks need this, and it
//! changes with the engine's internals: there is no promise that a later version has any of it.
//!
//! [`FirstWindow`] is a transcription up to its first token, and [`load`] reads a model without the
//! rest of an engine. [`set_tail_policy`] and [`observe_windows`] are for comparing window
//! boundaries. For the kernels, build matrices and caches with a
//! [`Compute`], and use them with one of the same kernel level. AVX and AVX2 can share them, while
//! the scalar kernels have a layout of their own.

use std::num::NonZeroUsize;

use crate::{Engine, Frames, KernelLevel, Result};

pub use crate::engine::FirstWindow;
pub use crate::kernels::{
    AudioCache, CacheShape, Compute, Epilogue, LayerNorm, Linear, Matrix, MatrixError, Q5_0_BLOCK,
    Q5_0_BLOCK_BYTES, Qkv, Rows, Run, TextCache, WindowCache,
};
pub use crate::layers::EncoderScratch;
pub use crate::loader::load;
pub use crate::model::{FeedForward, Model};

/// Compare the old boundaries (zero) with a strict threshold of 50, 100 or 300 frames.
/// Remainders of ten frames or fewer never trigger a cut.
/// With `force`, take the quietest point even if the pause or activity checks fail.
/// Applies to this engine's Recover transcriptions with Full or Fit context.
pub fn set_tail_policy(engine: &mut Engine, below: Frames, force: bool) {
    assert!(matches!(below.get(), 0 | 50 | 100 | 300));
    engine.tail.below = below;
    engine.tail.force = force;
}

/// For every completed ordinary window, report its start within the input, its real span
/// before padding, and how far it advanced. Runs on the transcribing thread, including for
/// previews and retries by the caller. Recovery halves are internal to their parent.
pub fn observe_windows(engine: &mut Engine, observe: Option<fn(Frames, Frames, Frames)>) {
    engine.observe_window = observe;
}

/// Start, chosen span and depth of the pause in dB.
pub type CutObserver = fn(Frames, Frames, Option<f32>);

/// Called before decoding each window shortened by the tail policy, including forced cuts.
/// Depth is the 90th percentile of 10 ms powers over the remaining audio relative to the
/// mean power of the 200 ms centred on the cut. A quiet pause gives a positive depth,
/// silence gives positive infinity and an unusable reference or power gives `None`.
pub fn observe_cuts(engine: &mut Engine, observe: Option<CutObserver>) {
    engine.tail.observe_cut = observe;
}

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
