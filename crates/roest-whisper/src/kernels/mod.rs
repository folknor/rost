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
//! Between two attentions each encoder position goes through the products on its own. A task there
//! owns a band of positions and takes it through all of them, so that few of the intermediates have to
//! go from one core to another. Its loops, over strips of a matrix, are open to threads that find no
//! more bands. The last of them writes queries, keys and values where attention reads them, one head
//! after another, if the heads fit its strips. In attention a task owns a head of a block of
//! positions. In a convolution a task of the vector kernels owns a strip for a block of rows.
//! In the projection of audio for the decoder it owns a whole head of one layer for the window,
//! unless the head is too narrow for a strip.
//! The decoder usually has only a few input rows. Its threads divide each
//! product by weight rows and attention by heads and position ranges. In a wide pass a task owns
//! a strip of outputs for the whole quantized product. Attention still tiles queries,
//! with the whole team on each tile so the heads share the causal work.
//!
//! # Sizes
//!
//! Schedule holds cuts that preserve arithmetic order. Layout sizes stay with the data.
//! Attention's position tiles and pieces each have their own maximum, so they affect
//! rounding and stay with the arithmetic even when a different schedule runs it.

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
mod schedule;
mod simd;
mod stacked;
#[cfg(test)]
pub(crate) mod tests;
mod window;

#[cfg(test)]
pub(crate) use attention::{POSITIONS, WHOLE};
pub use isa::{Isa, VectorIsa};
pub use key_values::{AudioCache, CacheFormat, CacheShape, Run, TextCache};
pub(crate) use key_values::{AudioLayers, AudioWrite};
pub use matrix::{Matrix, MatrixError};
pub(crate) use q5_0::nonfinite_scale;
pub use q5_0::{BLOCK as Q5_0_BLOCK, BLOCK_BYTES as Q5_0_BLOCK_BYTES, dequantize, f16_to_f32};
pub use rows::{RowLayout, Rows};
use schedule::Schedule;
pub use stacked::Qkv;
use std::num::NonZeroUsize;
pub use window::WindowHeads;

pub(crate) use buffer::{Buffer, unwritten, with_floats};
pub(crate) use gemm::Inputs;
pub(crate) use key_values::StepTable;
pub(crate) use log_sum::{LogMass, Mass};
#[cfg(feature = "bench")]
pub(crate) use stacked::Kv;
pub(crate) use stacked::Projection;
pub(crate) use window::{WindowBand, WindowWrite};

use crate::error::Result;
use crate::pool::Pool;

/// Common row cut for both weight layouts. It bounds padding when planning
/// storage and keeps vocabulary tiles aligned to the probability reduction
/// lanes as well. For powers of two the largest is the common multiple.
pub(crate) const PANEL: usize = {
    let widths = [buffer::LINE, matrix::GROUP, simd::LANES];
    let mut cut = 1;
    let mut i = 0;
    while i < widths.len() {
        assert!(widths[i].is_power_of_two());
        if widths[i] > cut {
            cut = widths[i];
        }
        i += 1;
    }
    cut
};

/// Beam history packs one full cache line of positions even in scalar
/// storage. The ancestry table and both attention paths use the same cut.
pub(crate) const HISTORY: usize = buffer::LINE;

/// A matrix and what is added to its products.
#[derive(Debug)]
pub struct Linear {
    pub weight: Matrix,
    /// One value per row of `weight`.
    pub bias: Option<Vec<f32>>,
}

/// One window or decoder step. The model supplies the widths, the caller the row count.
/// Kernel tests can exercise intermediate widths that no model uses.
#[derive(Clone, Copy)]
pub(crate) struct BlockShape {
    pub count: usize,
    pub state: usize,
    pub hidden: usize,
}

impl BlockShape {
    pub(crate) fn new(count: usize, state: usize) -> Self {
        Self {
            count,
            state,
            hidden: crate::model::hidden_width(state),
        }
    }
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

/// The instruction set and the threads to compute with.
pub struct Compute {
    #[cfg(feature = "bench")]
    pub(crate) experiment: crate::bench::Experiment,
    isa: Isa,
    pool: Pool,
    schedule: &'static Schedule,
}

impl Compute {
    pub(crate) fn new(isa: Isa, threads: NonZeroUsize) -> Result<Self> {
        Self::configured(
            isa,
            threads,
            #[cfg(feature = "bench")]
            crate::bench::Experiment::default(),
        )
    }

    pub(crate) fn configured(
        isa: Isa,
        threads: NonZeroUsize,
        #[cfg(feature = "bench")] experiment: crate::bench::Experiment,
    ) -> Result<Self> {
        Ok(Self {
            isa,
            pool: Pool::new(threads)?,
            schedule: &Schedule::DEFAULT,
            #[cfg(feature = "bench")]
            experiment,
        })
    }

    #[inline]
    pub(crate) fn isa(&self) -> Isa {
        self.isa
    }

    pub(crate) fn pool(&self) -> &Pool {
        &self.pool
    }

    /// Above the direct product limit, all six vector products use strips.
    pub(crate) fn wide_pass(&self, count: usize) -> bool {
        self.schedule.wide_pass(count)
    }

    pub(crate) fn product_rows(&self) -> usize {
        self.schedule.product_rows
    }

    /// How many decoder layers over `rows` rows go into one region of the pool. The caller can
    /// only be asked whether to stop between regions.
    pub(crate) fn layers_per_region(&self, rows: usize) -> usize {
        (self.schedule.region_rows / rows).max(1)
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
        let fewest = self.schedule.row_step;
        assert!(most >= fewest);

        // Aim for two blocks per thread before rounding to the row step.
        let share = (data.len() / width).div_ceil(2 * self.threads());
        if share >= fewest {
            let rows = share.min(most) / fewest * fewest;
            self.pool
                .for_each_chunk(data, rows * width, &|i, block| task(i * rows, block));
        } else {
            for (i, block) in data.chunks_mut(most * width).enumerate() {
                task(i * most, block);
            }
        }
    }

    /// Normalizes every row of `input`, `[rows][state]`, into `out`.
    pub(crate) fn layer_norm(
        &self,
        norm: &LayerNorm,
        shape: BlockShape,
        input: &[f32],
        out: &mut [f32],
    ) {
        let state = shape.state;
        assert_eq!(norm.gain.len(), state);
        assert_eq!(norm.bias.len(), state);
        assert_eq!(input.len(), out.len());
        assert!(state > 0 && input.len().is_multiple_of(state));
        self.normalize_rows(input, shape, out, state, &|input, out| {
            for (input, out) in input.chunks_exact(state).zip(out.chunks_exact_mut(state)) {
                self.normalize_one(norm, input, out);
            }
        });
    }

    fn normalize_one(&self, norm: &LayerNorm, input: &[f32], out: &mut [f32]) {
        match self.isa {
            Isa::Scalar => scalar::layer_norm(norm, input, out),
            Isa::Vector(isa) => micro::layer_norm(isa, norm, input, out),
        }
    }

    /// Normalize just the requested decoder rows directly into scoring order.
    pub(crate) fn normalize_selected(
        &self,
        norm: &LayerNorm,
        input: Rows<'_>,
        want: &[usize],
        out: &mut [f32],
    ) {
        let state = input.width();
        assert_eq!(norm.gain.len(), state);
        assert_eq!(norm.bias.len(), state);
        assert_eq!(out.len(), want.len() * state);
        self.norm_blocks(out, state, &|first, out| {
            for (&i, row) in want[first..].iter().zip(out.chunks_exact_mut(state)) {
                self.normalize_one(norm, input.row(i), row);
            }
        });
    }

    /// Calls `task` for blocks of rows of `input` and the same rows of `out`, which has `per_row`
    /// elements for each.
    fn normalize_rows<T: Send>(
        &self,
        input: &[f32],
        shape: BlockShape,
        out: &mut [T],
        per_row: usize,
        task: &(dyn Fn(&[f32], &mut [T]) + Sync),
    ) {
        let BlockShape { count, state, .. } = shape;
        assert_eq!(input.len(), count * state);
        assert_eq!(out.len(), count * per_row);
        self.norm_blocks(out, per_row, &|first, out| {
            let count = out.len() / per_row;
            task(&input[first * state..][..count * state], out);
        });
    }

    fn norm_blocks<T: Send>(
        &self,
        out: &mut [T],
        per_row: usize,
        task: &(dyn Fn(usize, &mut [T]) + Sync),
    ) {
        let rows = self.schedule.norm_rows;
        if out.len() / per_row <= self.schedule.norm_serial {
            task(0, out);
        } else {
            self.pool
                .for_each_chunk(out, rows * per_row, &|i, out| task(i * rows, out));
        }
    }
}

impl Isa {
    /// Approximate the erf form of GELU, `x * (1 + erf(x / sqrt(2))) / 2`.
    /// Vector kernels can flush tiny tails to zero, as at -14.
    /// ggml uses a tanh approximation to GELU.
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
