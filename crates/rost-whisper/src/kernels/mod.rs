//! The arithmetic: everything that gains from vector instructions goes through here.
//!
//! [`Compute`] has the operations that spread over threads, [`Isa`] the ones on a single slice.
//! Weights ([`Matrix`]) and cached keys and values ([`KeyValues`]) are opaque, so that each
//! instruction set can keep them in the layout it reads fastest.
//!
//! So far only the scalar kernels exist, and every instruction set runs them. They define the right
//! result, and vector versions are tested against them. Vector versions may round differently, but
//! for any [`Isa`] the result must not depend on the number of threads.

mod isa;
mod key_values;
mod matrix;
mod q5_0;
mod scalar;

use std::num::NonZeroUsize;

pub use isa::{Isa, Level};
pub use key_values::{KeyValues, Run, Seen};
pub use matrix::Matrix;
pub use q5_0::{BLOCK as Q5_0_BLOCK, BLOCK_BYTES as Q5_0_BLOCK_BYTES, dequantize, f16_to_f32};

use crate::error::Result;
use crate::pool::Pool;

/// What layer norm adds to the variance.
pub const LAYER_NORM_EPSILON: f32 = 1e-5;

/// Rows of activations, not necessarily next to each other in memory. They can be parts of longer
/// rows, or overlap, as the windows of a convolution do.
#[derive(Clone, Copy, Debug)]
pub struct Rows<'a> {
    data: &'a [f32],
    count: usize,
    width: usize,
    stride: usize,
}

impl<'a> Rows<'a> {
    /// `count` rows of `width` values, each starting `stride` values after the one before.
    pub fn new(data: &'a [f32], count: usize, width: usize, stride: usize) -> Self {
        assert!(count > 0 && width > 0);
        // Kernels rely on this for safety, so it must hold for any numbers.
        let end = (count - 1)
            .checked_mul(stride)
            .and_then(|last| last.checked_add(width));
        assert!(
            end.is_some_and(|end| end <= data.len()),
            "{count} rows of {width} every {stride} do not fit in {}",
            data.len()
        );
        Self {
            data,
            count,
            width,
            stride,
        }
    }

    /// All of `data` as rows of `width` values with nothing between them.
    pub fn dense(data: &'a [f32], width: usize) -> Self {
        assert!(width > 0 && data.len().is_multiple_of(width));
        Self::new(data, data.len() / width, width, width)
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn row(&self, i: usize) -> &'a [f32] {
        assert!(i < self.count);
        &self.data[i * self.stride..][..self.width]
    }
}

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
/// pass over the memory.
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
    isa: Isa,
    pool: Pool,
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

    /// The product of every row of `input` with every row of the weights, plus bias.
    ///
    /// `out` is `[input rows][weight rows]`. With quantized weights the input is quantized too, and
    /// has to be in the range given at [`Matrix`].
    pub fn linear(&self, layer: &Linear, input: Rows<'_>, out: &mut [f32], epilogue: Epilogue) {
        let weight = &layer.weight;
        assert_eq!(weight.isa(), self.isa, "weights packed for another CPU");
        assert_eq!(input.width(), weight.cols());
        assert_eq!(Some(out.len()), input.count().checked_mul(weight.rows()));
        if let Some(bias) = &layer.bias {
            assert_eq!(bias.len(), weight.rows());
        }
        scalar::linear(&self.pool, layer, input, out, epilogue);
    }

    /// Multi-head scaled dot-product attention.
    ///
    /// `queries` and `out` are `[rows][state]`. The query rows are divided among `runs` in order,
    /// and each run says which keys and values its rows look at.
    pub fn attention(&self, queries: Rows<'_>, runs: &[Run<'_>], out: &mut [f32]) {
        assert_eq!(
            Some(out.len()),
            queries.count().checked_mul(queries.width())
        );
        let total = runs
            .iter()
            .fold(0usize, |sum, run| sum.saturating_add(run.queries));
        assert_eq!(total, queries.count(), "runs do not cover the queries");
        for run in runs {
            assert_eq!(run.source.isa(), self.isa, "cache made for another CPU");
            assert_eq!(run.source.state(), queries.width());
            let most = run.most_seen();
            assert!(
                (1..=run.source.len()).contains(&most) && run.seen(0) > 0,
                "a query sees {most} of {} positions",
                run.source.len()
            );
        }
        scalar::attention(&self.pool, queries, runs, out);
    }

    /// Normalizes every row of `input`, `[rows][state]`, into `out`.
    pub fn layer_norm(&self, norm: &LayerNorm, input: &[f32], out: &mut [f32]) {
        let state = norm.gain.len();
        assert_eq!(norm.bias.len(), state);
        assert_eq!(input.len(), out.len());
        assert!(state > 0 && input.len().is_multiple_of(state));
        self.pool.for_each_chunk(out, state, &|i, out| {
            scalar::layer_norm(norm, &input[i * state..][..state], out);
        });
    }
}

impl Isa {
    /// The exact GELU, `x * (1 + erf(x / sqrt(2))) / 2`, which Whisper was trained with. ggml uses
    /// the `tanh` approximation instead, so its activations differ slightly.
    pub fn gelu(self, x: &mut [f32]) {
        for v in x {
            *v = scalar::gelu(*v);
        }
    }

    /// Turns scores into probabilities. At least one score must be finite, and the others can be
    /// negative infinity.
    pub fn softmax(self, x: &mut [f32]) {
        scalar::softmax(x);
    }

    /// The logarithm of the sum of `e^x`, without overflow. Negative infinity counts as nothing, and
    /// is the result if there is nothing else.
    ///
    /// Subtracting it from every score gives log-probabilities.
    pub fn log_sum_exp(self, x: &[f32]) -> f32 {
        scalar::log_sum_exp(x)
    }
}
