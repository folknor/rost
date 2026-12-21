//! The arithmetic: everything that gains from vector instructions goes through here.
//!
//! [`Compute`] has the operations that spread over threads, [`Isa`] the ones on a single slice.
//! Build weights ([`Matrix`]) and caches ([`KeyValues`]) through the same [`Compute`].
//! AVX and AVX2 share a panel layout. Scalar kernels require plain rows.
//! Dispatch on the checked enum at the operation boundary. Only the vector
//! arm can enter the SIMD kernels, which share one implementation per operation.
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
mod products;
mod q5_0;
mod scalar;
mod simd;
#[cfg(test)]
mod tests;
mod vector;
mod window;
pub(crate) use matrix::VectorProduct;

pub(crate) use window::{Inputs as AudioInputs, Window};

use std::num::NonZeroUsize;

pub use isa::{Isa, Level, VectorIsa};
pub use key_values::{Branches, Format, KeyValues, Run, Seen};
pub use matrix::Matrix;
use matrix::Product;
pub use q5_0::{BLOCK as Q5_0_BLOCK, BLOCK_BYTES as Q5_0_BLOCK_BYTES, dequantize, f16_to_f32};

pub(crate) use buffer::{LINE as PANEL, with_floats};
pub(crate) use key_values::Part;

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
    #[inline(always)]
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
    #[inline(always)]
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

    /// `count` of the rows, from `first` on.
    #[inline(always)]
    pub(crate) fn slice(&self, first: usize, count: usize) -> Self {
        assert!(first < self.count);
        let data = &self.data[first * self.stride..];
        Self::new(data, count, self.width, self.stride)
    }

    /// `width` values of every row, from `first` on.
    #[inline(always)]
    pub(crate) fn columns(&self, first: usize, width: usize) -> Self {
        assert!(first < self.width && width <= self.width - first);
        Self::new(&self.data[first..], self.count, width, self.stride)
    }

    #[inline(always)]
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
const PRODUCT_BLOCK: usize = 12;

/// Rows that go through a single product together. The more there are, the less often the weights are
/// read from memory.
const LINEAR_BLOCK: usize = 48;

/// Queries that go over the same keys and values together.
const ATTENTION_BLOCK: usize = 24;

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

    /// One team for the layer loop and the output projection. The
    /// caller owns the cache writes and checks cancellation between layers.
    pub(crate) fn decoder_step<R>(&self, step: impl FnOnce() -> R) -> R {
        self.pool.region(step)
    }

    /// Calls `task` for blocks of at most `most` rows of `data`, with the number of the first row.
    /// With many rows the threads take different blocks, with few `task` has all threads to itself.
    fn for_blocks(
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

    /// The product of every row of `input` with every row of the weights, plus bias.
    ///
    /// `out` is `[input rows][weight rows]`. With quantized weights the input is quantized too, and
    /// has to be in the range given at [`Matrix`].
    pub fn linear(&self, layer: &Linear, input: Rows<'_>, out: &mut [f32], epilogue: Epilogue) {
        let rows = layer.weight.rows();
        assert_eq!(Some(out.len()), input.count().checked_mul(rows));
        self.for_blocks(out, rows, LINEAR_BLOCK, &|first, out| {
            let input = input.slice(first, out.len() / rows);
            self.product(layer, input, out, epilogue);
        });
    }

    /// [`Self::linear`] for one block of rows.
    fn product(&self, layer: &Linear, input: Rows<'_>, out: &mut [f32], epilogue: Epilogue) {
        let weight = &layer.weight;
        assert_eq!(input.width(), weight.cols());
        assert_eq!(Some(out.len()), input.count().checked_mul(weight.rows()));
        match self.bind(layer) {
            Product::Scalar(product) => product.linear(input, out, epilogue),
            Product::Vector(product) => product.linear(input, out, epilogue),
        }
    }

    /// Multi-head scaled dot-product attention.
    ///
    /// `queries` and `out` are `[rows][state]`. The query rows are divided among `runs` in order,
    /// and each run says which keys and values its rows look at. All of those have equally many heads.
    pub fn attention(&self, queries: Rows<'_>, runs: &[Run<'_>], out: &mut [f32]) {
        let state = queries.width();
        assert_eq!(Some(out.len()), queries.count().checked_mul(state));
        self.check_runs(queries, runs);
        self.for_blocks(out, state, ATTENTION_BLOCK, &|first, out| {
            let count = out.len() / state;
            let mut block = [runs[0]; ATTENTION_BLOCK];
            let runs = Run::slice(runs, first, count, &mut block);
            self.attend(queries.slice(first, count), runs, out);
        });
    }

    fn check_runs(&self, queries: Rows<'_>, runs: &[Run<'_>]) {
        let total = runs
            .iter()
            .fold(0usize, |sum, run| sum.saturating_add(run.queries));
        assert_eq!(total, queries.count(), "runs do not cover the queries");
        // So that the threads can divide the rows of all runs by heads.
        let heads = runs.first().map(|run| run.prefix().heads());
        for run in runs {
            assert!(self.accepts(run.prefix()), "incompatible cache layout");
            assert_eq!(run.prefix().state(), queries.width());
            assert_eq!(Some(run.prefix().heads()), heads);
            if let Seen::Branches(branches) = run.seen {
                branches.check(run.source, run.queries);
                continue;
            }
            let most = run.most_seen();
            assert!(
                (1..=run.source.len()).contains(&most) && run.seen(0) > 0,
                "a query sees {most} of {} positions",
                run.source.len()
            );
        }
    }

    /// [`Self::attention`] for one block of rows.
    fn attend(&self, queries: Rows<'_>, runs: &[Run<'_>], out: &mut [f32]) {
        match self.isa {
            Isa::Scalar => scalar::attention(&self.pool, queries, runs, out),
            Isa::Vector(isa) => attention::compute(&self.pool, isa, queries, runs, out),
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
                    Isa::Vector(isa) => vector::layer_norm(isa, norm, input, out),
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

    /// Adds to every row, `[rows][state]`, what a feed-forward block makes of it: the row is
    /// normalized, then goes through `expand`, a GELU and `contract`.
    pub fn feed_forward(
        &self,
        norm: &LayerNorm,
        expand: &Linear,
        contract: &Linear,
        rows: &mut [f32],
    ) {
        let state = norm.gain.len();
        assert!(rows.len().is_multiple_of(state));
        let hidden = expand.weight.rows();
        self.for_blocks(rows, state, PRODUCT_BLOCK, &|_, rows| {
            let count = rows.len() / state;
            buffer::with_floats(rows.len(), |normed| {
                self.layer_norm(norm, rows, normed);
                buffer::with_floats(count * hidden, |wide| {
                    self.product(expand, Rows::dense(normed, state), wide, Epilogue::Gelu);
                    self.product(contract, Rows::dense(wide, hidden), rows, Epilogue::Add);
                });
            });
        });
    }

    /// Adds to `rows` what `project` makes of the attention that [`Self::attention`] describes.
    pub fn add_attention(
        &self,
        queries: Rows<'_>,
        runs: &[Run<'_>],
        project: &Linear,
        rows: &mut [f32],
    ) {
        let state = queries.width();
        assert_eq!(Some(rows.len()), queries.count().checked_mul(state));
        self.check_runs(queries, runs);
        self.for_blocks(rows, state, ATTENTION_BLOCK, &|first, rows| {
            let count = rows.len() / state;
            let mut block = [runs[0]; ATTENTION_BLOCK];
            let runs = Run::slice(runs, first, count, &mut block);
            buffer::with_floats(rows.len(), |found| {
                self.attend(queries.slice(first, count), runs, found);
                self.product(project, Rows::dense(found, state), rows, Epilogue::Add);
            });
        });
    }

    /// Normalizes and projects decoder self-attention rows into queries
    /// and the corresponding cache parts.
    pub(crate) fn project<'a>(
        &self,
        norm: &LayerNorm,
        layer: &Linear,
        input: Rows<'_>,
        queries: &mut [f32],
        parts: impl Iterator<Item = Part<'a>>,
    ) {
        let (wide, count, state) = (layer.weight.rows(), input.count(), input.width());
        assert_eq!(wide, 3 * state);
        assert_eq!(queries.len(), count * state);
        assert_eq!(input.stride, state);
        // The product already divides long prompts into row blocks. Keep
        // those boundaries independent of the cache's position chunks.
        buffer::with_floats(count * wide, |products| {
            buffer::with_floats(count * state, |normed| {
                self.layer_norm(norm, &input.data[..count * state], normed);
                self.linear(layer, Rows::dense(normed, state), products, Epilogue::Store);
            });
            for (to, from) in queries
                .chunks_exact_mut(state)
                .zip(products.chunks_exact(wide))
            {
                to.copy_from_slice(&from[..state]);
            }
            let keys_values = Rows::dense(products, wide).columns(state, 2 * state);
            let mut first = 0;
            for part in parts {
                let n = part.count();
                part.write(keys_values.slice(first, n));
                first += n;
            }
            assert_eq!(first, count);
        });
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
            Self::Vector(isa) => vector::gelu(isa, x),
        }
    }

    /// Turns scores into probabilities. At least one score must be finite, and the others can be
    /// negative infinity.
    pub fn softmax(self, x: &mut [f32]) {
        match self {
            Self::Scalar => scalar::softmax(x),
            Self::Vector(isa) => vector::softmax(isa, x, 1.0),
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
        vector::relative(self, scores, max);
    }

    pub(crate) fn accumulate(self, scores: &[f32], lanes: &mut [f32; 8]) {
        vector::accumulate(self, scores, lanes);
    }

    pub(crate) fn log_sum_exp(self, scores: &[f32]) -> f32 {
        vector::log_sum_exp(self, scores)
    }
}
