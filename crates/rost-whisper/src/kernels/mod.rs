//! The arithmetic: everything that gains from vector instructions goes through here.
//!
//! [`Compute`] has the operations that spread over threads, [`Isa`] the ones on a single slice.
//! Weights ([`Matrix`]) and cached keys and values ([`KeyValues`]) are opaque, so that each
//! instruction set can keep them in the layout it reads fastest.
//!
//! The scalar kernels define the right result, and the vector ones are tested against them. Those may
//! round differently, but for any [`Isa`] the result must not depend on the number of threads.
//!
//! # How work spreads over threads
//!
//! In the encoder a task owns a strip of a matrix for the whole window.
//! The decoder usually has only a few input rows. Its threads divide each
//! product by weight rows and attention by heads. With a long prompt the
//! threads take separate blocks of input rows through several operations,
//! since a loop of the pool inside a task runs in place.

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

pub(crate) use window::Window;

use std::num::NonZeroUsize;

pub use isa::{Isa, Level};
pub use key_values::{Branches, Format, KeyValues, Run, Seen};
pub use matrix::Matrix;
pub use q5_0::{BLOCK as Q5_0_BLOCK, BLOCK_BYTES as Q5_0_BLOCK_BYTES, dequantize, f16_to_f32};

pub(crate) use buffer::LINE as PANEL;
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

    /// `count` of the rows, from `first` on.
    pub(crate) fn slice(&self, first: usize, count: usize) -> Self {
        assert!(first < self.count);
        let data = &self.data[first * self.stride..];
        Self::new(data, count, self.width, self.stride)
    }

    /// `width` values of every row, from `first` on.
    pub(crate) fn columns(&self, first: usize, width: usize) -> Self {
        assert!(first < self.width && width <= self.width - first);
        Self::new(&self.data[first..], self.count, width, self.stride)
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
        assert_eq!(weight.isa(), self.isa, "weights packed for another CPU");
        assert_eq!(input.width(), weight.cols());
        assert_eq!(Some(out.len()), input.count().checked_mul(weight.rows()));
        if let Some(bias) = &layer.bias {
            assert_eq!(bias.len(), weight.rows());
        }
        if self.isa.level() == Level::Scalar {
            scalar::linear(&self.pool, layer, input, out, epilogue);
        } else {
            products::linear(&self.pool, self.isa, layer, input, out, epilogue);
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
            let runs = Run::slice(runs, first, count);
            self.attend(queries.slice(first, count), &runs, out);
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
            assert_eq!(run.prefix().isa(), self.isa, "cache made for another CPU");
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
        if self.isa.level() == Level::Scalar {
            scalar::attention(&self.pool, queries, runs, out);
            return;
        }
        // Queries that look at the same positions go over them together.
        let mut groups: Vec<(usize, Run<'_>)> = Vec::new();
        let mut row = 0;
        for run in runs {
            if let Seen::Branches(_) = run.seen {
                groups.push((row, *run));
                row += run.queries;
                continue;
            }
            for i in 0..run.queries {
                let seen = run.seen(i);
                match groups.last_mut() {
                    Some((_, last))
                        if std::ptr::eq(last.source, run.source)
                            && matches!(last.seen, Seen::First(n) if n == seen) =>
                    {
                        last.queries += 1;
                    }
                    _ => groups.push((
                        row,
                        Run {
                            source: run.source,
                            queries: 1,
                            seen: Seen::First(seen),
                        },
                    )),
                }
                row += 1;
            }
        }
        let state = queries.width();
        let width = state / runs[0].prefix().heads();
        let tile = (queries.count(), width);
        self.pool.for_each_tile(out, state, tile, &|_, col, out| {
            let queries = queries.columns(col, width);
            for &(first, run) in &groups {
                let (count, source, seen) = (run.queries, run.prefix(), run.seen(0));
                let (scores, result) = vector::attention_scratch(source, count, seen);
                buffer::with_floats((scores + result) * buffer::LINE, |scratch| {
                    let (scratch, _) = scratch.as_chunks_mut();
                    let queries = queries.slice(first, count);
                    if let Seen::Branches(branches) = run.seen {
                        vector::branches(
                            self.isa,
                            queries,
                            branches,
                            run.source,
                            col / width,
                            scratch,
                        );
                    } else {
                        vector::attention(self.isa, queries, source, col / width, seen, scratch);
                    }
                    for i in 0..count {
                        let found = scratch[scores + i..].iter().step_by(count).flatten();
                        for (out, &found) in out.row(first + i).iter_mut().zip(found) {
                            *out = found;
                        }
                    }
                });
            }
        });
    }

    /// Normalizes every row of `input`, `[rows][state]`, into `out`.
    pub fn layer_norm(&self, norm: &LayerNorm, input: &[f32], out: &mut [f32]) {
        let state = norm.gain.len();
        assert_eq!(norm.bias.len(), state);
        assert_eq!(input.len(), out.len());
        assert!(state > 0 && input.len().is_multiple_of(state));
        self.pool.for_each_chunk(out, 4 * state, &|i, out| {
            let input = &input[i * 4 * state..][..out.len()];
            for (input, out) in input.chunks_exact(state).zip(out.chunks_exact_mut(state)) {
                if self.isa.level() == Level::Scalar {
                    scalar::layer_norm(norm, input, out);
                } else {
                    vector::layer_norm(self.isa, norm, input, out);
                }
            }
        });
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
            let runs = Run::slice(runs, first, count);
            buffer::with_floats(rows.len(), |found| {
                self.attend(queries.slice(first, count), &runs, found);
                self.product(project, Rows::dense(found, state), rows, Epilogue::Add);
            });
        });
    }

    /// Writes the products of `input` with `layer` into caches, after normalizing it if there is a
    /// `norm`. The end of each product is a key and its value, and the rest goes to `queries`, which
    /// can be empty.
    ///
    /// `input` is `[rows][state]`, and `parts` has room for exactly these rows.
    pub(crate) fn project(
        &self,
        norm: Option<&LayerNorm>,
        layer: &Linear,
        input: Rows<'_>,
        queries: &mut [f32],
        parts: Vec<Part<'_>>,
    ) {
        /// Rows whose products are together before they go to the caches.
        const MOST: usize = 32;

        struct Batch<'a> {
            first: usize,
            queries: &'a mut [f32],
            parts: Vec<Part<'a>>,
        }

        let (wide, count) = (layer.weight.rows(), input.count());
        assert!(queries.len().is_multiple_of(count));
        let front = queries.len() / count;
        assert_eq!(parts.iter().map(Part::count).sum::<usize>(), count);

        // As in `for_blocks`. A part is one chunk of a cache, so nobody else writes there.
        let spread = parts.len() >= 2 * self.threads() && count >= 4 * parts.len();
        let most = if spread { 0 } else { MOST };
        let mut batches: Vec<(usize, Vec<Part<'_>>)> = Vec::new();
        for part in parts {
            match batches.last_mut() {
                Some((rows, parts)) if *rows + part.count() <= most => {
                    *rows += part.count();
                    parts.push(part);
                }
                _ => batches.push((part.count(), vec![part])),
            }
        }
        let mut done = 0;
        let mut rest = queries;
        let mut batches: Vec<Batch<'_>> = batches
            .into_iter()
            .map(|(rows, parts)| {
                let first = done;
                done += rows;
                Batch {
                    first,
                    queries: rest.split_off_mut(..rows * front).expect("enough"),
                    parts,
                }
            })
            .collect();

        let work = |batch: &mut Batch<'_>| {
            let parts = std::mem::take(&mut batch.parts);
            let count = parts.iter().map(Part::count).sum();
            let input = input.slice(batch.first, count);
            buffer::with_floats(count * wide, |products| {
                self.normalized(norm, input, |input| {
                    self.product(layer, input, products, Epilogue::Store);
                });
                if front > 0 {
                    let rows = products.chunks_exact(wide);
                    for (to, from) in batch.queries.chunks_exact_mut(front).zip(rows) {
                        to.copy_from_slice(&from[..front]);
                    }
                }
                let keys_values = Rows::dense(products, wide).columns(front, wide - front);
                let mut first = 0;
                for part in parts {
                    let count = part.count();
                    part.write(keys_values.slice(first, count));
                    first += count;
                }
            });
        };
        if spread {
            self.pool
                .for_each_chunk(&mut batches, 1, &|_, batch| work(&mut batch[0]));
        } else {
            batches.iter_mut().for_each(work);
        }
    }

    /// Calls `task` with `input`, normalized if there is a `norm`.
    fn normalized(&self, norm: Option<&LayerNorm>, input: Rows<'_>, task: impl FnOnce(Rows<'_>)) {
        let Some(norm) = norm else {
            return task(input);
        };
        let state = input.width();
        buffer::with_floats(input.count() * state, |normed| {
            for (i, normed) in normed.chunks_exact_mut(state).enumerate() {
                self.layer_norm(norm, input.row(i), normed);
            }
            task(Rows::dense(normed, state));
        });
    }
}

impl Isa {
    /// The exact GELU, `x * (1 + erf(x / sqrt(2))) / 2`, which Whisper was trained with. ggml uses
    /// the `tanh` approximation instead, so its activations differ slightly.
    pub fn gelu(self, x: &mut [f32]) {
        if self.level() == Level::Scalar {
            for v in x {
                *v = scalar::gelu(*v);
            }
        } else {
            vector::gelu(self, x);
        }
    }

    /// Turns scores into probabilities. At least one score must be finite, and the others can be
    /// negative infinity.
    pub fn softmax(self, x: &mut [f32]) {
        if self.level() == Level::Scalar {
            scalar::softmax(x);
        } else {
            vector::softmax(self, x, 1.0);
        }
    }

    /// The logarithm of the sum of `e^x`, without overflow. Negative infinity counts as nothing, and
    /// is the result if there is nothing else. If a score is positive infinity or not a number, the
    /// result is not finite.
    ///
    /// Subtracting it from every score gives log-probabilities.
    pub fn log_sum_exp(self, x: &[f32]) -> f32 {
        if self.level() == Level::Scalar {
            scalar::log_sum_exp(x)
        } else {
            vector::log_sum_exp(self, x)
        }
    }
}
