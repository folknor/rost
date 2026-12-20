//! The kernels in plain Rust. They favour being obviously right over being fast.

use super::key_values::Run;
use super::matrix::{Block, Matrix, Weights};
use super::q5_0::BLOCK;
use super::{Epilogue, LAYER_NORM_EPSILON, LayerNorm, Linear, Rows};
use crate::pool::Pool;

/// Output values per task.
const TASK: usize = 256;

pub(super) fn linear(
    pool: &Pool,
    layer: &Linear,
    input: Rows<'_>,
    out: &mut [f32],
    epilogue: Epilogue,
) {
    let rows = layer.weight.rows();
    let bias = layer.bias.as_deref();
    let each = |product: &(dyn Fn(usize, usize) -> f32 + Sync), out: &mut [f32]| {
        pool.for_each_chunk(out, TASK, &|task, out| {
            for (at, out) in (task * TASK..).zip(out) {
                let row = at % rows;
                let value = product(row, at / rows) + bias.map_or(0.0, |bias| bias[row]);
                match epilogue {
                    Epilogue::Store => *out = value,
                    Epilogue::Gelu => *out = gelu(value),
                    Epilogue::Add => *out += value,
                }
            }
        });
    };
    let cols = layer.weight.cols();
    match layer.weight.weights() {
        Weights::F32(weights) => each(
            &|row, i| dot(&weights[row * cols..][..cols], input.row(i)),
            out,
        ),
        Weights::Q5_0(blocks) => {
            let per_row = cols / BLOCK;
            let input: Vec<Block> = (0..input.count())
                .flat_map(|i| quantize(input.row(i)))
                .collect();
            each(
                &|row, i| {
                    let weights = &blocks[row * per_row..][..per_row];
                    let input = &input[i * per_row..][..per_row];
                    weights
                        .iter()
                        .zip(input)
                        .map(|(w, x)| dot_block(w, x))
                        .sum()
                },
                out,
            );
        }
    }
}

/// The activations as [`Matrix`] describes them.
fn quantize(row: &[f32]) -> impl Iterator<Item = Block> + '_ {
    let (blocks, _) = row.as_chunks::<BLOCK>();
    blocks.iter().map(|block| {
        let largest = block.iter().fold(0.0f32, |max, x| max.max(x.abs()));
        if largest < Matrix::SMALLEST_ACTIVATION {
            return Block {
                scale: 0.0,
                weights: [0; BLOCK],
            };
        }
        let inverse = 127.0 / largest;
        // At most 127 in size, so the cast keeps every value.
        #[allow(clippy::cast_possible_truncation)]
        let weights = block.map(|x| (x * inverse).round_ties_even() as i8);
        Block {
            scale: largest / 127.0,
            weights,
        }
    })
}

fn dot_block(a: &Block, b: &Block) -> f32 {
    // At most 32 * 16 * 127, which fits in 17 bits, so the conversion is exact.
    #[allow(clippy::cast_precision_loss)]
    let sum = a
        .weights
        .iter()
        .zip(&b.weights)
        .map(|(&a, &b)| i32::from(a) * i32::from(b))
        .sum::<i32>() as f32;
    a.scale * b.scale * sum
}

/// Sums in eight lanes, which the compiler can turn into vector instructions any CPU has.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a, a_rest) = a.as_chunks::<8>();
    let (b, b_rest) = b.as_chunks::<8>();
    let mut lanes = [0.0f32; 8];
    for (a, b) in a.iter().zip(b) {
        for (lane, (a, b)) in lanes.iter_mut().zip(a.iter().zip(b)) {
            *lane += a * b;
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    lanes.iter().sum::<f32>() + rest
}

pub(super) fn attention(pool: &Pool, queries: Rows<'_>, runs: &[Run<'_>], out: &mut [f32]) {
    let rows: Vec<(&Run<'_>, usize)> = runs
        .iter()
        .flat_map(|run| (0..run.queries).map(move |i| (run, run.seen(i))))
        .collect();
    pool.for_each_chunk(out, queries.width(), &|i, out| {
        let (run, seen) = rows[i];
        let heads = run.source.heads();
        let width = queries.width() / heads;
        // At most a few thousand, so the conversion is exact.
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (width as f32).sqrt();
        let query = queries.row(i);
        for (head, out) in out.chunks_exact_mut(width).enumerate() {
            let query = &query[head * width..][..width];
            let (keys, values) = run.source.head(head, seen);
            let mut scores: Vec<f32> = keys
                .chunks_exact(width)
                .map(|key| dot(query, key) * scale)
                .collect();
            softmax(&mut scores);
            out.fill(0.0);
            for (score, value) in scores.iter().zip(values.chunks_exact(width)) {
                for (out, value) in out.iter_mut().zip(value) {
                    *out += score * value;
                }
            }
        }
    });
}

pub(super) fn layer_norm(norm: &LayerNorm, x: &[f32], out: &mut [f32]) {
    // At most a few thousand, so the conversion is exact.
    #[allow(clippy::cast_precision_loss)]
    let count = x.len() as f32;
    let mean = x.iter().sum::<f32>() / count;
    let variance = x.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / count;
    let scale = 1.0 / (variance + LAYER_NORM_EPSILON).sqrt();
    let weights = norm.gain.iter().zip(&norm.bias);
    for ((out, x), (gain, bias)) in out.iter_mut().zip(x).zip(weights) {
        *out = (x - mean) * scale * gain + bias;
    }
}

pub(super) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in &mut *x {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in x {
        *x /= sum;
    }
}

pub(super) fn log_sum_exp(x: &[f32]) -> f32 {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return max;
    }
    x.iter().map(|x| (x - max).exp()).sum::<f32>().ln() + max
}

/// With the error function from formula 7.1.26 of Abramowitz and Stegun, which is off by at most
/// 1.5e-7. It has only one exponential and a polynomial, so vector versions can use it as well.
pub(super) fn gelu(x: f32) -> f32 {
    const P: f32 = 0.327_591_1;
    const A: [f32; 5] = [
        1.061_405_4,
        -1.453_152,
        1.421_413_8,
        -0.284_496_74,
        0.254_829_6,
    ];
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + P * z);
    let polynomial = A.iter().fold(0.0, |sum, a| sum * t + a) * t;
    // Half of 1 - erf(z): the weight of the tail on the far side of zero.
    let tail = 0.5 * polynomial * (-z * z).exp();
    if x < 0.0 { x * tail } else { x - x * tail }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::super::{Compute, Isa, KeyValues, Q5_0_BLOCK_BYTES, Seen};
    use super::*;

    /// Numbers from -1 to 1 that look random and are always the same.
    fn noise(count: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761) | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let [_, _, low, high] = state.to_le_bytes();
                f32::from(i16::from_le_bytes([low, high])) / 32768.0
            })
            .collect()
    }

    fn compute(threads: usize) -> Compute {
        Compute::new(Isa::detect(), NonZeroUsize::new(threads).expect("not zero"))
            .expect("threads start")
    }

    fn assert_close(got: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(got.len(), expected.len());
        for (i, (g, e)) in got.iter().zip(expected).enumerate() {
            assert!((g - e).abs() <= tolerance, "{i}: {g} is not {e}");
        }
    }

    /// `[rows][cols]` times each row of `input`, plus bias.
    fn products(weights: &[f32], bias: &[f32], input: Rows<'_>) -> Vec<f32> {
        let mut out = Vec::new();
        for i in 0..input.count() {
            for (row, bias) in weights.chunks_exact(input.width()).zip(bias) {
                let sum: f32 = row.iter().zip(input.row(i)).map(|(a, b)| a * b).sum();
                out.push(sum + bias);
            }
        }
        out
    }

    #[test]
    fn float_products_with_every_epilogue() {
        let (rows, cols) = (37, 19);
        let weights = noise(rows * cols, 1);
        let bias = noise(rows, 2);
        let data = noise(60, 3);
        // Overlapping windows, as in a convolution.
        let input = Rows::new(&data, 5, cols, 8);
        let expected = products(&weights, &bias, input);
        let compute = compute(3);
        let layer = Linear {
            weight: Matrix::from_f32(compute.isa(), rows, cols, &weights).expect("right size"),
            bias: Some(bias),
        };

        let mut out = vec![5.0; expected.len()];
        compute.linear(&layer, input, &mut out, Epilogue::Store);
        assert_close(&out, &expected, 1e-5);

        compute.linear(&layer, input, &mut out, Epilogue::Add);
        let doubled: Vec<f32> = expected.iter().map(|x| 2.0 * x).collect();
        assert_close(&out, &doubled, 1e-5);

        compute.linear(&layer, input, &mut out, Epilogue::Gelu);
        let mut curved = expected;
        compute.isa().gelu(&mut curved);
        assert_close(&out, &curved, 1e-5);
    }

    #[test]
    fn quantized_products_are_close_to_exact_ones() {
        let (rows, cols) = (9, 96);
        let mut bytes: Vec<u8> = noise(rows * cols / BLOCK * Q5_0_BLOCK_BYTES, 4)
            .iter()
            .map(|x| x.to_le_bytes()[2])
            .collect();
        for block in bytes.as_chunks_mut::<Q5_0_BLOCK_BYTES>().0 {
            block[..2].copy_from_slice(&0x2c00u16.to_le_bytes()); // 1/16
        }
        let mut weights = vec![0.0; rows * cols];
        super::super::dequantize(&bytes, &mut weights);
        let mut data = noise(3 * cols, 5);
        data[..BLOCK].fill(0.0);
        data[BLOCK..2 * BLOCK].fill(1e-42);
        let input = Rows::dense(&data, cols);
        let expected = products(&weights, &[0.0; 9], input);
        let compute = compute(2);
        let layer = Linear {
            weight: Matrix::from_q5_0(compute.isa(), rows, cols, &bytes).expect("right size"),
            bias: None,
        };
        let mut out = vec![0.0; expected.len()];
        compute.linear(&layer, input, &mut out, Epilogue::Store);
        // Rounding moves each activation by at most 1/254, and weights are at most 1.
        assert_close(&out, &expected, 96.0 / 254.0);
        let error: f32 = out.iter().zip(&expected).map(|(a, b)| (a - b).abs()).sum();
        assert!(error > 0.0 && error / 27.0 < 0.05, "{error}");
    }

    #[test]
    fn attention_gives_each_run_its_own_view() {
        let (heads, width) = (2, 3);
        let state = heads * width;
        let compute = compute(3);
        let source = |seed: u32| {
            let mut cache = KeyValues::new(compute.isa(), heads, state, 8);
            let rows = noise(5 * 2 * state, seed);
            cache.store(0, Rows::dense(&rows, 2 * state));
            (cache, rows)
        };
        let (a, a_rows) = source(6);
        let (b, b_rows) = source(7);
        let queries = noise(4 * state, 8);
        let runs = [
            Run {
                source: &a,
                queries: 3,
                seen: Seen::Causal { before: 1 },
            },
            Run {
                source: &b,
                queries: 1,
                seen: Seen::First(5),
            },
        ];
        let mut out = vec![9.0; 4 * state];
        compute.attention(Rows::dense(&queries, state), &runs, &mut out);

        let mut expected = Vec::new();
        let seen = [(&a_rows, 2), (&a_rows, 3), (&a_rows, 4), (&b_rows, 5)];
        for (query, (rows, seen)) in queries.chunks_exact(state).zip(seen) {
            for head in 0..heads {
                let part = head * width..(head + 1) * width;
                let q = &query[part.clone()];
                let rows: Vec<_> = rows.chunks_exact(2 * state).take(seen).collect();
                let weight = |row: &&[f32]| {
                    let k = &row[part.clone()];
                    let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                    (dot / 3.0f32.sqrt()).exp()
                };
                let total: f32 = rows.iter().map(weight).sum();
                for i in part.clone() {
                    let sum: f32 = rows.iter().map(|r| weight(r) * r[state + i]).sum();
                    expected.push(sum / total);
                }
            }
        }
        assert_close(&out, &expected, 1e-5);
    }

    #[test]
    #[should_panic(expected = "of 2 positions")]
    fn attention_cannot_see_unwritten_positions() {
        let compute = compute(1);
        let mut cache = KeyValues::new(compute.isa(), 1, 2, 8);
        cache.store(0, Rows::dense(&[0.0; 8], 4));
        let run = Run {
            source: &cache,
            queries: 1,
            seen: Seen::First(3),
        };
        compute.attention(Rows::dense(&[0.0; 2], 2), &[run], &mut [0.0; 2]);
    }

    #[test]
    fn results_do_not_depend_on_the_threads() {
        let (rows, cols) = (300, 64);
        let weights = noise(rows * cols, 9);
        let data = noise(7 * cols, 10);
        let run = |threads: usize| {
            let compute = compute(threads);
            let layer = Linear {
                weight: Matrix::from_f32(compute.isa(), rows, cols, &weights).expect("right size"),
                bias: None,
            };
            let mut out = vec![0.0; 7 * rows];
            compute.linear(&layer, Rows::dense(&data, cols), &mut out, Epilogue::Gelu);
            out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(6));
    }

    #[test]
    fn layer_norm_centres_and_scales() {
        let norm = LayerNorm {
            gain: vec![1.0, 1.0, 2.0, 2.0],
            bias: vec![0.0, 0.0, 0.0, 1.0],
        };
        let mut out = [0.0; 8];
        let input = [1.0, 3.0, 1.0, 3.0, 7.0, 7.0, 7.0, 7.0];
        compute(2).layer_norm(&norm, &input, &mut out);
        let expected = [-1.0, 1.0, -2.0, 3.0, 0.0, 0.0, 0.0, 1.0];
        assert_close(&out, &expected, 1e-4);
    }

    #[test]
    fn gelu_matches_known_values() {
        // x * normal_cdf(x), from a table of the normal distribution.
        let mut x = [0.0, 1.0, -1.0, 2.0, -3.0, 40.0, -40.0];
        Isa::detect().gelu(&mut x);
        let expected = [
            0.0,
            0.841_344_7,
            -0.158_655_25,
            1.954_499_7,
            -0.004_049_694,
            40.0,
            0.0,
        ];
        assert_close(&x, &expected, 5e-7);
    }

    #[test]
    fn softmax_and_log_sum_exp_handle_masked_and_large_scores() {
        let isa = Isa::detect();
        let mut x = [1000.0, f32::NEG_INFINITY, 1000.0 + 3.0f32.ln()];
        assert!((isa.log_sum_exp(&x) - (1000.0 + 4.0f32.ln())).abs() < 1e-3);
        isa.softmax(&mut x);
        assert_close(&x, &[0.25, 0.0, 0.75], 1e-4);
        assert_eq!(
            isa.log_sum_exp(&[f32::NEG_INFINITY; 3]).to_bits(),
            f32::NEG_INFINITY.to_bits()
        );
    }
}
