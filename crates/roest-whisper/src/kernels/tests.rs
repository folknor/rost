//! The scalar kernels against known results, and the vector kernels against the scalar ones.

use std::num::NonZeroUsize;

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
            // Reference PCM uses a signed 16-bit scale: -32768 maps to -1.0.
            f32::from(i16::from_le_bytes([low, high])) / 32768.0
        })
        .collect()
}

pub(super) fn compute(isa: Isa, threads: usize) -> Compute {
    Compute::new(isa, NonZeroUsize::new(threads).expect("not zero")).expect("threads start")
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
    for isa in Isa::all() {
        let (rows, cols) = (37, 19);
        let weights = noise(rows * cols, 1);
        let bias = noise(rows, 2);
        let data = noise(60, 3);
        // Overlapping windows, as in a convolution.
        let input = Rows::new(&data, 5, cols, 8);
        let expected = products(&weights, &bias, input);
        let compute = compute(isa, 3);
        let layer = Linear {
            weight: compute
                .matrix_f32(rows, cols, &weights)
                .expect("right size"),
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
}

#[test]
fn quantized_products_are_close_to_exact_ones() {
    for isa in Isa::all() {
        let (rows, cols) = (9, 96);
        let mut bytes: Vec<u8> = noise(rows * cols / Q5_0_BLOCK * Q5_0_BLOCK_BYTES, 4)
            .iter()
            .map(|x| x.to_le_bytes()[2])
            .collect();
        for block in bytes.as_chunks_mut::<Q5_0_BLOCK_BYTES>().0 {
            block[..2].copy_from_slice(&0x2c00u16.to_le_bytes()); // 1/16
        }
        let mut weights = vec![0.0; rows * cols];
        dequantize(&bytes, &mut weights);
        let mut data = noise(3 * cols, 5);
        data[..Q5_0_BLOCK].fill(0.0);
        data[Q5_0_BLOCK..2 * Q5_0_BLOCK].fill(1e-42);
        let input = Rows::dense(&data, cols);
        let expected = products(&weights, &[0.0; 9], input);
        let compute = compute(isa, 2);
        let layer = Linear {
            weight: compute.matrix_q5_0(rows, cols, &bytes).expect("right size"),
            bias: None,
        };
        let mut out = vec![0.0; expected.len()];
        compute.linear(&layer, input, &mut out, Epilogue::Store);
        // Rounding moves each activation by at most 1/254, and weights are at most 1.
        assert_close(&out, &expected, 96.0 / 254.0);
        let error: f32 = out.iter().zip(&expected).map(|(a, b)| (a - b).abs()).sum();
        assert!(error > 0.0 && error / 27.0 < 0.05, "{error}");
    }
}

#[test]
fn attention_gives_each_run_its_own_view() {
    for isa in Isa::all() {
        let (heads, width) = (2, 3);
        let state = heads * width;
        let compute = compute(isa, 3);
        let source = |seed: u32| {
            let mut cache = compute.key_values(heads, state, 8);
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
}

#[test]
#[should_panic(expected = "of 2 positions")]
fn attention_cannot_see_unwritten_positions() {
    let compute = compute(Isa::detect(), 1);
    let mut cache = compute.key_values(1, 2, 8);
    cache.store(0, Rows::dense(&[0.0; 8], 4));
    let run = Run {
        source: &cache,
        queries: 1,
        seen: Seen::First(3),
    };
    compute.attention(Rows::dense(&[0.0; 2], 2), &[run], &mut [0.0; 2]);
}

#[test]
fn layer_norm_centres_and_scales() {
    for isa in Isa::all() {
        let norm = LayerNorm {
            gain: vec![1.0, 1.0, 2.0, 2.0],
            bias: vec![0.0, 0.0, 0.0, 1.0],
        };
        let mut out = [0.0; 8];
        let input = [1.0, 3.0, 1.0, 3.0, 7.0, 7.0, 7.0, 7.0];
        compute(isa, 2).layer_norm(&norm, &input, &mut out);
        let expected = [-1.0, 1.0, -2.0, 3.0, 0.0, 0.0, 0.0, 1.0];
        assert_close(&out, &expected, 1e-4);
    }
}

#[test]
fn gelu_matches_known_values() {
    for isa in Isa::all() {
        // x * normal_cdf(x), from a table of the normal distribution.
        let mut x = [0.0, 1.0, -1.0, 2.0, -3.0, 40.0, -40.0];
        isa.gelu(&mut x);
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
}

#[test]
fn softmax_and_log_sum_exp_handle_masked_and_large_scores() {
    for isa in Isa::all() {
        let mut x = [1000.0, f32::NEG_INFINITY, 1000.0 + 3.0f32.ln()];
        assert!((isa.log_sum_exp(&x) - (1000.0 + 4.0f32.ln())).abs() < 1e-3);
        isa.softmax(&mut x);
        assert_close(&x, &[0.25, 0.0, 0.75], 1e-4);
        for nothing in [&[][..], &[f32::NEG_INFINITY; 3], &[f32::NEG_INFINITY; 9]] {
            let sum = isa.log_sum_exp(nothing);
            assert_eq!(sum.to_bits(), f32::NEG_INFINITY.to_bits());
        }
        for bad in [f32::NAN, f32::INFINITY] {
            for at in 0..20 {
                let mut x = [1.0; 20];
                x[at] = bad;
                assert!(!isa.log_sum_exp(&x).is_finite());
            }
        }
    }
}

fn vector_levels() -> impl Iterator<Item = VectorIsa> {
    Isa::all().filter_map(|isa| match isa {
        Isa::Scalar => None,
        Isa::Vector(isa) => Some(isa),
    })
}

fn vectors() -> impl Iterator<Item = Isa> {
    vector_levels().map(Isa::Vector)
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn slices_of_any_length_match_the_scalar_kernels() {
    for isa in vectors() {
        for len in (1..=41).chain([768, 3001]) {
            let x: Vec<f32> = noise(len, 11).iter().map(|x| 9.0 * x).collect();
            let close = |operation: fn(Isa, &mut [f32])| {
                let (mut got, mut expected) = (x.clone(), x.clone());
                operation(isa, &mut got);
                operation(Isa::Scalar, &mut expected);
                assert_close(&got, &expected, 1e-6);
            };
            close(Isa::gelu);
            close(Isa::softmax);
            assert!((isa.log_sum_exp(&x) - Isa::Scalar.log_sum_exp(&x)).abs() < 2e-6);

            let norm = LayerNorm {
                gain: noise(len, 12),
                bias: noise(len, 13),
            };
            let [got, expected] = [isa, Isa::Scalar].map(|isa| {
                let mut out = vec![0.0; len];
                compute(isa, 1).layer_norm(&norm, &x, &mut out);
                out
            });
            assert_close(&got, &expected, 1e-5);
        }
    }
}

#[test]
fn exponentials_are_right_over_their_whole_range() {
    for isa in vectors() {
        for step in 0..9000u16 {
            let x = -f32::from(step) / 100.0;
            let mut scores = [0.0, x, f32::NEG_INFINITY];
            isa.softmax(&mut scores);
            let exact = f64::from(x).exp() / (1.0 + f64::from(x).exp());
            if x < -87.0 {
                assert_eq!(scores[1].to_bits(), 0);
            } else {
                let error = f64::from(scores[1]) / exact - 1.0;
                assert!(error.abs() < 4e-7, "{x}: {error}");
            }
            assert_eq!(scores[2].to_bits(), 0);
        }
    }
}

/// A layer whose q5_0 weights use every value, with scales of both signs that differ by block.
fn quantized(compute: &Compute, rows: usize, cols: usize) -> Linear {
    let mut bytes: Vec<u8> = noise(rows * cols / Q5_0_BLOCK * Q5_0_BLOCK_BYTES, 14)
        .iter()
        .map(|x| x.to_le_bytes()[2])
        .collect();
    let (blocks, _) = bytes.as_chunks_mut::<Q5_0_BLOCK_BYTES>();
    for (i, block) in blocks.iter_mut().enumerate() {
        block[1] = [0x2c, 0xac, 0x28, 0x30][i % 4];
        // All weights as large as they get, where the sums in 16 bits are nearest to overflow.
        if i % 5 == 0 {
            block[2..].fill(0xff);
        }
    }
    Linear {
        weight: compute.matrix_q5_0(rows, cols, &bytes).expect("right size"),
        bias: Some(noise(rows, 15)),
    }
}

fn floats(compute: &Compute, rows: usize, cols: usize) -> Linear {
    Linear {
        weight: compute
            .matrix_f32(rows, cols, &noise(rows * cols, 16))
            .expect("right size"),
        bias: Some(noise(rows, 17)),
    }
}

const LAYERS: [fn(&Compute, usize, usize) -> Linear; 2] = [floats, quantized];

/// Compares the products of `count` rows in every layout, epilogue and instruction set.
fn check_products(rows: usize, cols: usize, count: usize) {
    let mut data = noise(count * cols, 18);
    // Values that round as ties, and blocks at the largest value of either sign and at 0.
    data[..8].copy_from_slice(&[127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 126.5]);
    if count > 2 {
        data[2 * cols - 32..2 * cols].fill(0.0);
        data[cols..cols + 32].fill(1.0);
        data[2 * cols..2 * cols + 32].fill(-1.0);
    }
    let input = Rows::dense(&data, cols);
    for layer in LAYERS {
        for epilogue in [Epilogue::Store, Epilogue::Gelu, Epilogue::Add] {
            let run = |isa, threads| {
                let mut out = vec![0.25; count * rows];
                let compute = compute(isa, threads);
                let layer = layer(&compute, rows, cols);
                compute.linear(&layer, input, &mut out, epilogue);
                out
            };
            let expected = run(Isa::Scalar, 1);
            let size = expected.iter().fold(1.0f32, |max, x| max.max(x.abs()));
            for isa in vectors() {
                let got = run(isa, 1);
                assert_close(&got, &expected, 2e-6 * size);
                assert_eq!(bits(&got), bits(&run(isa, 3)));
            }
        }
    }
}

#[test]
fn products_of_any_shape_match_the_scalar_kernels() {
    // More columns than the kernels take at a time, and rows that do not fill a panel.
    for (rows, cols) in [(1, 32), (8, 64), (35, 1120), (65, 96)] {
        for count in [1, 2, 3, 4, 5, 6, 7, 13, 50] {
            check_products(rows, cols, count);
        }
    }
}

#[test]
fn packed_scales_widen_exactly() {
    use super::matrix::{Group, Packed};
    for isa in vector_levels() {
        let mut group = Group::default();
        for base in (0..=u16::MAX).step_by(8) {
            if base & 0x7c00 == 0x7c00 {
                continue;
            }
            let scales = std::array::from_fn(|i| base + u16::try_from(i).expect("lane"));
            let packed = Packed {
                scales,
                ..Packed::default()
            };
            vector::unpack(isa, &[packed], std::slice::from_mut(&mut group));
            assert_eq!(
                group.scales.map(f32::to_bits),
                scales.map(f16_to_f32).map(f32::to_bits)
            );
        }
    }
}

#[test]
fn packed_and_scratch_tiles_agree_at_the_integer_limits() {
    let mut bytes = vec![0; 9 * Q5_0_BLOCK_BYTES];
    for (i, block) in bytes
        .as_chunks_mut::<Q5_0_BLOCK_BYTES>()
        .0
        .iter_mut()
        .enumerate()
    {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[2..].fill(if i % 2 == 0 { 0 } else { 255 });
    }
    let mut data = [127.0; 8 * Q5_0_BLOCK];
    data[32..64].fill(-127.0);
    for pair in data[64..96].as_chunks_mut::<4>().0 {
        pair[..2].fill(-127.0);
    }
    let input = Rows::dense(&data, Q5_0_BLOCK);
    for isa in Isa::all() {
        let compute = compute(isa, 3);
        let layer = Linear {
            weight: compute.matrix_q5_0(9, Q5_0_BLOCK, &bytes).expect("valid"),
            bias: None,
        };
        let mut all = [0.0; 72];
        compute.linear(&layer, input, &mut all, Epilogue::Store);
        assert_eq!(bits(&all[..2]), bits(&[-65024.0, 60960.0]));
        assert_eq!(bits(&all[9..11]), bits(&[65024.0, -60960.0]));
        assert_eq!(bits(&all[18..20]), bits(&[0.0; 2]));
        for n in 1..=5 {
            let mut few = vec![0.0; 9 * n];
            compute.linear(&layer, input.slice(0, n), &mut few, Epilogue::Store);
            assert_eq!(bits(&few), bits(&all[..9 * n]));
        }
    }
}

#[test]
fn a_short_neighbour_does_not_change_a_split_softmax() {
    // An uneven number of heads, clipped final panel and peaks far
    // apart. Only one position should contribute to the long query.
    let mut data = vec![0.0; 401 * 4];
    for row in data.as_chunks_mut::<4>().0 {
        row[2..].fill(0.25);
    }
    for peak in [10, 170, 400] {
        data[4 * peak..][..4].copy_from_slice(&[100., 100., 3., -2.]);
        for isa in Isa::all() {
            let serial = compute(isa, 1);
            let mut cache = serial.key_values(2, 2, 401);
            cache.store(0, Rows::dense(&data, 4));
            let run = |n| Run {
                source: &cache,
                queries: 1,
                seen: Seen::First(n),
            };
            let queries = Rows::dense(&[1.0; 4], 2);
            let mut out = [0.; 4];
            compute(isa, 3).attention(queries, &[run(10), run(401)], &mut out);
            assert_close(&out, &[0.25, 0.25, 3., -2.], 1e-6);
            let mut alone = [0.; 2];
            serial.attention(queries.slice(0, 1), &[run(10)], &mut alone);
            assert_eq!(bits(&out[..2]), bits(&alone));
        }
        data[4 * peak..][..4].copy_from_slice(&[0., 0., 0.25, 0.25]);
    }
}

#[test]
fn attention_of_any_shape_matches_the_scalar_kernels() {
    for (heads, width) in [(3, 20), (2, 64), (1, 1)] {
        for (count, len) in [
            (1, 1),
            (5, 16),
            (7, 17),
            (30, 150),
            (200, 33),
            (3, 280),
            (13, 265),
        ] {
            check_attention(heads, heads * width, count, len);
        }
    }
}

fn check_attention(heads: usize, state: usize, count: usize, len: usize) {
    let queries = noise(count * state, 19);
    let queries = Rows::dense(&queries, state);
    let rows = noise(2 * state * len, 20);
    let run = |isa, threads, seen| {
        let compute = compute(isa, threads);
        let mut cache = compute.key_values(heads, state, 300);
        // What an earlier use left behind must not be seen.
        let old = vec![f32::NAN; 2 * state * 300];
        cache.store(0, Rows::dense(&old, 2 * state));
        cache.store(0, Rows::dense(&rows, 2 * state));
        let run = Run {
            source: &cache,
            queries: count,
            seen,
        };
        let mut out = vec![9.0; count * state];
        compute.attention(queries, &[run], &mut out);
        out
    };
    let causal = len.checked_sub(count).map(|before| Seen::Causal { before });
    for seen in [Seen::First(len)].into_iter().chain(causal) {
        let expected = run(Isa::Scalar, 1, seen);
        for isa in vectors() {
            let got = run(isa, 1, seen);
            assert_close(&got, &expected, 1e-6);
            for threads in [2, 5] {
                assert_eq!(bits(&got), bits(&run(isa, threads, seen)));
            }
        }
    }
}

/// The same history must give the same bits as one contiguous cache, wherever
/// the prefix ends. A wide run is cut into different blocks by the two pools.
#[test]
fn shared_histories_match_independent_caches_bit_for_bit() {
    use crate::beams::BeamCache;
    fn write<'a>(cache: &'a mut BeamCache, rows: Rows<'_>) -> Run<'a> {
        let (mut tail, seen) = cache.layer(0);
        let mut first = 0;
        for part in tail.parts(rows.count()) {
            let n = part.count();
            part.write(rows.slice(first, n));
            first += n;
        }
        Run {
            source: tail.finish(rows.count()),
            queries: rows.count(),
            seen,
        }
    }
    for isa in Isa::all() {
        let one = compute(isa, 1);
        let many = compute(isa, 4);
        for (heads, width, beams, shared, depth) in [
            (2, 64, 5, 399, 1),
            // Both boundaries inside ancestry panels, then one in
            // the prefix and one in a panel. Neither prefix is aligned.
            (2, 19, 5, 113, 287),
            (2, 19, 5, 177, 223),
            (3, 19, 5, 15, 18),
            (2, 64, 5, 64, 3),
            (1, 1, 2, 1, 1),
            (2, 9, 33, 17, 37),
            (2, 64, 5, 3, 128),
            (2, 64, 5, 3, 95),
        ] {
            let state = heads * width;
            let stride = state * 2;
            let queries = noise(state * beams, 43);
            let queries = Rows::dense(&queries, state);
            let common = noise(stride * shared, 44);
            let mut cache = one.beam_cache(beams, 1, heads, state, shared + depth);
            cache.reset();
            write(&mut cache, Rows::dense(&common, stride));
            cache.commit(shared);
            let suffix = noise(stride * beams * depth, 45);
            let mut histories = vec![common];
            let mut got = vec![0.; state * beams];
            for (i, rows) in suffix.chunks_exact(stride * beams).enumerate() {
                // Keep two lineages alive across many panels, with siblings
                // sometimes adjacent and sometimes separated by other beams.
                let parents: Vec<_> = (0..beams)
                    .map(|b| match i {
                        0 => 0,
                        // Beam 0 and beam 1 keep distinct histories until the late collapse.
                        96 => 1,
                        _ if i.is_multiple_of(3) => b % 2,
                        _ if b < 2 => 1 - b,
                        _ => b,
                    })
                    .collect();
                cache.begin(&parents);
                histories = parents
                    .iter()
                    .zip(rows.chunks_exact(stride))
                    .map(|(&p, row)| {
                        let mut history = histories[p].clone();
                        history.extend_from_slice(row);
                        history
                    })
                    .collect();
                let run = write(&mut cache, Rows::dense(rows, stride));
                if i + 1 == depth {
                    one.attention(queries, &[run], &mut got);
                    let mut parallel = vec![0.; got.len()];
                    many.attention(queries, &[run], &mut parallel);
                    assert_eq!(bits(&got), bits(&parallel));
                }
                cache.commit(1);
            }
            for (i, history) in histories.iter().enumerate() {
                let mut cache = one.key_values(heads, state, shared + depth);
                cache.store(0, Rows::dense(history, stride));
                let run = Run {
                    source: &cache,
                    queries: 1,
                    seen: Seen::First(cache.len()),
                };
                let mut expected = vec![0.0; state];
                one.attention(queries.slice(i, 1), &[run], &mut expected);
                assert_eq!(
                    bits(&got[i * state..][..state]),
                    bits(&expected),
                    "{isa:?}, beam {i}, prefix {shared}"
                );
            }
        }
    }
}

/// Keys and values in 16 bits give what `f32` ones holding the same rounded values give, to the bit,
/// and the scalar kernels agree as they do for `f32`.
#[test]
fn attention_to_halves_is_attention_to_their_values() {
    use super::buffer::{from_half, to_half};
    for (heads, width) in [(3, 20), (2, 64), (1, 1)] {
        let state = heads * width;
        for (count, len) in [(1, 1), (5, 16), (7, 17), (3, 150), (6, 280)] {
            let queries = noise(count * state, 19);
            let queries = Rows::dense(&queries, state);
            let rows = noise(2 * state * len, 20);
            let rounded: Vec<f32> = rows.iter().map(|&x| from_half(to_half(x))).collect();
            let run = |isa, threads, format, rows: &[f32]| {
                let compute = compute(isa, threads);
                let mut cache = compute.key_values_with_format(heads, state, 300, format);
                let old = vec![f32::NAN; 2 * state * 300];
                cache.store(0, Rows::dense(&old, 2 * state));
                cache.store(0, Rows::dense(rows, 2 * state));
                let run = Run {
                    source: &cache,
                    queries: count,
                    seen: Seen::First(len),
                };
                let mut out = vec![9.0; count * state];
                compute.attention(queries, &[run], &mut out);
                out
            };
            let expected = run(Isa::Scalar, 1, Format::Bf16, &rows);
            assert_eq!(
                bits(&expected),
                bits(&run(Isa::Scalar, 1, Format::F32, &rounded))
            );
            for isa in vectors() {
                let got = run(isa, 1, Format::Bf16, &rows);
                assert_eq!(bits(&got), bits(&run(isa, 1, Format::F32, &rounded)));
                assert_close(&got, &expected, 1e-6);
                assert_eq!(bits(&got), bits(&run(isa, 4, Format::Bf16, &rows)));
            }
        }
    }
}

const HEADS: usize = 2;
const STATE: usize = 64;

fn norm() -> LayerNorm {
    LayerNorm {
        gain: noise(STATE, 21),
        bias: noise(STATE, 22),
    }
}

/// Calls `check` with numbers of rows that are cut into blocks in different ways.
fn joined(check: impl Fn(&Compute, fn(&Compute, usize, usize) -> Linear, usize)) {
    for isa in Isa::all() {
        for threads in [1, 4] {
            let compute = compute(isa, threads);
            for layer in LAYERS {
                for count in [1, 5, 13, 31, 33, 100, 200] {
                    check(&compute, layer, count);
                }
            }
        }
    }
}

#[test]
fn feed_forward_is_its_steps_one_by_one() {
    joined(|compute, layer, count| {
        let expand = layer(compute, 160, STATE);
        let contract = layer(compute, STATE, 160);
        let before = noise(count * STATE, 23);
        let mut normed = before.clone();
        compute.layer_norm(&norm(), &before, &mut normed);
        let mut wide = vec![0.0; count * 160];
        let input = Rows::dense(&normed, STATE);
        compute.linear(&expand, input, &mut wide, Epilogue::Gelu);
        let mut expected = before.clone();
        let input = Rows::dense(&wide, 160);
        compute.linear(&contract, input, &mut expected, Epilogue::Add);

        let mut got = before;
        compute.feed_forward(&norm(), &expand, &contract, &mut got);
        assert_eq!(bits(&got), bits(&expected));
    });
}

#[test]
fn projection_and_attention_are_their_steps_one_by_one() {
    joined(|compute, layer, count| {
        let wide = layer(compute, 3 * STATE, STATE);
        let out = layer(compute, STATE, STATE);
        let before = noise(count * STATE, 23);
        // The caches begin with three rows, so the new ones start in the middle of a chunk.
        let old = noise(3 * 2 * STATE, 24);
        let [mut plain, mut joined] = [(); 2].map(|()| {
            let mut cache = compute.key_values(HEADS, STATE, 203);
            cache.store(0, Rows::dense(&old, 2 * STATE));
            cache
        });

        let mut normed = before.clone();
        compute.layer_norm(&norm(), &before, &mut normed);
        let mut products = vec![0.0; count * 3 * STATE];
        let input = Rows::dense(&normed, STATE);
        compute.linear(&wide, input, &mut products, Epilogue::Store);
        let products = Rows::dense(&products, 3 * STATE);
        plain.store(3, products.columns(STATE, 2 * STATE));
        let run = |source| Run {
            source,
            queries: count,
            seen: Seen::Causal { before: 3 },
        };
        let mut found = vec![0.0; count * STATE];
        compute.attention(products.columns(0, STATE), &[run(&plain)], &mut found);
        let mut expected = before.clone();
        let input = Rows::dense(&found, STATE);
        compute.linear(&out, input, &mut expected, Epilogue::Add);

        let mut queries = vec![0.0; count * STATE];
        let parts = joined.parts(3, count);
        let input = Rows::dense(&before, STATE);
        compute.project(&norm(), &wide, input, &mut queries, parts);
        joined.finish(3 + count);
        let mut got = before;
        let queries = Rows::dense(&queries, STATE);
        compute.add_attention(queries, &[run(&joined)], &out, &mut got);
        assert_eq!(bits(&got), bits(&expected));
    });
}

/// Rows of several texts whose caches all start in the middle of a chunk, in batches that end inside
/// a text and between two.
#[test]
fn projections_go_to_the_right_text_and_leave_old_positions() {
    let before = noise(5 * 21 * STATE, 25);
    for isa in Isa::all() {
        for each in [1, 7, 16, 21] {
            let layer = quantized(&compute(isa, 1), 3 * STATE, STATE);
            let input = Rows::dense(&before[..5 * each * STATE], STATE);
            let mut results = [1, 2, 6].map(|threads| {
                let compute = compute(isa, threads);
                let mut caches = [0, 1, 2, 3, 4].map(|text| {
                    let mut cache = compute.key_values(HEADS, STATE, 40);
                    let old = noise(17 * 2 * STATE, 30 + text);
                    cache.store(0, Rows::dense(&old, 2 * STATE));
                    cache
                });
                let mut queries = vec![0.0; 5 * each * STATE];
                let parts = caches.iter_mut().flat_map(|c| c.parts(17, each));
                compute.project(&norm(), &layer, input, &mut queries, parts);
                let look = |cache: &KeyValues| {
                    let run = Run {
                        source: cache,
                        queries: 17 + each,
                        seen: Seen::Causal { before: 0 },
                    };
                    // Queries so large that each gets little but the position it likes best.
                    let probes: Vec<f32> = noise((17 + each) * STATE, 26)
                        .iter()
                        .map(|x| 40.0 * x)
                        .collect();
                    let mut out = vec![0.0; probes.len()];
                    compute.attention(Rows::dense(&probes, STATE), &[run], &mut out);
                    bits(&out)
                };
                let found = caches.each_mut().map(|cache| {
                    cache.finish(17 + each);
                    look(cache)
                });

                let mut normed = vec![0.0; 5 * each * STATE];
                compute.layer_norm(&norm(), &before[..5 * each * STATE], &mut normed);
                let mut products = vec![0.0; 5 * each * 3 * STATE];
                let normed = Rows::dense(&normed, STATE);
                compute.linear(&layer, normed, &mut products, Epilogue::Store);
                let products = Rows::dense(&products, 3 * STATE);
                for (text, found) in found.iter().enumerate() {
                    let mut cache = compute.key_values(HEADS, STATE, 40);
                    let seed = 30 + u32::try_from(text).expect("small");
                    cache.store(0, Rows::dense(&noise(17 * 2 * STATE, seed), 2 * STATE));
                    let rows = products.slice(text * each, each);
                    cache.store(17, rows.columns(STATE, 2 * STATE));
                    assert_eq!(*found, look(&cache), "text {text}");
                    for i in 0..each {
                        let at = (text * each + i) * STATE;
                        assert_eq!(bits(&queries[at..at + STATE]), bits(&rows.row(i)[..STATE]));
                    }
                }
                (found, bits(&queries))
            });
            results.sort();
            assert_eq!(results[0], results[2], "the threads changed something");
        }
    }
}

#[test]
fn every_kernel_quantizes_activations_alike() {
    let mut row = noise(6 * Q5_0_BLOCK, 27);
    let (blocks, _) = row.as_chunks_mut::<Q5_0_BLOCK>();
    for (i, x) in (0u8..).zip(&mut blocks[0]) {
        *x = f32::from(i) - 15.5;
    }
    blocks[0][0] = -127.0;
    blocks[1].fill(-3.0);
    blocks[2].fill(Matrix::SMALLEST_ACTIVATION);
    blocks[3].fill(Matrix::SMALLEST_ACTIVATION * 0.99);
    blocks[4].fill(-Matrix::LARGEST_ACTIVATION);
    for isa in vector_levels() {
        let mut out = [super::products::InputBlock::default(); 6];
        vector::quantize(isa, &row, &mut out);
        for (block, expected) in out.iter().zip(scalar::quantize(&row)) {
            assert_eq!(*block.values.as_flattened(), expected.weights);
            assert_eq!(block.scale.to_bits(), expected.scale.to_bits());
            let [a, b, c, d] = block.correction.to_le_bytes();
            for (lane, got) in [i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d])]
                .into_iter()
                .enumerate()
            {
                let sum: i16 = expected
                    .weights
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .skip(lane)
                    .step_by(2)
                    .flatten()
                    .copied()
                    .map(i16::from)
                    .sum();
                assert_eq!(got, -16 * sum);
            }
        }
        assert_eq!(out[0].values[0], [-127, -14, -14, -12]);
        assert_eq!(out[3].scale.to_bits(), 0);
    }
}

/// Contrast the two executors directly, including the tails of position,
/// weight and K tiles and the overlapping stride of the second convolution.
#[test]
fn window_products_match_row_blocks_bit_for_bit() {
    use super::gemm::{Gemm, Input};
    use super::products::InputBlock;

    let (count, cols, width) = (101, 1056, 69);
    let data = noise(count * cols, 32);
    let input = Rows::dense(&data, cols);
    for isa in Isa::all() {
        let serial = compute(isa, 1);
        let parallel = compute(isa, 5);
        for make in LAYERS {
            let layer = make(&serial, width, cols);
            let mut blocks = vec![InputBlock::default(); data.len() / Q5_0_BLOCK];
            let x = if let Some(isa) = serial.block_kernel(&layer) {
                vector::quantize(isa, &data, &mut blocks);
                Input::Blocks(&blocks)
            } else {
                Input::Floats(input)
            };
            for op in [Epilogue::Store, Epilogue::Gelu, Epilogue::Add] {
                let mut expected = vec![0.25; count * width];
                serial.linear(&layer, input, &mut expected, op);
                for compute in [&serial, &parallel] {
                    let mut got = vec![0.25; expected.len()];
                    Gemm::new(compute, &layer, x).write(&mut got, op);
                    assert_eq!(bits(&got), bits(&expected));
                }
            }
        }
        let layer = floats(&serial, width, 3 * 97);
        let input = Rows::new(&data, count, 3 * 97, 2 * 97);
        let mut expected = vec![0.0; count * width];
        let mut got = expected.clone();
        serial.linear(&layer, input, &mut expected, Epilogue::Gelu);
        parallel.convolve(&layer, input, &mut got);
        assert_eq!(bits(&got), bits(&expected));
    }
}

/// Adjacent matrices can have different weight formats. Include heads
/// narrower than a quantization block. With one tile even the softmax
/// rounds as in the decoder. Longer windows are checked separately.
#[test]
fn single_tile_window_layers_match_the_decoder_operations_bit_for_bit() {
    use crate::model::{FeedForward, SelfAttention};

    for isa in Isa::all() {
        let serial = compute(isa, 1);
        let parallel = compute(isa, 4);
        let mut window = Window::default();
        for first in LAYERS {
            for second in LAYERS {
                let ff = FeedForward {
                    expand: first(&serial, 544, STATE),
                    contract: second(&serial, STATE, 544),
                };
                let attention = SelfAttention {
                    query_key_value: first(&serial, 3 * STATE, STATE),
                    out: second(&serial, STATE, STATE),
                };
                for heads in [1, 4] {
                    let mut cache = serial.key_values(heads, STATE, 101);
                    for count in [63, 1, 17] {
                        let before = noise(count * STATE, 33);
                        let mut expected = before.clone();
                        let mut queries = vec![0.0; before.len()];
                        let mut old = serial.key_values(heads, STATE, count);
                        let parts = old.parts(0, count);
                        serial.project(
                            &norm(),
                            &attention.query_key_value,
                            Rows::dense(&before, STATE),
                            &mut queries,
                            parts,
                        );
                        old.finish(count);
                        let run = Run {
                            source: &old,
                            queries: count,
                            seen: Seen::First(count),
                        };
                        serial.add_attention(
                            Rows::dense(&queries, STATE),
                            &[run],
                            &attention.out,
                            &mut expected,
                        );
                        let mut got = before;
                        window.self_attention(&parallel, &norm(), &attention, &mut got, &mut cache);
                        assert_eq!(cache.len(), count);
                        assert_eq!(bits(&got), bits(&expected));

                        // Start from well-scaled inputs in both paths.
                        let mut got = noise(count * STATE, 34);
                        let mut expected = got.clone();
                        serial.feed_forward(&norm(), &ff.expand, &ff.contract, &mut expected);
                        window.feed_forward(&parallel, &norm(), &ff, &mut got);
                        assert_eq!(bits(&got), bits(&expected));
                    }
                }
            }
        }
    }
}

#[test]
fn multiple_tiles_give_identical_projected_rows_across_threads() {
    use crate::model::SelfAttention;
    for isa in vectors() {
        let serial = compute(isa, 1);
        let parallel = compute(isa, 5);
        for make in LAYERS {
            let attention = SelfAttention {
                query_key_value: make(&serial, 3 * STATE, STATE),
                out: make(&serial, STATE, STATE),
            };
            for heads in [1, 4] {
                let run = |compute| {
                    let mut cache = serial.key_values(heads, STATE, 273);
                    let mut window = Window::default();
                    let mut result = Vec::new();
                    for count in [273, 101] {
                        let mut rows = noise(count * STATE, 33);
                        window.self_attention(compute, &norm(), &attention, &mut rows, &mut cache);
                        result.extend(bits(&rows));
                    }
                    result
                };
                assert_eq!(run(&serial), run(&parallel));
            }
        }
    }
}

#[test]
fn flash_matches_scalar_across_tiles_and_is_thread_independent() {
    let count = 53;
    for (heads, width) in [(2, 64), (3, 17)] {
        let state = heads * width;
        let q = noise(count * state, 41);
        let queries = Rows::dense(&q, state);
        for len in [64, 65, 128, 129, 256, 1500] {
            let kv = noise(len * 2 * state, 42);
            let run = |isa, threads| {
                let compute = compute(isa, threads);
                let mut source = compute.key_values(heads, state, 1504);
                source.store(0, Rows::dense(&vec![f32::NAN; 1504 * 2 * state], 2 * state));
                source.store(0, Rows::dense(&kv, 2 * state));
                let mut inputs = AudioInputs::default();
                let next = floats(&compute, state, state);
                let gemm::Input::Floats(rows) = inputs.attend(&compute, queries, &source, &next)
                else {
                    panic!("float projection")
                };
                rows.data.to_vec()
            };
            let expected = run(Isa::Scalar, 1);
            for isa in vectors() {
                let got = run(isa, 1);
                assert_close(&got, &expected, 2e-6);
                assert_eq!(bits(&got), bits(&run(isa, 5)));
            }
        }
    }
}

#[test]
fn stacked_audio_matches_independent_products_bit_for_bit() {
    use crate::model::AudioProjection;
    let count = 51;
    let rows = noise(count * STATE, 43);
    for isa in Isa::all() {
        let serial = compute(isa, 1);
        let parallel = compute(isa, 5);
        let mut normalized = vec![0.0; rows.len()];
        serial.layer_norm(&norm(), &rows, &mut normalized);
        let input = Rows::dense(&normalized, STATE);
        for mixed in [false, true] {
            let mut stacks = vec![quantized(&serial, 4 * STATE, STATE)];
            if mixed {
                stacks.push(floats(&serial, 2 * STATE, STATE));
            }
            let projection = AudioProjection {
                norm: norm(),
                stacks,
            };
            for format in [Format::F32, Format::Bf16] {
                for heads in [1, 2, 4] {
                    let cache = || serial.key_values_with_format(heads, STATE, count, format);
                    let mut expected = Vec::new();
                    for stack in &projection.stacks {
                        let width = stack.weight.rows();
                        let mut out = vec![0.0; count * width];
                        serial.linear(stack, input, &mut out, Epilogue::Store);
                        for offset in (0..width).step_by(2 * STATE) {
                            let mut layer = cache();
                            layer.store(0, Rows::dense(&out, width).columns(offset, 2 * STATE));
                            expected.push(layer);
                        }
                    }
                    let mut got: Vec<_> = expected.iter().map(|_| cache()).collect();
                    let mut inputs = AudioInputs::default();
                    for compute in [&serial, &parallel] {
                        inputs.audio(compute, &projection, &rows, &mut got);
                        for (actual, reference) in got.iter().zip(&expected) {
                            assert_eq!(actual.len(), count);
                            let read = |source: &KeyValues| -> Vec<_> {
                                match source.lines() {
                                    key_values::Lines::Floats(lines) => lines
                                        .iter()
                                        .flat_map(|line| line.0.map(f32::to_bits))
                                        .collect(),
                                    key_values::Lines::Halves(lines) => {
                                        lines.iter().flat_map(|line| line.0).collect()
                                    }
                                }
                            };
                            assert_eq!(read(actual), read(reference));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn causal_tiles_follow_each_query_across_partition_boundaries() {
    const WIDTH: usize = 40;
    let values = noise(2 * WIDTH * 349, 80);
    let data = noise(116 * WIDTH, 81);
    let queries = Rows::dense(&data, WIDTH);
    for isa in vectors() {
        let serial = compute(isa, 1);
        let mut cache = serial.key_values(2, WIDTH, 349);
        cache.store(0, Rows::dense(&values, 2 * WIDTH));
        let mut expected = vec![0.; data.len()];
        for (i, row) in expected.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
            let run = Run {
                source: &cache,
                queries: 1,
                seen: Seen::First(234 + i),
            };
            serial.attention(queries.slice(i, 1), &[run], row);
        }
        for threads in [1, 3, 6] {
            let team = compute(isa, threads);
            let mut got = vec![0.; data.len()];
            let run = Run {
                source: &cache,
                queries: 116,
                seen: Seen::Causal { before: 233 },
            };
            team.pool()
                .region(|| team.attention(queries, &[run], &mut got));
            assert_eq!(bits(&expected), bits(&got));
        }
    }
}

#[test]
fn vector_levels_can_share_weights_and_caches() {
    let scalar = compute(Isa::Scalar, 1);
    for source in vectors() {
        let pack = compute(source, 1);
        let mut cache = pack.key_values(1, 2, 1);
        cache.store(0, Rows::dense(&[1., 2., 3., 4.], 4));
        let beams = pack.beam_cache(2, 1, 1, 2, 4);
        assert!(!scalar.accepts(&cache));
        assert!(!beams.fits(&scalar, 1, 1, 2, 4));
        for target in vectors() {
            let run = compute(target, 1);
            assert!(beams.fits(&run, 1, 1, 2, 4));
            let mut out = [0.; 2];
            let view = Run {
                source: &cache,
                queries: 1,
                seen: Seen::First(1),
            };
            run.attention(Rows::dense(&[1., 1.], 2), &[view], &mut out);
            assert_eq!(bits(&out), bits(&[3., 4.]));
            let input = noise(32, 5);
            for make in LAYERS {
                let mut expected = [0.; 2];
                let project = |owner: &Compute, out: &mut [f32]| {
                    run.linear(
                        &make(owner, 2, 32),
                        Rows::dense(&input, 32),
                        out,
                        Epilogue::Store,
                    );
                };
                project(&run, &mut expected);
                project(&pack, &mut out);
                assert_eq!(bits(&out), bits(&expected));
            }
        }
    }
}
