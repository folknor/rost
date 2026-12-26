use super::*;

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
fn avx_rounds_the_product_before_adding_even_on_a_cpu_with_fma() {
    // (1 + e) * (1 - e) rounds to 1. Only a fused multiply-add keeps
    // the -e^2 when accumulating that product into -1.
    let e = 1.0_f32 / 8192.0;
    let input = [1.0, 1.0 + e];
    for isa in vector_levels() {
        let expected = match isa {
            VectorIsa::Avx(_) => 0.0,
            VectorIsa::Avx2(_) => -e * e,
        };
        let compute = compute(Isa::Vector(isa), 1);
        let layer = Linear {
            weight: compute
                .matrix_f32(1, 2, &[-1.0, 1.0 - e])
                .expect("right size"),
            bias: None,
        };
        let mut out = [0.0];
        compute.linear(&layer, Rows::dense(&input, 2), &mut out, Epilogue::Store);
        assert_eq!(out[0].to_bits(), expected.to_bits(), "{isa:?}");
    }
}

#[test]
fn float_products_with_every_epilogue() {
    for isa in Isa::all() {
        let (rows, cols) = (37, 19);
        let weights = noise(rows * cols, 1);
        let bias = noise(rows, 2);
        let data = noise(60, 3);
        // Overlapping windows, as in a convolution.
        let input = Rows::strided(
            &data,
            RowLayout {
                count: 5,
                width: cols,
                stride: 8,
            },
        );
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
            }
        }
    }
}

#[test]
fn products_of_any_shape_match_the_scalar_kernels() {
    // More columns than the kernels take at a time, and rows that do not fill a panel.
    for (rows, cols) in [(1, 32), (8, 64), (35, 1120), (2 * Q5_0_BLOCK + 1, 96)] {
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
                scales: scales.map(q5_0::F16),
                ..Packed::default()
            };
            micro::unpack(isa, &[packed], std::slice::from_mut(&mut group));
            assert_eq!(
                group.scales.map(f32::to_bits),
                scales.map(f16_to_f32).map(f32::to_bits)
            );
        }
    }
}

#[test]
fn each_file_bit_reaches_only_its_weight_in_both_products() {
    // Independent file fixture. One row per bit, one input per column.
    // An activation of 127 gives an exact scale of one.
    let mut bytes = [[0_u8; 22]; 160];
    for (bit, row) in bytes.iter_mut().enumerate() {
        row[1] = 0x3c;
        row[2 + bit / 8] = 1 << (bit % 8);
    }
    let mut inputs = [[0.; 32]; 32];
    let mut expected = [[-16.0_f32 * 127.0; 160]; 32];
    for (col, input) in inputs.iter_mut().enumerate() {
        input[col] = 127.;
        expected[col][col] = 0.;
        let nibble = 32 + (col % 16) * 8 + (col / 16) * 4;
        for (i, delta) in [1., 2., 4., 8.].into_iter().enumerate() {
            expected[col][nibble + i] += delta * 127.;
        }
    }
    let input = Rows::dense(inputs.as_flattened(), 32);
    for isa in Isa::all() {
        let team = compute(isa, 1);
        let layer = Linear {
            weight: team
                .matrix_q5_0(160, 32, bytes.as_flattened())
                .expect("fixture"),
            bias: None,
        };
        let mut out = vec![0.; 32 * 160];
        team.window_linear(&layer, input, &mut out, Epilogue::Store);
        assert_eq!(bits(&out), bits(expected.as_flattened()));
        for (i, row) in out.as_chunks_mut::<160>().0.iter_mut().enumerate() {
            row.fill(f32::NAN);
            team.product(&layer, input.slice(i, 1), row, Epilogue::Store);
            assert_eq!(bits(row), bits(&expected[i]));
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
fn nonfinite_activations_survive_quantization() {
    for isa in Isa::all() {
        let compute = compute(isa, 1);
        let layer = quantized(&compute, 5, Q5_0_BLOCK);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut rows = [[1.0; Q5_0_BLOCK]; Q5_0_BLOCK + 1];
            for (i, row) in rows.iter_mut().enumerate().take(Q5_0_BLOCK) {
                row[i] = bad;
            }
            rows[Q5_0_BLOCK].fill(bad);
            let input = Rows::dense(rows.as_flattened(), Q5_0_BLOCK);
            let mut out = vec![0.0; input.count() * 5];
            compute.linear(&layer, input, &mut out, Epilogue::Store);
            assert!(out.iter().all(|x| x.is_nan()), "{isa:?} {bad}");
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
        let mut out = [crate::kernels::gemm::InputBlock::default(); 6];
        micro::quantize(isa, &row, &mut out);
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

#[test]
fn partial_encoder_strips_match_the_decoder_across_group_pairs() {
    // Cross a K cut and finish with an unpaired position. The last strip
    // has one to four groups and its last group can be partially filled.
    let cols = (Schedule::SMALL.encoder_blocks + 1) * Q5_0_BLOCK;
    let data = noise(3 * cols, 31);
    let input = Rows::dense(&data, cols);
    for isa in vectors() {
        let team = finely_cut(isa, 2);
        for tail in 1..=Q5_0_BLOCK {
            let rows = Q5_0_BLOCK + tail;
            let layer = quantized(&team, rows, cols);
            let mut expected = vec![0.0; 3 * rows];
            let mut got = expected.clone();
            team.linear(&layer, input, &mut expected, Epilogue::Store);
            team.window_linear(&layer, input, &mut got, Epilogue::Store);
            assert_eq!(bits(&got), bits(&expected), "{isa:?}, tail {tail}");
        }
    }
}

/// Contrast the two executors directly, including the tails of position,
/// weight and K tiles and the overlapping stride of the second convolution.
#[test]
fn window_products_match_row_blocks_bit_for_bit() {
    let plan = Schedule::DEFAULT;
    let count = 2 * plan.encoder_rows.max(plan.linear_rows) + 1;
    let blocks = plan.encoder_blocks.max(plan.decoder_blocks);
    let cols = (blocks.max(plan.float_depth / Q5_0_BLOCK) + 1) * Q5_0_BLOCK;
    let width = 2 * Q5_0_BLOCK + 5;
    let data = noise(count * cols, 32);
    let input = Rows::dense(&data, cols);
    for isa in Isa::all() {
        let serial = compute(isa, 1);
        let parallel = compute(isa, 5);
        for make in LAYERS {
            let layer = make(&serial, width, cols);
            for op in [Epilogue::Store, Epilogue::Gelu, Epilogue::Add] {
                let mut expected = vec![0.25; count * width];
                serial.linear(&layer, input, &mut expected, op);
                for compute in [&serial, &parallel] {
                    let mut got = vec![0.25; expected.len()];
                    compute.window_linear(&layer, input, &mut got, op);
                    assert_eq!(bits(&got), bits(&expected));
                }
            }
        }
        let layer = floats(&serial, width, 3 * 97);
        let input = Rows::strided(
            &data,
            RowLayout {
                count,
                width: 3 * 97,
                stride: 2 * 97,
            },
        );
        let mut expected = vec![0.0; count * width];
        let mut got = expected.clone();
        serial.linear(&layer, input, &mut expected, Epilogue::Gelu);
        parallel.window_linear(&layer, input, &mut got, Epilogue::Gelu);
        assert_eq!(bits(&got), bits(&expected));
    }
}
