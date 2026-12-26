use super::*;

#[test]
fn layer_norm_centres_and_scales() {
    for isa in Isa::all() {
        let norm = LayerNorm {
            gain: vec![1.0, 1.0, 2.0, 2.0],
            bias: vec![0.0, 0.0, 0.0, 1.0],
        };
        let mut out = [0.0; 8];
        let input = [1.0, 3.0, 1.0, 3.0, 7.0, 7.0, 7.0, 7.0];
        compute(isa, 2).layer_norm(&norm, BlockShape::new(2, 4), &input, &mut out);
        let expected = [-1.0, 1.0, -2.0, 3.0, 0.0, 0.0, 0.0, 1.0];
        assert_close(&out, &expected, 1e-4);
    }
}

#[test]
fn layer_norm_retains_one_ulp_around_a_large_offset() {
    for isa in Isa::all() {
        let compute = compute(isa, 1);
        for width in [384, 512, 768, 1024, 1280, 769] {
            let norm = LayerNorm {
                gain: vec![1.0; width],
                bias: vec![0.0; width],
            };
            let mut out = vec![0.0; width];
            for base in [100.1_f32, 1000.1] {
                let mut input = vec![base; width];
                compute.layer_norm(&norm, BlockShape::new(1, width), &input, &mut out);
                assert_close(&out, &norm.bias, 0.0);

                // Change the anchor too. The true mean lies between adjacent floats.
                let n = f32::from(u16::try_from(width).expect("small"));
                let delta = base.next_up() - base;
                let mean = delta / n;
                let variance = mean * (delta - mean);
                let divisor = (variance + LayerNorm::EPSILON).sqrt();
                for i in [0, width - 1] {
                    input[i] = base.next_up();
                    compute.layer_norm(&norm, BlockShape::new(1, width), &input, &mut out);
                    let mut expected = vec![-mean / divisor; width];
                    expected[i] = (delta - mean) / divisor;
                    assert_close(&out, &expected, 1e-7);
                    input[i] = base;
                }
            }
        }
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
    }
}

/// Negative infinity would pass for a row without scores, and a broken model for a masked one.
#[test]
fn a_log_sum_with_an_invalid_score_is_not_a_number() {
    for isa in Isa::all() {
        for bad in [f32::NAN, f32::INFINITY] {
            for others in [1.0, f32::NEG_INFINITY, bad] {
                for at in 0..20 {
                    let mut x = [others; 20];
                    x[at] = bad;
                    assert!(isa.log_sum_exp(&x).is_nan(), "{isa:?}, {bad} at {at}");
                }
            }
        }
    }
    // An invalid score must not hide the maximum before it in the same lane.
    let mut x = [f32::NEG_INFINITY; 24];
    (x[0], x[8], x[16]) = (100.0, f32::NAN, 0.0);
    for isa in vector_levels() {
        assert_eq!(micro::highest(isa, &x).to_bits(), 100f32.to_bits());
    }
}

/// How many masked scores follow depends on what else is in the batch.
#[test]
fn masked_scores_at_the_end_do_not_change_a_log_sum() {
    for isa in Isa::all() {
        let mut x: Vec<f32> = noise(1019, 21).iter().map(|x| 9.0 * x).collect();
        let expected = isa.log_mass(&x);
        for len in [1023, 1024, 1025, 2049] {
            x.resize(len, f32::NEG_INFINITY);
            assert_eq!(isa.log_mass(&x).to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn a_log_sum_does_not_depend_on_how_the_row_is_cut() {
    let even = noise(4099, 22);
    // Maxima far apart, with the highest in the middle or in the last part.
    let mut middle = even.clone();
    middle[1024..2048].iter_mut().for_each(|x| *x += 20.0);
    middle[3000..].iter_mut().for_each(|x| *x -= 30.0);
    let mut end = even.clone();
    end[4097] = 12.0;
    // Either zero can come out as the highest of these.
    let mut zeros: Vec<f32> = even.iter().map(|x| x.abs() - 5.0).collect();
    (zeros[1023], zeros[1024]) = (-0.0, 0.0);
    let rows = [&even, &middle, &end, &zeros];
    for (isa, x) in Isa::all().flat_map(|isa| rows.map(|x| (isa, x))) {
        let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let expected = isa.log_mass(x);
        let scalar = Isa::Scalar.log_mass(x);
        assert!((expected.relative_to(max) - scalar.relative_to(max)).abs() < 1e-5);
        // The other zero, or the same number again.
        for max in [max, if max == 0.0 { -max } else { max }] {
            for size in [8, 1024, 1032, 4096, 5000] {
                assert_eq!(
                    isa.log_sum(max, x.chunks(size)).to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
}

#[test]
fn a_part_that_shifts_the_lanes_of_the_next_is_refused() {
    for isa in vector_levels() {
        let sum = |parts: [&[f32]; 2]| std::panic::catch_unwind(|| isa.log_sum(0.0, parts));
        assert!(sum([&[0.0; 8], &[0.0; 9]]).is_ok());
        assert!(sum([&[0.0; 9], &[0.0; 8]]).is_err());
    }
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
                compute(isa, 1).layer_norm(&norm, BlockShape::new(1, len), &x, &mut out);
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
