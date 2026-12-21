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
