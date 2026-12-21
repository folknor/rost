//! The scalar kernels against known results, and the vector kernels against the scalar ones.

use std::num::NonZeroUsize;

use super::*;

/// Numbers from -1 to 1 that look random and are always the same.
pub(crate) fn noise(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let [_, _, low, high] = state.to_le_bytes();
            // Map the signed high word to [-1, 1) in exact steps of 1/32768.
            f32::from(i16::from_le_bytes([low, high])) / 32768.0
        })
        .collect()
}

pub(crate) fn compute(isa: Isa, threads: usize) -> Compute {
    Compute::new(isa, NonZeroUsize::new(threads).expect("not zero")).expect("threads start")
}

fn assert_close(got: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(got.len(), expected.len());
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!((g - e).abs() <= tolerance, "{i}: {g} is not {e}");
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

pub(crate) fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|x| x.to_bits()).collect()
}

/// A layer whose q5_0 weights use every value, with scales of both signs that differ by block.
pub(crate) fn quantized(compute: &Compute, rows: usize, cols: usize) -> Linear {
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

pub(crate) fn floats(compute: &Compute, rows: usize, cols: usize) -> Linear {
    Linear {
        weight: compute
            .matrix_f32(rows, cols, &noise(rows * cols, 16))
            .expect("right size"),
        bias: Some(noise(rows, 17)),
    }
}

pub(crate) const LAYERS: [fn(&Compute, usize, usize) -> Linear; 2] = [floats, quantized];

#[test]
fn vector_levels_can_share_weights_and_caches() {
    let scalar = compute(Isa::Scalar, 1);
    for source in vectors() {
        let pack = compute(source, 1);
        let mut cache = pack.text_cache(CacheShape {
            heads: 1,
            state: 2,
            capacity: 1,
        });
        cache.store(0, Rows::dense(&[1., 2., 3., 4.], 4));
        let beams = pack.beam_cache(
            2,
            1,
            CacheShape {
                heads: 1,
                state: 2,
                capacity: 4,
            },
        );
        assert!(!cache.shape().accepts(&scalar));
        assert!(!beams.fits(
            &scalar,
            1,
            CacheShape {
                heads: 1,
                state: 2,
                capacity: 4
            }
        ));
        for target in vectors() {
            let run = compute(target, 1);
            assert!(beams.fits(
                &run,
                1,
                CacheShape {
                    heads: 1,
                    state: 2,
                    capacity: 4
                }
            ));
            let mut out = [0.; 2];
            let view = cache.first(1, 1);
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

mod attention;
mod gemm;
mod math;
mod threads;
pub(crate) use threads::independent;
