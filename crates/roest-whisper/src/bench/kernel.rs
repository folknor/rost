//! Fixed inputs, seeds and timing boundaries for comparisons across commits.

use std::hint::black_box;
use std::time::{Duration, Instant};

use crate::kernels::{
    BlockShape, CacheShape, Compute, Epilogue, Kv, LayerNorm, Linear, Matrix, MatrixError,
    Q5_0_BLOCK, Q5_0_BLOCK_BYTES, Qkv, Rows, Run, TextCache,
};
use crate::layers::{EncoderScratch, WindowContext};
use crate::model::{FeedForward, hidden_width};
use crate::stimulus::{noise, random};
use crate::{CacheFormat, Cancel};

/// The stopwatch for the single-stage benchmarks. No scheduling or
/// arithmetic decision depends on anything it reports.
pub(crate) fn timed<R>(run: impl FnOnce() -> R) -> (R, Duration) {
    let start = Instant::now();
    let result = run();
    (result, start.elapsed())
}

pub(crate) fn clock() -> Instant {
    Instant::now()
}

type Result<T> = std::result::Result<T, MatrixError>;

// The case names freeze these shapes for comparisons across commits, even
// when the models used by other benchmarks change.
struct Dims {
    layers: u32,
    heads: usize,
    state: usize,
}

#[cfg(not(test))]
mod workload {
    use super::Dims;

    pub(super) const SMALL: Dims = Dims {
        layers: 12,
        heads: 12,
        state: 768,
    };
    pub(super) const MEDIUM: Dims = Dims {
        layers: 24,
        heads: 16,
        state: 1024,
    };
    pub(super) const VOCAB: usize = 51_865;
    /// Encoder positions of a full window.
    pub(super) const AUDIO: usize = 1500;
    pub(super) const BEAMS: usize = 5;
    /// Tokens that the short decoder case has behind it.
    pub(super) const TEXT: usize = 32;
    /// Tokens that the long decoder case has behind it: a long text after a prompt.
    pub(super) const LONG_TEXT: usize = 400;
    /// Tokens of a prompt, decoded in one call.
    pub(super) const PROMPT: usize = 224;
}

// Exercise the same dispatch on a small model in unoptimized unit tests.
#[cfg(test)]
mod workload {
    use super::Dims;

    pub(super) const SMALL: Dims = Dims {
        layers: 2,
        heads: 1,
        state: 64,
    };
    pub(super) const MEDIUM: Dims = Dims {
        layers: 3,
        heads: 2,
        state: 128,
    };
    pub(super) const VOCAB: usize = 129;
    pub(super) const AUDIO: usize = 65;
    pub(super) const BEAMS: usize = 5;
    pub(super) const TEXT: usize = 32;
    pub(super) const LONG_TEXT: usize = 257;
    pub(super) const PROMPT: usize = 33;
}

use workload::{AUDIO, BEAMS, LONG_TEXT, MEDIUM, PROMPT, SMALL, TEXT, VOCAB};

const STATE: usize = SMALL.state;
const HIDDEN: usize = hidden_width(STATE);
const HEADS: usize = SMALL.heads;

#[derive(Clone, Copy, Debug)]
pub enum Kernel {
    /// One decoder feed-forward expansion, including bias but before GELU.
    LayerSmallOne,
    LayerSmallFive,
    LayerMediumOne,
    LayerMediumFive,
    /// The same vocabulary size as LogitsOneQ5_0, with medium's state width.
    LogitsMediumOne,
    LogitsMediumFive,
    /// The first product of a feed-forward block over a full window, through the decoder's driver.
    /// The encoder has a driver of its own, so this says nothing about its speed
    ExpandQ5_0,
    ExpandF32,
    /// Full encoder window, including the input copy, norm and both q5_0 products
    FeedForwardEncoderQ5_0,
    /// The same block with both products in f32
    FeedForwardEncoderF32,
    /// Scores for every token, for all beams
    LogitsQ5_0,
    LogitsF32,
    /// The same for one text, as in a greedy search. Reading the weights takes most of the time
    LogitsOneQ5_0,
    /// Historical full-window case using decoder attention
    AttentionEncoder,
    /// Encoder self-attention over a full window, with f32 output
    AttentionEncoderV2,
    /// One step of every beam, each looking at its own short text
    AttentionText,
    /// The same with a long text behind every beam
    AttentionTextLong,
    /// A prompt read in one call: every token sees those before it
    AttentionPrefill,
    /// One step of every beam, all looking at a full window of audio
    AttentionAudio,
    AttentionAudioSmallBeam1F32,
    AttentionAudioSmallBeam1Bf16,
    AttentionAudioSmallBeam5F32,
    AttentionAudioSmallBeam5Bf16,
    AttentionAudioMediumBeam1F32,
    AttentionAudioMediumBeam1Bf16,
    AttentionAudioMediumBeam5F32,
    AttentionAudioMediumBeam5Bf16,
    LayerNorm,
    /// This and the two below work on one thread and do not use the others. Those that overwrite
    /// their input get it copied back each time, which is part of the time
    Gelu,
    Softmax,
    LogSumExp,
}

impl Kernel {
    /// The threads that the operation has to itself: all of them, or one for an operation on a
    /// single slice, which does not use the pool. How many of them find work is up to the engine.
    ///
    /// The number of repeats follows from it, so it is part of the work that a case's name
    /// stands for. A case that gets another team needs a new name.
    pub fn team(self, compute: &super::Compute) -> usize {
        match self {
            Self::Gelu | Self::Softmax | Self::LogSumExp => 1,
            _ => compute.threads(),
        }
    }
}

pub struct Timed {
    pub time: Duration,
    pub out: Vec<f32>,
}

/// Prepare fixed inputs and time only the requested repetitions.
pub(super) fn measure(kernel: Kernel, count: u32, compute: &Compute) -> Result<Timed> {
    let audio_layers =
        |dims, beams, format| attention_audio_layers(compute, count, dims, beams, format);
    let layer = |state, rows| token_product(compute, count, state, hidden_width(state), rows);
    Ok(match kernel {
        Kernel::LayerSmallOne => layer(SMALL.state, 1)?,
        Kernel::LayerSmallFive => layer(SMALL.state, BEAMS)?,
        Kernel::LayerMediumOne => layer(MEDIUM.state, 1)?,
        Kernel::LayerMediumFive => layer(MEDIUM.state, BEAMS)?,
        Kernel::LogitsMediumOne => token_product(compute, count, MEDIUM.state, VOCAB, 1)?,
        Kernel::LogitsMediumFive => token_product(compute, count, MEDIUM.state, VOCAB, BEAMS)?,
        Kernel::ExpandQ5_0 => {
            let weight = token_q5(compute, HIDDEN, STATE, 1)?;
            linear(compute, count, weight, AUDIO, Epilogue::Gelu)
        }
        Kernel::ExpandF32 => {
            let weight = floats(compute, HIDDEN, STATE, 1)?;
            linear(compute, count, weight, AUDIO, Epilogue::Gelu)
        }
        Kernel::FeedForwardEncoderQ5_0 => feed_forward_encoder(compute, count, AUDIO, STATE, q5_0)?,
        Kernel::FeedForwardEncoderF32 => {
            feed_forward_encoder(compute, count, AUDIO, STATE, floats)?
        }
        Kernel::LogitsQ5_0 => {
            let weight = token_q5(compute, VOCAB, STATE, 1)?;
            linear(compute, count, weight, BEAMS, Epilogue::Store)
        }
        Kernel::LogitsOneQ5_0 => {
            let weight = token_q5(compute, VOCAB, STATE, 1)?;
            linear(compute, count, weight, 1, Epilogue::Store)
        }
        Kernel::LogitsF32 => {
            let weight = floats(compute, VOCAB, STATE, 1)?;
            linear(compute, count, weight, BEAMS, Epilogue::Store)
        }
        Kernel::AttentionEncoder => attention_audio(compute, count, AUDIO),
        Kernel::AttentionEncoderV2 => attention_encoder(compute, count, AUDIO),
        Kernel::AttentionText => attention_text(compute, count, TEXT),
        Kernel::AttentionTextLong => attention_text(compute, count, LONG_TEXT),
        Kernel::AttentionPrefill => {
            let source = cache(compute, PROMPT, 3);
            let run = source.causal(0, PROMPT);
            attention(compute, count, &[run])
        }
        Kernel::AttentionAudio => attention_audio(compute, count, BEAMS),
        Kernel::AttentionAudioSmallBeam1F32 => audio_layers(SMALL, 1, CacheFormat::F32),
        Kernel::AttentionAudioSmallBeam1Bf16 => audio_layers(SMALL, 1, CacheFormat::Bf16),
        Kernel::AttentionAudioSmallBeam5F32 => audio_layers(SMALL, 5, CacheFormat::F32),
        Kernel::AttentionAudioSmallBeam5Bf16 => audio_layers(SMALL, 5, CacheFormat::Bf16),
        Kernel::AttentionAudioMediumBeam1F32 => audio_layers(MEDIUM, 1, CacheFormat::F32),
        Kernel::AttentionAudioMediumBeam1Bf16 => audio_layers(MEDIUM, 1, CacheFormat::Bf16),
        Kernel::AttentionAudioMediumBeam5F32 => audio_layers(MEDIUM, 5, CacheFormat::F32),
        Kernel::AttentionAudioMediumBeam5Bf16 => audio_layers(MEDIUM, 5, CacheFormat::Bf16),
        Kernel::LayerNorm => {
            let norm = LayerNorm {
                gain: noise(STATE, 1),
                bias: noise(STATE, 2),
            };
            let input = noise(AUDIO * STATE, 3);
            repeat(count, input.len(), |out| {
                compute.layer_norm(&norm, BlockShape::new(AUDIO, STATE), black_box(&input), out);
            })
        }
        Kernel::Gelu => {
            let input = noise(HIDDEN, 1);
            repeat(count, input.len(), |out| {
                out.copy_from_slice(black_box(&input));
                compute.isa().gelu(out);
            })
        }
        Kernel::Softmax => {
            let input = scores();
            repeat(count, input.len(), |out| {
                out.copy_from_slice(black_box(&input));
                compute.isa().softmax(out);
            })
        }
        Kernel::LogSumExp => {
            let input = scores();
            repeat(count, 1, |out| {
                out[0] = compute.isa().log_sum_exp(black_box(&input));
            })
        }
    })
}

/// Times `count` calls of `kernel`, which writes `len` values.
fn repeat(count: u32, len: usize, mut kernel: impl FnMut(&mut [f32])) -> Timed {
    let mut out = vec![0.0; len];
    let start = Instant::now();
    for _ in 0..count {
        kernel(black_box(&mut out));
    }
    Timed {
        time: start.elapsed(),
        out: black_box(out),
    }
}

/// The product of `weight` with `rows` rows.
fn linear(compute: &Compute, count: u32, weight: Matrix, rows: usize, epilogue: Epilogue) -> Timed {
    let layer = Linear {
        bias: Some(noise(weight.rows(), 2)),
        weight,
    };
    let input = noise(rows * layer.weight.cols(), 3);
    let input = Rows::dense(&input, layer.weight.cols());
    repeat(count, rows * layer.weight.rows(), |out| {
        compute.linear(&layer, black_box(input), out, epilogue);
    })
}

fn feed_forward_encoder(
    compute: &Compute,
    count: u32,
    positions: usize,
    state: usize,
    weight: fn(&Compute, usize, usize, u32) -> Result<Matrix>,
) -> Result<Timed> {
    let norm = LayerNorm {
        gain: noise(state, 1),
        bias: noise(state, 2),
    };
    let shape = BlockShape::new(positions, state);
    let hidden = shape.hidden;
    let layer = FeedForward {
        expand: Linear {
            weight: weight(compute, hidden, state, 3)?,
            bias: Some(noise(hidden, 4)),
        },
        // The contract weights decide whether GELU can write quantized blocks directly.
        contract: Linear {
            weight: weight(compute, state, hidden, 5)?,
            bias: Some(noise(state, 6)),
        },
    };
    let input = noise(positions * state, 7);
    let window = WindowContext {
        compute,
        shape,
        cancel: Cancel::never(),
    };
    let mut scratch = EncoderScratch::default();
    let mut run = |rows: &mut [f32]| {
        scratch
            .feed_forward(window, &norm, &layer, rows)
            .expect("nobody cancels");
    };
    // The first call sizes both scratch buffers. Keep that outside the clock.
    run(&mut input.clone());
    Ok(repeat(count, input.len(), |out| {
        out.copy_from_slice(black_box(&input));
        run(out);
    }))
}

fn attention(compute: &Compute, count: u32, runs: &[Run<'_>]) -> Timed {
    let rows: usize = runs.iter().map(Run::queries).sum();
    let queries = noise(rows * STATE, 2);
    let queries = Rows::dense(&queries, STATE);
    repeat(count, rows * STATE, |out| {
        compute.attention(black_box(queries), runs, out);
    })
}

/// One step of every beam, each with `text` tokens of its own behind it.
fn attention_text(compute: &Compute, count: u32, text: usize) -> Timed {
    let sources: Vec<TextCache> = (3..).take(BEAMS).map(|s| cache(compute, text, s)).collect();
    let runs: Vec<Run<'_>> = sources
        .iter()
        .map(|source| source.causal(text - 1, 1))
        .collect();
    attention(compute, count, &runs)
}

/// Queries, keys and values are in place before the timing starts, as the projection leaves them.
fn attention_encoder(compute: &Compute, count: u32, positions: usize) -> Timed {
    let mut window = compute.window_heads(CacheShape {
        heads: HEADS,
        state: STATE,
        capacity: positions,
    });
    let rows = noise(positions * Qkv::width(STATE), 2);
    window.store(Rows::dense(&rows, Qkv::width(STATE)));
    repeat(count, positions * STATE, |out| {
        compute.window_attention(black_box(&window), out);
    })
}

/// All queries see the same full window, with one layer of f32 keys and values.
fn attention_audio(compute: &Compute, count: u32, queries: usize) -> Timed {
    let mut source = compute.audio_cache(
        CacheShape {
            heads: HEADS,
            state: STATE,
            capacity: AUDIO,
        },
        CacheFormat::F32,
    );
    let rows = noise(AUDIO * Kv(STATE).width(), 3);
    source.store(0, Rows::dense(&rows, Kv(STATE).width()));
    attention(compute, count, &[source.all(queries)])
}

/// A full decoder step's worth of cross-attention, with independently populated layer caches.
fn attention_audio_layers(
    compute: &Compute,
    count: u32,
    Dims {
        layers,
        heads,
        state,
    }: Dims,
    beams: usize,
    format: CacheFormat,
) -> Timed {
    let caches: Vec<_> = (3..layers + 3)
        .map(|seed| {
            let mut cache = compute.audio_cache(
                CacheShape {
                    heads,
                    state,
                    capacity: AUDIO,
                },
                format,
            );
            let rows = noise(AUDIO * Kv(state).width(), seed);
            cache.store(0, Rows::dense(&rows, Kv(state).width()));
            cache
        })
        .collect();
    let queries = noise(caches.len() * beams * state, 2);
    repeat(count, queries.len(), |out| {
        for ((source, queries), out) in caches
            .iter()
            .zip(queries.chunks_exact(beams * state))
            .zip(out.chunks_exact_mut(beams * state))
        {
            let run = source.all(beams);
            compute.attention(Rows::dense(black_box(queries), state), &[run], out);
        }
    })
}

/// Keys and values for `positions` positions.
fn cache(compute: &Compute, positions: usize, seed: u32) -> TextCache {
    let mut cache = compute.text_cache(CacheShape {
        heads: HEADS,
        state: STATE,
        capacity: positions,
    });
    let rows = noise(positions * Kv(STATE).width(), seed);
    cache.store(0, Rows::dense(&rows, Kv(STATE).width()));
    cache
}

/// One score per token, from -16 to 16.
fn scores() -> Vec<f32> {
    noise(VOCAB, 1).iter().map(|x| 16.0 * x).collect()
}

/// Random weights from -1 to 1.
fn floats(compute: &Compute, rows: usize, cols: usize, seed: u32) -> Result<Matrix> {
    compute.matrix_f32(rows, cols, &noise(rows * cols, seed))
}

fn token_product(
    compute: &Compute,
    count: u32,
    state: usize,
    outputs: usize,
    rows: usize,
) -> Result<Timed> {
    let weight = token_q5(compute, outputs, state, 1)?;
    Ok(linear(compute, count, weight, rows, Epilogue::Store))
}

fn token_q5(compute: &Compute, rows: usize, cols: usize, seed: u32) -> Result<Matrix> {
    compute.token_matrix(rows, cols, &q5_bytes(rows, cols, seed)?)
}

fn q5_0(compute: &Compute, rows: usize, cols: usize, seed: u32) -> Result<Matrix> {
    compute.audio_matrix(rows, cols, &q5_bytes(rows, cols, seed)?)
}

fn q5_bytes(rows: usize, cols: usize, seed: u32) -> Result<Vec<u8>> {
    if !cols.is_multiple_of(Q5_0_BLOCK) {
        return Err(MatrixError::PartialBlock { cols });
    }
    let size = rows * (cols / Q5_0_BLOCK) * Q5_0_BLOCK_BYTES;
    let mut bytes: Vec<u8> = random(seed).flat_map(u32::to_le_bytes).take(size).collect();
    for block in bytes.as_chunks_mut::<Q5_0_BLOCK_BYTES>().0 {
        // The scale, 1/16 in IEEE binary16.
        block[..2].copy_from_slice(&0x2c00u16.to_le_bytes());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{Isa, tests::compute};
    use crate::reference::bits;

    #[test]
    fn all_cases_keep_the_same_bits_on_more_threads() {
        let cases = [
            Kernel::LayerSmallOne,
            Kernel::LayerSmallFive,
            Kernel::LayerMediumOne,
            Kernel::LayerMediumFive,
            Kernel::LogitsMediumOne,
            Kernel::LogitsMediumFive,
            Kernel::ExpandQ5_0,
            Kernel::ExpandF32,
            Kernel::FeedForwardEncoderQ5_0,
            Kernel::FeedForwardEncoderF32,
            Kernel::LogitsQ5_0,
            Kernel::LogitsOneQ5_0,
            Kernel::LogitsF32,
            Kernel::AttentionEncoder,
            Kernel::AttentionEncoderV2,
            Kernel::AttentionText,
            Kernel::AttentionTextLong,
            Kernel::AttentionPrefill,
            Kernel::AttentionAudio,
            Kernel::AttentionAudioSmallBeam1F32,
            Kernel::AttentionAudioSmallBeam1Bf16,
            Kernel::AttentionAudioSmallBeam5F32,
            Kernel::AttentionAudioSmallBeam5Bf16,
            Kernel::AttentionAudioMediumBeam1F32,
            Kernel::AttentionAudioMediumBeam1Bf16,
            Kernel::AttentionAudioMediumBeam5F32,
            Kernel::AttentionAudioMediumBeam5Bf16,
            Kernel::LayerNorm,
            Kernel::Gelu,
            Kernel::Softmax,
            Kernel::LogSumExp,
        ];
        for isa in Isa::all() {
            let [one, three] = [1, 3].map(|n| compute(isa, n));
            for case in cases {
                let run = |team: &Compute| measure(case, 2, team).expect("valid shapes").out;
                let expected = run(&one);
                assert!(expected.iter().all(|x| x.is_finite()), "{case:?} {isa:?}");
                assert!(expected.iter().any(|&x| x != 0.0), "{case:?} {isa:?}");
                assert_eq!(bits(&expected), bits(&run(&three)), "{case:?} {isa:?}");
            }
        }
    }

    #[test]
    fn four_output_panels_match_avx() {
        use crate::bench::DecoderPanel;
        let Ok(isa) = Isa::new(crate::KernelLevel::Avx) else {
            return;
        };
        let (rows, cols) = (43, 32 * 9);
        let mut bytes = q5_bytes(rows, cols, 91).expect("whole blocks");
        for (i, b) in bytes.as_chunks_mut::<22>().0.iter_mut().enumerate() {
            if i % 7 == 0 {
                b[..2].copy_from_slice(&1u16.to_le_bytes());
            }
            if i % 3 == 0 {
                b[2..].fill(if i % 2 == 0 { 0 } else { 255 });
            }
        }
        let mut data = noise(cols * 37, 12);
        data[..32].fill(1.0);
        data[32..64].fill(-1.0);
        let base = compute(isa, 1);
        let layer = |c: &Compute| Linear {
            weight: c.token_matrix(rows, cols, &bytes).expect("whole blocks"),
            bias: Some(noise(rows, 4)),
        };
        let reference = layer(&base);
        for variant in [DecoderPanel::Four, DecoderPanel::Bytes] {
            let mut team = compute(isa, 3);
            team.experiment.decoder = variant;
            let other = layer(&team);
            for i in 0..rows {
                let mut a = vec![0.; cols];
                let mut b = a.clone();
                reference.weight.read_row(i, &mut a);
                other.weight.read_row(i, &mut b);
                assert_eq!(bits(&a), bits(&b));
            }
            for n in [1, 2, 3, 4, 5, 37] {
                let input = Rows::dense(&data[..cols * n], cols);
                let mut a = vec![0.; rows * n];
                let mut b = a.clone();
                base.linear(&reference, input, &mut a, Epilogue::Store);
                team.linear(&other, input, &mut b, Epilogue::Store);
                assert_eq!(bits(&a), bits(&b));
                team.window_linear(&other, input, &mut b, Epilogue::Store);
                assert_eq!(bits(&a), bits(&b));
            }
        }
    }

    #[test]
    fn scratch_matches_permanent_across_depth_and_row_tails() {
        use crate::bench::EncoderPanel;
        let Ok(isa) = Isa::new(crate::KernelLevel::Avx) else {
            return;
        };
        let (rows, cols) = (53, 32 * 11);
        let bytes = q5_bytes(rows, cols, 17).expect("whole blocks");
        let data = noise(cols * 103, 93);
        let run = |tile, threads| {
            let mut team = compute(isa, threads);
            team.experiment.encoder = tile;
            let layer = Linear {
                weight: team.audio_matrix(rows, cols, &bytes).expect("panel"),
                bias: Some(noise(rows, 19)),
            };
            let mut out = vec![0.; 103 * rows];
            team.window_linear(&layer, Rows::dense(&data, cols), &mut out, Epilogue::Gelu);
            bits(&out)
        };
        let expected = run(EncoderPanel::Permanent, 1);
        for tile in [
            EncoderPanel::Permanent,
            EncoderPanel::Scratch16,
            EncoderPanel::Scratch8,
            EncoderPanel::Scratch4x16,
            EncoderPanel::Scratch8x8,
        ] {
            for threads in [1, 3, 6] {
                assert_eq!(run(tile, threads), expected);
            }
        }
    }

    #[test]
    fn adjacent_matches_split_on_partial_panels() {
        let Ok(isa) = Isa::new(crate::KernelLevel::Avx) else {
            return;
        };
        for state in [45, 96] {
            let rows = noise(71 * 2 * state, 1);
            let queries = noise(37 * state, 2);
            for count in [1, 5, 37] {
                let run = |adjacent| {
                    let mut team = compute(isa, 3);
                    team.experiment.adjacent = adjacent;
                    let mut cache = team.audio_cache(
                        CacheShape {
                            heads: 3,
                            state,
                            capacity: 79,
                        },
                        CacheFormat::Bf16,
                    );
                    cache.store(0, Rows::dense(&rows, 2 * state));
                    let mut out = vec![0.; count * state];
                    team.attention(
                        Rows::dense(&queries[..state * count], state),
                        &[cache.all(count)],
                        &mut out,
                    );
                    (cache.bits(), bits(&out))
                };
                assert_eq!(run(true), run(false));
            }
        }
    }
}
