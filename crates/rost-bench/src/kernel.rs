//! The engine's kernels one at a time, on made-up input with the shapes of nb-whisper-small.
//!
//! A case's name stands for everything below that decides its work: shape, input, seeds and what is
//! timed. Stored runs are compared by name, so a case that changes needs a new one.

use std::hint::black_box;
use std::num::{NonZeroU16, NonZeroU32};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use roest_whisper::kernels::{
    CacheFormat, CacheShape, Compute, Epilogue, Isa, LayerNorm, Level, Linear, Matrix, Q5_0_BLOCK,
    Q5_0_BLOCK_BYTES, Qkv, Rows, Run, TextCache,
};
use serde_json::json;

use crate::digest::digest;
use crate::micros;

// The case names freeze these shapes for comparisons across commits, even
// when the models used by other benchmarks change.
struct Dims {
    layers: u32,
    heads: usize,
    state: usize,
}

const SMALL: Dims = Dims {
    layers: 12,
    heads: 12,
    state: 768,
};
const MEDIUM: Dims = Dims {
    layers: 24,
    heads: 16,
    state: 1024,
};
const STATE: usize = SMALL.state;
const HIDDEN: usize = 4 * STATE;
const HEADS: usize = SMALL.heads;
const VOCAB: usize = 51_865;
/// Encoder positions of a full window.
const AUDIO: usize = 1500;
const BEAMS: usize = 5;
/// Tokens that the short decoder case has behind it.
const TEXT: usize = 32;
/// Tokens that the long decoder case has behind it: a long text after a prompt.
const LONG_TEXT: usize = 400;
/// Tokens of a prompt, decoded in one call.
const PROMPT: usize = 224;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    kernel: Kernel,
    /// The instructions to compute with. This fails on a CPU without them
    #[arg(long)]
    isa: IsaLevel,
    #[arg(long)]
    threads: NonZeroU16,
    /// How many times to run the kernel per thread, or in all for one that uses one thread
    #[arg(long)]
    count: NonZeroU32,
}

#[derive(Clone, Copy, ValueEnum)]
enum Kernel {
    /// The first half of the encoder's feed-forward block
    #[value(name = "expand-q5_0")]
    ExpandQ5_0,
    #[value(name = "expand-f32")]
    ExpandF32,
    /// Scores for every token, for all beams
    #[value(name = "logits-q5_0")]
    LogitsQ5_0,
    #[value(name = "logits-f32")]
    LogitsF32,
    /// The same for one text, as in a greedy search. Reading the weights takes most of the time
    #[value(name = "logits-one-q5_0")]
    LogitsOneQ5_0,
    /// Historical full-window case using decoder attention
    AttentionEncoder,
    /// Encoder self-attention over a full window, with f32 output
    #[value(name = "attention-encoder-v2")]
    AttentionEncoderV2,
    /// One step of every beam, each looking at its own short text
    AttentionText,
    /// The same with a long text behind every beam
    AttentionTextLong,
    /// A prompt read in one call: every token sees those before it
    AttentionPrefill,
    /// One step of every beam, all looking at a full window of audio
    AttentionAudio,
    #[value(name = "attention-audio-small-beam1-f32")]
    AttentionAudioSmallBeam1F32,
    #[value(name = "attention-audio-small-beam1-bf16")]
    AttentionAudioSmallBeam1Bf16,
    #[value(name = "attention-audio-small-beam5-f32")]
    AttentionAudioSmallBeam5F32,
    #[value(name = "attention-audio-small-beam5-bf16")]
    AttentionAudioSmallBeam5Bf16,
    #[value(name = "attention-audio-medium-beam1-f32")]
    AttentionAudioMediumBeam1F32,
    #[value(name = "attention-audio-medium-beam1-bf16")]
    AttentionAudioMediumBeam1Bf16,
    #[value(name = "attention-audio-medium-beam5-f32")]
    AttentionAudioMediumBeam5F32,
    #[value(name = "attention-audio-medium-beam5-bf16")]
    AttentionAudioMediumBeam5Bf16,
    LayerNorm,
    /// This and the two below work on one thread and do not use the others. Those that overwrite
    /// their input get it copied back each time, which is part of the time
    Gelu,
    Softmax,
    LogSumExp,
}

impl Kernel {
    fn single_threaded(self) -> bool {
        matches!(self, Self::Gelu | Self::Softmax | Self::LogSumExp)
    }
}

#[derive(Clone, Copy, ValueEnum)]
// Clap needs a local ValueEnum adapter because the engine has no CLI dependency.
enum IsaLevel {
    Scalar,
    Avx,
    Avx2,
}

struct Timed {
    time: Duration,
    out: Vec<f32>,
}

pub fn run(args: &Args) -> Result<()> {
    let start = Instant::now();
    let isa = Isa::new(match args.isa {
        IsaLevel::Scalar => Level::Scalar,
        IsaLevel::Avx => Level::Avx,
        IsaLevel::Avx2 => Level::Avx2,
    })
    .context("this CPU does not have the instructions asked for")?;
    let compute = Compute::new(isa, args.threads.into())?;
    // A kernel that shares its work runs once more per thread, so that every thread count takes
    // about as long and stays long enough to measure.
    let count = if args.kernel.single_threaded() {
        args.count.get()
    } else {
        args.count
            .get()
            .checked_mul(u32::from(args.threads.get()))
            .context("too many repeats for this many threads")?
    };
    let timed = measure(args.kernel, count, &compute)?;
    let report = json!({
        "report_schema": crate::REPORT_SCHEMA,
        "isa": args.isa.to_possible_value().map(|v| v.get_name().to_owned()),
        "threads": compute.threads(),
        "count": count,
        "setup_us": micros(start.elapsed().saturating_sub(timed.time)),
        "kernel_us": micros(timed.time),
        "output": digest(timed.out.iter().flat_map(|x| x.to_bits().to_le_bytes())),
    });
    println!("{report}");
    Ok(())
}

fn measure(kernel: Kernel, count: u32, compute: &Compute) -> Result<Timed> {
    let isa = compute.isa();
    let audio_layers =
        |dims, beams, format| attention_audio_layers(compute, count, dims, beams, format);
    Ok(match kernel {
        Kernel::ExpandQ5_0 => {
            let weight = q5_0(compute, HIDDEN, STATE)?;
            linear(compute, count, weight, AUDIO, Epilogue::Gelu)
        }
        Kernel::ExpandF32 => {
            let weight = compute.matrix_f32(HIDDEN, STATE, &noise(HIDDEN * STATE, 1))?;
            linear(compute, count, weight, AUDIO, Epilogue::Gelu)
        }
        Kernel::LogitsQ5_0 => {
            let weight = q5_0(compute, VOCAB, STATE)?;
            linear(compute, count, weight, BEAMS, Epilogue::Store)
        }
        Kernel::LogitsOneQ5_0 => {
            let weight = q5_0(compute, VOCAB, STATE)?;
            linear(compute, count, weight, 1, Epilogue::Store)
        }
        Kernel::LogitsF32 => {
            let weight = compute.matrix_f32(VOCAB, STATE, &noise(VOCAB * STATE, 1))?;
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
                compute.layer_norm(&norm, black_box(&input), out);
            })
        }
        Kernel::Gelu => {
            let input = noise(HIDDEN, 1);
            repeat(count, input.len(), |out| {
                out.copy_from_slice(black_box(&input));
                isa.gelu(out);
            })
        }
        Kernel::Softmax => {
            let input = scores();
            repeat(count, input.len(), |out| {
                out.copy_from_slice(black_box(&input));
                isa.softmax(out);
            })
        }
        Kernel::LogSumExp => {
            let input = scores();
            repeat(count, 1, |out| {
                out[0] = isa.log_sum_exp(black_box(&input));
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

/// Keep cache preparation out of the timing. As in the encoder, queries
/// are the first state-wide columns of the projected QKV rows.
fn attention_encoder(compute: &Compute, count: u32, positions: usize) -> Timed {
    let mut source = compute.window_cache(CacheShape {
        heads: HEADS,
        state: STATE,
        capacity: positions,
    });
    let rows = noise(positions * Qkv::width(STATE), 2);
    let qkv = Qkv::new(&rows, STATE);
    source.store(compute.pool(), qkv.keys_values);
    repeat(count, positions * STATE, |out| {
        compute.window_attention(black_box(qkv.queries), &source, out);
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
    let rows = noise(AUDIO * 2 * STATE, 3);
    source.store(0, Rows::dense(&rows, 2 * STATE));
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
            let rows = noise(AUDIO * 2 * state, seed);
            cache.store(0, Rows::dense(&rows, 2 * state));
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
    let rows = noise(positions * 2 * STATE, seed);
    cache.store(0, Rows::dense(&rows, 2 * STATE));
    cache
}

/// One score per token, from -16 to 16.
fn scores() -> Vec<f32> {
    noise(VOCAB, 1).iter().map(|x| 16.0 * x).collect()
}

/// Random weights from -1 to 1.
fn q5_0(compute: &Compute, rows: usize, cols: usize) -> Result<Matrix> {
    ensure!(
        cols.is_multiple_of(Q5_0_BLOCK),
        "q5_0 columns must fill whole blocks"
    );
    let size = rows * (cols / Q5_0_BLOCK) * Q5_0_BLOCK_BYTES;
    let mut bytes: Vec<u8> = random(1).flat_map(u32::to_le_bytes).take(size).collect();
    for block in bytes.as_chunks_mut::<Q5_0_BLOCK_BYTES>().0 {
        // The scale, 1/16 in IEEE binary16.
        block[..2].copy_from_slice(&0x2c00u16.to_le_bytes());
    }
    Ok(compute.matrix_q5_0(rows, cols, &bytes)?)
}

/// Numbers from -1 to 1 that look random and are always the same.
fn noise(count: usize, seed: u32) -> Vec<f32> {
    random(seed)
        .map(|bits| {
            let [_, _, low, high] = bits.to_le_bytes();
            // Map the signed high word to [-1, 1) in exact steps of 1/32768.
            f32::from(i16::from_le_bytes([low, high])) / 32768.0
        })
        .take(count)
        .collect()
}

/// Marsaglia's xorshift.
fn random(seed: u32) -> impl Iterator<Item = u32> {
    let mut state = seed.wrapping_mul(2_654_435_761) | 1;
    std::iter::repeat_with(move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_attention_crosses_a_tile_boundary() {
        let [one, three] = [1, 3].map(|threads| {
            let threads = NonZeroU16::new(threads).expect("not zero");
            let compute = Compute::new(Isa::detect(), threads.into()).expect("threads start");
            attention_encoder(&compute, 1, 65).out
        });
        assert_eq!(one.len(), 65 * STATE);
        assert!(one.iter().any(|&x| x.abs() > 0.0));
        assert!(
            one.iter()
                .zip(three)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn every_kernel_runs_and_gives_the_same_on_more_threads() {
        // The large ones take too long without optimization.
        let kernels = [
            Kernel::AttentionText,
            Kernel::AttentionAudio,
            Kernel::LayerNorm,
            Kernel::Gelu,
            Kernel::Softmax,
            Kernel::LogSumExp,
        ];
        for kernel in kernels {
            let [one, three] = [1, 3].map(|threads| {
                let threads = NonZeroU16::new(threads).expect("not zero");
                let compute = Compute::new(Isa::detect(), threads.into()).expect("threads start");
                let timed = measure(kernel, 2, &compute).expect("it runs");
                timed.out.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            });
            assert!(one == three && one.iter().any(|&bits| bits != 0));
        }
    }
}
