//! For tests: a tiny model with random weights, and Whisper's forward pass over it written as
//! plainly as possible, in `f64`, without caches or batches. It unpacks its
//! own weights and builds its own input rows, so that a fault in the engine's cannot hide in both.

use crate::cancel::Cancel;
use crate::error::{Error, Result};
use crate::kernels::{Compute, Isa, LayerNorm, Linear, Q5_0_BLOCK, Q5_0_BLOCK_BYTES};
use crate::model::{
    AudioProjection, CrossAttention, DecoderLayer, DecoderWeights, EncoderLayer, EncoderWeights,
    FeedForward, SelfAttention,
};

/// Calls `task` with a [`Cancel`] that stops at the first question, then one that stops at the
/// second, and so on until it gets through. Returns how often it was stopped. None of the questions
/// may come from inside a pool.
pub(crate) fn stop_everywhere(mut task: impl FnMut(Cancel<'_>) -> Result<()>) -> usize {
    use std::cell::Cell;

    // Leave room for multi-window tests, but bound retries if cancellation never clears.
    for stops in 0..4096 {
        let asked = Cell::new(0);
        let stop = || {
            assert!(!crate::pool::held(), "asked while a pool was held");
            asked.replace(asked.get() + 1) == stops
        };
        match task(Cancel::when(&stop)) {
            Ok(()) => return stops,
            Err(Error::Cancelled) => (),
            Err(error) => panic!("unexpected error at check {stops}: {error}"),
        }
    }
    panic!("still cancelling after 4096 attempts");
}

pub const BINS: usize = 32;
pub const STATE: usize = 64;
/// Different ones, so that neither can stand in for the other.
pub const AUDIO_HEADS: usize = 2;
pub const TEXT_HEADS: usize = 4;
pub const LAYERS: usize = 2;
pub const AUDIO_CONTEXT: usize = 12;
pub const TEXT_CONTEXT: usize = 10;
pub const VOCAB: usize = 40;

type Table = Vec<Vec<f64>>;

#[derive(Clone, Copy, Debug)]
pub enum TestWeights {
    F32,
    Q5_0,
}

impl TestWeights {
    /// Each error is bounded by tolerance times (1 + the absolute reference value).
    /// Both use the same weights, but q5_0 products round the activations to 8 bits. That error
    /// follows the largest activation of a block, not the value it ends up in, so small values get
    /// most of it for their size. This model rounded that way in `f64` is off by up to 0.106.
    pub const WITH_TOLERANCE: [(Self, f64); 2] = [(Self::F32, 1e-5), (Self::Q5_0, 0.15)];
}

pub fn compute(threads: usize) -> Compute {
    crate::kernels::tests::compute(Isa::detect(), threads)
}

pub(crate) use crate::stimulus::noise;

pub fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn zeros_match_exactly() {
    assert_close(&[0.0], &[vec![0.0]], 0.0);
}

#[test]
#[should_panic(expected = "off by")]
fn a_large_neighbour_cannot_hide_a_wrong_zero() {
    assert_close(&[1e8, 1.0], &[vec![1e8, 0.0]], 1e-5);
}

pub fn assert_close(got: &[f32], expected: &[Vec<f64>], tolerance: f64) {
    let expected = expected.concat();
    assert_eq!(got.len(), expected.len());
    for (i, (&got, expected)) in got.iter().zip(&expected).enumerate() {
        let error = (f64::from(got) - expected).abs();
        assert!(
            expected.is_finite() && error <= tolerance * (1.0 + expected.abs()),
            "{i}: {got} is not {expected}, off by {error}"
        );
    }
}

struct Random(crate::stimulus::Random);

impl Random {
    fn new(seed: u32) -> Self {
        Self(crate::stimulus::random(seed))
    }

    fn bytes(&mut self) -> [u8; 2] {
        let [_, _, low, high] = self.0.next().expect("infinite stream").to_le_bytes();
        [low, high]
    }

    fn number(&mut self) -> f32 {
        // Map a signed word to [-1, 1) in exact steps of 1/32768.
        f32::from(i16::from_le_bytes(self.bytes())) / 32768.0
    }

    fn numbers(&mut self, count: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..count).map(|_| self.number() * scale + offset).collect()
    }
}

/// One matrix as a file has it, and its bias.
struct Plain {
    cols: usize,
    blocks: Vec<u8>,
    weights: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl Plain {
    fn new(random: &mut Random, rows: usize, cols: usize, with_bias: bool) -> Self {
        let mut blocks = vec![0; rows * cols / Q5_0_BLOCK * Q5_0_BLOCK_BYTES];
        for block in blocks.as_chunks_mut::<Q5_0_BLOCK_BYTES>().0 {
            block.as_chunks_mut().0.fill_with(|| random.bytes());
            // 1/64 as IEEE binary16, which makes the largest weight 1/4.
            block[..2].copy_from_slice(&0x2400u16.to_le_bytes());
        }
        // These synthetic blocks all have scale 1/64. Read each bit directly
        // so the reference can catch a mistake in the engine's unpacker.
        let mut weights = Vec::with_capacity(rows * cols);
        for block in blocks.as_chunks::<Q5_0_BLOCK_BYTES>().0 {
            for i in 0..32 {
                let high = (block[2 + i / 8] >> (i % 8)) & 1;
                let low = (block[6 + i % 16] >> (4 * (i / 16))) & 15;
                weights.push((f32::from(high * 16 + low) - 16.0) / 64.0);
            }
        }
        Self {
            cols,
            blocks,
            weights,
            bias: with_bias.then(|| random.numbers(rows, 0.3, 0.0)),
        }
    }

    /// Stacks matrices the way the model wants them.
    fn pack(compute: &Compute, format: TestWeights, parts: &[&Self]) -> Linear {
        let cols = parts[0].cols;
        let blocks: Vec<u8> = parts.iter().flat_map(|p| p.blocks.clone()).collect();
        let weights: Vec<f32> = parts.iter().flat_map(|p| p.weights.clone()).collect();
        let rows = weights.len() / cols;
        let weight = match format {
            TestWeights::F32 => compute.matrix_f32(rows, cols, &weights),
            TestWeights::Q5_0 => compute.matrix_q5_0(rows, cols, &blocks),
        };
        let bias = parts.iter().any(|p| p.bias.is_some()).then(|| {
            parts
                .iter()
                .flat_map(|p| {
                    p.bias
                        .clone()
                        .unwrap_or_else(|| vec![0.0; p.weights.len() / cols])
                })
                .collect()
        });
        Linear {
            weight: weight.expect("right size"),
            bias,
        }
    }

    fn times(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.cols);
        let rows = self.weights.chunks_exact(self.cols).enumerate();
        rows.map(|(i, row)| {
            let sum: f64 = row.iter().zip(x).map(|(&w, x)| f64::from(w) * x).sum();
            sum + self.bias.as_ref().map_or(0.0, |bias| f64::from(bias[i]))
        })
        .collect()
    }

    fn each(&self, x: &Table) -> Table {
        x.iter().map(|row| self.times(row)).collect()
    }
}

struct Attention {
    norm: LayerNorm,
    query: Plain,
    key: Plain,
    value: Plain,
    out: Plain,
}

impl Attention {
    fn new(random: &mut Random) -> Self {
        let mut matrix = |with_bias| Plain::new(random, STATE, STATE, with_bias);
        let [query, value, out] = [(); 3].map(|()| matrix(true));
        let key = matrix(false);
        Self {
            norm: layer_norm(random),
            query,
            key,
            value,
            out,
        }
    }

    fn packed(&self, compute: &Compute, format: TestWeights) -> SelfAttention {
        SelfAttention {
            query_key_value: Plain::pack(compute, format, &[&self.query, &self.key, &self.value]),
            out: Plain::pack(compute, format, &[&self.out]),
        }
    }

    fn packed_cross(&self, compute: &Compute, format: TestWeights) -> CrossAttention {
        CrossAttention {
            query: Plain::pack(compute, format, &[&self.query]),
            out: Plain::pack(compute, format, &[&self.out]),
        }
    }

    /// Adds attention from `x` to `source`, or to itself.
    fn run(&self, heads: usize, x: &mut Table, source: Option<&Table>, causal: bool) {
        let normed = normalize(&self.norm, x);
        let source = source.unwrap_or(&normed);
        let (keys, values) = (self.key.each(source), self.value.each(source));
        let width = STATE / heads;
        let scale = f64::from(u32::try_from(width).expect("small")).sqrt();
        for (i, x) in x.iter_mut().enumerate() {
            let query = self.query.times(&normed[i]);
            let mut joined = vec![0.0; STATE];
            for head in 0..heads {
                let part = head * width..(head + 1) * width;
                let seen = if causal { i + 1 } else { keys.len() };
                let score = |key: &Vec<f64>| {
                    let dot: f64 = part.clone().map(|c| query[c] * key[c]).sum();
                    (dot / scale).exp()
                };
                let scores: Vec<f64> = keys[..seen].iter().map(score).collect();
                let total: f64 = scores.iter().sum();
                for c in part.clone() {
                    let sum: f64 = scores.iter().zip(&values).map(|(s, v)| s * v[c]).sum();
                    joined[c] = sum / total;
                }
            }
            add(x, &self.out.times(&joined));
        }
    }
}

struct Hidden {
    norm: LayerNorm,
    expand: Plain,
    contract: Plain,
}

impl Hidden {
    fn new(random: &mut Random) -> Self {
        Self {
            norm: layer_norm(random),
            // Independent oracle for the hidden width of the 64-wide test model.
            expand: Plain::new(random, 256, STATE, true),
            contract: Plain::new(random, STATE, 256, true),
        }
    }

    fn packed(&self, compute: &Compute, format: TestWeights) -> FeedForward {
        FeedForward {
            expand: Plain::pack(compute, format, &[&self.expand]),
            contract: Plain::pack(compute, format, &[&self.contract]),
        }
    }

    fn run(&self, x: &mut Table) {
        let normed = normalize(&self.norm, x);
        for (x, normed) in x.iter_mut().zip(&normed) {
            let hidden: Vec<f64> = self.expand.times(normed).into_iter().map(gelu).collect();
            add(x, &self.contract.times(&hidden));
        }
    }
}

/// The model in both forms.
pub struct Tiny {
    pub encoder: EncoderWeights,
    pub decoder: DecoderWeights,
    conv1: Plain,
    conv2: Plain,
    audio_layers: Vec<(Attention, Hidden)>,
    embedding: Plain,
    text_layers: Vec<(Attention, Attention, Hidden)>,
}

impl Tiny {
    pub fn new(compute: &Compute, format: TestWeights) -> Self {
        let random = &mut Random::new(5);
        let conv1 = Plain::new(random, STATE, 3 * BINS, true);
        let conv2 = Plain::new(random, STATE, 3 * STATE, true);
        let audio_layers: Vec<_> = (0..LAYERS)
            .map(|_| (Attention::new(random), Hidden::new(random)))
            .collect();
        let embedding = Plain::new(random, VOCAB, STATE, false);
        let text_layers: Vec<_> = (0..LAYERS)
            .map(|_| {
                let attention = (Attention::new(random), Attention::new(random));
                (attention.0, attention.1, Hidden::new(random))
            })
            .collect();
        let layout = crate::model::Layout::synthetic(crate::model::Dims {
            vocab: VOCAB,
            state: STATE,
            audio_context: AUDIO_CONTEXT,
            audio_layers: LAYERS,
            audio_heads: AUDIO_HEADS,
            text_context: TEXT_CONTEXT,
            text_layers: LAYERS,
            text_heads: TEXT_HEADS,
            mel_bins: BINS,
        });
        let encoder = EncoderWeights {
            layout,
            conv1: Plain::pack(compute, TestWeights::F32, &[&conv1]),
            conv2: Plain::pack(compute, TestWeights::F32, &[&conv2]),
            positions: random.numbers(AUDIO_CONTEXT * STATE, 0.5, 0.0),
            layers: audio_layers
                .iter()
                .map(|(attention, hidden)| EncoderLayer {
                    attention_norm: attention.norm.clone(),
                    attention: attention.packed(compute, format),
                    feed_forward_norm: hidden.norm.clone(),
                    feed_forward: hidden.packed(compute, format),
                })
                .collect(),
        };
        let parts: Vec<_> = text_layers
            .iter()
            .flat_map(|(_, cross, _)| [&cross.key, &cross.value])
            .collect();
        let decoder = DecoderWeights {
            audio: AudioProjection {
                norm: layer_norm(random),
                stacks: vec![crate::model::AudioStack {
                    layers: LAYERS,
                    projection: Plain::pack(compute, format, &parts),
                }],
            },
            layout,
            embedding: Plain::pack(compute, format, &[&embedding]),
            positions: random.numbers(TEXT_CONTEXT * STATE, 0.5, 0.0),
            layers: text_layers
                .iter()
                .map(|(attention, cross, hidden)| DecoderLayer {
                    self_attention_norm: attention.norm.clone(),
                    self_attention: attention.packed(compute, format),
                    cross_attention_norm: cross.norm.clone(),
                    cross_attention: cross.packed_cross(compute, format),
                    feed_forward_norm: hidden.norm.clone(),
                    feed_forward: hidden.packed(compute, format),
                })
                .collect(),
            norm: layer_norm(random),
        };
        Self {
            encoder,
            decoder,
            conv1,
            conv2,
            audio_layers,
            embedding,
            text_layers,
        }
    }

    /// What the encoder should give for a window of `positions` from frame `first`, over the sound
    /// of the encoder's tests: 15 frames of noise, then silence.
    pub fn encode(&self, first: usize, positions: usize) -> Table {
        let sound = noise(15 * BINS, 77);
        let frames: Table = (first..first + 2 * positions)
            .map(|frame| {
                if frame < 15 {
                    sound[frame * BINS..(frame + 1) * BINS]
                        .iter()
                        .copied()
                        .map(f64::from)
                        .collect()
                } else {
                    vec![-1.25_f64; BINS]
                }
            })
            .collect();
        let mut x = convolve(&self.conv1, &frames, 1);
        x = convolve(&self.conv2, &x, 2);
        assert_eq!(x.len(), positions);
        for (i, x) in x.iter_mut().enumerate() {
            add(x, &position(&self.encoder.positions, i));
        }
        for (attention, hidden) in &self.audio_layers {
            attention.run(AUDIO_HEADS, &mut x, None, false);
            hidden.run(&mut x);
        }
        x
    }

    /// What the decoder should give after each token of `text`.
    pub fn logits(&self, audio: &Table, text: &[u32]) -> Table {
        let mut x: Table = text
            .iter()
            .enumerate()
            .map(|(i, &token)| {
                let row = &self.embedding.weights[token as usize * STATE..][..STATE];
                let mut x: Vec<f64> = row.iter().copied().map(f64::from).collect();
                add(&mut x, &position(&self.decoder.positions, i));
                x
            })
            .collect();
        let audio = normalize(&self.decoder.audio.norm, audio);
        for (attention, cross, hidden) in &self.text_layers {
            attention.run(TEXT_HEADS, &mut x, None, true);
            cross.run(TEXT_HEADS, &mut x, Some(&audio), false);
            hidden.run(&mut x);
        }
        self.embedding.each(&normalize(&self.decoder.norm, &x))
    }
}

fn layer_norm(random: &mut Random) -> LayerNorm {
    LayerNorm {
        gain: random.numbers(STATE, 0.3, 1.0),
        bias: random.numbers(STATE, 0.3, 0.0),
    }
}

fn position(table: &[f32], i: usize) -> Vec<f64> {
    let row = &table[i * STATE..][..STATE];
    row.iter().copied().map(f64::from).collect()
}

fn add(x: &mut [f64], y: &[f64]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += y;
    }
}

fn normalize(norm: &LayerNorm, x: &Table) -> Table {
    let count = f64::from(u32::try_from(STATE).expect("small"));
    x.iter()
        .map(|row| {
            let mean = row.iter().sum::<f64>() / count;
            let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / count;
            let deviation = (variance + 1e-5).sqrt();
            row.iter()
                .zip(norm.gain.iter().zip(&norm.bias))
                .map(|(x, (&gain, &bias))| {
                    (x - mean) / deviation * f64::from(gain) + f64::from(bias)
                })
                .collect()
        })
        .collect()
}

/// Kernel 3, padding 1, then GELU.
fn convolve(weights: &Plain, x: &Table, stride: usize) -> Table {
    let zeros = [vec![0.0; x[0].len()]];
    let padded = [&zeros, x.as_slice(), &zeros].concat();
    padded
        .windows(3)
        .step_by(stride)
        .map(|window| {
            let out = weights.times(&window.concat());
            out.into_iter().map(gelu).collect()
        })
        .collect()
}

fn gelu(x: f64) -> f64 {
    let z = x / std::f64::consts::SQRT_2;
    // Past this the error function is 1 to more digits than `f32` has.
    if z.abs() > 4.5 {
        return x.max(0.0);
    }
    // Its Taylor series.
    let (mut sum, mut power, mut n) = (0.0, z, 0.0);
    while power.abs() > 1e-18 {
        sum += power / (2.0 * n + 1.0);
        n += 1.0;
        power *= -z * z / n;
    }
    x * (1.0 + sum * std::f64::consts::FRAC_2_SQRT_PI) / 2.0
}
