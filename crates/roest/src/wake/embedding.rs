//! The embedding network has no padding in time. Each convolution needs
//! either one or three rows. Each pool consumes one or two. Together they
//! advance by one hop for each result.

use super::error::{Context, Result, bail, ensure};
use crate::onnx::{Graph, Node, Value};
use crate::wake::{BINS, DIM, Embedding, FRAMES, accumulate, file};

// Input normalization and initial padding from openWakeWord. See THIRD-PARTY-NOTICES.md.
const MEL_SCALE_DIVISOR: f32 = 10.0;
const MEL_OFFSET: f32 = 2.0;
const INITIAL_MEL_FRAMES_TO_SKIP: usize = 4;
const RECEPTIVE_FIELD: usize = 76;
const FIRST_ROWS: usize = INITIAL_MEL_FRAMES_TO_SKIP + RECEPTIVE_FIELD;
const _: () = assert!(INITIAL_MEL_FRAMES_TO_SKIP < FRAMES && FIRST_ROWS.is_multiple_of(FRAMES));

#[derive(Clone)]
pub(super) struct Encoder {
    layers: Vec<Layer>,
    first_hop: bool,
}

#[derive(Clone)]
enum Layer {
    Conv(Convolution),
    Pool(Pool),
}

impl Encoder {
    pub const HOPS_TO_FIRST_EMBEDDING: usize = FIRST_ROWS / FRAMES;

    pub fn read(file: &[u8]) -> Result<Self> {
        // The fingerprint pins the operations and attributes, including
        // MaxPool strides. This extracts layers from that one export.
        let graph = file::fixed(file, 0xb1ba_7006_e304_1444, "embedding")?;
        let mut layers = Vec::new();
        let mut bins = BINS;
        let mut channels = 1;
        for node in &graph.nodes {
            match node.op {
                "Conv" => {
                    let conv = Convolution::read(&graph, node, bins)?;
                    channels = conv.bias.len();
                    layers.push(Layer::Conv(conv));
                }
                "MaxPool" => {
                    bins /= 2;
                    let pair = matches!(node.attribute("strides"), Some(Value::Ints(v)) if v.first() == Some(&2));
                    layers.push(Layer::Pool(Pool {
                        channels,
                        pair,
                        pending: false,
                        output: vec![0.0; bins * channels],
                    }));
                }
                // In this export reshapes preserve memory order. Activation is folded into Conv.
                _ => {}
            }
        }
        // Walk back from one output row. Each paired pool needs two rows per
        // output and each convolution needs its extra history only once.
        let mut rows = 1;
        let mut stride = 1;
        for layer in layers.iter().rev() {
            match layer {
                Layer::Conv(conv) => rows += conv.height - 1,
                Layer::Pool(pool) if pool.pair => {
                    rows *= 2;
                    stride *= 2;
                }
                Layer::Pool(_) => {}
            }
        }
        ensure!(
            rows == RECEPTIVE_FIELD && stride == FRAMES,
            "unexpected embedding time grid"
        );
        Ok(Self {
            layers,
            first_hop: true,
        })
    }

    /// Forget all rows and partial pools after a gap in the audio.
    pub fn reset(&mut self) {
        self.first_hop = true;
        for layer in &mut self.layers {
            match layer {
                Layer::Conv(conv) => conv.history.clear(),
                Layer::Pool(pool) => pool.pending = false,
            }
        }
    }

    /// Feed eight consecutive mel frames from one call to Mel::compute.
    /// After warm-up the stride produces one result per hop.
    pub fn push_hop(&mut self, frames: &[[f32; BINS]; FRAMES]) -> Result<Option<Embedding>> {
        let skip = if self.first_hop {
            INITIAL_MEL_FRAMES_TO_SKIP
        } else {
            0
        };
        self.first_hop = false;
        let mut result = None;
        for frame in &frames[skip..] {
            result = self.push(&frame.map(|x| x / MEL_SCALE_DIVISOR + MEL_OFFSET))?;
        }
        Ok(result)
    }

    fn push(&mut self, frame: &[f32; BINS]) -> Result<Option<Embedding>> {
        let mut row = &frame[..];
        for layer in &mut self.layers {
            let next = match layer {
                Layer::Conv(conv) => conv.push(row),
                Layer::Pool(pool) => pool.push(row),
            };
            let Some(output) = next else { return Ok(None) };
            row = output;
        }
        let mut embedding = [0.0; DIM];
        embedding.copy_from_slice(row);
        ensure!(
            embedding.iter().all(|x| x.is_finite()),
            "non-finite embedding"
        );
        Ok(Some(embedding))
    }
}

/// A row holds all mel positions at one time, channels innermost.
/// Zero padding on the mel axis makes each horizontal kernel contiguous.
#[derive(Clone)]
struct Convolution {
    bias: Vec<f32>,
    weights: Vec<f32>,
    activate: bool,
    height: usize,
    width: usize,
    channels: usize,
    history: Vec<f32>,
    output: Vec<f32>,
}

impl Convolution {
    fn read(graph: &Graph<'_>, node: &Node<'_>, bins: usize) -> Result<Self> {
        let name = node.inputs[1];
        let tensor = graph.tensor(name).context("missing convolution weights")?;
        let &[outputs, channels, height, width] = tensor.shape.as_slice() else {
            bail!("invalid convolution {}", crate::diagnostic::name(name));
        };
        let raw = file::weights(graph, name, &tensor.shape)?;
        // ONNX (out, in, time, mel) -> (time, mel, in, out).
        let mut weights = vec![0.0; raw.len()];
        for (index, row) in weights.chunks_exact_mut(outputs).enumerate() {
            let offset = (index % channels) * height * width + index / channels;
            for (out, w) in row.iter_mut().enumerate() {
                *w = raw[out * channels * height * width + offset];
            }
        }
        let bias = node.inputs.get(2);
        Ok(Self {
            weights,
            activate: bias.is_some(),
            bias: match bias {
                Some(name) => file::weights(graph, name, &[outputs])?,
                None => vec![0.0; outputs],
            },
            height,
            width,
            channels,
            history: Vec::with_capacity(height * (bins + width - 1) * channels),
            output: vec![0.0; bins * outputs],
        })
    }

    fn push(&mut self, input: &[f32]) -> Option<&[f32]> {
        let pad = self.width / 2 * self.channels;
        let stride = input.len() + 2 * pad;
        let start = self.history.len();
        self.history.resize(start + stride, 0.0);
        self.history[start + pad..][..input.len()].copy_from_slice(input);
        if self.history.len() < stride * self.height {
            return None;
        }
        let kernel = self.width * self.channels;
        let row_weights = kernel * self.bias.len();
        for (bin, output) in self.output.chunks_exact_mut(self.bias.len()).enumerate() {
            output.copy_from_slice(&self.bias);
            for (row, weights) in self
                .history
                .chunks_exact(stride)
                .zip(self.weights.chunks_exact(row_weights))
            {
                let x = &row[bin * self.channels..][..kernel];
                accumulate(output, x, weights);
            }
        }
        self.history.drain(..stride);
        if self.activate {
            for x in &mut self.output {
                if *x < 0.0 {
                    *x = (*x * 0.2).max(-0.4);
                }
            }
        }
        Some(&self.output)
    }
}

/// Halve the mel axis. Three of the five pools also halve time.
#[derive(Clone)]
struct Pool {
    channels: usize,
    pair: bool,
    pending: bool,
    output: Vec<f32>,
}

impl Pool {
    fn push(&mut self, input: &[f32]) -> Option<&[f32]> {
        let pairs = input.chunks_exact(2 * self.channels);
        for (pair, bin) in pairs.zip(self.output.chunks_exact_mut(self.channels)) {
            let (left, right) = pair.split_at(self.channels);
            for ((&a, &b), y) in left.iter().zip(right).zip(bin) {
                let value = a.max(b);
                *y = if self.pending { y.max(value) } else { value };
            }
        }
        self.pending = self.pair && !self.pending;
        (!self.pending).then_some(&self.output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_mel_axis_is_padded() {
        let mut conv = Convolution {
            bias: vec![0.0],
            weights: vec![1.0; 9],
            activate: false,
            height: 3,
            width: 3,
            channels: 1,
            history: Vec::new(),
            output: vec![0.0; 3],
        };
        assert!(conv.push(&[1.0, 2.0, 3.0]).is_none());
        assert!(conv.push(&[4.0, 5.0, 6.0]).is_none());
        assert_eq!(conv.push(&[7.0, 8.0, 9.0]), Some(&[27.0, 45.0, 33.0][..]));
        assert_eq!(conv.push(&[0.0; 3]), Some(&[24.0, 39.0, 28.0][..]));
    }

    #[test]
    fn pool_pairs_do_not_overlap() {
        let mut pool = Pool {
            channels: 2,
            pair: true,
            pending: false,
            output: vec![0.0; 2],
        };
        assert!(pool.push(&[4.0, 1.0, 2.0, 3.0]).is_none());
        assert_eq!(pool.push(&[3.0, 2.0, 1.0, 5.0]), Some(&[4.0, 5.0][..]));
        assert!(pool.push(&[-3.0, -2.0, -1.0, -5.0]).is_none());
        assert_eq!(
            pool.push(&[-4.0, -1.0, -2.0, -3.0]),
            Some(&[-1.0, -1.0][..])
        );
    }
}
