//! The embedding network's convolutions, one row in and at most one out.
//!
//! This is most of what røst computes while it waits. The compiler is to turn the inner loop of
//! [`tile`] into vector instructions that keep every sum in a register. Nothing fails when it stops
//! doing so, but `brokkr bench wake` takes several times as long.
//!
//! Products are not fused with the additions, so an embedding has the same bits whatever vector
//! instructions the build may use. That is also why the kernel is not compiled again for newer CPUs
//! and chosen when the program runs: a build for any x86-64 would save about a thousandth of a core,
//! for the first unsafe code in this crate. The rows of a hop are taken one by one, which keeps
//! warm-up and pools simple. Several at once would walk the weights of the last layers fewer times
//! and save even less.

use std::sync::Arc;

use super::error::{Result, ensure};

/// Outputs computed side by side. Every layer of the network has a multiple of these.
const PANEL: usize = 24;
/// Mel positions computed side by side, from the same load of the weights.
///
/// With 24 outputs that is six sums of eight lanes with AVX and twelve of four with SSE2. There are
/// sixteen registers, and a product takes one of its own, since it is not fused with the addition.
/// Four positions do not fit and took 40% longer. Four by sixteen outputs are a few percent faster
/// with AVX and slower with SSE2, and leave a remainder of eight.
const PAIR: usize = 2;

type Line = [f32; PANEL];

/// A row holds all mel positions at one time, channels innermost.
/// Zero padding on the mel axis makes each horizontal kernel contiguous.
/// Clones share the weights.
#[derive(Clone)]
pub(super) struct Convolution {
    weights: Arc<Weights>,
    /// As many padded rows as the kernel is high, in turn. The padding is never written.
    history: Vec<f32>,
    /// The row to write next. Once none is missing, it is the oldest.
    next: usize,
    /// Rows to come before the first output. What the history holds until then may be from before a
    /// reset, and is not read.
    missing: usize,
    output: Vec<f32>,
}

struct Weights {
    bias: Vec<Line>,
    /// For each panel of outputs a line per input: oldest row first, then from the lowest mel
    /// position, then by channel. The sums depend on this order, to the last bit.
    taps: Vec<Line>,
    activate: bool,
    height: usize,
    width: usize,
    channels: usize,
}

impl Convolution {
    /// From weights as in ONNX, by output, channel, time and mel, over rows of `positions`. The last
    /// convolution has no bias and no activation.
    pub fn new(
        raw: &[f32],
        shape: [usize; 4],
        bias: Option<&[f32]>,
        positions: usize,
    ) -> Result<Self> {
        let [outputs, channels, height, width] = shape;
        ensure!(
            raw.len() == shape.iter().product::<usize>()
                && !raw.is_empty()
                && bias.is_none_or(|bias| bias.len() == outputs)
                && outputs.is_multiple_of(PANEL)
                && !width.is_multiple_of(2),
            "unexpected convolution shape"
        );
        let panels = outputs / PANEL;
        let mut taps = Vec::with_capacity(raw.len() / PANEL);
        for panel in 0..panels {
            for time in 0..height {
                for mel in 0..width {
                    for channel in 0..channels {
                        taps.push(std::array::from_fn(|i| {
                            let output = panel * PANEL + i;
                            raw[((output * channels + channel) * height + time) * width + mel]
                        }));
                    }
                }
            }
        }
        Ok(Self {
            weights: Arc::new(Weights {
                bias: match bias {
                    Some(bias) => bias.as_chunks().0.to_vec(),
                    None => vec![[0.0; PANEL]; panels],
                },
                taps,
                activate: bias.is_some(),
                height,
                width,
                channels,
            }),
            history: vec![0.0; height * (positions + width - 1) * channels],
            next: 0,
            missing: height,
            output: vec![0.0; positions * outputs],
        })
    }

    pub fn outputs(&self) -> usize {
        self.weights.bias.len() * PANEL
    }

    pub fn height(&self) -> usize {
        self.weights.height
    }

    /// Forget all rows.
    pub fn reset(&mut self) {
        self.missing = self.weights.height;
    }

    pub fn push(&mut self, input: &[f32]) -> Option<&[f32]> {
        let outputs = self.outputs();
        let weights = &*self.weights;
        let channels = weights.channels;
        let pad = weights.width / 2 * channels;
        let stride = self.history.len() / weights.height;
        debug_assert_eq!(input.len() + 2 * pad, stride);
        self.history[self.next * stride + pad..][..input.len()].copy_from_slice(input);
        self.next = (self.next + 1) % weights.height;
        self.missing = self.missing.saturating_sub(1);
        if self.missing > 0 {
            return None;
        }
        let (newer, older) = self.history.split_at(self.next * stride);
        let rows = older.chunks_exact(stride).chain(newer.chunks_exact(stride));
        let panels = weights.taps.chunks_exact(weights.inputs());
        for (panel, (taps, bias)) in panels.zip(&weights.bias).enumerate() {
            for (pair, output) in self.output.chunks_mut(PAIR * outputs).enumerate() {
                let rows = rows.clone().map(|row| &row[pair * PAIR * channels..]);
                let kernel = weights.kernel();
                let positions = output
                    .chunks_exact_mut(outputs)
                    .map(|position| &mut position[panel * PANEL..][..PANEL]);
                if positions.len() == PAIR {
                    weights.store(positions, tile::<PAIR>(rows, channels, taps, bias, kernel));
                } else {
                    weights.store(positions, tile::<1>(rows, channels, taps, bias, kernel));
                }
            }
        }
        Some(&self.output)
    }

    /// Spoil every row that was heard, as an overflow in the layers before does.
    #[cfg(test)]
    pub fn spoil(&mut self) {
        assert_eq!(self.weights.width, 1, "there is padding");
        self.history.fill(f32::NAN);
    }
}

impl Weights {
    /// The inputs that one output takes from one row, which are adjacent.
    fn kernel(&self) -> usize {
        self.width * self.channels
    }

    fn inputs(&self) -> usize {
        self.height * self.kernel()
    }

    #[inline(always)]
    fn store<'a, const P: usize>(
        &self,
        output: impl Iterator<Item = &'a mut [f32]>,
        sums: [Line; P],
    ) {
        for (output, sums) in output.zip(&sums) {
            // Before a pool, only the maxima would need this. It is next to no work, and a layer
            // does not know what comes after it.
            for (y, &sum) in output.iter_mut().zip(sums) {
                *y = if self.activate && sum < 0.0 {
                    (sum * 0.2).max(-0.4)
                } else {
                    sum
                };
            }
        }
    }
}

/// One panel of outputs at `P` adjacent positions, the first at the start of each row. The rows come
/// oldest first, `kernel` inputs from each for one position.
#[inline(always)]
fn tile<'a, const P: usize>(
    rows: impl Iterator<Item = &'a [f32]>,
    channels: usize,
    taps: &[Line],
    bias: &Line,
    kernel: usize,
) -> [Line; P] {
    let mut sums = [*bias; P];
    for (row, taps) in rows.zip(taps.chunks_exact(kernel)) {
        let inputs: [&[f32]; P] =
            std::array::from_fn(|position| &row[position * channels..][..taps.len()]);
        for (i, tap) in taps.iter().enumerate() {
            for (sums, input) in sums.iter_mut().zip(inputs) {
                let x = input[i];
                for (sum, &weight) in sums.iter_mut().zip(tap) {
                    *sum += weight * x;
                }
            }
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, on weights as in ONNX and the latest rows, oldest first.
    fn reference(
        raw: &[f32],
        [outputs, channels, height, width]: [usize; 4],
        bias: Option<&[f32]>,
        rows: &[Vec<f32>],
    ) -> Vec<u32> {
        let positions = rows[0].len() / channels;
        let mut result = Vec::new();
        for position in 0..positions {
            for output in 0..outputs {
                let mut sum = bias.map_or(0.0, |bias| bias[output]);
                for (time, row) in rows.iter().enumerate() {
                    for mel in 0..width {
                        for channel in 0..channels {
                            let at = (position + mel).checked_sub(width / 2);
                            let x = at
                                .filter(|&at| at < positions)
                                .map_or(0.0, |at| row[at * channels + channel]);
                            let index = [output, channel, time, mel]
                                .iter()
                                .zip([outputs, channels, height, width])
                                .fold(0, |index, (i, size)| index * size + i);
                            sum += raw[index] * x;
                        }
                    }
                }
                if bias.is_some() && sum < 0.0 {
                    sum = (sum * 0.2).max(-0.4);
                }
                result.push(sum.to_bits());
            }
        }
        result
    }

    #[test]
    fn every_shape_gives_the_bits_of_the_definition() {
        let mut seed = 1u32;
        let mut noise = |count: usize| -> Vec<f32> {
            std::iter::repeat_with(|| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 16) as f32 / 65536.0 - 0.5
            })
            .take(count)
            .collect()
        };
        for (height, width) in [(1, 1), (1, 3), (3, 1), (3, 3)] {
            for (outputs, channels) in [(24, 1), (48, 24), (72, 5), (96, 2)] {
                for (positions, linear) in [(1, true), (2, false), (3, true), (4, false)] {
                    let shape = [outputs, channels, height, width];
                    let raw = noise(shape.iter().product());
                    let bias = noise(outputs);
                    let bias = (!linear).then_some(&bias[..]);
                    let mut conv = Convolution::new(&raw, shape, bias, positions).expect("shape");
                    let mut negative = false;
                    // Resets with the ring empty, partly filled and at each place in its turn.
                    for count in [1, 2, 9, 4, 5] {
                        conv.reset();
                        let rows: Vec<_> =
                            (0..count).map(|_| noise(positions * channels)).collect();
                        for (i, row) in rows.iter().enumerate() {
                            let bits = |out: &[f32]| out.iter().map(|x| x.to_bits()).collect();
                            let found: Option<Vec<u32>> = conv.push(row).map(bits);
                            let expected = (i + 1)
                                .checked_sub(height)
                                .map(|first| reference(&raw, shape, bias, &rows[first..=i]));
                            assert_eq!(found, expected, "{shape:?} {positions} {i}");
                            negative |= conv.output.iter().any(|&x| x < -0.4);
                        }
                    }
                    // Only the activation has a floor.
                    assert!(linear || !negative);
                    if linear && channels == 24 {
                        assert!(negative);
                    }
                }
            }
        }
    }

    #[test]
    fn only_the_mel_axis_is_padded() {
        let raw = [1.0; 9 * PANEL];
        let mut conv = Convolution::new(&raw, [PANEL, 1, 3, 3], None, 3).expect("shape");
        assert!(conv.push(&[1.0, 2.0, 3.0]).is_none());
        assert!(conv.push(&[4.0, 5.0, 6.0]).is_none());
        let rows = [27.0, 45.0, 33.0].map(|x| [x; PANEL]);
        assert_eq!(conv.push(&[7.0, 8.0, 9.0]), Some(rows.as_flattened()));
        let rows = [24.0, 39.0, 28.0].map(|x| [x; PANEL]);
        assert_eq!(conv.push(&[0.0; 3]), Some(rows.as_flattened()));
    }

    #[test]
    fn other_shapes_are_refused() {
        let raw = [0.0; 4 * PANEL];
        for shape in [
            [2 * PANEL, 1, 1, 1],
            [4, PANEL, 1, 1],
            [PANEL, 1, 2, 2],
            [0, 1, 1, 1],
        ] {
            assert!(Convolution::new(&raw, shape, None, 1).is_err(), "{shape:?}");
        }
        assert!(Convolution::new(&raw, [PANEL, 4, 1, 1], Some(&[0.0]), 1).is_err());
        assert!(Convolution::new(&raw, [PANEL, 4, 1, 1], None, 1).is_ok());
    }
}
