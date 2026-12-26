//! The 16 kHz network used by the Silero VAD models accepted by the loader.
//!
//! A short-time Fourier transform, four small convolutions, a recurrent cell (LSTM) and a sigmoid:
//! 0.35 million multiply-adds per frame and the transform. These are plain loops without
//! instructions for particular CPUs, laid out so that the compiler can use what the build allows.
//!
//! The convolutions and the cell are one operation, [`product`]. How many outputs it computes side by
//! side, and that it takes one input vector at a time, was measured: two time steps from the same load
//! of the weights were slower, and so was half or twice the width with SSE2.

use crate::Probability;
use crate::fourier::Fourier;
use crate::vad::{FRAME_SAMPLES, FrameError, ModelError};

/// Samples before a frame that the network also looks at.
pub const CONTEXT: usize = 64;

/// Width of the recurrent cell.
pub const HIDDEN: usize = 128;

/// Samples in a window of the Fourier transform, and from one to the next.
const WINDOW: usize = 256;
const HOP: usize = 128;

/// Frequencies from 0 to half the sample rate.
const BINS: usize = WINDOW / 2 + 1;

/// Samples a frame is transformed from: the context, the frame, and a reflection of its end.
const INPUT: usize = CONTEXT + FRAME_SAMPLES + CONTEXT;
const WINDOWS: usize = (INPUT - WINDOW) / HOP + 1;

/// Steps in time that a convolution looks at: the one before, its own and the next.
const KERNEL: usize = 3;

/// Inputs, outputs and stride of the convolutions. The four windows become four, two, one and one
/// steps in time.
const CONVOLUTIONS: [(usize, usize, usize); 4] =
    [(BINS, 128, 1), (128, 64, 2), (64, 64, 2), (64, HIDDEN, 1)];

/// What the weights are called at the end of their names, and their shapes.
pub const BASIS: (&str, &[usize]) = ("stft.forward_basis_buffer", &[2 * BINS, 1, WINDOW]);

const GATES: usize = 4 * HIDDEN;

/// Outputs computed side by side. Every convolution has a multiple of these, and so has the cell.
const PANEL: usize = 32;

/// Inputs added up before their sum goes to the total. With one long sum the probabilities were on
/// average up to three times as far from those of the network in `f64`.
const BLOCK: usize = 16;

type Line = [f32; PANEL];

/// In load order. File exports can prefix these names independently for each sample rate.
pub(super) const WEIGHTS: [(&str, &[usize]); 15] = [
    BASIS,
    (
        "encoder.0.reparam_conv.weight",
        &[CONVOLUTIONS[0].1, CONVOLUTIONS[0].0, KERNEL],
    ),
    ("encoder.0.reparam_conv.bias", &[CONVOLUTIONS[0].1]),
    (
        "encoder.1.reparam_conv.weight",
        &[CONVOLUTIONS[1].1, CONVOLUTIONS[1].0, KERNEL],
    ),
    ("encoder.1.reparam_conv.bias", &[CONVOLUTIONS[1].1]),
    (
        "encoder.2.reparam_conv.weight",
        &[CONVOLUTIONS[2].1, CONVOLUTIONS[2].0, KERNEL],
    ),
    ("encoder.2.reparam_conv.bias", &[CONVOLUTIONS[2].1]),
    (
        "encoder.3.reparam_conv.weight",
        &[CONVOLUTIONS[3].1, CONVOLUTIONS[3].0, KERNEL],
    ),
    ("encoder.3.reparam_conv.bias", &[CONVOLUTIONS[3].1]),
    ("decoder.rnn.weight_ih", &[GATES, HIDDEN]),
    ("decoder.rnn.weight_hh", &[GATES, HIDDEN]),
    ("decoder.rnn.bias_ih", &[GATES]),
    ("decoder.rnn.bias_hh", &[GATES]),
    ("decoder.decoder.2.weight", &[1, HIDDEN, 1]),
    ("decoder.decoder.2.bias", &[1]),
];

pub struct Network {
    fourier: Fourier<WINDOW, { WINDOW / 2 }>,
    convolutions: [Convolution; CONVOLUTIONS.len()],
    /// To the input, forget, cell and output gates.
    from_input: Weights,
    from_hidden: Weights,
    gate_bias: Vec<Line>,
    output: Vec<f32>,
    output_bias: f32,
}

/// What the network remembers from one frame to the next.
#[derive(Clone, PartialEq)]
pub struct State {
    pub hidden: [f32; HIDDEN],
    pub cell: [f32; HIDDEN],
    /// The end of the last frame.
    pub context: [f32; CONTEXT],
}

impl std::fmt::Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("State").finish_non_exhaustive()
    }
}

impl State {
    pub const START: Self = Self {
        hidden: [0.0; HIDDEN],
        cell: [0.0; HIDDEN],
        context: [0.0; CONTEXT],
    };
}

/// A line per input for each panel of outputs, one panel after the other.
struct Weights {
    lines: Vec<Line>,
    inputs: usize,
}

/// One that takes the time before the first step and after the last for silent, and is followed by a
/// ReLU.
struct Convolution {
    /// From the step before, by input, then from its own and from the next.
    weights: Weights,
    bias: Vec<Line>,
    /// In one step.
    inputs: usize,
    stride: usize,
}

impl Network {
    /// Takes the weights from `get`, which gives the one with a name and shape.
    pub fn load(
        mut get: impl FnMut(&str, &[usize]) -> Result<Vec<f32>, ModelError>,
    ) -> Result<Self, ModelError> {
        let [
            basis,
            conv0,
            bias0,
            conv1,
            bias1,
            conv2,
            bias2,
            conv3,
            bias3,
            from_input,
            from_hidden,
            input_bias,
            hidden_bias,
            output,
            output_bias,
        ] = WEIGHTS;
        let mut load = |(name, shape)| get(name, shape);
        // At frequency 0 every sample counts as much as the window says. The rest of the basis follows
        // from that, and the loader checks that it does.
        let basis = load(basis)?;
        let window = basis.first_chunk().expect("a window");
        let [first, second, third, last] = CONVOLUTIONS;
        let mut convolution = |weight, bias, (inputs, _, stride)| {
            Ok::<_, ModelError>(Convolution::new(
                &load(weight)?,
                &load(bias)?,
                inputs,
                stride,
            ))
        };
        let convolutions = [
            convolution(conv0, bias0, first)?,
            convolution(conv1, bias1, second)?,
            convolution(conv2, bias2, third)?,
            convolution(conv3, bias3, last)?,
        ];
        let mut gates = |weight| {
            let weight = load(weight)?;
            Ok::<_, ModelError>(Weights::new(GATES, HIDDEN, |output, input| {
                weight[output * HIDDEN + input]
            }))
        };
        let (from_input, from_hidden) = (gates(from_input)?, gates(from_hidden)?);
        Ok(Self {
            fourier: Fourier::new(*window),
            convolutions,
            from_input,
            from_hidden,
            gate_bias: lines(&add(&load(input_bias)?, &load(hidden_bias)?)),
            output: load(output)?,
            output_bias: load(output_bias)?[0],
        })
    }

    /// The probability of speech in `frame`, which follows the frames `state` has seen.
    ///
    /// On an error `state` is of no more use.
    pub fn run(
        &self,
        state: &mut State,
        frame: &[f32; FRAME_SAMPLES],
    ) -> Result<Probability, FrameError> {
        let [first, second, third, last] = &self.convolutions;
        let magnitudes = self.magnitudes(&reflected(&state.context, frame));
        let mut four = [0.0; WINDOWS * CONVOLUTIONS[0].1];
        first.run(&magnitudes, &mut four);
        let mut two = [0.0; WINDOWS / 2 * CONVOLUTIONS[1].1];
        second.run(&four, &mut two);
        let mut one = [0.0; CONVOLUTIONS[2].1];
        third.run(&two, &mut one);
        let mut features = [0.0; HIDDEN];
        last.run(&one, &mut features);
        self.remember(state, &features);
        let (_, end) = frame.split_at(FRAME_SAMPLES - CONTEXT);
        state.context.copy_from_slice(end);

        let heard = state.hidden.map(|h| h.max(0.0));
        let probability = sigmoid(self.output_bias + dot(&self.output, &heard));
        // Otherwise one bad frame would spoil every later one.
        let remembered = state.hidden.iter().chain(&state.cell);
        if remembered.copied().all(f32::is_finite) {
            Probability::new(probability).ok_or(FrameError::Diverged)
        } else {
            Err(FrameError::Diverged)
        }
    }

    /// How strong each frequency is in each window.
    fn magnitudes(&self, input: &[f32; INPUT]) -> [f32; WINDOWS * BINS] {
        let windows = std::array::from_fn(|i| input[i * HOP..].first_chunk().expect("a window"));
        let spectrum = self.fourier.transform::<WINDOWS>(windows);
        let mut steps = [0.0; WINDOWS * BINS];
        for bin in 0..BINS {
            for (step, power) in spectrum.power(bin).into_iter().enumerate() {
                steps[step * BINS + bin] = power.sqrt();
            }
        }
        steps
    }

    /// One step of the LSTM cell.
    fn remember(&self, state: &mut State, features: &[f32; HIDDEN]) {
        let mut gates = [0.0; GATES];
        let weights = self.from_input.panels().zip(self.from_hidden.panels());
        let outputs = gates
            .as_chunks_mut::<PANEL>()
            .0
            .iter_mut()
            .zip(&self.gate_bias);
        for ((from_input, from_hidden), (gates, bias)) in weights.zip(outputs) {
            // Two sums, and the bias last. One long sum from the bias on would round it away sooner.
            let input = product(from_input, features);
            let hidden = product(from_hidden, &state.hidden);
            *gates = std::array::from_fn(|i| input[i] + hidden[i] + bias[i]);
        }
        for i in 0..HIDDEN {
            let [input, forget, cell, output] = [0, 1, 2, 3].map(|gate| gates[gate * HIDDEN + i]);
            state.cell[i] = sigmoid(forget) * state.cell[i] + sigmoid(input) * cell.tanh();
            state.hidden[i] = sigmoid(output) * state.cell[i].tanh();
        }
    }

    /// See [`crate::fourier::exact::furthest`].
    #[cfg(test)]
    pub fn furthest_from(&self, basis: &[f32]) -> f64 {
        let (cosines, sines) = basis.split_at(BINS * WINDOW);
        let basis = [cosines, sines];
        crate::fourier::exact::furthest::<_, _, WINDOWS>(&self.fourier, basis, HOP, 1.0)
    }
}

impl Weights {
    fn new(outputs: usize, inputs: usize, weight: impl Fn(usize, usize) -> f32) -> Self {
        assert!(outputs.is_multiple_of(PANEL));
        let line = |panel, input| std::array::from_fn(|i| weight(panel * PANEL + i, input));
        let lines = (0..outputs / PANEL)
            .flat_map(|panel| (0..inputs).map(move |input| (panel, input)))
            .map(|(panel, input)| line(panel, input))
            .collect();
        Self { lines, inputs }
    }

    fn panels(&self) -> std::slice::ChunksExact<'_, Line> {
        self.lines.chunks_exact(self.inputs)
    }
}

impl Convolution {
    /// `weight` is `[outputs, inputs, KERNEL]`, as in the file.
    fn new(weight: &[f32], bias: &[f32], inputs: usize, stride: usize) -> Self {
        Self {
            weights: Weights::new(bias.len(), KERNEL * inputs, |output, input| {
                let (time, input) = (input / inputs, input % inputs);
                weight[(output * inputs + input) * KERNEL + time]
            }),
            bias: lines(bias),
            inputs,
            stride,
        }
    }

    /// Fills `out` with one step for each `stride` steps of `steps`.
    fn run(&self, steps: &[f32], out: &mut [f32]) {
        let last = steps.len() / self.inputs - 1;
        let outputs = self.bias.len() * PANEL;
        debug_assert_eq!(out.len() / outputs, last / self.stride + 1);
        for (i, out) in out.chunks_exact_mut(outputs).enumerate() {
            // Where there is no step before or after, its weights are passed over.
            let now = i * self.stride;
            let (from, to) = (now.saturating_sub(1), (now + 1).min(last));
            let seen = &steps[from * self.inputs..(to + 1) * self.inputs];
            let missing = (from + 1 - now) * self.inputs;
            let panels = self.weights.panels().zip(&self.bias);
            for ((weights, bias), out) in panels.zip(out.as_chunks_mut::<PANEL>().0) {
                let sums = product(&weights[missing..][..seen.len()], seen);
                *out = std::array::from_fn(|i| {
                    let sum = sums[i] + bias[i];
                    // Not `max`, which would make 0 of what is not a number.
                    if sum < 0.0 { 0.0 } else { sum }
                });
            }
        }
    }
}

/// The weighted sums of the inputs for one panel of outputs.
///
/// The compiler is to turn the inner loop into vector instructions that keep every sum in a register.
/// Nothing fails when it stops doing so, but `brokkr bench vad` takes several times as long.
#[inline(always)]
fn product(weights: &[Line], input: &[f32]) -> Line {
    debug_assert_eq!(weights.len(), input.len());
    let mut total = [0.0; PANEL];
    for (weights, input) in weights.chunks(BLOCK).zip(input.chunks(BLOCK)) {
        let mut sums = [0.0; PANEL];
        for (line, &x) in weights.iter().zip(input) {
            for (sum, &weight) in sums.iter_mut().zip(line) {
                *sum += weight * x;
            }
        }
        for (total, sum) in total.iter_mut().zip(sums) {
            *total += sum;
        }
    }
    total
}

fn lines(values: &[f32]) -> Vec<Line> {
    let (lines, rest) = values.as_chunks();
    assert!(rest.is_empty());
    lines.to_vec()
}

/// The frame with what came before it, and after it its own end backwards. The last sample itself is
/// not repeated.
fn reflected(context: &[f32; CONTEXT], frame: &[f32; FRAME_SAMPLES]) -> [f32; INPUT] {
    let mut input = [0.0; INPUT];
    let heard = CONTEXT + FRAME_SAMPLES;
    input[..CONTEXT].copy_from_slice(context);
    input[CONTEXT..heard].copy_from_slice(frame);
    for i in 0..CONTEXT {
        input[heard + i] = input[heard - 2 - i];
    }
    input
}

/// Eight running sums, which the compiler can keep in vector registers.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (a, a_rest) = a.as_chunks::<8>();
    let (b, b_rest) = b.as_chunks::<8>();
    let mut sums = [0.0f32; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_end_is_reflected_without_repeating_the_last_sample() {
        let context = std::array::from_fn(|i| i as f32);
        let frame = std::array::from_fn(|i| (64 + i) as f32);
        let input = reflected(&context, &frame);
        assert_eq!(
            input[..576],
            std::array::from_fn::<f32, 576, _>(|i| i as f32)
        );
        assert_eq!(input[574..580], [574.0, 575.0, 574.0, 573.0, 572.0, 571.0]);
        assert_eq!(input[639], 511.0);
    }

    /// Two inputs and three panels of outputs. The first output has a different weight for everything it
    /// can see, and each after it a 64th of that more.
    fn convolution(stride: usize) -> Convolution {
        // The first input one step before, now and one step later, then the second.
        let first = [1.0, 10.0, 100.0, 2.0, 20.0, 200.0];
        let weights: Vec<f32> = (0..3 * PANEL)
            .flat_map(|i| first.map(|weight| weight * scale(i)))
            .collect();
        Convolution::new(&weights, &[-5.0; 3 * PANEL], 2, stride)
    }

    fn scale(output: usize) -> f32 {
        1.0 + output as f32 / 64.0
    }

    #[test]
    fn a_convolution_sees_the_step_before_its_own_and_the_next() {
        let steps = [[1.0, 0.0], [0.0, 1.0], [3.0, 0.0], [0.0, 4.0]].concat();
        let run = |stride: usize, steps: &[f32], count: usize| {
            let mut out = vec![f32::NAN; count * 3 * PANEL];
            convolution(stride).run(steps, &mut out);
            out
        };
        let expected = |sums: &[f32]| -> Vec<f32> {
            let step = |&sum: &f32| (0..3 * PANEL).map(move |i| (sum * scale(i) - 5.0).max(0.0));
            sums.iter().flat_map(step).collect()
        };
        let [a, b, c, d] = [
            10.0 + 200.0,
            1.0 + 20.0 + 300.0,
            2.0 + 30.0 + 800.0,
            3.0 + 80.0,
        ];
        assert_eq!(run(1, &steps, 4), expected(&[a, b, c, d]));
        assert_eq!(run(2, &steps, 2), expected(&[a, c]));
        // With a stride of two, the last of three steps is an end too.
        assert_eq!(run(2, &steps[..6], 2), expected(&[a, 2.0 + 30.0]));
        assert_eq!(run(1, &[0.0, 4.0], 1), expected(&[80.0]));
        // Negative sums become 0, but what is not a number is not hidden.
        assert_eq!(run(1, &[0.0; 2], 1), [0.0; 3 * PANEL]);
        assert!(run(1, &[f32::NAN, 0.0], 1).iter().all(|x| x.is_nan()));
    }

    #[test]
    fn products_count_every_element() {
        for len in 0..40u8 {
            let a: Vec<f32> = (0..len).map(f32::from).collect();
            let b: Vec<f32> = a.iter().map(|x| 2.0 * x + 1.0).collect();
            let expected: u32 = (0..u32::from(len)).map(|x| x * (2 * x + 1)).sum();
            assert_eq!(f64::from(dot(&a, &b)), f64::from(expected));
        }
    }

    #[test]
    fn a_product_takes_every_input_and_adds_up_in_blocks() {
        for len in 0..3 * BLOCK + 2 {
            let input: Vec<f32> = (0..len).map(|i| i as f32 + 1.0).collect();
            let weights: Vec<Line> = (0..len)
                .map(|i| std::array::from_fn(|output| (i * PANEL + output) as f32))
                .collect();
            let expected: Line = std::array::from_fn(|output| {
                let term = |i| (i + 1) * (i * PANEL + output);
                (0..len).map(term).sum::<usize>() as f32
            });
            assert_eq!(product(&weights, &input), expected, "{len}");
        }
        // One long sum would lose every one of these ones.
        let mut input = [1.0; 2 * BLOCK];
        input[0] = 16_777_216.0;
        input[1..BLOCK].fill(0.0);
        let sums = product(&[[1.0; PANEL]; 2 * BLOCK], &input);
        assert_eq!(sums, [16_777_216.0 + BLOCK as f32; PANEL]);
    }

    /// A network that hears nothing and has the same four gates for every unit, from its bias, and
    /// from its own hidden value for unit 0.
    fn gates(bias: [f32; 4], own: [f32; 4]) -> Network {
        Network::load(|name, shape| {
            let mut values = vec![0.0; shape.iter().product()];
            match name {
                "decoder.rnn.bias_ih" => {
                    for (values, bias) in values.as_chunks_mut::<HIDDEN>().0.iter_mut().zip(bias) {
                        values.fill(bias);
                    }
                }
                "decoder.rnn.weight_hh" => {
                    for (gate, own) in own.into_iter().enumerate() {
                        values[gate * HIDDEN * HIDDEN] = own;
                    }
                }
                "decoder.decoder.2.weight" => values[0] = 1.0,
                _ => {}
            }
            Ok(values)
        })
        .expect("a network")
    }

    fn close(a: f32, b: f64) -> bool {
        (f64::from(a) - b).abs() < 1e-6
    }

    #[test]
    fn the_cell_has_its_gates_in_the_order_of_the_file() {
        let (bias, own) = ([0.5, -1.0, 2.0, 1.5], [0.3, -0.7, 1.1, -0.2]);
        let network = gates(bias, own);
        let mut state = State::START;
        let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
        let (mut hidden, mut cell) = (0.0f64, 0.0f64);
        for _ in 0..5 {
            let found = network
                .run(&mut state, &[0.0; FRAME_SAMPLES])
                .expect("a probability");
            let gate = |i: usize| f64::from(bias[i]) + f64::from(own[i]) * hidden;
            let [input, forget, new, output] = [0, 1, 2, 3].map(gate);
            cell = sigmoid(forget) * cell + sigmoid(input) * new.tanh();
            hidden = sigmoid(output) * cell.tanh();
            assert!(close(state.cell[0], cell) && close(state.hidden[0], hidden));
            assert!(close(found.get(), sigmoid(hidden)));
        }
        // The others start the same but do not hear themselves.
        assert!((state.cell[1] - state.cell[0]).abs() > 1e-3);
    }

    #[test]
    fn only_positive_hidden_values_are_heard() {
        // The cell gate pulls everything down.
        let network = gates([0.0, 0.0, -2.0, 0.0], [0.0; 4]);
        let mut state = State::START;
        let found = network
            .run(&mut state, &[0.0; FRAME_SAMPLES])
            .expect("a probability");
        assert!(state.hidden[0] < 0.0);
        assert!(close(found.get(), 0.5));
    }
}
