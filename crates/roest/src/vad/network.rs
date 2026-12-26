//! The 16 kHz network used by the Silero VAD models accepted by the loader.
//!
//! A short-time Fourier transform, four small convolutions, a recurrent cell (LSTM) and a sigmoid:
//! 0.7 million multiply-adds per frame. These are plain loops without instructions for particular
//! CPUs. The transform is the product with the basis in the file that the original does too.

use crate::Probability;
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

/// Inputs, outputs and stride of the convolutions. Four steps in time become one.
const CONVOLUTIONS: [(usize, usize, usize); 4] =
    [(BINS, 128, 1), (128, 64, 2), (64, 64, 2), (64, HIDDEN, 1)];

/// What the weights are called at the end of their names, and their shapes.
pub const BASIS: (&str, &[usize]) = ("stft.forward_basis_buffer", &[2 * BINS, 1, WINDOW]);

const GATES: usize = 4 * HIDDEN;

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
    /// `[2 * BINS, WINDOW]`: the cosines of all frequencies, then the sines.
    basis: Vec<f32>,
    convolutions: Vec<Convolution>,
    /// `[4 * HIDDEN, HIDDEN]`: the input, forget, cell and output gates.
    from_input: Vec<f32>,
    from_hidden: Vec<f32>,
    gate_bias: Vec<f32>,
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

/// One that pads the time with a step of zeros at both ends, and is followed by a ReLU.
struct Convolution {
    /// `[outputs, KERNEL, inputs]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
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
        let basis = load(basis)?;
        let convolutions = [
            (conv0, bias0),
            (conv1, bias1),
            (conv2, bias2),
            (conv3, bias3),
        ]
        .into_iter()
        .zip(CONVOLUTIONS)
        .map(|((weight, bias), (inputs, _, stride))| {
            Ok(Convolution::new(
                &load(weight)?,
                load(bias)?,
                inputs,
                stride,
            ))
        })
        .collect::<Result<_, ModelError>>()?;
        Ok(Self {
            basis,
            convolutions,
            from_input: load(from_input)?,
            from_hidden: load(from_hidden)?,
            gate_bias: add(&load(input_bias)?, &load(hidden_bias)?),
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
        let mut steps = self.magnitudes(&reflected(&state.context, frame));
        for convolution in &self.convolutions {
            steps = convolution.run(&steps);
        }
        let features = &steps[HIDDEN..2 * HIDDEN];
        self.remember(state, features);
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

    /// How strong each frequency is in each window, with a step of zeros before and after.
    fn magnitudes(&self, input: &[f32; INPUT]) -> Vec<f32> {
        let (cosines, sines) = self.basis.split_at(BINS * WINDOW);
        let mut steps = vec![0.0; (WINDOWS + 2) * BINS];
        for (i, window) in input.windows(WINDOW).step_by(HOP).enumerate() {
            let magnitudes = &mut steps[(i + 1) * BINS..(i + 2) * BINS];
            let waves = cosines.as_chunks::<WINDOW>().0.iter();
            let waves = waves.zip(sines.as_chunks::<WINDOW>().0);
            for (magnitude, (cosine, sine)) in magnitudes.iter_mut().zip(waves) {
                let (re, im) = (dot(cosine, window), dot(sine, window));
                *magnitude = (re * re + im * im).sqrt();
            }
        }
        steps
    }

    /// One step of the LSTM cell.
    fn remember(&self, state: &mut State, features: &[f32]) {
        let rows = self.from_input.as_chunks::<HIDDEN>().0.iter();
        let gates: Vec<f32> = rows
            .zip(self.from_hidden.as_chunks::<HIDDEN>().0)
            .zip(&self.gate_bias)
            .map(|((input, hidden), bias)| dot(input, features) + dot(hidden, &state.hidden) + bias)
            .collect();
        for i in 0..HIDDEN {
            let [input, forget, cell, output] = [0, 1, 2, 3].map(|gate| gates[gate * HIDDEN + i]);
            state.cell[i] = sigmoid(forget) * state.cell[i] + sigmoid(input) * cell.tanh();
            state.hidden[i] = sigmoid(output) * state.cell[i].tanh();
        }
    }
}

impl Convolution {
    /// `weight` is `[outputs, inputs, KERNEL]`, as in the file.
    fn new(weight: &[f32], bias: Vec<f32>, inputs: usize, stride: usize) -> Self {
        // All inputs of a step are used together, so they are kept together.
        let by_time = weight
            .chunks_exact(inputs * KERNEL)
            .flat_map(|output| (0..KERNEL).flat_map(move |t| output.iter().skip(t).step_by(KERNEL)))
            .copied()
            .collect();
        Self {
            weight: by_time,
            bias,
            inputs,
            stride,
        }
    }

    /// Both the steps it takes and those it gives have one of zeros before and after.
    fn run(&self, steps: &[f32]) -> Vec<f32> {
        let seen = KERNEL * self.inputs;
        let mut out = vec![0.0; self.bias.len()];
        for seen_now in steps.windows(seen).step_by(self.stride * self.inputs) {
            let outputs = self.weight.chunks_exact(seen).zip(&self.bias);
            out.extend(outputs.map(|(weight, bias)| (dot(weight, seen_now) + bias).max(0.0)));
        }
        out.resize(out.len() + self.bias.len(), 0.0);
        out
    }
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

    /// Two inputs and one output, with a different weight for everything it can see.
    fn convolution(stride: usize) -> Convolution {
        // The first input one step before, now and one step later, then the second.
        Convolution::new(&[1.0, 10.0, 100.0, 2.0, 20.0, 200.0], vec![-5.0], 2, stride)
    }

    #[test]
    fn a_convolution_sees_the_step_before_its_own_and_the_next() {
        let steps = [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [3.0, 0.0],
            [0.0, 4.0],
            [0.0, 0.0],
        ];
        let steps = steps.concat();
        let sums = [
            10.0 + 200.0 - 5.0,
            1.0 + 20.0 + 300.0 - 5.0,
            2.0 + 30.0 + 800.0 - 5.0,
            3.0 + 80.0 - 5.0,
        ];
        let [a, b, c, d] = sums;
        assert_eq!(convolution(1).run(&steps), [0.0, a, b, c, d, 0.0]);
        assert_eq!(convolution(2).run(&steps), [0.0, a, c, 0.0]);
        // Negative sums become 0.
        assert_eq!(convolution(1).run(&[0.0; 6]), [0.0; 3]);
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
