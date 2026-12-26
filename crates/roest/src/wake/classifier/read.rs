//! Read the PyTorch and tf2onnx exports by following the inputs of each
//! operation. Names and layer widths vary with the word. Merely finding
//! three matrices of the right sizes would miss changes like the verifier.
//! These exports vary by classifier, so their structure is checked directly.

mod export;
#[cfg(test)]
mod tests;

use std::path::Path;

use super::{Classifier, Dense, Hidden, Network, PANEL};
use crate::diagnostic::name as label;
use crate::onnx::recognize::finite_weight;
use crate::onnx::{Graph, Model, Node, Tensor, Value};
use crate::wake::error::{Context, Result, bail, ensure};
use crate::wake::{DIM, file};

impl Classifier {
    /// Load a word classifier from its ONNX file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        file::load(path.as_ref(), Self::read)
    }

    /// Read up to 16 MiB of ONNX data from memory.
    pub fn read(file: &[u8]) -> Result<Self> {
        Self::from_model(&Model::read(file)?)
    }

    fn from_model(model: &Model<'_>) -> Result<Self> {
        let (input, width) = export::interface(model)?;
        let mut reader = Reader::new(&model.graph, export::Scope::new())?;
        let (first, score) = reader.network(input, width)?;
        let verifier = if reader.nodes.is_empty() {
            reader.finish(score)?;
            None
        } else {
            let test = reader.take("GreaterOrEqual", &[score], 1)?;
            let threshold = crate::Probability::new(reader.scalar(test.inputs[1])?)
                .context("invalid verifier threshold")?;
            let cast = reader.take("Cast", &[test.outputs[0]], 0)?;
            ensure!(
                cast.attribute("to") == Some(&Value::Int(9)),
                "expected cast to bool"
            );
            let branch = reader.take("If", &[cast.outputs[0]], 0)?;
            reader.finish(branch.outputs[0])?;
            let (Some(Value::Graph(yes)), Some(Value::Graph(no))) = (
                branch.attribute("then_branch"),
                branch.attribute("else_branch"),
            ) else {
                bail!("missing verifier branch")
            };
            let mut otherwise = reader.branch(no)?;
            let original = otherwise.take("Identity", &[score], 0)?;
            otherwise.finish(original.outputs[0])?;
            let mut then = reader.branch(yes)?;
            let (second, verified) = then.network(input, width)?;
            then.finish(verified)?;
            Some((threshold, second))
        };
        Ok(Self { first, verifier })
    }
}

struct Reader<'a> {
    output: &'a str,
    scope: export::Scope<'a>,
    nodes: Vec<&'a Node<'a>>,
}

impl<'a> Reader<'a> {
    fn finish(&self, output: &str) -> Result<()> {
        ensure!(
            self.nodes.is_empty() && self.output == output,
            "unsupported classifier output"
        );
        Ok(())
    }

    fn next_is(&self, op: &str) -> bool {
        self.nodes.last().is_some_and(|n| n.op == op)
    }

    fn take(&mut self, op: &str, inputs: &[&str], extra: usize) -> Result<&'a Node<'a>> {
        let n = self
            .nodes
            .pop()
            .with_context(|| format!("missing {op} in classifier"))?;
        ensure!(
            n.op == op && n.inputs.len() == inputs.len() + extra && n.inputs.starts_with(inputs),
            "unsupported classifier at {} ({}), expected {op} following {:?}",
            label(n.name),
            label(n.op),
            inputs.iter().map(|input| label(input)).collect::<Vec<_>>()
        );
        Ok(n)
    }

    fn op(&mut self, op: &str, inputs: &[&str]) -> Result<&'a str> {
        Ok(self.take(op, inputs, 0)?.outputs[0])
    }

    fn tensor(&self, name: &str) -> Result<&'a Tensor<'a>> {
        self.scope
            .get(name)
            .copied()
            .flatten()
            .with_context(|| format!("missing classifier tensor {}", label(name)))
    }

    fn weights(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(finite_weight(self.tensor(name)?, name, shape)?)
    }

    fn scalar(&self, name: &str) -> Result<f32> {
        Ok(self.weights(name, &[])?[0])
    }

    fn network(&mut self, input: &str, width: usize) -> Result<(Network, &'a str)> {
        let flat = if self.next_is("Flatten") {
            let n = self.take("Flatten", &[input], 0)?;
            ensure!(
                matches!(n.attribute("axis"), None | Some(Value::Int(1))),
                "unexpected flatten axis"
            );
            n.outputs[0]
        } else {
            let n = self.take("Reshape", &[input], 1)?;
            let tensor = self.tensor(n.inputs[1])?;
            ensure!(tensor.shape == [2], "expected a two-element shape vector");
            let shape = tensor.ints(n.inputs[1])?;
            let &[1 | -1, columns] = shape.as_slice() else {
                bail!("unsupported classifier input shape")
            };
            ensure!(
                usize::try_from(columns)? == width,
                "classifier reshape mismatch"
            );
            n.outputs[0]
        };
        let (first, a) = self.hidden(flat, width)?;
        let (second, b) = self.hidden(a, first.values.len())?;
        let (output, x) = self.dense(b, second.values.len())?;
        ensure!(output.bias.len() == 1, "expected a single score");
        let network = Network {
            hidden: [first, second],
            output,
        };
        Ok((network, self.op("Sigmoid", &[x])?))
    }

    fn dense(&mut self, input: &str, expected: usize) -> Result<(Dense, &'a str)> {
        let n = self.take("Gemm", &[input], 2)?;
        for a in &n.attributes {
            ensure!(
                matches!(
                    (a.name, &a.value),
                    ("alpha" | "beta", Value::Float(1.0))
                        | ("transA", Value::Int(0))
                        | ("transB", Value::Int(0 | 1))
                ),
                "unsupported Gemm attribute {}",
                label(a.name)
            );
        }
        let transpose = n.attribute("transB") == Some(&Value::Int(1));
        let name = n.inputs[1];
        let shape = &self.tensor(name)?.shape;
        let &[a, b] = shape.as_slice() else {
            bail!("expected a matrix for {}", label(name))
        };
        let (inputs, outputs) = if transpose { (b, a) } else { (a, b) };
        ensure!(
            inputs == expected && outputs > 0,
            "wrong matrix dimensions for {}: got {shape:?}, expected {expected} inputs",
            label(name)
        );
        let weights = pack(self.weights(name, shape)?, inputs, outputs, transpose)?;
        let bias = self.weights(n.inputs[2], &[outputs])?;
        Ok((Dense { weights, bias }, n.outputs[0]))
    }

    fn mean(&mut self, input: &str) -> Result<&'a str> {
        let n = self.take("ReduceMean", &[input], 0)?;
        ensure!(
            matches!(n.attribute("axes"), Some(Value::Ints(v)) if matches!(v.as_slice(), [-1 | 1]))
                && matches!(n.attribute("keepdims"), None | Some(Value::Int(1))),
            "unexpected reduction axes"
        );
        Ok(n.outputs[0])
    }

    fn hidden(&mut self, input: &str, width: usize) -> Result<(Hidden, &'a str)> {
        let (dense, x) = self.dense(input, width)?;
        let size = dense.bias.len();
        let mean = self.mean(x)?;
        let centered = self.op("Sub", &[x, mean])?;
        let square = if self.next_is("Pow") {
            let pow = self.take("Pow", &[centered], 1)?;
            ensure!(
                self.scalar(pow.inputs[1])?.to_bits() == 2f32.to_bits(),
                "expected square"
            );
            pow.outputs[0]
        } else {
            self.op("Mul", &[centered, centered])?
        };
        let variance = self.mean(square)?;
        let add = self.take("Add", &[variance], 1)?;
        let epsilon = self.scalar(add.inputs[1])?;
        ensure!(epsilon > 0., "expected positive normalization epsilon");
        let stddev = self.op("Sqrt", &[add.outputs[0]])?;
        let (gain, offset, y) = if self.next_is("Div") {
            let normalized = self.op("Div", &[centered, stddev])?;
            self.affine(normalized)?
        } else {
            let inverse = self.op("Reciprocal", &[stddev])?;
            if self
                .nodes
                .last()
                .is_some_and(|n| n.inputs.first() == Some(&centered))
            {
                let normalized = self.op("Mul", &[centered, inverse])?;
                self.affine(normalized)?
            } else {
                // TensorFlow can write this as x * scale + (bias - mean * scale).
                let scale = self.take("Mul", &[inverse], 1)?;
                let correction = self.op("Mul", &[mean, scale.outputs[0]])?;
                let sub = self.take("Sub", &[], 2)?;
                ensure!(
                    sub.inputs[1] == correction,
                    "unexpected normalization offset"
                );
                let product = self.op("Mul", &[x, scale.outputs[0]])?;
                let y = self.op("Add", &[product, sub.outputs[0]])?;
                (scale.inputs[1], sub.inputs[0], y)
            }
        };
        let layer = Hidden {
            dense,
            epsilon,
            values: zeros(size)?,
            gain: self.weights(gain, &[size])?,
            offset: self.weights(offset, &[size])?,
        };
        Ok((layer, self.op("Relu", &[y])?))
    }

    fn affine(&mut self, input: &str) -> Result<(&'a str, &'a str, &'a str)> {
        let mul = self.take("Mul", &[input], 1)?;
        let add = self.take("Add", &[mul.outputs[0]], 1)?;
        Ok((mul.inputs[1], add.inputs[1], add.outputs[0]))
    }
}

fn pack(raw: Vec<f32>, inputs: usize, outputs: usize, transpose: bool) -> Result<Vec<f32>> {
    if outputs == 1 || (!transpose && outputs <= PANEL) {
        return Ok(raw);
    }
    let mut weights = zeros(raw.len())?;
    for (p, panel) in weights.chunks_mut(inputs * PANEL).enumerate() {
        let width = panel.len() / inputs;
        for (i, row) in panel.chunks_exact_mut(width).enumerate() {
            for (j, w) in row.iter_mut().enumerate() {
                let output = p * PANEL + j;
                *w = raw[if transpose {
                    output * inputs + i
                } else {
                    i * outputs + output
                }];
            }
        }
    }
    Ok(weights)
}

fn zeros(len: usize) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .context("cannot allocate classifier layer")?;
    values.resize(len, 0.0);
    Ok(values)
}
