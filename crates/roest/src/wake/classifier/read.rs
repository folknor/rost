//! Read the PyTorch and tf2onnx exports by following the inputs of each
//! operation. Names and layer widths vary with the word. Merely finding
//! three matrices of the right sizes would miss changes like the verifier.
//! These exports vary by classifier, so their structure is checked directly.

use std::path::Path;

use super::{Classifier, Dense, Hidden, Network};
use crate::error::{Context, Result, bail, ensure};
use crate::onnx::{Graph, Model, Node, Value};
use crate::wake::{DIM, file};

impl Classifier {
    /// Load a word classifier from its ONNX file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::read(&file::read(path)?).with_context(|| format!("Cannot parse {}", path.display()))
    }

    pub fn read(file: &[u8]) -> Result<Self> {
        let model = Model::read(file)?;
        let graph = &model.graph;
        let &[input] = graph.inputs.as_slice() else {
            bail!("expected one classifier input")
        };
        let mut reader = Reader::new(graph, graph);
        let (first, score) = reader.network(input)?;
        let verifier = if reader.nodes.is_empty() {
            reader.finish(score)?;
            None
        } else {
            let test = reader.take("GreaterOrEqual", &[score], 1)?;
            let threshold = reader.scalar(test.inputs[1])?;
            ensure!(
                (0.0..=1.0).contains(&threshold),
                "invalid verifier threshold"
            );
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
            let mut otherwise = Reader::new(no, graph);
            let original = otherwise.take("Identity", &[score], 0)?;
            otherwise.finish(original.outputs[0])?;
            let mut then = Reader::new(yes, graph);
            let (second, verified) = then.network(input)?;
            then.finish(verified)?;
            ensure!(
                first.inputs() == second.inputs(),
                "verifier takes a different window"
            );
            Some((threshold, second))
        };
        Ok(Self { first, verifier })
    }
}

struct Reader<'a> {
    graph: &'a Graph<'a>,
    outer: &'a Graph<'a>,
    nodes: Vec<&'a Node<'a>>,
}

impl<'a> Reader<'a> {
    fn new(graph: &'a Graph<'a>, outer: &'a Graph<'a>) -> Self {
        let nodes = graph
            .nodes
            .iter()
            .rev()
            .filter(|n| n.op != "Constant")
            .collect();
        Self {
            graph,
            outer,
            nodes,
        }
    }

    fn finish(&self, output: &str) -> Result<()> {
        ensure!(
            self.nodes.is_empty() && self.graph.outputs == [output],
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
            n.op == op
                && n.domain.is_empty()
                && n.inputs.len() == inputs.len() + extra
                && n.inputs.starts_with(inputs)
                && n.outputs.len() == 1
                && !n.outputs[0].is_empty(),
            "unsupported classifier at {:?} ({}), expected {op} following {inputs:?}",
            n.name,
            n.op
        );
        Ok(n)
    }

    fn op(&mut self, op: &str, inputs: &[&str]) -> Result<&'a str> {
        Ok(self.take(op, inputs, 0)?.outputs[0])
    }

    fn scalar(&self, name: &str) -> Result<f32> {
        Ok(file::weights(self.graph, name, &[])?[0])
    }

    fn network(&mut self, input: &str) -> Result<(Network, &'a str)> {
        let (flat, width) = if self.next_is("Flatten") {
            let n = self.take("Flatten", &[input], 0)?;
            ensure!(
                matches!(n.attribute("axis"), None | Some(Value::Int(1))),
                "unexpected flatten axis"
            );
            (n.outputs[0], None)
        } else {
            let n = self.take("Reshape", &[input], 1)?;
            let shape = self
                .graph
                .tensor(n.inputs[1])
                .context("missing classifier shape")?
                .ints()?;
            let &[1 | -1, width] = shape.as_slice() else {
                bail!("unsupported classifier input shape")
            };
            (n.outputs[0], Some(usize::try_from(width)?))
        };
        let (first, a) = self.hidden(flat, width)?;
        let (second, b) = self.hidden(a, Some(first.values.len()))?;
        let (output, x) = self.dense(b, Some(second.values.len()))?;
        ensure!(output.bias.len() == 1, "expected a single score");
        let network = Network {
            hidden: [first, second],
            output,
        };
        ensure!(
            network.inputs().is_multiple_of(DIM),
            "classifier does not take {DIM}-wide embeddings"
        );
        Ok((network, self.op("Sigmoid", &[x])?))
    }

    fn dense(&mut self, input: &str, expected: Option<usize>) -> Result<(Dense, &'a str)> {
        let n = self.take("Gemm", &[input], 2)?;
        for a in &n.attributes {
            ensure!(
                matches!(
                    (a.name, &a.value),
                    ("alpha" | "beta", Value::Float(1.0))
                        | ("transA", Value::Int(0))
                        | ("transB", Value::Int(0 | 1))
                ),
                "unsupported Gemm attribute {a:?}"
            );
        }
        let transpose = n.attribute("transB") == Some(&Value::Int(1));
        let name = n.inputs[1];
        let shape = &self
            .outer
            .tensor(name)
            .context("missing classifier matrix")?
            .shape;
        let &[a, b] = shape.as_slice() else {
            bail!("expected a matrix for {name}")
        };
        let (inputs, outputs) = if transpose { (b, a) } else { (a, b) };
        ensure!(
            inputs > 0 && outputs > 0 && expected.is_none_or(|k| k == inputs),
            "wrong matrix dimensions for {name}"
        );
        let mut weights = file::weights(self.outer, name, shape)?;
        if transpose {
            let raw = weights;
            weights = vec![0.; raw.len()];
            for (i, row) in weights.chunks_exact_mut(outputs).enumerate() {
                for (j, w) in row.iter_mut().enumerate() {
                    *w = raw[j * inputs + i];
                }
            }
        }
        let bias = file::weights(self.outer, n.inputs[2], &[outputs])?;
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

    fn hidden(&mut self, input: &str, width: Option<usize>) -> Result<(Hidden, &'a str)> {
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
            values: vec![0.; size],
            gain: file::weights(self.outer, gain, &[size])?,
            offset: file::weights(self.outer, offset, &[size])?,
        };
        Ok((layer, self.op("Relu", &[y])?))
    }

    fn affine(&mut self, input: &str) -> Result<(&'a str, &'a str, &'a str)> {
        let mul = self.take("Mul", &[input], 1)?;
        let add = self.take("Add", &[mul.outputs[0]], 1)?;
        Ok((mul.inputs[1], add.inputs[1], add.outputs[0]))
    }
}
