//! The two classifier exports, including the values visible to an If branch.

use std::collections::HashMap;

use super::{DIM, Graph, Model, Node, Reader, Result, Value, bail, ensure};
use crate::diagnostic::name as label;
use crate::onnx::{Tensor, ValueInfo, data_type};
use crate::wake::error::Context;

pub(super) fn interface<'a>(model: &'a Model<'a>) -> Result<(&'a str, usize)> {
    // tf2onnx also imports the ML domain, but uses no operators from it.
    let mut standard = false;
    let mut ml = false;
    for import in &model.opsets {
        match (import.domain, import.version) {
            ("", 13 | 15) if !standard => standard = true,
            ("ai.onnx.ml", 2) if !ml => ml = true,
            _ => bail!(
                "unsupported or repeated classifier opset {} version {}",
                label(import.domain),
                import.version
            ),
        }
    }
    ensure!(standard, "missing classifier opset");
    let [input] = model.graph.inputs.as_slice() else {
        bail!("expected one classifier input")
    };
    let [Some(window), Some(width)] = dimensions(input)? else {
        bail!("expected classifier input [1, window, {DIM}]")
    };
    ensure!(
        *window > 0 && usize::try_from(*width)? == DIM,
        "invalid classifier window or embedding width"
    );
    let columns = usize::try_from(*window)?
        .checked_mul(DIM)
        .context("classifier window too large")?;
    Ok((input.name, columns))
}

// We always supply one example. Only the batch axis may be dynamic.
fn dimensions<'a>(info: &'a ValueInfo<'_>) -> Result<&'a [Option<i64>]> {
    let tensor = info.tensor.as_ref().context("expected a tensor")?;
    ensure!(tensor.element == data_type::FLOAT, "expected FLOAT");
    let Some([None | Some(1), rest @ ..]) = tensor.shape.as_deref() else {
        bail!("expected a single classifier example")
    };
    Ok(rest)
}

// None marks a runtime value. No value, even a constant, may hide one
// already visible under the same name.
pub(super) type Scope<'a> = HashMap<&'a str, Option<&'a Tensor<'a>>>;

impl<'a> Reader<'a> {
    pub(super) fn new(graph: &'a Graph<'a>, mut scope: Scope<'a>) -> Result<Self> {
        let [output] = graph.outputs.as_slice() else {
            bail!("expected one classifier output")
        };
        ensure!(dimensions(output)? == [Some(1)], "expected one score");
        for input in &graph.inputs {
            define(&mut scope, input.name, None)?;
        }
        for tensor in &graph.initializers {
            define(&mut scope, tensor.name, Some(tensor))?;
        }
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(graph.nodes.len())
            .context("cannot index classifier nodes")?;
        for (index, node) in graph.nodes.iter().enumerate() {
            validate(node)?;
            // The verifier ends the graph. Its branches must never capture
            // a Constant defined after the If.
            ensure!(
                node.op != "If" || index + 1 == graph.nodes.len(),
                "expected verifier at end of classifier"
            );
            ensure!(
                node.inputs.iter().all(|name| scope.contains_key(name)),
                "undefined classifier input at {}",
                label(node.name)
            );
            let [name] = node.outputs.as_slice() else {
                bail!("expected one output at {}", label(node.name))
            };
            let value = if node.op == "Constant" {
                let Some(Value::Tensor(tensor)) = node.attribute("value") else {
                    bail!("expected a tensor Constant")
                };
                ensure!(node.inputs.is_empty(), "unexpected Constant inputs");
                Some(tensor)
            } else {
                nodes.push(node);
                None
            };
            define(&mut scope, name, value)?;
        }
        nodes.reverse();
        Ok(Self {
            output: output.name,
            scope,
            nodes,
        })
    }

    pub(super) fn branch(&self, graph: &'a Graph<'a>) -> Result<Self> {
        ensure!(graph.inputs.is_empty(), "unexpected verifier inputs");
        let mut scope = Scope::new();
        scope
            .try_reserve(self.scope.len())
            .context("cannot copy classifier scope")?;
        scope.extend(self.scope.iter().map(|(&name, &value)| (name, value)));
        Self::new(graph, scope)
    }
}

fn define<'a>(scope: &mut Scope<'a>, name: &'a str, value: Option<&'a Tensor<'a>>) -> Result<()> {
    scope
        .try_reserve(1)
        .context("cannot index classifier values")?;
    ensure!(
        !name.is_empty() && scope.insert(name, value).is_none(),
        "empty or repeated classifier value {}",
        label(name)
    );
    Ok(())
}

fn validate(node: &Node<'_>) -> Result<()> {
    ensure!(
        node.domain.is_empty(),
        "foreign operator {}",
        label(node.op)
    );
    let allowed: &[&str] = match node.op {
        "Constant" => &["value"],
        "Flatten" => &["axis"],
        "Gemm" => &["alpha", "beta", "transA", "transB"],
        "ReduceMean" => &["axes", "keepdims"],
        "Cast" => &["to"],
        "If" => &["then_branch", "else_branch"],
        _ => &[],
    };
    for (index, attr) in node.attributes.iter().enumerate() {
        ensure!(
            allowed.contains(&attr.name)
                && !node.attributes[..index].iter().any(|a| a.name == attr.name),
            "unsupported or repeated {} attribute {}",
            label(node.op),
            label(attr.name)
        );
    }
    Ok(())
}
