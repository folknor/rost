use crate::error::{Context, Result, ensure};
use crate::onnx::{Graph, Model, data_type};

/// Check the whole shared-network export. Only top-level raw FLOAT tensors
/// with a dimension greater than one have their payloads zeroed.
pub fn fixed<'a>(file: &'a [u8], expected: u64, name: &str) -> Result<Graph<'a>> {
    let model = Model::read(file)?;
    let found = model.fingerprint(false, |_, tensor| {
        tensor.data_type == data_type::FLOAT && tensor.shape.iter().any(|&d| d > 1)
    })?;
    ensure!(
        found == expected,
        "unsupported {name} network (found {found:#018x}, expected {expected:#018x}), use the openWakeWord v0.5.1 file"
    );
    Ok(model.graph)
}

pub fn weights(graph: &Graph<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    Ok(graph
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?
        .finite_floats(name, shape)?)
}
