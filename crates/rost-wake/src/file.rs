use anyhow::{Context, Result, ensure};
use rost_onnx::{Data, Graph, Model, data_type};

/// Only the two shared networks are fixed. Check the entire export, including
/// the order of axes, clipping constants and strides. As in rost-vad, blank
/// the weights in place so another training of the same network still loads.
/// The scalar constants are part of the computation. This identifies files
/// that have been compared with ONNX Runtime, not malicious modifications.
pub fn fixed<'a>(file: &'a [u8], expected: u64, name: &str) -> Result<Graph<'a>> {
    let graph = Model::read(file)?.graph;
    let mut blank = file.to_vec();
    for (_, t) in graph.tensors() {
        if t.data_type == data_type::FLOAT
            && t.shape.iter().any(|&d| d > 1)
            && let Data::Raw(bytes) = t.data
        {
            let start = bytes.as_ptr().addr() - file.as_ptr().addr();
            blank[start..start + bytes.len()].fill(0);
        }
    }
    // FNV-1a
    let found = blank.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    ensure!(
        found == expected,
        "unsupported {name} network ({found:#018x}), use the openWakeWord v0.5.1 file"
    );
    Ok(graph)
}

pub fn weights(graph: &Graph<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = graph
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    ensure!(
        t.shape == shape,
        "unexpected shape for {name}: {:?}, expected {shape:?}",
        t.shape
    );
    let values = t.floats()?;
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "non-finite weight in {name}"
    );
    Ok(values)
}
