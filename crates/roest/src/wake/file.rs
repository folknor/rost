use std::path::Path;

use super::error::{Context, Result};
use crate::onnx::recognize::{KnownNetwork, ModelError, Recognize, finite_weight};
use crate::onnx::{Graph, data_type};

pub(super) fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).with_context(|| format!("Cannot read {}", path.display()))
}

/// Check the whole shared-network export. Only top-level raw FLOAT tensors
/// with a dimension greater than one have their payloads zeroed.
pub fn fixed<'a>(file: &'a [u8], expected: u64, name: &'static str) -> Result<Graph<'a>> {
    let (model, _) = Recognize {
        network: name,
        nested: false,
        known: &[KnownNetwork::new(expected, "openWakeWord v0.5.1")],
        blank: |_, tensor| {
            tensor.data_type == data_type::FLOAT && tensor.shape.iter().any(|&d| d > 1)
        },
    }
    .read(file)?;
    Ok(model.graph)
}

pub fn weights(graph: &Graph<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let tensor = graph
        .tensor(name)
        .ok_or_else(|| ModelError::MissingWeight(name.to_owned()))?;
    Ok(finite_weight(tensor, name, shape)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    #[test]
    fn fixed_exports_distinguish_unknown_networks_from_parse_errors() {
        let unknown = fixed(&[0x3a, 0], 0, "test").expect_err("unknown network");
        assert!(matches!(
            unknown.source().and_then(|source| source.downcast_ref::<ModelError>()),
            Some(ModelError::UnknownNetwork { supported, .. })
                if supported == &[KnownNetwork::new(0, "openWakeWord v0.5.1")]
        ));

        let damaged = fixed(&[0x3a, 1], 0, "test").expect_err("truncated file");
        assert!(matches!(
            damaged.source().and_then(|source| source.downcast_ref::<ModelError>()),
            Some(ModelError::Damaged(error)) if error.offset.is_some()
        ));
    }

    #[test]
    fn the_whole_chain_tells_each_cause_once() {
        let damaged = || fixed(&[0x3a, 1], 0, "test").map(|_| ());
        let error = damaged().expect_err("truncated file");
        let cause = error.source().expect("the model error").to_string();
        assert!(cause.contains("at byte"), "{cause}");
        let bare = format!("invalid wake word model: {cause}");
        assert_eq!(format!("{error:#}"), bare);
        let named = damaged().context("Cannot parse x").expect_err("the same");
        assert_eq!(format!("{named:#}"), format!("Cannot parse x: {bare}"));
    }
}
