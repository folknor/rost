use std::path::Path;

use super::error::{Context, Result};
use crate::onnx::recognize::{KnownNetwork, ModelError, Recognize, finite_weight};
use crate::onnx::{Graph, data_type};

pub(super) fn load<T>(path: &Path, parse: fn(&[u8]) -> Result<T>) -> Result<T> {
    let bytes = crate::input::read(path, crate::onnx::MAX_BYTES)
        .with_context(|| format!("Cannot read {}", crate::diagnostic::path(path)))?;
    parse(&bytes).with_context(|| format!("Cannot parse {}", crate::diagnostic::path(path)))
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
    fn missing_file_keeps_its_io_error_and_escapes_the_path() {
        let error = load(Path::new("missing\nmodel"), |_| Ok(())).expect_err("missing");
        assert_eq!(error.to_string(), "Cannot read missing\\nmodel");
        let cause = error.source().expect("I/O");
        assert!(cause.is::<std::io::Error>());
        assert_eq!(format!("{error:#}"), format!("{error}: {cause}"));
    }

    #[test]
    fn the_whole_chain_tells_each_cause_once() {
        let damaged = || fixed(&[0x3a, 1], 0, "test").map(|_| ());
        let error = damaged().expect_err("truncated file");
        let model = error.source().expect("the model error");
        let parser = model.source().expect("the parser error");
        assert!(parser.is::<crate::onnx::Error>());
        let cause = format!("{model}: {parser}");
        assert!(cause.contains("at byte"), "{cause}");
        let bare = format!("invalid wake word model: {cause}");
        assert_eq!(format!("{error:#}"), bare);
        let named = damaged().context("Cannot parse x").expect_err("the same");
        assert_eq!(format!("{named:#}"), format!("Cannot parse x: {bare}"));
    }
}
