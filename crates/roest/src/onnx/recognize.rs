//! Checks an ONNX export against the requirements of a native network.

use std::fmt;

#[cfg(feature = "vad")]
use super::Graph;
use super::{Model, Tensor};

/// A failure to load a native network from ONNX.
#[derive(Debug)]
pub enum ModelError {
    Damaged(super::Error),
    UnknownNetwork {
        network: &'static str,
        fingerprint: u64,
        supported: Vec<(u64, &'static str)>,
    },
    MissingWeight(String),
    DuplicateWeight(String),
    Shape {
        name: String,
        found: Vec<usize>,
        expected: Vec<usize>,
    },
    NonFiniteWeight {
        name: String,
    },
    Missing16KhzGraph,
    FailedSilenceCheck,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Damaged(source) => write!(f, "damaged ONNX model: {source}"),
            Self::UnknownNetwork {
                network,
                fingerprint,
                supported,
            } => {
                write!(
                    f,
                    "unsupported {network} network (found {fingerprint:#018x}). Supported versions: "
                )?;
                for (index, (hash, version)) in supported.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{version} ({hash:#018x})")?;
                }
                Ok(())
            }
            Self::MissingWeight(name) => write!(f, "missing tensor {name}"),
            Self::DuplicateWeight(name) => write!(f, "more than one tensor matches {name}"),
            Self::Shape {
                name,
                found,
                expected,
            } => write!(f, "{name} has shape {found:?}, expected {expected:?}"),
            Self::NonFiniteWeight { name } => write!(f, "{name} has values that are not finite"),
            Self::Missing16KhzGraph => {
                f.write_str("the Silero model has no network for 16 kHz audio")
            }
            Self::FailedSilenceCheck => f.write_str("the Silero model failed on silence"),
        }
    }
}

impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Damaged(source) => Some(source),
            _ => None,
        }
    }
}

pub(crate) struct Recognize<'a> {
    pub network: &'static str,
    pub nested: bool,
    pub known: &'a [(u64, &'static str)],
    pub blank: fn(&str, &Tensor<'_>) -> bool,
}

impl Recognize<'_> {
    pub fn read<'a>(&self, bytes: &'a [u8]) -> Result<(Model<'a>, u64), ModelError> {
        let model = Model::read(bytes).map_err(ModelError::Damaged)?;
        let fingerprint = model
            .fingerprint(self.nested, self.blank)
            .map_err(ModelError::Damaged)?;
        if self.known.iter().any(|&(hash, _)| hash == fingerprint) {
            Ok((model, fingerprint))
        } else {
            Err(ModelError::UnknownNetwork {
                network: self.network,
                fingerprint,
                supported: self.known.to_vec(),
            })
        }
    }
}

#[cfg(feature = "vad")]
pub(crate) fn suffix_weight<'g, 'a>(
    graph: &'g Graph<'a>,
    suffix: &str,
) -> Result<&'g Tensor<'a>, ModelError> {
    // Exact graph names are already unique. Silero's suffixes need their own check.
    let mut matches = graph
        .tensors()
        .filter_map(|(name, tensor)| name.ends_with(suffix).then_some(tensor));
    match (matches.next(), matches.next()) {
        (Some(tensor), None) => Ok(tensor),
        (None, _) => Err(ModelError::MissingWeight(suffix.to_owned())),
        _ => Err(ModelError::DuplicateWeight(suffix.to_owned())),
    }
}

pub(crate) fn finite_weight(
    tensor: &Tensor<'_>,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, ModelError> {
    if tensor.shape != shape {
        return Err(ModelError::Shape {
            name: name.to_owned(),
            found: tensor.shape.clone(),
            expected: shape.to_vec(),
        });
    }
    let values = tensor.floats().map_err(ModelError::Damaged)?;
    if values.iter().all(|value| value.is_finite()) {
        Ok(values)
    } else {
        Err(ModelError::NonFiniteWeight {
            name: name.to_owned(),
        })
    }
}
