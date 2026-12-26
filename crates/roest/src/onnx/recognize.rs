//! Checks an ONNX export against the requirements of a native network.

use std::fmt;

use crate::diagnostic::name as label;

#[cfg(feature = "vad")]
use super::Graph;
use super::{Model, Tensor};

/// Identifies a network export with selected weight payloads blanked.
/// This differs from a digest of the complete model file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fingerprint(pub u64);

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// A network export accepted by a native implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KnownNetwork {
    pub fingerprint: Fingerprint,
    pub label: &'static str,
}

impl KnownNetwork {
    pub(crate) const fn new(hash: u64, label: &'static str) -> Self {
        Self {
            fingerprint: Fingerprint(hash),
            label,
        }
    }
}

/// A failure to load a native network from ONNX. A damaged model retains
/// the parser error as its source. Alternate display includes that source.
#[derive(Debug)]
pub enum ModelError {
    Damaged(super::Error),
    UnknownNetwork {
        network: &'static str,
        fingerprint: Fingerprint,
        supported: Vec<KnownNetwork>,
    },
    MissingWeight(String),
    DuplicateWeight(String),
    Shape {
        offset: usize,
        name: String,
        found: Vec<usize>,
        expected: Vec<usize>,
    },
    NonFiniteWeight {
        offset: usize,
        name: String,
    },
    /// The matrix of the Fourier transform is not the one that the code stands in for.
    UnknownBasis(String),
    Missing16KhzGraph,
    FailedSilenceCheck,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Damaged(_) => {
                f.write_str("damaged ONNX model")?;
                if f.alternate() {
                    crate::diagnostic::sources(self, f)?;
                }
                Ok(())
            }
            Self::UnknownNetwork {
                network,
                fingerprint,
                supported,
            } => {
                write!(
                    f,
                    "unsupported {network} network (found {fingerprint}). Supported versions: "
                )?;
                for (index, known) in supported.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{} ({})", known.label, known.fingerprint)?;
                }
                Ok(())
            }
            Self::MissingWeight(name) => write!(f, "missing tensor {}", label(name)),
            Self::DuplicateWeight(name) => {
                write!(f, "more than one tensor matches {}", label(name))
            }
            Self::Shape {
                offset,
                name,
                found,
                expected,
            } => write!(
                f,
                "{} at byte {offset} has shape {found:?}, expected {expected:?}",
                label(name)
            ),
            Self::NonFiniteWeight { name, offset } => {
                write!(
                    f,
                    "{} at byte {offset} has values that are not finite",
                    label(name)
                )
            }
            Self::UnknownBasis(name) => write!(
                f,
                "{} is not the Fourier transform of a supported version",
                label(name)
            ),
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
            Self::Damaged(error) => Some(error),
            _ => None,
        }
    }
}

pub(crate) struct Recognize<'a> {
    pub network: &'static str,
    pub nested: bool,
    pub known: &'a [KnownNetwork],
    pub blank: fn(&str, &Tensor<'_>) -> bool,
}

impl Recognize<'_> {
    pub fn read<'a>(&self, bytes: &'a [u8]) -> Result<(Model<'a>, Fingerprint), ModelError> {
        let model = Model::read(bytes).map_err(ModelError::Damaged)?;
        let fingerprint = model
            .fingerprint(self.nested, self.blank)
            .map_err(ModelError::Damaged)?;
        if self
            .known
            .iter()
            .any(|known| known.fingerprint == fingerprint)
        {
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
            offset: tensor.offset,
            name: name.to_owned(),
            found: tensor.shape.clone(),
            expected: shape.to_vec(),
        });
    }
    let values = tensor.floats(name).map_err(ModelError::Damaged)?;
    if values.iter().all(|value| value.is_finite()) {
        Ok(values)
    } else {
        Err(ModelError::NonFiniteWeight {
            offset: tensor.offset,
            name: name.to_owned(),
        })
    }
}

/// Identifies the values of a Fourier basis, however they are stored. The code computes the transform
/// itself, so another basis with the same shape would go unheard.
pub(crate) fn basis_digest(parts: &[&[f32]]) -> u64 {
    let values = parts.iter().copied().flatten();
    crate::fnv1a(values.flat_map(|value| value.to_le_bytes()))
}
