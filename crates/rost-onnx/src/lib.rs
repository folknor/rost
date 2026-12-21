//! Reads what is in an ONNX file: its graphs, their nodes and their tensors.
//!
//! Nothing is run or interpreted. Programs that know a network use this to get its weights, and to
//! check that a file holds the network they know. `Constant` nodes stay nodes, and [`Graph::tensor`]
//! finds a value whichever way the file stores it.
//!
//! Everything borrows from the bytes of the file. What the reader does not know is skipped, as
//! protobuf prescribes. So a file can hold more than what is shown here, such as functions of its
//! own that change what a node means. Who depends on that must look at the bytes.
//!
//! The file is trusted to be the user's own choice. Damage gives an error, and memory use follows
//! from the bytes that are there rather than from sizes they claim.
//!
//! Some parts are adapted from another project. `THIRD-PARTY-NOTICES.md` in this crate has its
//! copyright notice, and has to go along with every copy.

mod graph;
mod tensor;
mod wire;

pub use graph::{Attribute, Graph, Model, Node, Opset, Value};
pub use tensor::{Data, Tensor, data_type};

use std::fmt;

/// Why a file cannot be used, for people to read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub message: String,
    pub kind: ErrorKind,
    /// Zero-based byte offset of the field, when available.
    pub offset: Option<usize>,
    /// Protobuf field numbers from the outermost message to the failing field.
    pub field_path: Vec<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    Invalid,
    NonFinite,
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)?;
        if let Some(offset) = self.offset {
            write!(f, " at byte {offset}")?;
        }
        if !self.field_path.is_empty() {
            write!(f, " (protobuf fields {:?})", self.field_path)?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {}

fn error<T>(what: impl Into<String>) -> Result<T> {
    Err(Error {
        message: what.into(),
        kind: ErrorKind::Invalid,
        offset: None,
        field_path: Vec::new(),
    })
}

/// FNV-1a over bytes, for reproducible fingerprints.
pub fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}
