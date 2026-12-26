//! Reads what is in an ONNX file: its graphs, their nodes and their tensors.
//!
//! Nothing is run or interpreted. Programs that know a network use this to get its weights, and to
//! check that a file holds the network they know. `Constant` nodes stay nodes, and [`Graph::tensor`]
//! finds a value whichever way the file stores it.
//!
//! Names and raw tensors borrow the file bytes. What the reader does not know is skipped, as
//! protobuf prescribes. So a file can hold more than what is shown here, such as functions of its
//! own that change what a node means. Who depends on that must look at the bytes.
//!
//! The file is trusted to be the user's own choice. Files are limited to 16 MiB.
//! Graph vectors share a 32 MiB budget. Name indexes and decoded weights are separate.
//!
//! Some parts are adapted from another project. `THIRD-PARTY-NOTICES.md` in this crate has its
//! copyright notice, and has to go along with every copy.

mod graph;
mod interface;
pub(crate) mod recognize;
mod tensor;
mod wire;

pub use graph::{Graph, Model, Node, Value};
pub use interface::ValueInfo;
pub use tensor::{Data, Tensor, data_type};

use std::fmt;

/// Why a file cannot be used, for people to read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub message: String,
    /// Zero-based byte offset of the field, when available.
    pub offset: Option<usize>,
    /// Protobuf field numbers from the outermost message to the failing field.
    pub field_path: Vec<u64>,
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
        offset: None,
        field_path: Vec::new(),
    })
}

// Installed Silero and wake networks are under 3 MiB. Bound the file and
// the decoded graph separately: a two-byte field can create a whole node.
pub(crate) const MAX_BYTES: usize = 16 << 20;
const MAX_RANK: usize = 32;

struct Budget {
    base: usize,
    left: usize,
}

impl Budget {
    fn new(file: &[u8]) -> Self {
        Self {
            base: file.as_ptr().addr(),
            left: 32 << 20,
        }
    }

    // Charge vector capacity, including slack. Don't refund discarded
    // fields: replacing the same message repeatedly still costs work.
    fn push<T>(&mut self, to: &mut Vec<T>, value: T) -> Result<()> {
        if to.len() == to.capacity() {
            let extra = to.capacity().max(1);
            if extra > self.left / size_of::<T>() {
                return error("ONNX graph exceeds the allocation budget");
            }
            self.left -= extra * size_of::<T>();
            if to.try_reserve_exact(extra).is_err() {
                return error("cannot allocate ONNX graph");
            }
        }
        to.push(value);
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn low_byte(value: u64) -> u8 {
    value.to_le_bytes()[0]
}

#[cfg(test)]
pub(crate) fn field(number: u64, content: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for mut value in [number << 3 | 2, content.len() as u64] {
        while value > 127 {
            bytes.push(low_byte(value) | 0x80);
            value /= 128;
        }
        bytes.push(low_byte(value));
    }
    bytes.extend(content);
    bytes
}
