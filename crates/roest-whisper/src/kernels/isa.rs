pub use crate::cpu::{Avx, Avx2, Isa, Level, VectorIsa};

/// Both vector kernels read the same panels. Beam step tables always use rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Layout {
    Rows,
    Panels,
}

impl Isa {
    pub(super) fn layout(self) -> Layout {
        match self {
            Self::Scalar => Layout::Rows,
            Self::Vector(_) => Layout::Panels,
        }
    }
}

impl Level {
    /// From least to most, whether or not this CPU has them.
    pub const ALL: [Self; 3] = [Self::Scalar, Self::Avx, Self::Avx2];

    /// The name to choose a level by, on a command line or in a config file.
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx => "avx",
            Self::Avx2 => "avx2",
        }
    }
}
