#[cfg(target_arch = "x86_64")]
pub use crate::cpu::{Avx, Avx2};
pub use crate::cpu::{Isa, VectorIsa};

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
