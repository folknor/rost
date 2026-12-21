/// Vector instructions, from least to most.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// Plain Rust, the reference for the others.
    Scalar,
    /// AVX for floats, and 128-bit SSSE3 and SSE4.1 for integers: Sandy Bridge. There is no FMA and
    /// no conversion from half precision.
    Avx,
    /// AVX2 and FMA.
    Avx2,
}

/// Proof that this CPU has the instructions of a [`Level`].
///
/// There is no other way to get one than to ask the CPU, so kernels can use it as the reason why
/// calling them is safe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Isa(Level);

impl Isa {
    /// The best this CPU has.
    pub fn detect() -> Self {
        [Level::Avx2, Level::Avx]
            .into_iter()
            .find_map(Self::new)
            .unwrap_or(Self(Level::Scalar))
    }

    /// `level`, if this CPU has it. Lets tests and benchmarks run the kernels of older CPUs.
    pub fn new(level: Level) -> Option<Self> {
        supported(level).then_some(Self(level))
    }

    /// Every one this CPU has, so that tests can compare them.
    #[cfg(test)]
    pub fn all() -> impl Iterator<Item = Self> {
        [Level::Scalar, Level::Avx, Level::Avx2]
            .into_iter()
            .filter_map(Self::new)
    }

    pub fn level(self) -> Level {
        self.0
    }
}

#[cfg(target_arch = "x86_64")]
fn supported(level: Level) -> bool {
    let avx = || {
        is_x86_feature_detected!("avx")
            && is_x86_feature_detected!("ssse3")
            && is_x86_feature_detected!("sse4.1")
    };
    match level {
        Level::Scalar => true,
        Level::Avx => avx(),
        Level::Avx2 => avx() && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn supported(level: Level) -> bool {
    level == Level::Scalar
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_best_level_is_detected() {
        let best = Isa::detect().level();
        for level in [Level::Scalar, Level::Avx, Level::Avx2] {
            assert_eq!(Isa::new(level).is_some(), level <= best);
        }
    }
}
