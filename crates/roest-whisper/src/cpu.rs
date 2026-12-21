//! The instructions and physical cores available to this process.

use std::num::NonZeroUsize;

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
/// Scalar needs no special instructions. Vector proofs can only be obtained
/// by asking this CPU which instructions it supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    Vector(VectorIsa),
}

/// Only the feature check below can construct the proof inside each variant.
/// Every vector entry requires one, including fused decoder reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorIsa {
    Avx(Avx),
    Avx2(Avx2),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Avx(());

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Avx2(());

impl Isa {
    /// The best this CPU has.
    pub fn detect() -> Self {
        [Level::Avx2, Level::Avx]
            .into_iter()
            .find_map(Self::new)
            .unwrap_or(Self::Scalar)
    }

    /// `level`, if this CPU has it. Lets tests and benchmarks run the kernels of older CPUs.
    pub fn new(level: Level) -> Option<Self> {
        if !supported(level) {
            return None;
        }
        Some(match level {
            Level::Scalar => Self::Scalar,
            Level::Avx => Self::Vector(VectorIsa::Avx(Avx(()))),
            Level::Avx2 => Self::Vector(VectorIsa::Avx2(Avx2(()))),
        })
    }

    /// Every one this CPU has, so that tests can compare them.
    #[cfg(test)]
    pub fn all() -> impl Iterator<Item = Self> {
        [Level::Scalar, Level::Avx, Level::Avx2]
            .into_iter()
            .filter_map(Self::new)
    }

    pub fn level(self) -> Level {
        match self {
            Self::Scalar => Level::Scalar,
            Self::Vector(VectorIsa::Avx(_)) => Level::Avx,
            Self::Vector(VectorIsa::Avx2(_)) => Level::Avx2,
        }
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

/// One thread per physical core where the topology is available, otherwise
/// one per logical CPU. A quota may allow less than the affinity mask does.
pub fn physical_cores() -> NonZeroUsize {
    let logical = std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status")
        && let Some(cores) = linux_cores(&status, |cpu| {
            std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            ))
            .ok()
        })
    {
        return cores.min(logical);
    }
    logical
}

/// Cores behind the CPUs in this process's affinity mask. Adapted from
/// oxinfer, see `THIRD-PARTY-NOTICES.md`.
#[cfg(any(target_os = "linux", test))]
fn linux_cores(status: &str, siblings: impl Fn(usize) -> Option<String>) -> Option<NonZeroUsize> {
    let allowed = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    let mut cores = std::collections::BTreeSet::new();
    for cpu in cpu_list(allowed)? {
        // CPUs on the same core list the same siblings.
        cores.insert(siblings(cpu)?);
    }
    NonZeroUsize::new(cores.len())
}

#[cfg(any(target_os = "linux", test))]
/// Parses the kernel's list format, such as `0-3,8`.
fn cpu_list(list: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in list.trim().split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        cpus.extend(first.parse::<usize>().ok()?..=last.parse().ok()?);
    }
    Some(cpus)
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

    #[test]
    fn affinity_counts_each_core_once_even_with_partial_sibling_sets() {
        let status = "Name:\twhisper\nCpus_allowed_list:\t0-2,5\n";
        let cores = linux_cores(status, |cpu| match cpu {
            0 => Some("0,4\n".into()),
            1 | 5 => Some("1,5\n".into()),
            2 => Some("2,6\n".into()),
            _ => panic!("CPU {cpu} outside affinity mask"),
        });
        assert_eq!(cores, NonZeroUsize::new(3));
        assert_eq!(
            linux_cores(status, |cpu| Some(cpu.to_string())),
            NonZeroUsize::new(4)
        );
    }

    #[test]
    fn cpu_lists_parse() {
        assert_eq!(cpu_list(" 0-2,5\n"), Some(vec![0, 1, 2, 5]));
        assert_eq!(cpu_list("x"), None);
        let all = std::thread::available_parallelism().expect("a CPU count");
        assert!(physical_cores() <= all);
    }
}
