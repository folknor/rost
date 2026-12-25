//! The instructions and physical cores available to this process.

use std::num::NonZeroUsize;

use crate::error::{Error, OptionError, Result};

/// The instructions the kernels are written for, from least to most.
///
/// Only x86_64 has vector kernels. Choosing a lower level does not lower the
/// CPU requirements of the compiled binary, even inside the selected kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum KernelLevel {
    /// Plain Rust, the reference for the others.
    Scalar,
    /// AVX, SSSE3 and SSE4.1 (Sandy Bridge). Products round before addition.
    /// Neither FMA nor F16C is required.
    Avx,
    /// AVX2 and FMA.
    Avx2,
}

impl KernelLevel {
    /// From least to most, whether or not this CPU has them.
    pub const ALL: [Self; 3] = [Self::Scalar, Self::Avx, Self::Avx2];

    /// The highest this CPU supports, which is what an engine uses if not told otherwise.
    pub fn detect() -> Self {
        Isa::detect().level()
    }

    /// The name to choose a level by, on a command line or in a config file.
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx => "avx",
            Self::Avx2 => "avx2",
        }
    }
}

/// Proof that this CPU has the instructions of a [`KernelLevel`].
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
        Self::all().next_back().expect("scalar is always supported")
    }

    /// `level`, if this CPU has it. Lets tests and benchmarks run the kernels of older CPUs.
    pub fn new(level: KernelLevel) -> Result<Self> {
        if !supported(level) {
            return Err(Error::Options(OptionError::UnsupportedLevel(level)));
        }
        Ok(match level {
            KernelLevel::Scalar => Self::Scalar,
            KernelLevel::Avx => Self::Vector(VectorIsa::Avx(Avx(()))),
            KernelLevel::Avx2 => Self::Vector(VectorIsa::Avx2(Avx2(()))),
        })
    }

    /// All levels this CPU supports, from least to most.
    pub fn all() -> impl DoubleEndedIterator<Item = Self> {
        KernelLevel::ALL
            .into_iter()
            .filter_map(|level| Self::new(level).ok())
    }

    pub fn level(self) -> KernelLevel {
        match self {
            Self::Scalar => KernelLevel::Scalar,
            Self::Vector(VectorIsa::Avx(_)) => KernelLevel::Avx,
            Self::Vector(VectorIsa::Avx2(_)) => KernelLevel::Avx2,
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn supported(level: KernelLevel) -> bool {
    let avx = || {
        is_x86_feature_detected!("avx")
            && is_x86_feature_detected!("ssse3")
            && is_x86_feature_detected!("sse4.1")
    };
    match level {
        KernelLevel::Scalar => true,
        KernelLevel::Avx => avx(),
        KernelLevel::Avx2 => {
            avx() && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn supported(level: KernelLevel) -> bool {
    level == KernelLevel::Scalar
}

/// One thread per physical core where the topology is available, otherwise
/// one per logical CPU. A quota may allow less than the affinity mask does.
pub fn physical_cores() -> NonZeroUsize {
    let logical = std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/thread-self/status")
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

/// Cores behind the CPUs in the loading thread's affinity mask. Adapted from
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

    /// The tests cover the levels this CPU has, so on a CPU with fewer than expected they
    /// pass with less tested. Where the level is known, `ROST_TEST_KERNEL_LEVEL` names the
    /// highest, and any other is an error.
    // This crate has no environment helper.
    #[allow(clippy::disallowed_methods)]
    #[test]
    fn the_best_level_is_detected() {
        assert_eq!(KernelLevel::ALL[0], KernelLevel::Scalar);
        assert!(KernelLevel::ALL.is_sorted_by(|a, b| a < b));
        let best = Isa::detect().level();
        for level in KernelLevel::ALL {
            assert_eq!(Isa::new(level).is_ok(), level <= best);
        }
        if let Some(expected) = std::env::var_os("ROST_TEST_KERNEL_LEVEL") {
            assert_eq!(best.name(), expected);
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
    fn siblings_in_the_loader_mask_can_share_one_of_the_main_threads_cores() {
        let siblings = |cpu| Some(format!("{},{}", cpu % 4, cpu % 4 + 4));
        let main = "Cpus_allowed_list:\t0-3";
        let loader = "Cpus_allowed_list:\t1,5";
        assert_eq!(linux_cores(main, siblings), NonZeroUsize::new(4));
        assert_eq!(linux_cores(loader, siblings), NonZeroUsize::new(1));
    }

    #[test]
    fn cpu_lists_parse() {
        assert_eq!(cpu_list(" 0-2,5\n"), Some(vec![0, 1, 2, 5]));
        assert_eq!(cpu_list("x"), None);
        let all = std::thread::available_parallelism().expect("a CPU count");
        assert!(physical_cores() <= all);
    }
}
