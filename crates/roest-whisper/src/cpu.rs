//! The instructions and physical cores available to this process.

use std::num::NonZeroUsize;

use crate::error::{Error, OptionError, Result};

// One row per vector level, in increasing order. The same feature tokens
// guard proof construction here and enable instructions in simd::entry.
macro_rules! vector_levels {
    (@base [$($base:tt),+] $emit:ident $($context:tt)*) => {
        $emit! {
            $($context)*
            /// AVX, SSSE3 and SSE4.1 (Sandy Bridge). Products round before addition.
            /// Neither FMA nor F16C is required.
            Avx avx [$($base),+],
            /// AVX2 and FMA in addition to the AVX level.
            Avx2 avx2 [$($base,)+ "avx2", "fma"],
        }
    };
    ($emit:ident $($context:tt)*) => {
        $crate::cpu::vector_levels! { @base ["avx", "ssse3", "sse4.1"] $emit $($context)* }
    };
}
pub(crate) use vector_levels;

macro_rules! define_levels {
    ($($(#[$doc:meta])* $level:ident $name:ident [$($feature:tt),+],)+) => {
        /// The instructions the kernels are written for, from least to most.
        ///
        /// Only x86_64 has vector kernels. Choosing a lower level does not lower the
        /// CPU requirements of the compiled binary, even inside the selected kernel.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        pub enum KernelLevel {
            /// Plain Rust, the reference for the others.
            Scalar,
            $($(#[$doc])* $level,)+
        }

        impl KernelLevel {
            /// From least to most, whether or not this CPU has them.
            pub const ALL: [Self; 1 + [$(stringify!($name)),+].len()] =
                [Self::Scalar, $(Self::$level),+];

            /// The name to choose a level by, on a command line or in a config file.
            pub fn name(self) -> &'static str {
                match self {
                    Self::Scalar => "scalar",
                    $(Self::$level => stringify!($name),)+
                }
            }
        }

        /// Every vector entry requires a proof issued by the feature check below.
        #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum VectorIsa {
            $($level($level),)+
        }

        $(
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub struct $level(());
        )+

        impl Isa {
            /// `level`, if this CPU has it. Tests and benchmarks can request older kernels.
            pub fn new(level: KernelLevel) -> Result<Self> {
                match level {
                    KernelLevel::Scalar => Ok(Self::Scalar),
                    $(
                        #[cfg(target_arch = "x86_64")]
                        KernelLevel::$level if $(is_x86_feature_detected!($feature))&&+ =>
                            Ok(Self::Vector(VectorIsa::$level($level(())))),
                    )+
                    _ => Err(Error::Options(OptionError::UnsupportedLevel(level))),
                }
            }

            pub fn level(self) -> KernelLevel {
                match self {
                    Self::Scalar => KernelLevel::Scalar,
                    $(Self::Vector(VectorIsa::$level(_)) => KernelLevel::$level,)+
                }
            }
        }
    };
}
vector_levels!(define_levels);

impl KernelLevel {
    /// The highest this CPU supports, which is what an engine uses if not told otherwise.
    pub fn detect() -> Self {
        Isa::detect().level()
    }
}

/// Proof that this CPU has the instructions of a [`KernelLevel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    Vector(VectorIsa),
}

impl Isa {
    /// The best this CPU has.
    pub fn detect() -> Self {
        Self::all().next_back().expect("scalar is always supported")
    }

    /// All levels this CPU supports, from least to most.
    pub fn all() -> impl DoubleEndedIterator<Item = Self> {
        KernelLevel::ALL
            .into_iter()
            .filter_map(|level| Self::new(level).ok())
    }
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
            assert_eq!(
                Isa::new(level).map(Isa::level).ok(),
                (level <= best).then_some(level)
            );
        }
        if let Some(expected) = std::env::var_os("ROST_TEST_KERNEL_LEVEL") {
            assert_eq!(best.name(), expected);
        } else {
            assert!(
                std::env::var_os("GITHUB_ACTIONS").is_none(),
                "set ROST_TEST_KERNEL_LEVEL for this runner"
            );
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
