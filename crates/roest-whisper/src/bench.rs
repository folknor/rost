//! Single stages of the engine, to measure them. Only this project's own benchmarks need this, and it
//! changes with the engine's internals: there is no promise that a later version has any of it.
//!
//! [`FirstWindow`] is a transcription up to its first token. [`set_tail_policy`] and
//! [`observe_windows`] are for comparing window boundaries. For kernels, [`Compute::measure`]
//! prepares all operands together so that the shapes and layouts cannot disagree.
//! The operands themselves stay private:
//!
//! ```compile_fail,E0432
//! use roest_whisper::bench::Rows;
//! ```
//!
//! ```compile_fail,E0432
//! use roest_whisper::bench::CacheShape;
//! ```

mod kernel;

use std::num::{NonZeroU32, NonZeroUsize};

use crate::{Engine, Frames, KernelLevel, Result};

pub use crate::engine::FirstWindow;
pub use crate::kernels::MatrixError;
pub use kernel::{Kernel, Timed};
pub(crate) use kernel::{clock, timed};

/// Compare the old boundaries (zero) with a strict threshold of 50, 100 or 300 frames.
/// Remainders of ten frames or fewer never trigger a cut.
/// With `force`, take the quietest point even if the pause or activity checks fail.
/// Applies to this engine's Recover transcriptions with Full or Fit context.
/// Returns false and leaves the policy unchanged for any other threshold.
#[must_use]
pub fn set_tail_policy(engine: &mut Engine, below: Frames, force: bool) -> bool {
    if !matches!(below.get(), 0 | 50 | 100 | 300) {
        return false;
    }
    engine.tail.below = below;
    engine.tail.force = force;
    true
}

/// For every completed ordinary window, report its start within the input, its real span
/// before padding, and how far it advanced. Runs on the transcribing thread, including for
/// previews and retries by the caller. Recovery halves are internal to their parent. A window
/// that a retry takes from the attempt before it is not decoded and not reported.
///
/// Unlike the question of a [`Cancel`](crate::Cancel), `observe` is called while the transcription has
/// its turn. It must neither use the engine nor wait for a thread that does.
pub fn observe_windows(engine: &mut Engine, observe: Option<fn(Frames, Frames, Frames)>) {
    engine.observe_window = observe;
}

/// A worker pool and a kernel level. Only fixed cases can supply work to this pool.
pub struct Compute(crate::kernels::Compute);

impl Compute {
    /// Refuses a level that this CPU does not support.
    pub fn with_level(level: KernelLevel, threads: NonZeroUsize) -> Result<Self> {
        crate::kernels::Compute::new(crate::cpu::Isa::new(level)?, threads).map(Self)
    }

    pub fn level(&self) -> KernelLevel {
        self.0.isa().level()
    }

    pub fn threads(&self) -> usize {
        self.0.threads()
    }

    /// Runs `kernel` `count` times in all, and times only those runs.
    pub fn measure(&self, kernel: Kernel, count: NonZeroU32) -> Result<Timed, MatrixError> {
        kernel::measure(kernel, count.get(), &self.0)
    }
}

#[test]
fn impossible_pool_size_is_refused_through_the_bench_api() {
    assert!(matches!(
        Compute::with_level(KernelLevel::Scalar, NonZeroUsize::MAX),
        Err(crate::Error::Threads { worker: 0, .. })
    ));
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecoderPanel {
    #[default]
    Standard,
    Four,
    Bytes,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EncoderPanel {
    #[default]
    Standard,
    Scratch16,
    Scratch8,
    Scratch4x16,
    Scratch8x8,
    Permanent,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Experiment {
    pub encoder: EncoderPanel,
    pub decoder: DecoderPanel,
    pub bands: Option<usize>,
    pub trace: bool,
    pub blocks: bool,
    pub measure: bool,
    pub adjacent: bool,
}

impl std::str::FromStr for Experiment {
    type Err = String;
    fn from_str(value: &str) -> std::result::Result<Self, String> {
        let mut settings = Self::default();
        for name in value.split(',') {
            match name {
                "default" if value == name => (),
                "four" if settings.decoder == DecoderPanel::Standard => {
                    settings.decoder = DecoderPanel::Four;
                }
                "bytes" if settings.decoder == DecoderPanel::Standard => {
                    settings.decoder = DecoderPanel::Bytes;
                }
                "scratch16" if settings.encoder == EncoderPanel::Standard => {
                    settings.encoder = EncoderPanel::Scratch16;
                }
                "scratch8" if settings.encoder == EncoderPanel::Standard => {
                    settings.encoder = EncoderPanel::Scratch8;
                }
                "scratch4x16" if settings.encoder == EncoderPanel::Standard => {
                    settings.encoder = EncoderPanel::Scratch4x16;
                }
                "scratch8x8" if settings.encoder == EncoderPanel::Standard => {
                    settings.encoder = EncoderPanel::Scratch8x8;
                }
                "permanent" if settings.encoder == EncoderPanel::Standard => {
                    settings.encoder = EncoderPanel::Permanent;
                }
                "band1" if settings.bands.is_none() => settings.bands = Some(1),
                "band2" if settings.bands.is_none() => settings.bands = Some(2),
                "band3" if settings.bands.is_none() => settings.bands = Some(3),
                "measure" if !settings.measure => settings.measure = true,
                "trace" if !settings.trace => settings.trace = true,
                "adjacent" if !settings.adjacent => settings.adjacent = true,
                "blocks" if !settings.blocks => settings.blocks = true,
                _ => return Err(format!("unknown or conflicting experiment {name}")),
            }
        }
        Ok(settings)
    }
}

impl Experiment {
    pub fn load(self, path: &std::path::Path, options: &crate::EngineOptions) -> Result<Engine> {
        Engine::experimental(path, options, self)
    }

    pub fn compute(self, level: KernelLevel, threads: NonZeroUsize) -> Result<Compute> {
        crate::kernels::Compute::configured(crate::cpu::Isa::new(level)?, threads, self)
            .map(Compute)
    }
}

mod trace;
pub use trace::{Trace, observe};
pub(crate) use trace::{projection, stage, window};

impl Compute {
    pub fn bands(&self, positions: usize) -> Vec<Vec<usize>> {
        self.0.partition(positions)
    }
}

pub use crate::engine::{MelTiming, PromptTiming, prefill, spectrogram};

impl std::fmt::Display for Experiment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut flags = Vec::new();
        match self.decoder {
            DecoderPanel::Standard => (),
            DecoderPanel::Four => flags.push("four"),
            DecoderPanel::Bytes => flags.push("bytes"),
        }
        match self.encoder {
            EncoderPanel::Standard => (),
            EncoderPanel::Scratch16 => flags.push("scratch16"),
            EncoderPanel::Scratch8 => flags.push("scratch8"),
            EncoderPanel::Scratch4x16 => flags.push("scratch4x16"),
            EncoderPanel::Scratch8x8 => flags.push("scratch8x8"),
            EncoderPanel::Permanent => flags.push("permanent"),
        }
        let band;
        if let Some(n) = self.bands {
            band = format!("band{n}");
            flags.push(&band);
        }
        for (set, name) in [
            (self.adjacent, "adjacent"),
            (self.blocks, "blocks"),
            (self.trace, "trace"),
            (self.measure, "measure"),
        ] {
            if set {
                flags.push(name);
            }
        }
        if flags.is_empty() {
            flags.push("default");
        }
        f.write_str(&flags.join(","))
    }
}

#[test]
fn selections_compose_and_refuse_conflicts() {
    for name in [
        "default",
        "four,scratch16,band2,adjacent,blocks,trace",
        "bytes,permanent,measure",
        "scratch8x8,band3",
        "scratch4x16,band1",
        "scratch8",
    ] {
        assert_eq!(
            name.parse::<Experiment>()
                .expect("valid settings")
                .to_string(),
            name
        );
    }
    for name in [
        "",
        "four,bytes",
        "scratch16,permanent",
        "band1,band3",
        "default,trace",
        "unknown",
    ] {
        assert!(name.parse::<Experiment>().is_err());
    }
}
