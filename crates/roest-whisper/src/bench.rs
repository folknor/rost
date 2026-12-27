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
mod trace;

use std::num::{NonZeroU32, NonZeroUsize};

use crate::{Engine, Frames, KernelLevel, Result};

pub use crate::engine::{FirstWindow, MelTiming, PromptTiming, prefill, spectrogram};
pub use crate::kernels::MatrixError;
pub use kernel::{Kernel, Timed};
pub(crate) use kernel::{clock, timed};
pub use trace::{Trace, observe};
pub(crate) use trace::{projection, stage, window};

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
