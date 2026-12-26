//! Single stages of the engine, to measure them. Only this project's own benchmarks need this, and it
//! changes with the engine's internals: there is no promise that a later version has any of it.
//!
//! [`FirstWindow`] is a transcription up to its first token, and [`load`] reads a model without the
//! rest of an engine. [`set_tail_policy`] and [`observe_windows`] are for comparing window
//! boundaries. For kernels, [`Compute::measure`] prepares all operands together
//! so that the shapes and layouts cannot disagree. The operands themselves stay private:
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
use std::path::Path;

use crate::{Engine, Frames, KernelLevel, Result, WeightFormat};

pub use crate::engine::FirstWindow;
pub use crate::kernels::MatrixError;
pub use crate::model::Model;
pub use kernel::{Kernel, Timed};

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
/// previews and retries by the caller. Recovery halves are internal to their parent.
pub fn observe_windows(engine: &mut Engine, observe: Option<fn(Frames, Frames, Frames)>) {
    engine.observe_window = observe;
}

/// Start, chosen span and depth of the pause in dB.
pub type CutObserver = fn(Frames, Frames, Option<f32>);

/// Called before decoding each window shortened by the tail policy, including forced cuts.
/// Depth is the 90th percentile of 10 ms powers over the remaining audio relative to the
/// mean power of the 200 ms centred on the cut. A quiet pause gives a positive depth,
/// silence gives positive infinity and an unusable reference or power gives `None`.
pub fn observe_cuts(engine: &mut Engine, observe: Option<CutObserver>) {
    engine.tail.observe_cut = observe;
}

/// Pack a model for the selected kernel level without starting a transcription.
pub fn load(
    path: &Path,
    compute: &Compute,
    encoder_weights: WeightFormat,
    decoder_weights: WeightFormat,
) -> Result<Model> {
    crate::loader::load(path, &compute.0, encoder_weights, decoder_weights)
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
