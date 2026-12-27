pub mod rost;
#[cfg(feature = "comparison")]
pub mod whisper_cpp;

use std::num::{NonZeroU16, NonZeroU32};
use std::path::Path;
use std::time::Duration;

pub struct Run<'a> {
    pub model: &'a Path,
    pub threads: NonZeroU16,
    pub passes: NonZeroU32,
}

pub struct Outcome {
    pub traces: Vec<roest_whisper::bench::Trace>,
    pub load: Duration,
    /// Each from a fresh state to the finished text.
    pub passes: Vec<Duration>,
    /// What each pass heard, before any of røst's filters.
    pub text: Option<String>,
    pub threads_used: Option<usize>,
    pub work: Option<roest_whisper::Work>,
    /// Which build of the engine this is, and the instructions it uses.
    pub build: String,
}
