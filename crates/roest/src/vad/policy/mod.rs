//! Decisions from frame scores, independent of the speech detector.

use std::time::Duration;

use crate::vad::Frames;

mod attempt;
mod clip;
mod cut;
mod endpoint;
mod threshold;

pub(super) use clip::scored_ranges;
pub use clip::{ClipOptions, speech_ranges};
pub use cut::{Cut, cut_point};
#[cfg(feature = "live")]
pub(crate) use cut::{CutSearch, MIN_PAUSE};
pub use endpoint::{End, EndpointOptions, Endpointer};
pub use threshold::{Threshold, Verdict};

/// A limit in whole frames. One of zero would be met before any audio came.
fn at_least_one(time: Duration) -> Frames {
    Frames::floor(time).max(Frames::ONE)
}
