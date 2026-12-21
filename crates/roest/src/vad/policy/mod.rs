//! Decisions from frame scores, independent of the speech detector.

mod attempt;
mod clip;
mod cut;
mod endpoint;
mod threshold;

pub(super) use clip::scored_ranges;
pub use clip::{ClipOptions, speech_ranges};
pub use cut::{Cut, cut_point};
pub use endpoint::{End, EndpointOptions, Endpointer};
pub use threshold::{Threshold, Verdict};
