//! Wake word, recording and end of a dictation, from a stream of audio.
//!
//! With `live`, `Listener` follows dictations in 16 kHz mono audio. [`WakeWords`] hears
//! the wake, submit and cancel words, and [`crate::wake::FrontEnd`] feeds it.
//! Nothing here logs: an observer gets an [`Observation`] of each thing worth
//! reporting.

#[cfg(feature = "live")]
mod listener;
#[cfg(feature = "live")]
mod masked;
mod observation;
mod outcome;
#[cfg(feature = "live")]
mod recording;
mod roles;
mod words;

pub use crate::wake::{Error, Score, Word};
#[cfg(feature = "live")]
pub use listener::Listener;
#[cfg(feature = "live")]
pub(crate) use listener::{Listening, RecordingHook};
pub use observation::{Classification, Observation, WordObservation};
pub use outcome::{DictationId, Dropped, Kept, Lost, SubmitWord, WordKept};
#[cfg(all(feature = "live", test))]
pub(crate) use recording::{Progress, Recording};
pub use roles::{Role, Roles, Words};
pub use words::{Heard, WakeWords};
