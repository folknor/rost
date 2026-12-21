//! Wake word, recording and end of a dictation, from a stream of audio.
//!
//! With `live`, `Listener` follows dictations in 16 kHz mono audio. [`WakeWords`] hears
//! the wake, submit and cancel words, and [`EmbeddingExtractor`] feeds it.
//! Nothing here logs: an observer gets an [`Observation`] of each thing worth
//! reporting.

mod embedding;
#[cfg(feature = "live")]
mod listener;
mod observation;
#[cfg(feature = "live")]
mod recording;
mod words;

pub use crate::wake::Error;
pub use embedding::{EMBEDDING_DIM, Embedding, EmbeddingExtractor, ModelIdentity};
#[cfg(feature = "live")]
pub use listener::Listener;
#[cfg(feature = "live")]
pub(crate) use listener::{Event, RecordingHook};
#[cfg(all(feature = "live", test))]
pub(crate) use listener::{Script, lose, record};
pub use observation::{Observation, Role};
#[cfg(all(feature = "live", test))]
pub(crate) use recording::{Progress, Recording};
pub use words::{Heard, Score, WakeWords, Word};
