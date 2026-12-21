//! Wake word, recording and end of a dictation, from a stream of audio.
//!
//! [`Listener`] turns 16 kHz mono audio into [`Event`]s. [`WakeWords`] hears
//! the wake, submit and cancel words, and [`EmbeddingExtractor`] feeds it.
//! Nothing here logs: an observer gets an [`Observation`] of each thing worth
//! reporting.

mod embedding;
mod listener;
mod observation;
mod words;

pub use crate::wake::Error;
pub use embedding::{EMBEDDING_DIM, Embedding, EmbeddingExtractor, ModelIdentity};
#[cfg(feature = "live")]
pub(crate) use listener::RecordingHook;
pub use listener::{Event, Listener};
#[cfg(all(feature = "live", test))]
pub(crate) use listener::{Script, lose, record};
pub use observation::{Observation, Role};
pub use words::{Heard, Score, WakeWords, Word};
