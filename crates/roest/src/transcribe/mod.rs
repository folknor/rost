//! How røst transcribes audio. [`policy`] sets the search and audio context.
//! [`Cleaner`] transcribes a clip, filters its text and retries implausibly
//! long results. [`FinalText`] renders a recording made up of such pieces.

mod filter;
pub mod policy;
mod text;

pub use filter::{Cleaner, Note, preview_text};
#[cfg(feature = "live")]
pub(crate) use text::join;
pub use text::{FinalText, PieceText};
