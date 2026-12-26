//! From a clip to clean text. [`policy`] sets the search and audio context.
//! [`Cleaner`] transcribes a clip, filters its text and retries implausibly
//! long results. [`FinalText`] renders a recording made up of such pieces.

mod error;
mod filter;
pub mod policy;
mod prompt;
mod text;

pub use error::Error;
pub use filter::{Cleaned, Cleaner, Note, preview_text};
pub use prompt::{MAX_PROMPT_BYTES, PromptError, raw_prompt, vocabulary};
pub use text::{FinalText, PieceText, join};
