//! The search for the text of one window.

mod batch;
mod draft;
mod plan;
mod search;
mod segments;
#[cfg(test)]
mod tests;

use crate::Frames;
use crate::cancel::Cancel;
use crate::error::Result;
use crate::kernels::Isa;
use crate::report::WindowSegment;
use crate::token_model::TokenModel;
pub use crate::token_model::Window;
use crate::token_model::scoring::{InvalidScores, Rules, index};
use crate::vocab::Vocab;
#[cfg(test)]
use crate::{Error, TranscribeOptions};
use batch::Session;
pub(crate) use batch::{PairError, decode_pair};
pub(crate) use draft::Draft;
pub(crate) use plan::Plan;
#[cfg(test)]
pub(crate) use segments::cut;

/// The text of a window.
#[derive(Clone, PartialEq)]
pub(crate) struct DecodedWindow {
    pub report: crate::WindowReport,
    /// Empty if the window was judged to be silence.
    pub segments: Vec<WindowSegment>,
    /// Every token of the chosen text, also if it was judged to be silence: text, timestamps and
    /// the end token if it came. A preview makes its next [`Draft`] of them.
    pub tokens: Vec<u32>,
    /// How far to move on before the next window starts.
    ///
    /// Always from one frame to [`Window::longest_advance`], so that a clip ends and no audio is skipped.
    /// If the model started a segment after a finished one, but did not finish it, this is where
    /// the finished one ends. The unfinished one is then not in `segments`, as the next window
    /// decodes it again. Otherwise this is the longest advance, even when the model chose
    /// the end token long before the audio ended. The engine checks for missed speech before
    /// moving on.
    pub advance: Frames,
}

/// How many tokens there are but not which, since they spell what was said.
impl std::fmt::Debug for DecodedWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodedWindow")
            .field("report", &self.report)
            .field("segments", &self.segments)
            .field("token_count", &self.tokens.len())
            .field("advance", &self.advance)
            .finish()
    }
}

/// Calls [`decode_one`] with an empty draft for tests.
#[cfg(test)]
pub(crate) fn decode_window(
    model: &mut dyn TokenModel,
    vocab: &Vocab,
    options: &TranscribeOptions,
    window: Window,
    cancel: Cancel<'_>,
) -> Result<DecodedWindow> {
    let plan = Plan::for_model(model, vocab, options.clone())?;
    decode_one(model, vocab, &plan, window, &Draft::default(), cancel)
}

/// Finds the text of a window, including the retries of
/// [`crate::TranscribeOptions::fallback`].
/// The draft never changes the text, just how many passes it takes.
/// Only a preview has one that is not empty.
///
/// As whisper.cpp does by default, a text cannot begin with a blank or end at once, and a timestamp
/// it begins with is at most one second. Unlike there, a timestamp that ends a segment is always
/// later than its start, and no timestamp can be later than the audio the encoder saw
/// ([`Window::length`]). An earlier planned cut acts as the local clip end. A timestamp in the
/// silence after that end is allowed and counts as the end for segment times and advance.
///
/// A timestamp leaving at most 100 ms before the local clip end stops the text, unless it is the
/// first token. If it ends a segment, what is left is too short for another. If it starts one,
/// the whole window advances, subject to the same recovery check as the end token.
///
/// A text that reaches a limit is kept as it is, including the token that reached it. That limit is
/// [`crate::Timing::max_tokens`], or having no room left to give the model the next token.
///
/// Log-probabilities are the model's own at every temperature, out of the tokens that could follow.
///
/// `window` must have encoded audio, and `model`
/// must know the tokens of `vocab` and allow as many beams as the search is wide.
pub(crate) fn decode_one<M: TokenModel + ?Sized>(
    model: &mut M,
    vocab: &Vocab,
    plan: &Plan,
    window: Window,
    draft: &Draft,
    cancel: Cancel<'_>,
) -> Result<DecodedWindow> {
    let speculation = draft.open(model, plan, cancel)?;
    let mut session = Session::new(model, vocab, plan, window, speculation)?;
    loop {
        let step = session.next(cancel)?;
        if step.is_idle() {
            break;
        }
        step.run(cancel)?;
    }
    session.finish()
}

/// The probability of `token`, out of all tokens.
fn probability(isa: Isa, scores: &[f32], token: u32) -> std::result::Result<f32, InvalidScores> {
    let total = isa.log_mass(scores);
    if total.is_finite() {
        Ok(total.probability(scores[index(token)]))
    } else {
        Err(InvalidScores)
    }
}
