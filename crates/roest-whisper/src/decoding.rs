//! The search for the text of one window.

mod batch;
mod plan;
mod search;
mod segments;
#[cfg(test)]
mod tests;

use crate::cancel::Cancel;
use crate::error::Result;
use crate::kernels::Isa;
pub(crate) use crate::token_model::TOO_SHORT;
use crate::token_model::TokenModel;
pub use crate::token_model::Window;
use crate::token_model::scoring::{InvalidScores, Rules, index};
use crate::transcript::Segment;
use crate::vocab::Vocab;
#[cfg(test)]
use crate::{Error, TranscribeOptions};
use batch::Session;
pub(crate) use batch::decode_batch;
pub(crate) use plan::Plan;

/// Maximum candidate tokens verified in one causal pass.
const DRAFT_TOKENS: usize = 32;

/// The text of a window.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedWindow {
    pub(crate) report: crate::WindowReport,
    /// Empty if the window was judged to be silence. Times here are from the start of the window,
    /// not of the clip: the caller adds where the window starts.
    pub segments: Vec<Segment>,
    /// Every token of the chosen text, also if it was judged to be silence: text, timestamps and
    /// the end token if it came. Different tokens can give the same text, so a comparison with
    /// another engine needs these.
    pub tokens: Vec<u32>,
    /// Frames to move on before the next window starts.
    ///
    /// Always from 1 to [`Window::longest_advance`], so that a clip ends and no audio is skipped.
    /// If the model started a segment after a finished one, but did not finish it, this is where
    /// the finished one ends. The unfinished one is then not in `segments`, as the next window
    /// decodes it again. Otherwise this is the longest advance, even when the model chose
    /// the end token long before the audio ended. The engine checks for missed speech before
    /// moving on.
    pub advance: usize,
}

/// Finds the text of a window, including the retries of
/// [`TranscribeOptions::fallback`].
///
/// As whisper.cpp does by default, a text cannot begin with a blank or end at once, and a timestamp
/// it begins with is at most one second. Unlike there, a timestamp that ends a segment is always
/// later than its start, and no timestamp can be later than the audio the encoder saw
/// ([`Window::encoded`]). One that falls in the silence after the clip is allowed, and counts as the
/// end of the clip for segment times and for [`DecodedWindow::advance`].
///
/// A timestamp in the last 100 ms of the clip or after it ends the text, unless it is the first
/// token. If it ends a segment, what is left is too short for another. If it starts one, the model
/// is trusted that nothing is said between the segment before and this one.
///
/// A text that reaches a limit is kept as it is, including the token that reached it. That limit is
/// [`crate::Timing::max_tokens`], or having no room left to give the model the next token.
///
/// Log-probabilities are the model's own at every temperature, out of the tokens that could follow.
///
/// `window` must have encoded audio, and `model`
/// must know the tokens of `vocab` and allow as many beams as the search is wide.
#[cfg(test)]
pub(crate) fn decode_window(
    model: &mut dyn TokenModel,
    vocab: &Vocab,
    options: &TranscribeOptions,
    window: Window,
    cancel: Cancel<'_>,
) -> Result<DecodedWindow> {
    let plan = Plan::for_model(model, vocab, options.clone())?;
    decode_one(model, vocab, &plan, window, &[], cancel).map(|(text, _)| text)
}

pub(crate) fn decode_one(
    model: &mut dyn TokenModel,
    vocab: &Vocab,
    plan: &Plan,
    window: Window,
    draft: &[u32],
    cancel: Cancel<'_>,
) -> Result<(DecodedWindow, usize)> {
    let prompt = &plan.prompt;
    let mut tokens = std::borrow::Cow::Borrowed(prompt.tokens.as_slice());
    let len = prompt.tokens.len();
    let mut want = vec![len - 1, prompt.start];
    if !draft.is_empty() {
        // Only the first window of a preview receives a draft.
        tokens.to_mut().extend(
            draft
                .iter()
                .copied()
                .take(plan.draft_tokens)
                .take_while(|&id| vocab.special().is_text(id)),
        );
        want.extend(len..tokens.len());
    }
    model.prefill(&tokens, &want, cancel)?;
    let mut session = Session::new(model, vocab, plan, window)?;
    let mut step = session.verify(model, &tokens[len..], cancel)?;
    while !step.tokens.is_empty() {
        model.step(
            &step.parents,
            &step.tokens,
            &session.selections().collect::<Vec<_>>(),
            cancel,
        )?;
        step = session.next(model, cancel)?;
    }
    session.finish(vocab)
}

/// The probability of `token`, out of all tokens.
fn probability(isa: Isa, scores: &[f32], token: u32) -> std::result::Result<f32, InvalidScores> {
    let total = isa.log_sum_exp(scores);
    if total.is_finite() {
        Ok((scores[index(token)] - total).exp())
    } else {
        Err(InvalidScores)
    }
}
