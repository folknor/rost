//! The seam between the search for the best text and the network that scores it.

pub(crate) mod scoring;
mod window;

pub use scoring::{InvalidScores, Ranked, Selection};
pub use window::Window;

use crate::cancel::Cancel;
use crate::error::Result;

/// A row of the last model pass. A model can always supply raw scores.
pub enum Scored<'a> {
    Raw(&'a [f32]),
    Ranked(&'a std::result::Result<Ranked, InvalidScores>),
}

impl<'a> Scored<'a> {
    pub(crate) fn raw(self) -> &'a [f32] {
        match self {
            Self::Raw(scores) => scores,
            Self::Ranked(_) => unreachable!("raw scores requested"),
        }
    }
}

/// Continuations for one window. A finished window submits no rows.
#[derive(Default)]
pub(crate) struct Step {
    pub parents: Vec<usize>,
    pub tokens: Vec<u32>,
}

/// A model that continues several texts at once.
///
/// The search only needs this much of the decoder, so it can be tested with a scripted model.
///
/// The model holds a batch of live texts. [`Self::prefill`] replaces it with one, and each
/// [`Self::step`] replaces it with continuations of the ones that were live before. After an error
/// nothing is live, and only `prefill` may follow.
pub trait TokenModel {
    /// Use the same reductions for raw logits and for any scores consumed
    /// directly during a search step.
    fn reductions(&self) -> crate::kernels::Isa;

    /// The most tokens the model can be given per text, prompt included. The scores after the last
    /// of them are still good for choosing one more, which then cannot be continued.
    fn context_limit(&self) -> usize;

    /// The most texts that can be live.
    fn max_beams(&self) -> usize;

    /// Forgets every text and starts a single one with `prompt`. The audio stays, so decoding a
    /// window again needs no new encoding.
    ///
    /// Afterwards `scores(i)` holds raw logits for what follows position `want[i]`
    /// of the prompt. The positions can come in any order and repeat.
    ///
    /// Panics if the prompt is empty or longer than [`Self::context_limit`], or if a wanted
    /// position is outside it.
    fn prefill(&mut self, prompt: &[u32], want: &[usize], cancel: Cancel<'_>) -> Result<()>;

    /// Keep the first `len` tokens of the last prefill as one live text,
    /// discarding later positions, forks and logits. Requires a completed
    /// prefill and no interruption since. Each rewind permanently shortens
    /// the retained prompt until the next prefill.
    fn rewind(&mut self, len: usize);

    /// Replaces the live texts: text `i` becomes what text `parents[i]` was before this call,
    /// followed by `tokens[i]`. A parent can be used several times, or not at all.
    ///
    /// One request per new text. A rank request permits a fused product,
    /// while a raw request always gives the full unmodified distribution.
    ///
    /// Panics if the lengths differ, are zero or exceed [`Self::max_beams`], if a parent was not
    /// live, or if the texts are already at [`Self::context_limit`].
    fn step(
        &mut self,
        parents: &[usize],
        tokens: &[u32],
        requests: &[Selection<'_>],
        cancel: Cancel<'_>,
    ) -> Result<()>;

    /// What follows row `row` of the last prefill or step.
    fn scores(&self, row: usize) -> Scored<'_>;
}
