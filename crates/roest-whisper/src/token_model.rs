//! The seam between the search for the best text and the network that scores it.

pub(crate) mod scoring;
mod window;

pub use scoring::{Answer, InvalidScores, Ranked, Selection};
pub use window::Window;

use crate::cancel::Cancel;
use crate::error::Result;

/// A new text: live text `parent` followed by `token`, and what is asked about what comes next.
#[derive(Clone, Copy)]
pub struct Row<'a> {
    pub parent: usize,
    pub token: u32,
    pub selection: Selection<'a>,
}

/// What is asked about the token after one position of a prompt.
#[derive(Clone, Copy)]
pub struct Want<'a> {
    pub position: usize,
    pub selection: Selection<'a>,
}

/// What one window has for a pass of the model.
pub enum Feed<'a> {
    /// Forgets every text and starts a single one. The audio stays, so decoding a window again needs
    /// no new encoding.
    ///
    /// Answer `i` is to `want[i]`. The positions can come in any order, and several questions can be
    /// about the same one.
    Prompt {
        tokens: &'a [u32],
        want: &'a [Want<'a>],
    },
    /// Replaces the live texts with these. A parent can be used several times, or not at all. Answer
    /// `i` is to what row `i` here asks.
    ///
    /// A window that is finished has none, and a batch leaves it alone.
    /// All parents belong to the preceding pass. Predicting descendants here
    /// would displace competing parents, unlike checking a single draft in order.
    Rows(Vec<Row<'a>>),
    /// Continue the sole text in order. Every position asks the same question, as it can
    /// when all the new tokens are words. Answer `i` is for the position after token `i`.
    Extend {
        tokens: Vec<u32>,
        selection: Selection<'a>,
    },
}

impl<'a> Feed<'a> {
    pub fn is_idle(&self) -> bool {
        matches!(self, Self::Rows(rows) if rows.is_empty())
    }

    /// How many tokens go through the layers.
    pub fn tokens(&self) -> usize {
        match self {
            Self::Prompt { tokens, .. } => tokens.len(),
            Self::Extend { tokens, .. } => tokens.len(),
            Self::Rows(rows) => rows.len(),
        }
    }

    /// Token `i`, and how many new ones come before it in its text.
    pub fn token(&self, i: usize) -> (u32, usize) {
        match self {
            Self::Prompt { tokens, .. } => (tokens[i], i),
            Self::Extend { tokens, .. } => (tokens[i], i),
            Self::Rows(rows) => (rows[i].token, 0),
        }
    }

    /// How many questions it has.
    pub fn requests(&self) -> usize {
        match self {
            Self::Prompt { want, .. } => want.len(),
            Self::Extend { tokens, .. } => tokens.len(),
            Self::Rows(rows) => rows.len(),
        }
    }

    /// Question `i`, and the token whose successor it is about.
    pub fn request(&self, i: usize) -> (usize, Selection<'a>) {
        match self {
            Self::Prompt { want, .. } => (want[i].position, want[i].selection),
            Self::Extend { selection, .. } => (i, *selection),
            Self::Rows(rows) => (i, rows[i].selection),
        }
    }
}

/// What a window has for a pass, tied to the model with its audio and its texts. Rows of two windows
/// can look alike, so they stay together with their model from the search to the pass.
#[must_use]
pub struct Submission<'a, M: ?Sized> {
    model: &'a mut M,
    feed: Feed<'a>,
}

impl<'a, M: TokenModel + ?Sized> Submission<'a, M> {
    pub fn new(model: &'a mut M, feed: Feed<'a>) -> Self {
        Self { model, feed }
    }

    /// The window is finished.
    pub fn is_idle(&self) -> bool {
        self.feed.is_idle()
    }

    /// A pass for this window alone.
    pub fn run(self, cancel: Cancel<'_>) -> Result<()> {
        self.model.run(self.feed, cancel)
    }

    /// Only for a model that takes several windows through one pass.
    pub fn into_parts(self) -> (&'a mut M, Feed<'a>) {
        (self.model, self.feed)
    }
}

/// A model that continues several texts at once.
///
/// The search only needs this much of the decoder, so it can be tested with a scripted model.
///
/// The model holds a batch of live texts, and each [`Self::run`] replaces it. After an error nothing
/// is live, and only a prompt may follow.
pub trait TokenModel {
    /// Use the same reductions for raw logits and for any scores consumed
    /// directly during a search step.
    fn reductions(&self) -> crate::kernels::Isa;

    /// The most tokens the model can be given per text, prompt included. The scores after the last
    /// of them are still good for choosing one more, which then cannot be continued.
    fn context_limit(&self) -> usize;

    /// The most texts that can be live.
    fn max_beams(&self) -> usize;

    /// Takes a prompt, a causal extension or one more token per text through the model, and answers what was asked.
    ///
    /// Panics, and changes nothing, if there is no token or one that the model does not know, if a
    /// prompt is longer than [`Self::context_limit`] or a wanted position outside it. For
    /// [`Feed::Rows`] also if there are more than [`Self::max_beams`], if a parent is not live, or if
    /// the texts are already at [`Self::context_limit`]. A [`Feed::Extend`] needs one unbranched
    /// text with room for every new token.
    fn run(&mut self, feed: Feed<'_>, cancel: Cancel<'_>) -> Result<()>;

    /// Keep the first `len` tokens of the text through the last prompt or extension as one live text,
    /// discarding later positions, forks and answers. Requires a completed
    /// prompt and no interruption since. Each rewind permanently shortens
    /// the retained prompt until the next prompt or extension.
    fn rewind(&mut self, len: usize);

    /// The answer to question `i` of the last pass of this window, of the kind that was asked for.
    fn answer(&self, i: usize) -> &Answer;
}
