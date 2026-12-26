//! What a search asks in the pass over its prompt, with the words of an earlier preview after it as a draft.

use super::Plan;
use super::search::{Choice, Search};
use crate::token_model::scoring::Progress;
use crate::token_model::{Feed, Row, Selection, TokenModel, Want};
use crate::vocab::{SpecialTokens, Token};

/// Maximum candidate tokens verified in one causal pass.
const DRAFT_TOKENS: usize = 32;

/// The words a preview chose, for the next preview of the same start to verify. Only text tokens,
/// and no more than one pass checks. Empty is a preview with nothing to go by.
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct Draft(Vec<u32>);

impl std::fmt::Debug for Draft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Draft").finish_non_exhaustive()
    }
}

impl Draft {
    /// What `chosen` begins with, up to the first token that is not text, such as the end token.
    pub fn new(special: &SpecialTokens, chosen: &[u32]) -> Self {
        let text = chosen.iter().copied().take_while(|&id| special.is_text(id));
        Self(text.take(DRAFT_TOKENS).collect())
    }

    /// As much of it as the plan has room for.
    pub(super) fn fit(&self, plan: &Plan) -> &[u32] {
        &self.0[..self.0.len().min(plan.draft_tokens)]
    }
}

/// The prompt of a window, with a draft after it that can be empty, and all that its search asks about
/// them. Every token of the draft gets the question that the search will have if it comes that far.
pub(super) struct Opening<'a> {
    tokens: Vec<u32>,
    want: Vec<Want<'a>>,
}

impl<'a> Opening<'a> {
    /// The answer that says whether anyone speaks.
    pub const NO_SPEECH: usize = 0;
    /// What follows the prompt. The answer after each token of the draft comes next, in their order.
    const FIRST: usize = 1;

    pub fn new(search: &'a Search<'_>, draft: &[u32]) -> Self {
        let plan = search.plan;
        let prompt = &plan.prompt;
        let special = search.rules.vocab.special();
        let mut want = vec![Want {
            position: prompt.start,
            selection: Selection::NoSpeech(special),
        }];
        let last = prompt.tokens.len() - 1;
        let choice = Choice::Likeliest(plan.beam);
        let mut progress = Progress::default();
        want.push(Want {
            position: last,
            selection: choice.selection(&search.rules, progress),
        });
        for i in 1..=draft.len() {
            // A draft is only text.
            progress.push(Token::Text);
            want.push(Want {
                position: last + i,
                selection: choice.selection(&search.rules, progress),
            });
        }
        if !plan.fallback.as_slice().is_empty() {
            want.push(Want {
                position: last,
                selection: Selection::Raw,
            });
        }
        Self {
            tokens: [prompt.tokens.as_slice(), draft].concat(),
            want,
        }
    }

    pub fn feed(&self) -> Feed<'_> {
        Feed::Prompt {
            tokens: &self.tokens,
            want: &self.want,
        }
    }

    /// The scores of the first token, which every retry draws from.
    pub fn first_scores(plan: &Plan, draft: &[u32]) -> Option<usize> {
        (!plan.fallback.as_slice().is_empty()).then_some(Self::FIRST + draft.len() + 1)
    }
}

/// How far a search has come with what the pass over the prompt has already answered: the first token,
/// and with a draft also what follows each token of that.
///
/// The search goes on as if there were no draft. As long as it continues its only text with the next
/// token of the draft, the answer it needs next is there already and no pass is needed. That
/// follows from the text alone, so it holds for any search.
pub(super) struct Speculation<'a> {
    /// How long the prompt is without the draft.
    prompt: usize,
    draft: &'a [u32],
    accepted: usize,
    /// Whether the search still reads these answers.
    reading: bool,
}

impl<'a> Speculation<'a> {
    pub fn new(plan: &Plan, draft: &'a [u32]) -> Self {
        Self {
            prompt: plan.prompt.tokens.len(),
            draft,
            accepted: 0,
            reading: true,
        }
    }

    /// The answer to what follows the accepted tokens, while the search still reads them here.
    pub fn answer(&self) -> Option<usize> {
        self.reading.then_some(Opening::FIRST + self.accepted)
    }

    /// Whether `rows` is just the next token of the draft. The model then needs no pass for them.
    pub fn accept(&mut self, rows: &[Row<'_>]) -> bool {
        let next = self.draft.get(self.accepted).filter(|_| self.reading);
        let accept = matches!(rows, [row] if row.parent == 0 && Some(&row.token) == next);
        self.accepted += usize::from(accept);
        accept
    }

    /// Leaves the answers, and takes what was not accepted of the draft out of the model.
    pub fn end<M: TokenModel + ?Sized>(&mut self, model: &mut M) {
        if std::mem::take(&mut self.reading) && !self.draft.is_empty() {
            model.rewind(self.prompt + self.accepted);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draft_is_the_text_before_any_other_token() {
        let special = SpecialTokens::for_vocab_size(51_865).expect("a Whisper size");
        let draft = |chosen: &[u32]| Draft::new(&special, chosen).0;
        assert_eq!(draft(&[1, 2, special.end_of_text]), [1, 2]);
        assert_eq!(draft(&[1, special.timestamp_begin, 2]), [1]);
        assert_eq!(draft(&[1, u32::MAX, 2]), [1]);
        assert!(draft(&[special.end_of_text, 1]).is_empty());
        assert_eq!(draft(&[7; DRAFT_TOKENS + 1]), [7; DRAFT_TOKENS]);
    }
}
