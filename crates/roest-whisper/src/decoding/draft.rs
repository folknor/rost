use super::Plan;
use super::plan::PromptRow;
use crate::token_model::{Feed, Row, TokenModel};
use crate::vocab::SpecialTokens;
use crate::{Cancel, Result};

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

    pub fn tokens(&self) -> &[u32] {
        &self.0
    }

    /// Runs the prompt with as much of the draft after it as the plan has room for, all in one pass.
    pub(super) fn open<M: TokenModel + ?Sized>(
        &self,
        model: &mut M,
        plan: &Plan,
        cancel: Cancel<'_>,
    ) -> Result<Speculation<'_>> {
        let prompt = &plan.prompt;
        let draft = self.tokens();
        let draft = &draft[..draft.len().min(plan.draft_tokens)];
        let tokens = [prompt.tokens.as_slice(), draft].concat();
        let mut want = prompt.wanted().to_vec();
        want.extend(prompt.tokens.len()..tokens.len());
        let feed = Feed::Prompt {
            tokens: &tokens,
            want: &want,
        };
        model.run(feed, cancel)?;
        Ok(Speculation {
            prompt: prompt.tokens.len(),
            draft: Some(draft).filter(|draft| !draft.is_empty()),
            accepted: 0,
        })
    }
}

/// A draft whose every token the model has already scored, in the pass that read the prompt.
///
/// The search goes on as if there were none. As long as it continues its only text with the next
/// token of the draft, the scores it needs next are there already and no pass is needed. That
/// follows from the text alone, so it holds for any search.
#[derive(Default)]
pub(super) struct Speculation<'a> {
    /// How long the prompt is without the draft.
    prompt: usize,
    /// `None` once the search has left it.
    draft: Option<&'a [u32]>,
    accepted: usize,
}

impl Speculation<'_> {
    /// The row of scores for what follows the accepted tokens, while the model holds the whole draft.
    pub fn row(&self) -> Option<usize> {
        self.draft?;
        Some(match self.accepted.checked_sub(1) {
            None => PromptRow::Next.index(),
            Some(before) => PromptRow::COUNT + before,
        })
    }

    /// Whether `rows` is just the next token of the draft. The model then needs no pass for them.
    pub fn accept(&mut self, rows: &[Row<'_>]) -> bool {
        let next = self.draft.and_then(|draft| draft.get(self.accepted));
        let accept = matches!(rows, [row] if row.parent == 0 && Some(&row.token) == next);
        self.accepted += usize::from(accept);
        accept
    }

    /// Leaves the draft: takes what was not accepted of it out of the model.
    pub fn end<M: TokenModel + ?Sized>(&mut self, model: &mut M) {
        if self.draft.take().is_some() {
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
