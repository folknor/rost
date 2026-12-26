//! How a search checks the words of an earlier preview on the new audio.

use super::Plan;
use super::search::{Choice, Search};
use crate::token_model::scoring::Progress;
use crate::token_model::{Feed, Row, Selection, TokenModel, Want};
use crate::vocab::{SpecialTokens, Token};

/// Maximum candidate tokens verified in one causal pass.
const DRAFT_TOKENS: usize = 32;
/// Check fewer tokens until the search agrees with the draft again.
const RESTART: usize = 4;

/// The words a preview chose, for the next preview of the same start to verify. Only text tokens,
/// bounded by the search that chose them. Empty is a preview with nothing to go by.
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
        Self(text.collect())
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
        let draft = opening(draft);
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
        (!plan.fallback.as_slice().is_empty()).then_some(Self::FIRST + opening(draft).len() + 1)
    }
}

fn opening(draft: &[u32]) -> &[u32] {
    &draft[..draft.len().min(DRAFT_TOKENS)]
}

/// The search still picks every token. While it picks the next word of the block already
/// scored, the next answer is waiting. Only the accepted prefix survives a disagreement.
pub(super) struct Speculation<'a> {
    draft: &'a [u32],
    /// Indices in the draft still awaiting verification. Empty at zero when out of sync.
    pending: std::ops::Range<usize>,
    /// Index of the next answer in this pass, if it scored a block.
    answer: Option<usize>,
    /// Positions kept in the model, including the prompt.
    kept: usize,
    previous: Option<u32>,
    width: usize,
}

impl<'a> Speculation<'a> {
    pub fn new(plan: &Plan, draft: &'a [u32]) -> Self {
        Self {
            draft,
            pending: 0..opening(draft).len(),
            answer: Some(Opening::FIRST),
            kept: plan.prompt.tokens.len(),
            previous: None,
            width: DRAFT_TOKENS,
        }
    }

    pub fn answer(&self) -> Option<usize> {
        self.answer
    }

    pub fn accept(&mut self, rows: &[Row<'_>]) -> bool {
        let [row] = rows else { return false };
        if row.parent != 0 || self.pending.is_empty() || self.draft[self.pending.start] != row.token
        {
            return false;
        }
        self.pending.start += 1;
        self.kept += 1;
        self.previous = Some(row.token);
        self.answer = self.answer.map(|i| i + 1);
        true
    }

    /// The retry rewinds to the prompt itself and starts from its saved scores.
    pub fn abandon(&mut self) {
        self.draft = &[];
        self.pending = 0..0;
        self.answer = None;
    }

    /// Send the correction and a likely continuation through the layers together. After a
    /// text token every further text token asks the same question under the greedy rules.
    pub fn feed<'r, M: TokenModel + ?Sized>(
        &mut self,
        model: &mut M,
        plan: &Plan,
        rows: Vec<Row<'r>>,
    ) -> Feed<'r> {
        self.answer = None;
        if !self.pending.is_empty() {
            model.rewind(self.kept);
        }
        if self.draft.is_empty() {
            return Feed::Rows(rows);
        }
        if rows.len() != 1 || plan.beam != crate::BeamWidth::GREEDY || plan.timestamps {
            self.abandon();
            return Feed::Rows(rows);
        }
        let row = rows[0];
        self.kept += 1;
        let room = plan.prompt.tokens.len() + plan.draft_tokens - self.kept;
        let start = self.resume(row.token);
        self.previous = Some(row.token);
        self.pending = 0..0;
        let Some(start) = start else {
            return Feed::Rows(rows);
        };
        let count = self.width.min(room).min(self.draft.len() - start);
        if count == 0 {
            self.abandon();
            return Feed::Rows(rows);
        }
        self.pending = start..start + count;
        self.answer = Some(0);
        Feed::Extend {
            tokens: [&[row.token][..], &self.draft[self.pending.clone()]].concat(),
            selection: row.selection,
        }
    }

    /// An agreed block earns a longer one. Try a substitution after a miss in a long block. If that
    /// too misses, wait for two consecutive words that locate us uniquely in the old text.
    /// Scanning the bounded draft only at a miss avoids building an index on every preview.
    fn resume(&mut self, token: u32) -> Option<usize> {
        let at = self.pending.start;
        if self.pending.end != 0 && self.draft.get(at) == Some(&token) {
            self.width = (self.width * 2).min(DRAFT_TOKENS);
            return Some(at + 1);
        }
        let substitute = self.pending.end != 0 && self.width != RESTART;
        self.width = RESTART;
        if let Some(previous) = self.previous {
            let mut hits = self
                .draft
                .windows(2)
                .enumerate()
                .filter(|(_, pair)| *pair == [previous, token]);
            if let Some((i, _)) = hits.next()
                && hits.next().is_none()
            {
                return Some(i + 2);
            }
        }
        (substitute && at < self.draft.len()).then_some(at + 1)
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
        assert_eq!(draft(&[7; DRAFT_TOKENS + 1]), [7; DRAFT_TOKENS + 1]);
    }
}
