use crate::vocab::SpecialTokens;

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
