//! Count attempts at the search boundary. Each decode_window starts with
//! one prefill and each temperature actually tried starts another. Counting
//! here includes a discarded recovery half and does not depend on its text.

use crate::{Cancel, Result, token_model::TokenModel};

pub(super) struct Attempts<'a, M> {
    pub model: &'a mut M,
    pub starts: usize,
}

impl<M: TokenModel> TokenModel for Attempts<'_, M> {
    fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    fn context_limit(&self) -> usize {
        self.model.context_limit()
    }

    fn max_beams(&self) -> usize {
        self.model.max_beams()
    }

    fn prefill(&mut self, prompt: &[u32], want: &[usize], cancel: Cancel<'_>) -> Result<()> {
        self.starts += 1;
        self.model.prefill(prompt, want, cancel)
    }

    fn step(&mut self, parents: &[usize], tokens: &[u32], cancel: Cancel<'_>) -> Result<()> {
        self.model.step(parents, tokens, cancel)
    }

    fn logits(&self, row: usize) -> &[f32] {
        self.model.logits(row)
    }
}
