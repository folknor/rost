//! The text decoder.

use crate::beams::BeamCache;
use crate::cancel::Cancel;
use crate::encoder::EncoderState;
use crate::error::Result;
use crate::kernels::{Compute, KeyValues};
use crate::model::DecoderWeights;
use crate::token_model::TokenModel;

/// The decoder over one encoded window.
pub struct Decoder<'a> {
    pub weights: &'a DecoderWeights,
    pub compute: &'a Compute,
    /// The keys and values of the audio, per layer. Every beam reads the same ones, and they stay
    /// when a window is decoded again at another temperature.
    pub cross: Vec<KeyValues>,
    /// The keys and values of the text so far.
    pub text: BeamCache,
    /// `[rows][vocab]` of the last call.
    pub logits: Vec<f32>,
}

impl<'a> Decoder<'a> {
    /// Prepares to decode up to `max_beams` texts side by side over the window in `audio`.
    pub fn new(
        weights: &'a DecoderWeights,
        compute: &'a Compute,
        audio: &EncoderState,
        max_beams: usize,
        cancel: Cancel<'_>,
    ) -> Result<Self> {
        cancel.check()?;
        todo!(
            "make the cross-attention keys and values of {} layers over {} positions for {max_beams} beams on {} threads",
            weights.layers.len(),
            audio.positions,
            compute.threads()
        )
    }
}

impl TokenModel for Decoder<'_> {
    fn vocab_size(&self) -> usize {
        self.weights.embedding.weight.rows()
    }

    fn context_limit(&self) -> usize {
        self.text.capacity()
    }

    fn max_beams(&self) -> usize {
        self.text.max_beams()
    }

    fn prefill(&mut self, prompt: &[u32], want: &[usize], cancel: Cancel<'_>) -> Result<()> {
        self.logits.clear();
        self.text.reset();
        cancel.check()?;
        todo!(
            "decode a prompt of {} tokens for the logits of {} of them",
            prompt.len(),
            want.len()
        )
    }

    fn step(&mut self, parents: &[usize], tokens: &[u32], cancel: Cancel<'_>) -> Result<()> {
        assert_eq!(parents.len(), tokens.len());
        self.logits.clear();
        // The step is open from here on, so after any error the cache insists on a new prompt.
        self.text.begin(parents);
        cancel.check()?;
        todo!("decode one more token for {} beams", tokens.len())
    }

    fn logits(&self, row: usize) -> &[f32] {
        let vocab = self.vocab_size();
        &self.logits[row * vocab..][..vocab]
    }
}
