//! The text decoder.

mod activations;
mod pass;

use crate::beams::BeamCache;
use crate::cancel::Cancel;
use crate::encoder::{Audio, EncoderState};
use crate::error::Result;
use crate::kernels::{BlockShape, CacheFormat, Compute, Epilogue, Rows};
use crate::model::DecoderWeights;
use crate::token_model::scoring::{Output, Tiles};
use crate::token_model::{Feed, Scored, Selection, Submission, TokenModel};
use activations::Activations;
use pass::Pass;

/// What a decoder computes in, kept from one transcription to the next so that it is allocated,
/// and its pages touched, only once. The encoder writes fresh audio caches into this storage
/// before the decoder can read its first token.
#[derive(Default)]
pub struct Storage {
    /// The keys and values of the audio, per layer, with room for the model's whole audio context.
    cross: Audio,
    /// The keys and values of the text.
    text: Option<BeamCache>,
    activations: Activations,
    tiles: Tiles,
    /// The answers to the last pass of this window.
    rows: Vec<Output>,
    /// The scores of each row that is [`Output::Raw`], in the place with its number. The other places
    /// hold whatever was there before, as does what lies after them.
    logits: Vec<f32>,
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage").finish_non_exhaustive()
    }
}

impl Storage {
    /// Answers each request from the row of the pass that `wanted` has for it. The raw ones are then
    /// in `logits`, each in the place with the number of its request.
    fn score(
        &mut self,
        weights: &DecoderWeights,
        compute: &Compute,
        block: BlockShape,
        wanted: &[usize],
        requests: &[Selection<'_>],
    ) -> Vec<Output> {
        assert_eq!(wanted.len(), requests.len());
        if wanted.is_empty() {
            return Vec::new();
        }
        let rows = wanted.iter().copied();
        let rows = self
            .activations
            .finish_some(compute, &weights.norm, block, rows);
        let rows = Rows::dense(rows, block.state);
        let len = wanted.len() * weights.layout.dims().vocab;
        if self.logits.len() < len {
            self.logits.resize(len, 0.0);
        }
        let logits = &mut self.logits[..len];
        if let Some(product) = compute.vector_product(&weights.embedding)
            && let Some(outputs) = self.tiles.score(product, rows, requests, logits)
        {
            return outputs;
        }
        compute.linear(&weights.embedding, rows, logits, Epilogue::Store);
        requests.iter().map(|_| Output::Raw).collect()
    }
}

/// The decoder over one encoded window.
///
/// If one of its functions panics, the decoder is either as it was or has no live text, so it never
/// gives scores for a text it has only half worked through.
pub struct Decoder<'a> {
    weights: &'a DecoderWeights,
    compute: &'a Compute,
    /// Every beam reads the same audio caches, and they stay when a window is decoded again at
    /// another temperature.
    storage: &'a mut Storage,
    /// Storage for the audio's keys and values.
    audio_cache: CacheFormat,
}

impl<'a> Decoder<'a> {
    /// Prepares to decode up to `max_beams` texts side by side over the window in `audio`, in
    /// `storage`, with the audio's keys and values kept as `audio_cache` says. Whatever `storage`
    /// held before is forgotten; what it has room for is used again.
    ///
    /// `audio` has to come from the encoder of the same model. Panics if it holds no window or one
    /// of another width, or if `max_beams` is 0.
    pub fn new(
        weights: &'a DecoderWeights,
        compute: &'a Compute,
        storage: &'a mut Storage,
        audio: &EncoderState,
        max_beams: usize,
        audio_cache: CacheFormat,
        cancel: Cancel<'_>,
    ) -> Result<Self> {
        assert!(max_beams > 0, "no beams");
        let layers = weights.layout.dims().text_layers;
        let shape = weights.layout.text_cache();
        let fits = |text: &BeamCache| text.fits(compute, layers, shape);
        match &mut storage.text {
            Some(text) if fits(text) => text.prepare(max_beams),
            text => {
                *text = Some(compute.beam_cache(max_beams, layers, shape));
            }
        }
        let mut decoder = Self {
            weights,
            compute,
            storage,
            audio_cache,
        };
        decoder.storage.rows.clear();
        decoder.text().reset();
        audio
            .finish(
                decoder.compute,
                decoder.weights,
                decoder.audio_cache,
                &mut decoder.storage.cross,
                cancel,
            )
            .map_err(|error| match error {
                crate::Error::NonFiniteAudio => crate::Error::NonFiniteProjection,
                other => other,
            })?;
        Ok(decoder)
    }

    /// One pass for several windows. Each has its own audio cache, live texts and scores, and gets the
    /// same as it would alone. Only the products span windows.
    ///
    /// A window that is idle is left alone: it keeps its texts and its scores, whatever becomes of the
    /// pass. The others are all checked before any of them changes.
    ///
    /// Panics if every window is idle, if they do not share weights and [`Compute`], and as
    /// [`TokenModel::run`] does.
    pub(crate) fn run_batch<'s>(
        submissions: impl IntoIterator<Item = Submission<'s, Self>>,
        cancel: Cancel<'_>,
    ) -> Result<()>
    where
        'a: 's,
    {
        Pass::open(submissions).run(cancel)
    }

    fn text(&mut self) -> &mut BeamCache {
        self.storage.text.as_mut().expect("made by `new`")
    }

    fn text_ref(&self) -> &BeamCache {
        self.storage.text.as_ref().expect("made by `new`")
    }

    /// Panics if the model cannot take `feed` now. The search and the engine keep to the limits:
    /// the engine checks the full prompt length and bounds a speculative draft by the remaining space
    /// and by the vocabulary, so this finds programming errors.
    fn check(&self, feed: &Feed<'_>) {
        match feed {
            Feed::Prompt { tokens, want } => {
                let limit = self.context_limit();
                assert!(
                    (1..=limit).contains(&tokens.len()),
                    "a prompt of {} tokens, where the model takes 1 to {limit}",
                    tokens.len()
                );
                assert!(
                    want.iter().all(|&i| i < tokens.len()),
                    "scores wanted after the prompt"
                );
            }
            Feed::Rows(rows) => {
                let parents: Vec<_> = rows.iter().map(|row| row.parent).collect();
                self.text_ref().check(&parents);
            }
        }
        let vocab = self.weights.layout.dims().vocab;
        for i in 0..feed.tokens() {
            let (token, _) = feed.token(i);
            assert!((token as usize) < vocab, "token {token} of {vocab}");
        }
    }

    /// Forgets the scores and starts to replace the live texts. They are gone until the pass commits.
    fn open(&mut self, feed: &Feed<'_>) {
        self.storage.rows.clear();
        match feed {
            Feed::Prompt { .. } => self.text().reset(),
            Feed::Rows(rows) => {
                let parents: Vec<_> = rows.iter().map(|row| row.parent).collect();
                self.text().begin(&parents);
            }
        }
    }
}

impl TokenModel for Decoder<'_> {
    fn reductions(&self) -> crate::kernels::Isa {
        self.compute.isa()
    }

    fn context_limit(&self) -> usize {
        self.weights.layout.dims().text_context
    }

    fn max_beams(&self) -> usize {
        self.text_ref().max_beams()
    }

    fn run(&mut self, feed: Feed<'_>, cancel: Cancel<'_>) -> Result<()> {
        Self::run_batch([Submission::new(self, feed)], cancel)
    }

    fn rewind(&mut self, len: usize) {
        self.text().rewind(len);
        self.storage.rows.clear();
    }

    fn scores(&self, row: usize) -> Scored<'_> {
        match &self.storage.rows[row] {
            Output::Ranked(ranked) => Scored::Ranked(ranked),
            Output::Raw => {
                let vocab = self.weights.layout.dims().vocab;
                Scored::Raw(&self.storage.logits[row * vocab..][..vocab])
            }
        }
    }
}

#[cfg(test)]
mod tests;
