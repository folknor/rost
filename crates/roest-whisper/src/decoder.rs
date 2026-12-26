//! The text decoder.

mod activations;
mod pass;

use crate::beams::{BeamCache, BeamStorage, Step};
use crate::cancel::Cancel;
use crate::encoder::{Audio, AudioStorage, Encoded};
use crate::error::Result;
use crate::kernels::{BlockShape, CacheFormat, Compute, Epilogue, Rows, unwritten};
use crate::model::Network;
use crate::token_model::scoring::{Output, Tiles};
use crate::token_model::{Feed, Scored, Selection, Submission, TokenModel};
use activations::Activations;
use pass::Pass;

/// What a decoder computes in, kept from one transcription to the next so that it is allocated,
/// and its pages touched, only once.
///
/// It can hold anything, such as parts of a window after a cancellation. What of it can be read is up
/// to the [`Decoder`] that borrows it, and each one starts with nothing but its audio.
#[derive(Default)]
pub struct Storage {
    /// The keys and values of the audio, per layer, with room for the model's whole audio context.
    cross: AudioStorage,
    /// The keys and values of the text.
    text: BeamStorage,
    scratch: Scratch,
    /// The scores of each row that is [`Output::Raw`], in the place with its number. The other places
    /// hold whatever was there before, as does what lies after them.
    logits: Vec<f32>,
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage").finish_non_exhaustive()
    }
}

/// What only matters during a pass.
#[derive(Default)]
struct Scratch {
    activations: Activations,
    tiles: Tiles,
}

impl Scratch {
    /// Answers each request from the row of the pass that `wanted` has for it. The raw ones are then
    /// in `logits`, each in the place with the number of its request.
    fn score(
        &mut self,
        network: &Network,
        compute: &Compute,
        block: BlockShape,
        wanted: &[usize],
        requests: &[Selection<'_>],
        logits: &mut Vec<f32>,
    ) -> Vec<Output> {
        assert_eq!(wanted.len(), requests.len());
        if wanted.is_empty() {
            return Vec::new();
        }
        let weights = &network.decoder;
        let rows = wanted.iter().copied();
        let rows = self
            .activations
            .finish_some(compute, &weights.norm, block, rows);
        let rows = Rows::dense(rows, block.state);
        let len = wanted.len() * network.layout().dims().vocab;
        if logits.len() < len {
            logits.resize(len, 0.0);
        }
        let logits = unwritten(&mut logits[..len]);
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
    network: &'a Network,
    compute: &'a Compute,
    /// Every beam reads the same audio caches, and they stay when a window is decoded again at
    /// another temperature.
    audio: Audio<'a>,
    text: BeamCache<'a>,
    /// The answers to the last pass of this window, if that got to its end.
    answers: Vec<Output>,
    /// The raw scores among them, as [`Storage`] describes.
    logits: &'a mut Vec<f32>,
    scratch: &'a mut Scratch,
}

impl<'a> Decoder<'a> {
    /// Prepares to decode up to `max_beams` texts side by side over `window`, in
    /// `storage`, with the audio's keys and values kept as `audio_cache` says. Whatever `storage`
    /// held before is forgotten; what it has room for is used again.
    ///
    /// The decoder is that of the network which encoded the window, and computes in the same way.
    /// Panics if `max_beams` is 0.
    pub fn new(
        window: &Encoded<'a, '_>,
        storage: &'a mut Storage,
        max_beams: usize,
        audio_cache: CacheFormat,
        cancel: Cancel<'_>,
    ) -> Result<Self> {
        let (network, compute) = (window.network(), window.compute());
        let Storage {
            cross,
            text,
            scratch,
            logits,
        } = storage;
        let layout = network.layout();
        let layers = layout.dims().text_layers;
        let text = text.texts(compute, max_beams, layers, layout.text_cache());
        Ok(Self {
            network,
            compute,
            audio: window.project(audio_cache, cross, cancel)?,
            text,
            answers: Vec::new(),
            logits,
            scratch,
        })
    }

    /// One pass for several windows. Each has its own audio cache, live texts and scores, and gets the
    /// same as it would alone. Only the products span windows.
    ///
    /// A window that is idle is left alone: it keeps its texts and its scores, whatever becomes of the
    /// pass. The others are all checked before any of them changes.
    ///
    /// Panics if every window is idle, if they do not share a [`Network`] and [`Compute`], and as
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
                self.text.check(&parents);
            }
        }
        let vocab = self.network.layout().dims().vocab;
        for i in 0..feed.tokens() {
            let (token, _) = feed.token(i);
            assert!((token as usize) < vocab, "token {token} of {vocab}");
        }
    }
}

/// Starts to replace the live texts of a window. They are gone until the step is published.
fn open<'s>(text: &'s mut BeamCache<'_>, feed: &Feed<'_>) -> Step<'s> {
    match feed {
        Feed::Prompt { tokens, .. } => text.prompt(tokens.len()),
        Feed::Rows(rows) => {
            let parents: Vec<_> = rows.iter().map(|row| row.parent).collect();
            text.begin(&parents)
        }
    }
}

impl TokenModel for Decoder<'_> {
    fn reductions(&self) -> crate::kernels::Isa {
        self.compute.isa()
    }

    fn context_limit(&self) -> usize {
        self.network.layout().dims().text_context
    }

    fn max_beams(&self) -> usize {
        self.text.max_beams()
    }

    fn run(&mut self, feed: Feed<'_>, cancel: Cancel<'_>) -> Result<()> {
        Self::run_batch([Submission::new(self, feed)], cancel)
    }

    fn rewind(&mut self, len: usize) {
        self.text.rewind(len);
        self.answers.clear();
    }

    fn scores(&self, row: usize) -> Scored<'_> {
        match &self.answers[row] {
            Output::Ranked(ranked) => Scored::Ranked(ranked),
            Output::Raw => {
                let vocab = self.network.layout().dims().vocab;
                Scored::Raw(&self.logits[row * vocab..][..vocab])
            }
        }
    }
}

#[cfg(test)]
mod tests;
