//! The text decoder.

mod activations;
mod pass;

use crate::beams::{BeamCache, BeamStorage, Step};
use crate::cancel::Cancel;
use crate::encoder::{Audio, AudioStorage, Encoded};
use crate::error::Result;
use crate::kernels::{BlockShape, CacheFormat, Compute, Rows};
use crate::model::Network;
use crate::token_model::scoring::{Question, Tiles};
use crate::token_model::{Answer, Feed, Submission, TokenModel};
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
    /// Keep these across retries of one search. Growing previews change the
    /// input to attention, so a new search needs the projection again.
    cross: AudioStorage,
    /// The keys and values of the text.
    text: BeamStorage,
    scratch: Scratch,
    /// Allocations of raw scores that nobody reads any more, for the next ones.
    spare: Vec<Vec<f32>>,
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
    /// Answers the questions about the rows of the pass that `wanted` lists, the raw ones in `raw`.
    fn score(
        &mut self,
        network: &Network,
        compute: &Compute,
        block: BlockShape,
        wanted: &[usize],
        questions: &[Question<'_>],
        raw: Vec<Vec<f32>>,
    ) -> Vec<Answer> {
        if wanted.is_empty() {
            return Vec::new();
        }
        let weights = &network.decoder;
        let rows = self
            .activations
            .finish_some(compute, &weights.norm, block, wanted);
        let rows = Rows::dense(rows, block.state);
        let layer = &weights.embedding;
        self.tiles.score(compute, layer, rows, questions, raw)
    }
}

/// Ends the use of `answers`, and keeps the allocations of raw ones in `spare`.
fn recycle(answers: &mut Vec<Answer>, spare: &mut Vec<Vec<f32>>) {
    spare.extend(answers.drain(..).filter_map(|answer| match answer {
        Answer::Raw(scores) => Some(scores),
        _ => None,
    }));
}

/// The decoder over one encoded window.
///
/// If one of its functions panics, the decoder is either as it was or has no live text, so it never
/// gives answers about a text it has only half worked through.
pub struct Decoder<'a> {
    network: &'a Network,
    compute: &'a Compute,
    /// Every beam reads the same audio caches, and they stay when a window is decoded again at
    /// another temperature.
    audio: Audio<'a>,
    text: BeamCache<'a>,
    /// The answers to the last pass of this window, if that got to its end.
    answers: Vec<Answer>,
    /// As [`Storage`] describes. Raw answers come from here and return here, whoever lends the
    /// scratch of a pass, so there are never more of them than this window once asked for together.
    spare: &'a mut Vec<Vec<f32>>,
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
            spare,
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
            spare,
            scratch,
        })
    }

    /// One pass for several windows. Each has its own audio cache, live texts and answers, and gets the
    /// same as it would alone. Only the products span windows.
    ///
    /// A window that is idle is left alone: it keeps its texts and its answers, whatever becomes of the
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
                    want.iter().all(|want| want.position < tokens.len()),
                    "a question after the prompt"
                );
            }
            Feed::Extend { tokens, .. } => self.text.check_extension(tokens.len()),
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
fn open<'s>(compute: &Compute, text: &'s mut BeamCache<'_>, feed: &Feed<'_>) -> Step<'s> {
    match feed {
        Feed::Prompt { tokens, .. } => text.prompt(tokens.len()),
        Feed::Extend { tokens, .. } => text.extend(tokens.len()),
        Feed::Rows(rows) => {
            let parents: Vec<_> = rows.iter().map(|row| row.parent).collect();
            text.begin(compute, &parents)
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
        recycle(&mut self.answers, self.spare);
    }

    fn answer(&self, i: usize) -> &Answer {
        &self.answers[i]
    }
}

#[cfg(test)]
mod tests;
