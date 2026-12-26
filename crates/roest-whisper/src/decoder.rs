//! The text decoder.

mod activations;

use crate::beams::BeamCache;
use crate::cancel::Cancel;
use crate::encoder::{Audio, EncoderState};
use crate::error::Result;
use crate::kernels::{CacheFormat, CacheShape, Compute, Epilogue, Rows};
use crate::model::DecoderWeights;
use crate::token_model::scoring::{Output, Tiles};
use crate::token_model::{Scored, Selection, Step, TokenModel};
use activations::Activations;

/// What a decoder computes in, kept from one transcription to the next so that it is allocated,
/// and its pages touched, only once. The encoder writes fresh audio caches into this storage
/// before the decoder can read its first token.
#[derive(Debug, Default)]
pub struct Storage {
    /// The keys and values of the audio, per layer, with room for the model's whole audio context.
    cross: Audio,
    /// The keys and values of the text.
    text: Option<BeamCache>,
    activations: Activations,
    /// Raw rows keep their position in the batch, including in a mixed step.
    logits: Vec<f32>,
    tiles: Tiles,
    rows: Vec<Output>,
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
        let state = weights.norm.gain.len();
        let (layers, heads) = (weights.layers.len(), weights.heads);
        let capacity = weights.positions.len() / state;
        let shape = CacheShape {
            heads,
            state,
            capacity,
        };
        let fits = |text: &BeamCache| text.fits(compute, layers, shape);
        match &mut storage.text {
            Some(text) if fits(text) => text.prepare(max_beams),
            text => {
                *text = Some(compute.beam_cache(max_beams, layers, shape));
            }
        }
        let decoder = Self {
            weights,
            compute,
            storage,
            audio_cache,
        };
        decoder.next_window(audio, cancel)
    }

    /// Goes on to another window, with the buffers of this one. No text is live until the next
    /// [`TokenModel::prefill`].
    ///
    /// It takes the decoder, so that none is left with the audio of half a window if this fails.
    ///
    /// `audio` is as for [`Self::new`].
    pub fn next_window(mut self, audio: &EncoderState, cancel: Cancel<'_>) -> Result<Self> {
        self.storage.rows.clear();
        self.text().reset();
        audio
            .finish(
                self.compute,
                self.weights,
                self.audio_cache,
                &mut self.storage.cross,
                cancel,
            )
            .map_err(|error| match error {
                crate::Error::NonFiniteAudio => crate::Error::NonFiniteProjection,
                other => other,
            })?;
        Ok(self)
    }

    fn text(&mut self) -> &mut BeamCache {
        self.storage.text.as_mut().expect("made by `new`")
    }

    fn text_ref(&self) -> &BeamCache {
        self.storage.text.as_ref().expect("made by `new`")
    }

    fn check_tokens(&self, tokens: &[u32]) {
        let vocab = self.vocab_size();
        for &token in tokens {
            assert!((token as usize) < vocab, "token {token} of {vocab}");
        }
    }

    /// Each stream owns an audio cache and live paths. Only the row products
    /// span streams. A finished stream contributes no more rows.
    pub(crate) fn step_batch(
        models: &mut [Self],
        steps: &[Step],
        requests: &[Selection<'_>],
        cancel: Cancel<'_>,
    ) -> Result<()> {
        assert_eq!(models.len(), steps.len());
        assert_eq!(
            requests.len(),
            steps.iter().map(|s| s.tokens.len()).sum::<usize>()
        );
        for (model, step) in models.iter().zip(steps) {
            if !step.tokens.is_empty() {
                model.check_step(&step.parents, &step.tokens);
            }
        }
        for (model, step) in models.iter_mut().zip(steps) {
            if !step.tokens.is_empty() {
                model.storage.rows.clear();
                model.text().begin(&step.parents);
            }
        }
        let inputs: Vec<_> = steps.iter().map(|s| s.tokens.as_slice()).collect();
        Self::advance(models, &inputs, None, requests, cancel)
    }

    pub(crate) fn prefill_batch(
        models: &mut [Self],
        prompt: &[u32],
        want: &[usize],
        cancel: Cancel<'_>,
    ) -> Result<()> {
        for model in models.iter() {
            model.check_prompt(prompt, want);
        }
        for model in models.iter_mut() {
            model.storage.rows.clear();
            model.text().reset();
        }
        Self::advance(models, &vec![prompt; models.len()], Some(want), &[], cancel)
    }

    /// Finish the open steps. During prefill, score the same positions
    /// in each prompt. During generation, score all the new rows.
    fn advance(
        models: &mut [Self],
        inputs: &[&[u32]],
        want: Option<&[usize]>,
        requests: &[Selection<'_>],
        cancel: Cancel<'_>,
    ) -> Result<()> {
        // One team for the layer loop and the output projection.
        models[0]
            .compute
            .pool()
            .region(|| Self::forward(models, inputs, want, requests, cancel))
    }

    fn forward(
        models: &mut [Self],
        inputs: &[&[u32]],
        want: Option<&[usize]>,
        requests: &[Selection<'_>],
        cancel: Cancel<'_>,
    ) -> Result<()> {
        let weights = models[0].weights;
        let compute = models[0].compute;
        let state = weights.norm.gain.len();
        let vocab = weights.embedding.weight.rows();
        let total = inputs.iter().map(|t| t.len()).sum::<usize>();
        // Borrow the first stream's scratch for the whole batch.
        let mut activations = std::mem::take(&mut models[0].storage.activations);
        let result = activations.forward(weights, compute, models, inputs, cancel);
        models[0].storage.activations = activations;
        result?;

        let (first, rest) = models.split_first_mut().expect("at least one stream");
        let Storage {
            activations,
            logits,
            tiles,
            rows: first_rows,
            ..
        } = &mut *first.storage;
        let scored = want.map_or(total, |positions| positions.len() * inputs.len());
        let mut fused = None;
        if scored > 0 {
            let len = scored * vocab;

            let rows = if let Some(positions) = want {
                let indices: Vec<_> = (0..inputs.len())
                    .flat_map(|i| positions.iter().map(move |p| i * inputs[0].len() + p))
                    .collect();
                activations.finish_some(compute, &weights.norm, indices.into_iter())
            } else {
                activations.finish_some(compute, &weights.norm, 0..total)
            };
            let rows = Rows::dense(rows, state);
            fused = compute
                .vector_product(&weights.embedding)
                .and_then(|product| tiles.score(product, rows, requests));
            if fused.is_none() {
                if logits.len() < len {
                    logits.resize(len, 0.0);
                }
                compute.linear(
                    &weights.embedding,
                    rows,
                    &mut logits[..len],
                    Epilogue::Store,
                );
            }
        }

        let count = |tokens: &[u32]| want.map_or(tokens.len(), <[usize]>::len);
        if let Some(outputs) = fused {
            let mut outputs = outputs.into_iter().enumerate();
            for ((rows, storage), tokens) in std::iter::once((first_rows, logits))
                .chain(
                    rest.iter_mut()
                        .map(|model| (&mut model.storage.rows, &mut model.storage.logits)),
                )
                .zip(inputs)
            {
                rows.clear();
                for (i, output) in outputs.by_ref().take(tokens.len()) {
                    if matches!(output, Output::Raw) {
                        let start = rows.len() * vocab;
                        storage.resize(start + vocab, 0.0);
                        tiles.raw(i, &mut storage[start..]);
                    }
                    rows.push(output);
                }
            }
        } else {
            let mut offset = count(inputs[0]) * vocab;
            for (model, tokens) in rest.iter_mut().zip(&inputs[1..]) {
                let len = count(tokens) * vocab;
                model.storage.logits.clear();
                model
                    .storage
                    .logits
                    .extend_from_slice(&logits[offset..offset + len]);
                offset += len;
            }
            for (model, tokens) in models.iter_mut().zip(inputs) {
                model
                    .storage
                    .rows
                    .resize_with(count(tokens), || Output::Raw);
            }
        }
        for (model, tokens) in models.iter_mut().zip(inputs) {
            if !tokens.is_empty() {
                let text = model.text();
                text.commit(tokens.len() / text.beams());
            }
        }
        Ok(())
    }

    fn check_prompt(&self, prompt: &[u32], want: &[usize]) {
        // TokenModel treats invalid calls as programmer errors. Engine checks the
        // full prompt length and bounds a speculative draft by the remaining space
        // and by the vocabulary before calling prefill.
        let limit = self.context_limit();
        assert!(
            (1..=limit).contains(&prompt.len()),
            "a prompt of {} tokens, where the model takes 1 to {limit}",
            prompt.len()
        );
        assert!(
            want.iter().all(|&i| i < prompt.len()),
            "scores wanted after the prompt"
        );
        self.check_tokens(prompt);
    }

    fn check_step(&self, parents: &[usize], tokens: &[u32]) {
        assert_eq!(parents.len(), tokens.len());
        assert!((1..=self.max_beams()).contains(&parents.len()));
        let live = self.text_ref().beams();
        assert!(parents.iter().all(|&p| p < live), "{parents:?} of {live}");
        assert!(
            self.text_ref().len() < self.context_limit(),
            "the texts are full"
        );
        self.check_tokens(tokens);
    }
}

impl Decoder<'_> {
    fn vocab_size(&self) -> usize {
        self.weights.embedding.weight.rows()
    }
}

impl TokenModel for Decoder<'_> {
    fn reductions(&self) -> crate::kernels::Isa {
        self.compute.isa()
    }

    fn context_limit(&self) -> usize {
        self.text_ref().capacity()
    }

    fn max_beams(&self) -> usize {
        self.text_ref().max_beams()
    }

    fn prefill(&mut self, prompt: &[u32], want: &[usize], cancel: Cancel<'_>) -> Result<()> {
        self.check_prompt(prompt, want);
        self.storage.rows.clear();
        self.text().reset();
        Self::advance(
            std::slice::from_mut(self),
            &[prompt],
            Some(want),
            &[],
            cancel,
        )
    }

    fn rewind(&mut self, len: usize) {
        self.text().rewind(len);
        self.storage.rows.clear();
    }

    fn step(
        &mut self,
        parents: &[usize],
        tokens: &[u32],
        requests: &[Selection<'_>],
        cancel: Cancel<'_>,
    ) -> Result<()> {
        assert_eq!(requests.len(), tokens.len());
        self.check_step(parents, tokens);
        self.storage.rows.clear();
        self.text().begin(parents);
        Self::advance(
            std::slice::from_mut(self),
            &[tokens],
            None,
            requests,
            cancel,
        )
    }

    fn scores(&self, row: usize) -> Scored<'_> {
        match &self.storage.rows[row] {
            Output::Ranked(ranked) => Scored::Ranked(ranked),
            Output::Raw => {
                let vocab = self.vocab_size();
                Scored::Raw(&self.storage.logits[row * vocab..][..vocab])
            }
        }
    }
}

#[cfg(test)]
mod tests;
