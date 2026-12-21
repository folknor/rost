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
        audio.finish(
            self.compute,
            self.weights,
            self.audio_cache,
            &mut self.storage.cross,
            cancel,
        )?;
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
mod tests {
    impl Decoder<'_> {
        fn logits(&self, row: usize) -> &[f32] {
            self.scores(row).raw()
        }
    }

    use std::cell::Cell;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;
    use crate::encoder::reference::{
        self, AUDIO_CONTEXT, STATE, TEXT_CONTEXT, TestWeights, Tiny, VOCAB, bits, compute,
    };
    use crate::error::Error;

    const F32: crate::kernels::CacheFormat = crate::kernels::CacheFormat::F32;

    /// An encoded window that is nothing but noise.
    fn audio(positions: usize, seed: u32) -> EncoderState {
        let mut state = EncoderState::default();
        state.length = Some(positions.try_into().expect("a context length"));
        state.rows = reference::noise(positions * STATE, seed);
        state
    }

    fn decoder<'a>(tiny: &'a Tiny, compute: &'a Compute, audio: &EncoderState) -> Decoder<'a> {
        with_storage(tiny, compute, fresh(), audio, 3)
    }

    /// Storage of its own for one decoder of a test.
    fn fresh() -> &'static mut Storage {
        Box::leak(Box::default())
    }

    fn with_storage<'a>(
        tiny: &'a Tiny,
        compute: &'a Compute,
        storage: &'a mut Storage,
        audio: &EncoderState,
        beams: usize,
    ) -> Decoder<'a> {
        in_format(tiny, compute, storage, audio, beams, F32)
    }

    fn in_format<'a>(
        tiny: &'a Tiny,
        compute: &'a Compute,
        storage: &'a mut Storage,
        audio: &EncoderState,
        beams: usize,
        audio_cache: crate::kernels::CacheFormat,
    ) -> Decoder<'a> {
        let (weights, cancel) = (&tiny.decoder, Cancel::never());
        Decoder::new(weights, compute, storage, audio, beams, audio_cache, cancel)
            .expect("not cancelled")
    }

    fn prefill(decoder: &mut Decoder<'_>, prompt: &[u32], want: &[usize]) {
        decoder
            .prefill(prompt, want, Cancel::never())
            .expect("not cancelled");
    }

    fn step(decoder: &mut Decoder<'_>, parents: &[usize], tokens: &[u32]) {
        decoder
            .step(
                parents,
                tokens,
                &vec![Selection::Raw; tokens.len()],
                Cancel::never(),
            )
            .expect("not cancelled");
    }

    /// The decoder next to the texts it should hold, and the reference.
    struct Checked<'a> {
        decoder: Decoder<'a>,
        tiny: &'a Tiny,
        audio: Vec<Vec<f64>>,
        texts: Vec<Vec<u32>>,
        tolerance: f64,
    }

    impl Checked<'_> {
        fn prefill(&mut self, prompt: &[u32], want: &[usize]) {
            prefill(&mut self.decoder, prompt, want);
            self.texts = vec![prompt.to_vec()];
            let expected = self.tiny.logits(&self.audio, prompt);
            for (row, &i) in want.iter().enumerate() {
                self.check(row, &expected[i]);
            }
        }

        fn step(&mut self, parents: &[usize], tokens: &[u32]) {
            step(&mut self.decoder, parents, tokens);
            let grown = parents
                .iter()
                .zip(tokens)
                .map(|(&p, &t)| [self.texts[p].as_slice(), &[t]].concat());
            self.texts = grown.collect();
            for (row, text) in self.texts.iter().enumerate() {
                let expected = self.tiny.logits(&self.audio, text);
                self.check(row, expected.last().expect("not empty"));
            }
        }

        fn check(&self, row: usize, expected: &[f64]) {
            let expected = [expected.to_vec()];
            reference::assert_close(self.decoder.logits(row), &expected, self.tolerance);
        }
    }

    #[test]
    fn prompts_and_branching_beams_match_the_reference() {
        let compute = compute(3);
        for (format, tolerance) in TestWeights::WITH_TOLERANCE {
            let tiny = Tiny::new(&compute, format);
            for positions in [AUDIO_CONTEXT, 5, 1] {
                let audio = audio(positions, 21);
                let (rows, _) = audio.rows.as_chunks::<STATE>();
                let mut t = Checked {
                    decoder: decoder(&tiny, &compute, &audio),
                    tiny: &tiny,
                    audio: rows
                        .iter()
                        .map(|row| row.iter().copied().map(f64::from).collect())
                        .collect(),
                    texts: Vec::new(),
                    tolerance,
                };
                t.prefill(&[39, 7, 0, 23], &[3, 0, 3, 1]);
                t.step(&[0, 0, 0], &[1, 2, 38]);
                // Only the order changes, while the texts already differ.
                t.step(&[2, 0, 1], &[5, 6, 7]);
                t.step(&[1, 1, 0], &[8, 9, 10]);
                t.step(&[2, 0], &[11, 11]);
                t.step(&[1, 0, 1], &[12, 13, 14]);
                t.step(&[2], &[15]);
                // Full: the scores are good, but nothing can follow.
                assert_eq!(t.texts[0].len(), TEXT_CONTEXT);
                let full = catch_unwind(AssertUnwindSafe(|| step(&mut t.decoder, &[0], &[1])));
                assert!(full.is_err());
                // The same audio with another text.
                t.prefill(&[4], &[0]);
                t.step(&[0, 0], &[30, 31]);
            }
        }
    }

    #[test]
    fn a_single_stream_can_request_both_ranked_and_raw_rows() {
        use crate::Frames;
        use crate::token_model::Window;
        use crate::token_model::scoring::{Progress, RankRequest, Rules};
        use crate::vocab::{SpecialTokens, Vocab};

        let compute = compute(2);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        let mut model = decoder(&tiny, &compute, &audio(4, 22));
        let special = SpecialTokens {
            end_of_text: 20,
            start_of_transcript: 21,
            languages: 0,
            translate: 22,
            transcribe: 23,
            start_of_lm: 24,
            previous_text: 25,
            no_speech: 26,
            no_timestamps: 27,
            timestamp_begin: 28,
        };
        let vocab = Vocab::new(Vec::new(), special);
        let rules = Rules::new(
            &vocab,
            Window {
                start: Frames::ZERO,
                length: 4.try_into().expect("length"),
                remaining: Frames::new(8),
            },
            true,
            false,
        );
        let rank = RankRequest {
            rules: &rules,
            progress: Progress::default(),
            beam: crate::BeamWidth::GREEDY,
        };
        let (parents, tokens) = ([0, 0, 0], [4, 5, 6]);
        prefill(&mut model, &[1, 2], &[]);
        step(&mut model, &parents, &tokens);
        let mut raw: Vec<_> = (0..3).map(|i| model.logits(i).to_vec()).collect();

        prefill(&mut model, &[1, 2], &[]);
        let requests = [Selection::Rank(rank), Selection::Raw, Selection::Rank(rank)];
        model
            .step(&parents, &tokens, &requests, Cancel::never())
            .expect("step");
        assert_eq!(bits(model.logits(1)), bits(&raw[1]));
        for i in [0, 2] {
            match model.scores(i) {
                Scored::Ranked(answer) => {
                    let expected = rank.raw(compute.isa(), &mut raw[i]).expect("raw");
                    let got = answer.as_ref().expect("ranked");
                    assert_eq!(expected.total.to_bits(), got.total.to_bits());
                    assert_eq!(expected.best, got.best);
                }
                Scored::Raw(scores) => {
                    assert_eq!(compute.isa(), crate::kernels::Isa::Scalar);
                    assert_eq!(bits(scores), bits(&raw[i]));
                }
            }
        }
    }

    #[test]
    fn a_prompt_can_go_unscored() {
        let compute = compute(2);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        let mut decoder = decoder(&tiny, &compute, &audio(4, 22));
        prefill(&mut decoder, &[1, 2], &[]);
        assert!(catch_unwind(AssertUnwindSafe(|| decoder.logits(0).len())).is_err());
        step(&mut decoder, &[0], &[3]);
        let unscored = bits(decoder.logits(0));
        assert_eq!(unscored.len(), VOCAB);
        prefill(&mut decoder, &[1, 2], &[0, 1]);
        step(&mut decoder, &[0], &[3]);
        assert_eq!(bits(decoder.logits(0)), unscored);
    }

    /// Scores after a prompt and after a step of two beams.
    fn scores(decoder: &mut Decoder<'_>) -> Vec<u32> {
        prefill(decoder, &[3, 1, 4], &[2]);
        let mut scores = bits(decoder.logits(0));
        step(decoder, &[0, 0], &[1, 5]);
        for row in 0..2 {
            scores.extend(bits(decoder.logits(row)));
        }
        scores
    }

    #[test]
    fn independent_streams_match_alone_even_when_one_restarts_or_stops() {
        let cancel = Cancel::never();
        let compute = compute(3);
        for (format, _) in TestWeights::WITH_TOLERANCE {
            let mut tiny = Tiny::new(&compute, format);
            tiny.decoder.positions = reference::noise(56 * STATE, 51);
            for cache in [F32, crate::kernels::CacheFormat::Bf16] {
                let make = || {
                    [
                        in_format(&tiny, &compute, fresh(), &audio(4, 50), 3, cache),
                        in_format(&tiny, &compute, fresh(), &audio(11, 55), 3, cache),
                    ]
                };
                let mut models = make();
                let mut alone = make();
                let prompt = [2, 4, 1];
                Decoder::prefill_batch(&mut models, &prompt, &[2, 0], cancel).expect("prompt");
                for (batch, single) in models.iter().zip(&mut alone) {
                    prefill(single, &prompt, &[2, 0]);
                    for i in 0..2 {
                        assert_eq!(bits(batch.logits(i)), bits(single.logits(i)));
                    }
                }
                for i in 0..38 {
                    if i == 23 {
                        // Discard a packed, divergent beam history.
                        models[0].rewind(prompt.len());
                        prefill(&mut alone[0], &prompt, &[2]);
                    }
                    let steps = [
                        if i >= 32 {
                            Step::default()
                        } else {
                            Step {
                                parents: if i == 0 || i == 23 {
                                    vec![0, 0]
                                } else {
                                    vec![1, 0]
                                },
                                tokens: vec![i, 39 - i],
                            }
                        },
                        Step {
                            parents: vec![0],
                            tokens: vec![i],
                        },
                    ];
                    let requests = vec![Selection::Raw; steps.iter().map(|s| s.tokens.len()).sum()];
                    Decoder::step_batch(&mut models, &steps, &requests, cancel).expect("step");
                    for ((batch, single), input) in models.iter().zip(&mut alone).zip(&steps) {
                        if !input.tokens.is_empty() {
                            step(single, &input.parents, &input.tokens);
                            for row in 0..input.tokens.len() {
                                assert_eq!(bits(batch.logits(row)), bits(single.logits(row)));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sampling_rows_match_single_paths_when_other_rows_drop_out() {
        let compute = compute(3);
        for (format, _) in TestWeights::WITH_TOLERANCE {
            let mut tiny = Tiny::new(&compute, format);
            tiny.decoder.positions = reference::noise(64 * STATE, 12);
            let make = || {
                let mut model = decoder(&tiny, &compute, &audio(7, 53));
                prefill(&mut model, &[1, 3, 5], &[2]);
                model
            };
            let mut batch = make();
            let mut singles = vec![make(), make(), make()];
            for i in 0..40 {
                let mut parents: Vec<_> = (0..singles.len()).collect();
                if i == 0 {
                    parents.fill(0);
                } else if i == 6 || i == 31 {
                    parents.remove(0);
                    singles.remove(0);
                }
                let tokens = [i, 39 - i, 7];
                step(&mut batch, &parents, &tokens[..parents.len()]);
                for (row, single) in singles.iter_mut().enumerate() {
                    step(single, &[0], &[tokens[row]]);
                    assert_eq!(bits(batch.logits(row)), bits(single.logits(0)));
                }
            }
        }
    }

    #[test]
    fn causal_draft_and_rewound_suffix_match_greedy_bit_for_bit() {
        let compute = compute(4);
        for (format, _) in TestWeights::WITH_TOLERANCE {
            let mut tiny = Tiny::new(&compute, format);
            tiny.decoder.positions = reference::noise(64 * STATE, 6);
            let make = || decoder(&tiny, &compute, &audio(9, 22));
            let mut draft = make();
            let mut greedy = make();
            let tokens: Vec<_> = (0..37).collect();
            prefill(&mut draft, &tokens, &(2..37).collect::<Vec<_>>());
            prefill(&mut greedy, &tokens[..3], &[2]);
            for i in 2..=21 {
                if i > 2 {
                    step(&mut greedy, &[0], &tokens[i..=i]);
                }
                assert_eq!(bits(draft.logits(i - 2)), bits(greedy.logits(0)));
            }
            draft.rewind(22);
            for token in [38, 35, 11] {
                step(&mut draft, &[0], &[token]);
                step(&mut greedy, &[0], &[token]);
                assert_eq!(bits(draft.logits(0)), bits(greedy.logits(0)));
            }
        }
    }

    #[test]
    fn the_threads_do_not_change_a_bit() {
        for (format, _) in TestWeights::WITH_TOLERANCE {
            let run = |threads| {
                let compute = compute(threads);
                let tiny = Tiny::new(&compute, format);
                scores(&mut decoder(&tiny, &compute, &audio(9, 23)))
            };
            assert_eq!(run(1), run(5));
        }
    }

    #[test]
    fn the_next_window_leaves_nothing_of_the_last() {
        let compute = compute(2);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        let mut used = decoder(&tiny, &compute, &audio(7, 24));
        // Shorter, then longer than any before.
        for (positions, seed) in [(3, 25), (AUDIO_CONTEXT, 26)] {
            scores(&mut used);
            let audio = audio(positions, seed);
            used = used
                .next_window(&audio, Cancel::never())
                .expect("not cancelled");
            let early = catch_unwind(AssertUnwindSafe(|| step(&mut used, &[0], &[1])));
            assert!(early.is_err(), "the last window's text went on");
            assert!(catch_unwind(AssertUnwindSafe(|| used.logits(0).len())).is_err());
            let mut fresh = decoder(&tiny, &compute, &audio);
            assert_eq!(scores(&mut used), scores(&mut fresh));
        }
    }

    /// Scores of every live text through a prompt and steps that fork into all three slots.
    fn three_beams(decoder: &mut Decoder<'_>) -> Vec<u32> {
        let mut scores = Vec::new();
        prefill(decoder, &[3, 1, 4, 1, 5, 9], &[5]);
        scores.extend(bits(decoder.logits(0)));
        for (parents, tokens) in [(&[0, 0, 0][..], &[1, 2, 3][..]), (&[2, 2, 1], &[4, 5, 6])] {
            step(decoder, parents, tokens);
            for row in 0..parents.len() {
                scores.extend(bits(decoder.logits(row)));
            }
        }
        scores
    }

    #[test]
    fn storage_that_was_used_changes_nothing() {
        let compute = compute(2);
        for audio_cache in [F32, crate::kernels::CacheFormat::Bf16] {
            let tiny = Tiny::new(&compute, TestWeights::F32);
            let mut storage = Storage::default();
            // All three slots written, then two, then all three again over shorter audio, which
            // brings back a slot that was idle with the text of before.
            for (beams, positions, seed) in [(3, AUDIO_CONTEXT, 29), (2, 4, 30), (3, 6, 31)] {
                let audio = audio(positions, seed);
                let expected = if beams == 3 {
                    three_beams(&mut in_format(
                        &tiny,
                        &compute,
                        fresh(),
                        &audio,
                        beams,
                        audio_cache,
                    ))
                } else {
                    scores(&mut in_format(
                        &tiny,
                        &compute,
                        fresh(),
                        &audio,
                        beams,
                        audio_cache,
                    ))
                };
                let mut used = in_format(&tiny, &compute, &mut storage, &audio, beams, audio_cache);
                assert_eq!(used.max_beams(), beams);
                let found = if beams == 3 {
                    three_beams(&mut used)
                } else {
                    scores(&mut used)
                };
                assert_eq!(found, expected);
                // Left half way through a step, as a cancelled transcription leaves it.
                let stop = || true;
                assert!(
                    used.step(&[0, 0], &[6, 7], &[Selection::Raw; 2], Cancel::when(&stop))
                        .is_err()
                );
            }
            // A window cancelled at the end of the stacked product.
            let long = audio(AUDIO_CONTEXT, 32);
            let asked = Cell::new(0);
            let stop = || asked.replace(asked.get() + 1) == 1;
            let (weights, cancel) = (&tiny.decoder, Cancel::when(&stop));
            let cancelled = Decoder::new(
                weights,
                &compute,
                &mut storage,
                &long,
                3,
                audio_cache,
                cancel,
            )
            .is_err();
            assert!(cancelled);
            let short = audio(3, 33);
            let expected = three_beams(&mut in_format(
                &tiny,
                &compute,
                fresh(),
                &short,
                3,
                audio_cache,
            ));
            assert_eq!(
                three_beams(&mut in_format(
                    &tiny,
                    &compute,
                    &mut storage,
                    &short,
                    3,
                    audio_cache
                )),
                expected
            );
        }
    }

    /// Calls `task` with a [`Cancel`] that stops at the first question, then one that stops at the
    /// second, and so on until it gets through. Returns how often it was stopped.
    fn stop_everywhere(mut task: impl FnMut(Cancel<'_>) -> Result<()>) -> usize {
        let mut stops = 0;
        loop {
            let asked = Cell::new(0);
            let stop = || asked.replace(asked.get() + 1) == stops;
            match task(Cancel::when(&stop)) {
                Ok(()) => return stops,
                Err(error) => assert!(matches!(error, Error::Cancelled)),
            }
            stops += 1;
        }
    }

    #[test]
    fn after_a_cancel_only_a_new_prompt_works() {
        let compute = compute(2);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        let audio = audio(6, 27);
        let made = stop_everywhere(|cancel| {
            Decoder::new(&tiny.decoder, &compute, fresh(), &audio, 2, F32, cancel).map(drop)
        });
        assert!(made > 0);

        let mut decoder = decoder(&tiny, &compute, &audio);
        let expected = scores(&mut decoder);
        for prompt in [true, false] {
            let stops = stop_everywhere(|cancel| {
                assert_eq!(scores(&mut decoder), expected);
                let result = if prompt {
                    decoder.prefill(&[9, 9], &[1], cancel)
                } else {
                    decoder.step(&[1, 1, 0], &[9, 8, 7], &[Selection::Raw; 3], cancel)
                };
                if result.is_err() {
                    let logits = catch_unwind(AssertUnwindSafe(|| decoder.logits(0).len()));
                    assert!(logits.is_err());
                    let on = catch_unwind(AssertUnwindSafe(|| step(&mut decoder, &[0], &[1])));
                    assert!(on.is_err());
                }
                result
            });
            assert!(stops > 0);
        }
    }

    #[test]
    fn bad_calls_panic_and_change_nothing() {
        let compute = compute(1);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        let audio = audio(6, 28);
        let mut other = decoder(&tiny, &compute, &audio);
        scores(&mut other);
        let before = bits(other.logits(1));
        step(&mut other, &[1, 0], &[6, 7]);
        let after = bits(other.logits(0));

        // The texts and scores from before the bad call are still there, and can go on.
        let mut decoder = decoder(&tiny, &compute, &audio);
        let intact = |decoder: &mut Decoder<'_>| {
            assert_eq!(bits(decoder.logits(1)), before);
            step(decoder, &[1, 0], &[6, 7]);
            assert_eq!(bits(decoder.logits(0)), after);
        };
        let prompts: [(&[u32], &[usize]); 4] = [
            (&[], &[]),
            (&[1; TEXT_CONTEXT + 1], &[0]),
            (&[1, 40], &[0]),
            (&[1, 2], &[2]),
        ];
        for (prompt, want) in prompts {
            scores(&mut decoder);
            let bad = catch_unwind(AssertUnwindSafe(|| prefill(&mut decoder, prompt, want)));
            assert!(bad.is_err(), "{prompt:?} {want:?}");
            intact(&mut decoder);
        }
        let steps: [(&[usize], &[u32]); 5] = [
            (&[], &[]),
            (&[0], &[1, 2]),
            (&[2], &[1]),
            (&[0; 4], &[1; 4]),
            (&[0], &[40]),
        ];
        for (parents, tokens) in steps {
            scores(&mut decoder);
            let bad = catch_unwind(AssertUnwindSafe(|| step(&mut decoder, parents, tokens)));
            assert!(bad.is_err(), "{parents:?} {tokens:?}");
            intact(&mut decoder);
        }
    }
}
