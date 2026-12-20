//! The text decoder.

mod activations;

use crate::beams::BeamCache;
use crate::cancel::Cancel;
use crate::encoder::EncoderState;
use crate::error::Result;
use crate::kernels::{Compute, Epilogue, Format, KeyValues, Rows};
use crate::model::DecoderWeights;
use crate::token_model::TokenModel;
use activations::Activations;

/// What a decoder computes in, kept from one transcription to the next so that it is allocated,
/// and its pages touched, only once. It holds no window: a [`Decoder`] made with it projects the
/// audio of its window again before any text can be decoded.
#[derive(Debug, Default)]
pub struct Storage {
    /// The keys and values of the audio, per layer, with room for the model's whole audio context.
    cross: Vec<KeyValues>,
    /// The keys and values of the text.
    text: Option<BeamCache>,
    activations: Activations,
    /// `[scored][vocab]` of the last call, and possibly more that means nothing.
    logits: Vec<f32>,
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
    audio_cache: Format,
    /// How many rows of `storage.logits` are good.
    scored: usize,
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
        audio_cache: Format,
        cancel: Cancel<'_>,
    ) -> Result<Self> {
        assert!(max_beams > 0, "no beams");
        let state = weights.norm.gain.len();
        let (isa, layers, heads) = (compute.isa(), weights.layers.len(), weights.heads);
        let capacity = weights.positions.len() / state;
        let fits = |text: &BeamCache| text.fits(isa, layers, heads, state, capacity);
        match &mut storage.text {
            Some(text) if fits(text) => text.prepare(max_beams),
            text => {
                *text = Some(BeamCache::new(
                    isa, max_beams, layers, heads, state, capacity,
                ));
            }
        }
        let decoder = Self {
            weights,
            compute,
            storage,
            audio_cache,
            scored: 0,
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
        let state = self.weights.norm.gain.len();
        let positions = audio.positions;
        assert!(positions > 0, "no encoded window");
        assert_eq!(audio.output.len(), positions * state);
        self.scored = 0;
        // This opens a step for a prompt, and until that is done there is nothing to continue.
        self.text().reset();

        let (isa, heads, layers) = (
            self.compute.isa(),
            self.weights.heads,
            self.weights.layers.len(),
        );
        let (format, context) = (self.audio_cache, audio.context());
        let fits = |c: &KeyValues| {
            c.isa() == isa
                && c.heads() == heads
                && c.state() == state
                && c.format() == format
                && c.capacity() >= context
        };
        let cross = &mut self.storage.cross;
        if cross.len() != layers || !cross.iter().all(fits) {
            // Reserved for the whole audio context, so a later window never needs more.
            cross.clear();
            cross.resize_with(layers, || {
                KeyValues::with_format(isa, heads, state, context, format)
            });
        }
        let audio = Rows::dense(&audio.output, state);
        for (layer, cross) in self.weights.layers.iter().zip(&mut self.storage.cross) {
            cancel.check()?;
            let weights = &layer.cross_attention.key_value;
            let parts = cross.parts(0, positions).collect();
            self.compute.project(None, weights, audio, &mut [], parts);
            cross.finish(positions);
        }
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

    /// Ends the step that is open in `self.text`. `tokens` has equally many for each live text, all
    /// of one text before those of the next. `want` says after which of them to score what follows.
    fn advance(
        &mut self,
        tokens: &[u32],
        want: impl ExactSizeIterator<Item = usize>,
        cancel: Cancel<'_>,
    ) -> Result<()> {
        let Self {
            weights,
            compute,
            ref mut storage,
            ..
        } = *self;
        let Storage {
            cross,
            text,
            activations,
            logits,
        } = &mut **storage;
        let text = text.as_mut().expect("made by `new`");
        let state = weights.norm.gain.len();
        let each = tokens.len() / text.beams();
        let before = text.len();

        let rows = activations.start(tokens.len() * state);
        for (i, (row, &token)) in rows.chunks_exact_mut(state).zip(tokens).enumerate() {
            weights.embedding.weight.read_row(token as usize, row);
            let position = &weights.positions[(before + i % each) * state..][..state];
            for (x, position) in row.iter_mut().zip(position) {
                *x += position;
            }
        }
        for (i, (layer, cross)) in weights.layers.iter().zip(&*cross).enumerate() {
            cancel.check()?;
            let (tail, seen) = text.layer(i);
            activations.self_attention(
                compute,
                &layer.self_attention_norm,
                &layer.self_attention,
                vec![tail],
                seen,
            );
            activations.cross_attention(
                compute,
                &layer.cross_attention_norm,
                &layer.cross_attention,
                cross,
            );
            activations.feed_forward(compute, &layer.feed_forward_norm, &layer.feed_forward);
        }

        let scored = want.len();
        if scored > 0 {
            let len = scored * weights.embedding.weight.rows();
            if logits.len() < len {
                logits.resize(len, 0.0);
            }
            let rows = activations.finish_some(compute, &weights.norm, want);
            compute.linear(
                &weights.embedding,
                Rows::dense(rows, state),
                &mut logits[..len],
                Epilogue::Store,
            );
        }
        text.commit(each);
        self.scored = scored;
        Ok(())
    }
}

impl TokenModel for Decoder<'_> {
    fn vocab_size(&self) -> usize {
        self.weights.embedding.weight.rows()
    }

    fn context_limit(&self) -> usize {
        self.text_ref().capacity()
    }

    fn max_beams(&self) -> usize {
        self.text_ref().max_beams()
    }

    fn prefill(&mut self, prompt: &[u32], want: &[usize], cancel: Cancel<'_>) -> Result<()> {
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
        self.scored = 0;
        self.text().reset();
        self.advance(prompt, want.iter().copied(), cancel)
    }

    fn step(&mut self, parents: &[usize], tokens: &[u32], cancel: Cancel<'_>) -> Result<()> {
        assert_eq!(parents.len(), tokens.len());
        assert!((1..=self.max_beams()).contains(&parents.len()));
        let live = self.text_ref().beams();
        assert!(parents.iter().all(|&p| p < live), "{parents:?} of {live}");
        assert!(
            self.text_ref().len() < self.context_limit(),
            "the texts are full"
        );
        self.check_tokens(tokens);
        self.scored = 0;
        // The step is open from here on, so after any error the cache insists on a new prompt.
        self.text().begin(parents);
        self.advance(tokens, 0..tokens.len(), cancel)
    }

    fn logits(&self, row: usize) -> &[f32] {
        assert!(row < self.scored, "row {row} of {}", self.scored);
        let vocab = self.vocab_size();
        &self.storage.logits[row * vocab..][..vocab]
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;
    use crate::encoder::reference::{
        self, AUDIO_CONTEXT, Format, STATE, TEXT_CONTEXT, Tiny, VOCAB, bits, compute,
    };
    use crate::error::Error;

    const F32: crate::kernels::Format = crate::kernels::Format::F32;

    /// An encoded window that is nothing but noise.
    fn audio(positions: usize, seed: u32) -> EncoderState {
        let mut state = EncoderState::default();
        state.positions = positions;
        state.output = reference::noise(positions * STATE, seed);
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
        audio_cache: crate::kernels::Format,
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
            .step(parents, tokens, Cancel::never())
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
        for (format, tolerance) in Format::WITH_TOLERANCE {
            let tiny = Tiny::new(compute.isa(), format);
            for positions in [AUDIO_CONTEXT, 5, 1] {
                let audio = audio(positions, 21);
                let (rows, _) = audio.output.as_chunks::<STATE>();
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
    fn a_prompt_can_go_unscored() {
        let compute = compute(2);
        let tiny = Tiny::new(compute.isa(), Format::F32);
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
    fn the_threads_do_not_change_a_bit() {
        for (format, _) in Format::WITH_TOLERANCE {
            let run = |threads| {
                let compute = compute(threads);
                let tiny = Tiny::new(compute.isa(), format);
                scores(&mut decoder(&tiny, &compute, &audio(9, 23)))
            };
            assert_eq!(run(1), run(5));
        }
    }

    #[test]
    fn the_next_window_leaves_nothing_of_the_last() {
        let compute = compute(2);
        let tiny = Tiny::new(compute.isa(), Format::F32);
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
        for audio_cache in [F32, crate::kernels::Format::Bf16] {
            let tiny = Tiny::new(compute.isa(), Format::F32);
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
                assert!(used.step(&[0, 0], &[6, 7], Cancel::when(&stop)).is_err());
            }
            // A window that was cancelled after some of its layers.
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
        let tiny = Tiny::new(compute.isa(), Format::F32);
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
                    decoder.step(&[1, 1, 0], &[9, 8, 7], cancel)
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
        let tiny = Tiny::new(compute.isa(), Format::F32);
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
