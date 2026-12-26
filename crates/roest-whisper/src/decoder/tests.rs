use std::panic::{AssertUnwindSafe, catch_unwind};

use super::*;
use crate::reference::{
    self, AUDIO_CONTEXT, STATE, TEXT_CONTEXT, TestWeights, Tiny, VOCAB, bits, compute,
};

const F32: crate::kernels::CacheFormat = crate::kernels::CacheFormat::F32;

impl Decoder<'_> {
    fn logits(&self, row: usize) -> &[f32] {
        self.scores(row).raw()
    }
}

/// An encoded window that is nothing but noise.
fn audio(positions: usize, seed: u32) -> EncoderState {
    let mut state = EncoderState::default();
    state.length = Some(positions.try_into().expect("a context length"));
    state.rows = reference::noise(positions * STATE, seed);
    state
}

fn extend_context(tiny: &mut Tiny, text_context: usize, seed: u32) {
    let layout = crate::model::Layout::synthetic(crate::model::Dims {
        text_context,
        ..*tiny.decoder.layout.dims()
    });
    tiny.encoder.layout = layout;
    tiny.decoder.layout = layout;
    tiny.decoder.positions = reference::noise(text_context * STATE, seed);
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
    for isa in crate::kernels::Isa::all() {
        let compute = crate::kernels::tests::compute(isa, 3);
        for (format, tolerance) in TestWeights::WITH_TOLERANCE {
            let tiny = Tiny::new(&compute, format);
            for positions in [AUDIO_CONTEXT, 5, 1] {
                let audio = audio(positions, 21);
                let (rows, _) = audio.rows.as_chunks::<STATE>();
                let mut slot = Storage::default();
                let mut t = Checked {
                    decoder: with_storage(&tiny, &compute, &mut slot, &audio, 3),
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
}

#[test]
fn a_single_stream_can_request_both_ranked_and_raw_rows() {
    use crate::Frames;
    use crate::token_model::Window;
    use crate::token_model::scoring::{Progress, RankRequest, Rules};
    use crate::vocab::{SpecialTokens, Vocab};

    let compute = compute(2);
    let tiny = Tiny::new(&compute, TestWeights::F32);
    let mut slot = Storage::default();
    let mut model = with_storage(&tiny, &compute, &mut slot, &audio(4, 22), 3);
    let special = SpecialTokens {
        end_of_text: 20,
        start_of_transcript: 21,
        languages: 0,
        transcribe: 23,
        previous_text: 25,
        no_speech: 26,
        no_timestamps: 27,
        timestamp_begin: 28,
    };
    let vocab = Vocab::scripted(Vec::new(), special);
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
    let mut slot = Storage::default();
    let mut decoder = with_storage(&tiny, &compute, &mut slot, &audio(4, 22), 3);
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
        extend_context(&mut tiny, 56, 51);
        for cache in [F32, crate::kernels::CacheFormat::Bf16] {
            let mut storage = [(); 2].map(|_| [Storage::default(), Storage::default()]);
            let [mut models, mut alone] = storage.each_mut().map(|[left, right]| {
                [
                    in_format(&tiny, &compute, left, &audio(4, 50), 3, cache),
                    in_format(&tiny, &compute, right, &audio(11, 55), 3, cache),
                ]
            });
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
        extend_context(&mut tiny, 64, 12);
        let mut storage = [(); 4].map(|_| Storage::default());
        let [mut batch, a, b, c] = storage.each_mut().map(|slot| {
            let mut model = with_storage(&tiny, &compute, slot, &audio(7, 53), 3);
            prefill(&mut model, &[1, 3, 5], &[2]);
            model
        });
        let mut singles = vec![a, b, c];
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
        extend_context(&mut tiny, 64, 6);
        let mut storage = [Storage::default(), Storage::default()];
        let [mut draft, mut greedy] = storage
            .each_mut()
            .map(|slot| with_storage(&tiny, &compute, slot, &audio(9, 22), 3));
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
        let run = |compute: Compute| {
            let tiny = Tiny::new(&compute, format);
            let mut slot = Storage::default();
            scores(&mut with_storage(
                &tiny,
                &compute,
                &mut slot,
                &audio(9, 23),
                3,
            ))
        };
        let expected = run(compute(1));
        assert_eq!(run(compute(5)), expected);
        // Nor does it matter how many regions the layers take.
        let finely = crate::kernels::tests::finely_cut(crate::kernels::Isa::detect(), 3);
        assert_eq!(run(finely), expected);
    }
}

#[test]
fn the_next_window_leaves_nothing_of_the_last() {
    let compute = compute(2);
    let tiny = Tiny::new(&compute, TestWeights::F32);
    let mut storage = Storage::default();
    let mut first = with_storage(&tiny, &compute, &mut storage, &audio(7, 24), 3);
    scores(&mut first);
    // Shorter, then longer than any before.
    for (positions, seed) in [(3, 25), (AUDIO_CONTEXT, 26)] {
        let audio = audio(positions, seed);
        let mut used = with_storage(&tiny, &compute, &mut storage, &audio, 3);
        let early = catch_unwind(AssertUnwindSafe(|| step(&mut used, &[0], &[1])));
        assert!(early.is_err(), "the last window's text went on");
        assert!(catch_unwind(AssertUnwindSafe(|| used.logits(0).len())).is_err());
        let mut slot = Storage::default();
        let mut fresh = with_storage(&tiny, &compute, &mut slot, &audio, 3);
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
                    &mut Storage::default(),
                    &audio,
                    beams,
                    audio_cache,
                ))
            } else {
                scores(&mut in_format(
                    &tiny,
                    &compute,
                    &mut Storage::default(),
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
        // A window cancelled anywhere, also at the end of the stacked product.
        let long = audio(AUDIO_CONTEXT, 32);
        let short = audio(3, 33);
        let expected = three_beams(&mut in_format(
            &tiny,
            &compute,
            &mut Storage::default(),
            &short,
            3,
            audio_cache,
        ));
        let stops = reference::stop_everywhere(|cancel| {
            let weights = &tiny.decoder;
            let made = Decoder::new(
                weights,
                &compute,
                &mut storage,
                &long,
                3,
                audio_cache,
                cancel,
            )
            .map(drop);
            let mut next = in_format(&tiny, &compute, &mut storage, &short, 3, audio_cache);
            assert_eq!(three_beams(&mut next), expected);
            made
        });
        assert!(stops >= 3, "{stops}");
    }
}

#[test]
fn after_a_cancel_only_a_new_prompt_works() {
    let compute = compute(2);
    let tiny = Tiny::new(&compute, TestWeights::F32);
    let audio = audio(6, 27);
    let made = reference::stop_everywhere(|cancel| {
        let mut slot = Storage::default();
        Decoder::new(&tiny.decoder, &compute, &mut slot, &audio, 2, F32, cancel).map(drop)
    });
    assert!(made > 0);

    // All layers in one region, or each in its own.
    let finely = crate::kernels::tests::finely_cut(compute.isa(), 2);
    for (compute, regions) in [(&compute, 1), (&finely, reference::LAYERS)] {
        let mut slot = Storage::default();
        let mut decoder = with_storage(&tiny, compute, &mut slot, &audio, 3);
        let expected = scores(&mut decoder);
        for prompt in [true, false] {
            let stops = reference::stop_everywhere(|cancel| {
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
            // Before each region of layers, and before scoring.
            assert_eq!(stops, regions + 1);
        }
    }
}

#[test]
fn a_cancelled_batch_leaves_an_idle_stream_as_it_was() {
    let compute = crate::kernels::tests::finely_cut(crate::kernels::Isa::detect(), 2);
    let tiny = Tiny::new(&compute, TestWeights::F32);
    let mut storage = [(); 3].map(|()| Storage::default());
    let [left, right, alone] = &mut storage;
    let mut models = [
        with_storage(&tiny, &compute, left, &audio(6, 34), 2),
        with_storage(&tiny, &compute, right, &audio(4, 35), 2),
    ];
    let mut alone = with_storage(&tiny, &compute, alone, &audio(4, 35), 2);
    let prompt = [2, 4, 1];
    prefill(&mut alone, &prompt, &[2]);
    step(&mut alone, &[0], &[7]);
    let expected = bits(alone.logits(0));
    let stops = reference::stop_everywhere(|cancel| {
        Decoder::prefill_batch(&mut models, &prompt, &[2], Cancel::never()).expect("prompt");
        let steps = [
            Step {
                parents: vec![0, 0],
                tokens: vec![5, 6],
            },
            Step::default(),
        ];
        let requests = [Selection::Raw; 2];
        let result = Decoder::step_batch(&mut models, &steps, &requests, cancel);
        let [busy, idle] = &mut models;
        if result.is_err() {
            assert!(catch_unwind(AssertUnwindSafe(|| busy.logits(0).len())).is_err());
            assert!(catch_unwind(AssertUnwindSafe(|| step(busy, &[0], &[1]))).is_err());
        }
        step(idle, &[0], &[7]);
        assert_eq!(bits(idle.logits(0)), expected);
        result
    });
    assert_eq!(stops, reference::LAYERS + 1);
}

#[test]
fn bad_calls_panic_and_change_nothing() {
    let compute = compute(1);
    let tiny = Tiny::new(&compute, TestWeights::F32);
    let audio = audio(6, 28);
    let mut slot = Storage::default();
    let mut other = with_storage(&tiny, &compute, &mut slot, &audio, 3);
    scores(&mut other);
    let before = bits(other.logits(1));
    step(&mut other, &[1, 0], &[6, 7]);
    let after = bits(other.logits(0));

    // The texts and scores from before the bad call are still there, and can go on.
    let mut slot = Storage::default();
    let mut decoder = with_storage(&tiny, &compute, &mut slot, &audio, 3);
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
