use std::panic::{AssertUnwindSafe, catch_unwind};

use super::*;
use crate::encoder::Encoded;
use crate::kernels::Isa;
use crate::reference::{
    self, AUDIO_CONTEXT, STATE, TEXT_CONTEXT, TestWeights, Tiny, VOCAB, bits, compute,
};
use crate::token_model::scoring::{Last, Progress, RankRequest, Rules};
use crate::token_model::{Row, Selection, Want, Window};
use crate::vocab::{SpecialTokens, Vocab};
use crate::{BeamWidth, Frames, Positions};

const F32: crate::kernels::CacheFormat = crate::kernels::CacheFormat::F32;

impl Decoder<'_> {
    fn logits(&self, row: usize) -> &[f32] {
        self.answer(row).raw()
    }
}

/// The rows of an encoded window that is nothing but noise.
fn audio(positions: usize, seed: u32) -> Vec<f32> {
    reference::noise(positions * STATE, seed)
}

fn extend_context(tiny: &mut Tiny, text_context: usize, seed: u32) {
    tiny.network
        .change_dims(|dims| dims.text_context = text_context);
    tiny.network.decoder.positions = reference::noise(text_context * STATE, seed);
}

fn with_storage<'a>(
    tiny: &'a Tiny,
    compute: &'a Compute,
    storage: &'a mut Storage,
    audio: &[f32],
    beams: usize,
) -> Decoder<'a> {
    in_format(tiny, compute, storage, audio, beams, F32)
}

fn in_format<'a>(
    tiny: &'a Tiny,
    compute: &'a Compute,
    storage: &'a mut Storage,
    audio: &[f32],
    beams: usize,
    audio_cache: crate::kernels::CacheFormat,
) -> Decoder<'a> {
    let window = Encoded::of_rows(&tiny.network, compute, audio);
    Decoder::new(&window, storage, beams, audio_cache, Cancel::never()).expect("not cancelled")
}

/// Rows that ask for raw scores.
fn raw_rows(parents: &[usize], tokens: &[u32]) -> Feed<'static> {
    assert_eq!(parents.len(), tokens.len());
    let rows = parents.iter().zip(tokens).map(|(&parent, &token)| Row {
        parent,
        token,
        selection: Selection::Raw,
    });
    Feed::Rows(rows.collect())
}

/// Raw scores after these positions of a prompt.
fn raw_after(positions: &[usize]) -> Vec<Want<'static>> {
    let want = |&position| Want {
        position,
        selection: Selection::Raw,
    };
    positions.iter().map(want).collect()
}

fn prefill(decoder: &mut Decoder<'_>, tokens: &[u32], want: &[usize]) {
    let want = &raw_after(want);
    decoder
        .run(Feed::Prompt { tokens, want }, Cancel::never())
        .expect("not cancelled");
}

fn step(decoder: &mut Decoder<'_>, parents: &[usize], tokens: &[u32]) {
    decoder
        .run(raw_rows(parents, tokens), Cancel::never())
        .expect("not cancelled");
}

/// One pass for all of `models`, each with the feed in its place.
fn together<'s, 'd: 's>(
    models: impl IntoIterator<Item = &'s mut Decoder<'d>>,
    feeds: impl IntoIterator<Item = Feed<'s>>,
    cancel: Cancel<'_>,
) -> Result<()> {
    let submissions = models.into_iter().zip(feeds);
    Decoder::run_batch(submissions.map(|(m, f)| Submission::new(m, f)), cancel)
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
                let (rows, _) = audio.as_chunks::<STATE>();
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

/// Words up to 20 and timestamps from 28, in the vocabulary of the tiny model.
fn small_vocab(end_of_text: u32) -> Vocab {
    let special = SpecialTokens {
        end_of_text,
        start_of_transcript: 21,
        languages: 0,
        transcribe: 23,
        previous_text: 25,
        no_speech: 26,
        no_timestamps: 27,
        timestamp_begin: 28,
    };
    Vocab::scripted(Vec::new(), special)
}

/// The rules for a window that is `positions` long.
fn rules(vocab: &Vocab, positions: usize) -> Rules<'_> {
    let window = Window {
        start: Frames::ZERO,
        length: positions.try_into().expect("length"),
        remaining: Frames::new(2 * positions),
    };
    Rules::new(vocab, window, true, false)
}

/// Holds the answers of `model` to `rows` against the raw scores that a decoder of its own gives for
/// the same texts.
fn check_answers(model: &Decoder<'_>, rows: &[Row<'_>], alone: &mut Decoder<'_>) {
    let isa = model.reductions();
    let (parents, tokens): (Vec<_>, Vec<_>) = rows.iter().map(|r| (r.parent, r.token)).unzip();
    step(alone, &parents, &tokens);
    for (i, row) in rows.iter().enumerate() {
        let raw = alone.logits(i);
        match (row.selection, model.answer(i)) {
            (Selection::Rank(rank), Answer::Ranked(answer)) => {
                let expected = rank.whole(isa, raw).expect("whole");
                let got = answer.as_ref().expect("ranked");
                assert_eq!(expected.total.to_bits(), got.total.to_bits(), "row {i}");
                let bits = |ranked: &crate::token_model::Ranked| -> Vec<_> {
                    ranked.best.iter().map(|b| (b.0.to_bits(), b.1)).collect()
                };
                assert_eq!(bits(&expected), bits(got), "row {i}");
            }
            (Selection::Raw, Answer::Raw(scores)) => {
                assert_eq!(bits(scores), bits(raw), "row {i}");
            }
            _ => panic!("another kind of answer for row {i}"),
        }
    }
}

/// The three windows differ in audio, in how long they are and in how far their texts have come, so
/// that rows which change places give other answers. Each window comes first once.
#[test]
fn windows_in_one_pass_get_the_answers_they_would_get_alone() {
    let vocab = small_vocab(20);
    let limits = [rules(&vocab, 4), rules(&vocab, 9), rules(&vocab, 6)];
    let rank = |window: usize, last, time, width| {
        Selection::Rank(RankRequest {
            rules: &limits[window],
            progress: Progress {
                last,
                time: Positions::new(time),
                finished: None,
            },
            beam: BeamWidth::new(width).expect("width"),
        })
    };
    let row = |parent, token, selection| Row {
        parent,
        token,
        selection,
    };
    // Unequal numbers of rows, both kinds in one window, and one window that only draws.
    let first = [
        vec![
            row(0, 4, rank(0, Last::Words, 1, 1)),
            row(0, 5, Selection::Raw),
            row(0, 6, rank(0, Last::Closing, 2, 3)),
        ],
        vec![row(0, 7, rank(1, Last::Opening, 3, 2))],
        vec![row(0, 4, Selection::Raw), row(0, 9, Selection::Raw)],
    ];
    let second = [
        vec![
            row(2, 8, rank(0, Last::Words, 2, 3)),
            row(0, 9, rank(0, Last::Nothing, 0, 3)),
        ],
        vec![
            row(0, 8, rank(1, Last::Words, 2, 3)),
            row(0, 9, rank(1, Last::Closing, 5, 1)),
        ],
        vec![row(1, 8, Selection::Raw)],
    ];
    // The last window is finished.
    let third = [
        vec![row(1, 3, rank(0, Last::Closing, 2, 3))],
        vec![row(1, 3, rank(1, Last::Closing, 5, 3))],
        vec![],
    ];
    let (prompt, want) = ([2, 4, 1], [2, 0, 2]);
    let asked = raw_after(&want);
    let audios = [audio(4, 60), audio(9, 61), audio(6, 62)];
    for isa in Isa::all() {
        let compute = crate::kernels::tests::compute(isa, 3);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        for order in [[0, 1, 2], [2, 1, 0], [1, 2, 0]] {
            // The batch in its order, then a decoder of its own for each window.
            let windows = order.into_iter().chain(0..3);
            let mut storage = [(); 6].map(|()| Storage::default());
            let mut models: Vec<_> = storage
                .iter_mut()
                .zip(windows)
                .map(|(slot, window)| with_storage(&tiny, &compute, slot, &audios[window], 3))
                .collect();
            let (batch, alone) = models.split_at_mut(3);
            let prompts = order.map(|_| Feed::Prompt {
                tokens: &prompt,
                want: &asked,
            });
            together(&mut *batch, prompts, Cancel::never()).expect("prompt");
            for (model, window) in batch.iter().zip(order) {
                prefill(&mut alone[window], &prompt, &want);
                for i in 0..want.len() {
                    assert_eq!(bits(model.logits(i)), bits(alone[window].logits(i)));
                }
            }
            for rows in [&first, &second, &third] {
                let feeds = order.map(|window| Feed::Rows(rows[window].clone()));
                together(&mut *batch, feeds, Cancel::never()).expect("step");
                for (model, window) in batch.iter().zip(order) {
                    if !rows[window].is_empty() {
                        check_answers(model, &rows[window], &mut alone[window]);
                    }
                }
            }
        }
    }
}

/// A prompt has other numbers of rows, of scores and of new positions, and can come in the same pass
/// as a step. The first one asks for no scores and still lends its buffers.
#[test]
fn prompts_and_steps_share_a_pass() {
    let vocab = small_vocab(20);
    let rules = rules(&vocab, 9);
    let rank = Selection::Rank(RankRequest {
        rules: &rules,
        progress: Progress {
            last: Last::Words,
            ..Progress::default()
        },
        beam: BeamWidth::new(3).expect("width"),
    });
    let row = |token, selection| Row {
        parent: 0,
        token,
        selection,
    };
    let steps = [
        vec![row(5, rank), row(6, Selection::Raw)],
        vec![row(7, Selection::Raw)],
    ];
    let (unscored, scored, start) = ([5, 6], [4, 7, 9], [2, 4, 1]);
    let asked = raw_after(&[2, 0, 2]);
    let feed = |window: usize| match window {
        0 => Feed::Prompt {
            tokens: &unscored,
            want: &[],
        },
        1 => Feed::Prompt {
            tokens: &scored,
            want: &asked,
        },
        _ => Feed::Rows(steps[window - 2].clone()),
    };
    let audios = [audio(4, 63), audio(9, 64), audio(6, 65), audio(5, 66)];
    for isa in Isa::all() {
        let compute = crate::kernels::tests::compute(isa, 3);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        for order in [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]] {
            let windows = order.into_iter().chain(0..4);
            let mut storage = [(); 8].map(|()| Storage::default());
            let mut models: Vec<_> = storage
                .iter_mut()
                .zip(windows)
                .map(|(slot, window)| with_storage(&tiny, &compute, slot, &audios[window], 3))
                .collect();
            for model in &mut models {
                prefill(model, &start, &[2]);
            }
            let (batch, alone) = models.split_at_mut(4);
            together(&mut *batch, order.map(feed), Cancel::never()).expect("a pass");
            for (model, window) in batch.iter().zip(order) {
                let alone = &mut alone[window];
                match window {
                    0 => {
                        prefill(alone, &unscored, &[]);
                        let none = catch_unwind(AssertUnwindSafe(|| model.logits(0).len()));
                        assert!(none.is_err());
                    }
                    1 => {
                        prefill(alone, &scored, &[2, 0, 2]);
                        for i in 0..3 {
                            assert_eq!(bits(model.logits(i)), bits(alone.logits(i)));
                        }
                    }
                    _ => check_answers(model, &steps[window - 2], alone),
                }
            }
            let next = order.map(|_| raw_rows(&[0], &[9]));
            together(&mut *batch, next, Cancel::never()).expect("a step");
            for (model, window) in batch.iter().zip(order) {
                step(&mut alone[window], &[0], &[9]);
                assert_eq!(bits(model.logits(0)), bits(alone[window].logits(0)));
            }
        }
    }
}

/// Whether it goes well or is cancelled, a pass does not touch a window that has no part in it. Not
/// even the first one, whose buffers would be the ones to borrow.
#[test]
fn a_pass_leaves_an_idle_window_as_it_was() {
    let vocab = small_vocab(20);
    let rules = rules(&vocab, 4);
    let rank = Selection::Rank(RankRequest {
        rules: &rules,
        progress: Progress::default(),
        beam: BeamWidth::GREEDY,
    });
    let compute = crate::kernels::tests::finely_cut(Isa::detect(), 2);
    let tiny = Tiny::new(&compute, TestWeights::F32);
    let (prompt, want) = ([2, 4, 1], [2]);
    for idle_first in [true, false] {
        for selection in [Selection::Raw, rank] {
            let mut storage = [(); 3].map(|()| Storage::default());
            let [left, right, alone] = &mut storage;
            let mut busy = with_storage(&tiny, &compute, left, &audio(6, 34), 2);
            let mut idle = with_storage(&tiny, &compute, right, &audio(4, 35), 2);
            let mut alone = with_storage(&tiny, &compute, alone, &audio(4, 35), 2);
            // Its texts have branched, and it has scores of both kinds.
            let branch = |model: &mut Decoder<'_>| {
                prefill(model, &prompt, &want);
                let rows = [(3, rank), (4, Selection::Raw)].map(|(token, selection)| Row {
                    parent: 0,
                    token,
                    selection,
                });
                let feed = Feed::Rows(rows.to_vec());
                model.run(feed, Cancel::never()).expect("not cancelled");
            };
            branch(&mut alone);
            let before = [0, 1].map(|row| answer(&alone, row));
            step(&mut alone, &[1], &[7]);
            let after = answer(&alone, 0);
            let stops = reference::stop_everywhere(|cancel| {
                prefill(&mut busy, &prompt, &want);
                branch(&mut idle);
                let rows = [5, 6].map(|token| Row {
                    parent: 0,
                    token,
                    selection,
                });
                let mut batch = [
                    Submission::new(&mut busy, Feed::Rows(rows.to_vec())),
                    Submission::new(&mut idle, Feed::Rows(Vec::new())),
                ];
                if idle_first {
                    batch.reverse();
                }
                let result = Decoder::run_batch(batch, cancel);
                if result.is_err() {
                    assert!(only_a_prompt_works(&mut busy));
                }
                assert_eq!([0, 1].map(|row| answer(&idle, row)), before);
                step(&mut idle, &[1], &[7]);
                assert_eq!(answer(&idle, 0), after);
                result
            });
            assert_eq!(stops, reference::LAYERS + 1);
        }
    }
}

/// A row of scores to the bit, of either kind.
fn answer(model: &Decoder<'_>, row: usize) -> Vec<u64> {
    match model.answer(row) {
        Answer::NoSpeech(_) => unreachable!("nobody asks"),
        Answer::Raw(scores) => bits(scores).into_iter().map(u64::from).collect(),
        Answer::Ranked(ranked) => {
            let ranked = ranked.as_ref().expect("ranked");
            let (unit, relative) = ranked.total.to_bits();
            let best = ranked.best.iter().flat_map(|b| [b.0.to_bits(), b.1]);
            let best = best.map(u64::from);
            [u64::from(unit), relative]
                .into_iter()
                .chain(best)
                .collect()
        }
    }
}

/// The same pass alone takes both kinds of rows too.
#[test]
fn one_window_can_mix_ranked_and_raw_rows() {
    let vocab = small_vocab(20);
    let rules = rules(&vocab, 4);
    let rank = Selection::Rank(RankRequest {
        rules: &rules,
        progress: Progress::default(),
        beam: BeamWidth::new(2).expect("width"),
    });
    for isa in Isa::all() {
        let compute = crate::kernels::tests::compute(isa, 2);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        let mut storage = [Storage::default(), Storage::default()];
        let [mut model, mut alone] = storage
            .each_mut()
            .map(|slot| with_storage(&tiny, &compute, slot, &audio(4, 22), 3));
        prefill(&mut model, &[1, 2], &[]);
        prefill(&mut alone, &[1, 2], &[]);
        let rows = [(4, rank), (5, Selection::Raw), (6, rank)].map(|(token, selection)| Row {
            parent: 0,
            token,
            selection,
        });
        let feed = Feed::Rows(rows.to_vec());
        model.run(feed, Cancel::never()).expect("not cancelled");
        check_answers(&model, &rows, &mut alone);
    }
}

/// Which window lends its buffers changes, and so does which one ends its answers with a rewind. No
/// allocation may move from one window to another, or one of them would gather more and more.
#[test]
fn raw_scores_use_the_allocations_of_their_own_window() {
    let vocab = small_vocab(20);
    let rules = rules(&vocab, 4);
    let rank = Selection::Rank(RankRequest {
        rules: &rules,
        progress: Progress::default(),
        beam: BeamWidth::GREEDY,
    });
    let rows = |selections: &[Selection<'static>]| -> Vec<Row<'static>> {
        let row = |&selection| Row {
            parent: 0,
            token: 5,
            selection,
        };
        selections.iter().map(row).collect()
    };
    let ranked = Row {
        parent: 0,
        token: 6,
        selection: rank,
    };
    for isa in Isa::all() {
        let compute = crate::kernels::tests::compute(isa, 2);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        let mut storage = [Storage::default(), Storage::default()];
        let mut models = storage
            .each_mut()
            .map(|slot| with_storage(&tiny, &compute, slot, &audio(4, 44), 3));
        let mut known = None;
        for round in 0..12 {
            for model in &mut models {
                prefill(model, &[2, 4], &[1, 0]);
            }
            let feeds = match round % 3 {
                0 => [vec![ranked], rows(&[Selection::Raw; 2])],
                1 => [rows(&[Selection::Raw]), vec![ranked]],
                _ => [vec![], rows(&[Selection::Raw; 2])],
            };
            together(&mut models, feeds.map(Feed::Rows), Cancel::never()).expect("a step");
            models[round % 2].rewind(2);
            let held = models.each_ref().map(|model| {
                let raw = model.answers.iter().filter_map(|answer| match answer {
                    Answer::Raw(scores) => Some(scores),
                    _ => None,
                });
                let mut places: Vec<_> = raw.chain(&*model.spare).map(Vec::as_ptr).collect();
                places.sort_unstable();
                places
            });
            assert!(held.iter().all(|places| places.len() == 2), "{isa:?}");
            assert_eq!(known.get_or_insert_with(|| held.clone()), &held, "{isa:?}");
        }
    }
}

/// One window starts over while the texts of the other branch.
#[test]
fn a_cancelled_batch_leaves_no_window_with_a_text() {
    let compute = crate::kernels::tests::finely_cut(Isa::detect(), 2);
    let tiny = Tiny::new(&compute, TestWeights::F32);
    let mut storage = [Storage::default(), Storage::default()];
    let [left, right] = &mut storage;
    let mut models = [
        with_storage(&tiny, &compute, left, &audio(6, 38), 2),
        with_storage(&tiny, &compute, right, &audio(4, 39), 2),
    ];
    let mut expected = None;
    let asked = raw_after(&[1]);
    let stops = reference::stop_everywhere(|cancel| {
        for model in &mut models {
            prefill(model, &[2, 4, 1], &[2]);
        }
        let prompt = Feed::Prompt {
            tokens: &[5, 6],
            want: &asked,
        };
        let result = together(&mut models, [prompt, raw_rows(&[0, 0], &[7, 8])], cancel);
        if result.is_err() {
            for model in &mut models {
                assert!(only_a_prompt_works(model));
            }
        }
        // A new prompt works, whatever happened before it.
        let scores = models.each_mut().map(scores);
        assert_eq!(expected.get_or_insert_with(|| scores.clone()), &scores);
        result
    });
    assert_eq!(stops, reference::LAYERS + 1);
}

/// One window that cannot take its rows must not cost the other its text.
#[test]
fn a_bad_window_in_a_batch_changes_none() {
    let compute = compute(2);
    let tiny = Tiny::new(&compute, TestWeights::F32);
    let other_weights = Tiny::new(&compute, TestWeights::F32);
    let other_pool = crate::reference::compute(1);
    // The end token of the last one is also its first timestamp.
    let vocabs = [20, 19, 28].map(small_vocab);
    let [rules, other_rules, no_rules] = vocabs.each_ref().map(|vocab| rules(vocab, 4));
    let rank = |rules| {
        Selection::Rank(RankRequest {
            rules,
            progress: Progress::default(),
            beam: BeamWidth::GREEDY,
        })
    };
    let (prompt, want) = ([2, 4, 1], [2]);
    let mut storage = [(); 5].map(|()| Storage::default());
    let [good, bad, fresh, weights, pool] = &mut storage;
    let mut good = with_storage(&tiny, &compute, good, &audio(6, 36), 2);
    let mut others = [
        with_storage(&tiny, &compute, bad, &audio(4, 37), 2),
        with_storage(&tiny, &compute, fresh, &audio(4, 37), 2),
        with_storage(&other_weights, &compute, weights, &audio(4, 37), 2),
        with_storage(&tiny, &other_pool, pool, &audio(4, 37), 2),
    ];
    let [bad, fresh, weights, pool] = [0, 1, 2, 3];
    prefill(&mut good, &prompt, &want);
    let before = bits(good.logits(0));
    step(&mut good, &[0], &[7]);
    let after = bits(good.logits(0));

    let row = |parent, token, selection| {
        Feed::Rows(vec![Row {
            parent,
            token,
            selection,
        }])
    };
    let raw = Selection::Raw;
    let asked = raw_after(&[3]);
    let outside = Feed::Prompt {
        tokens: &prompt,
        want: &asked,
    };
    // The first has cancelled its last pass and the second never had a prompt. Both look as if they
    // had a text.
    let cases = [
        (bad, row(0, 1, raw)),
        (fresh, row(0, 1, raw)),
        (bad, row(1, 1, raw)),
        (bad, row(0, 40, raw)),
        (bad, outside),
        (bad, row(0, 1, rank(&other_rules))),
        (weights, row(0, 1, raw)),
        (pool, row(0, 1, raw)),
        // Wrong in itself, and not only next to another.
        (bad, row(0, 1, rank(&no_rules))),
    ];
    let last = cases.len() - 1;
    for (i, (other, feed)) in cases.into_iter().enumerate() {
        let own = if i == last { raw } else { rank(&rules) };
        let other_model = &mut others[other];
        if other != fresh {
            prefill(other_model, &prompt, &want);
        }
        if i == 0 {
            let stop = || true;
            let step = other_model.run(raw_rows(&[0], &[1]), Cancel::when(&stop));
            assert!(step.is_err());
        }
        prefill(&mut good, &prompt, &want);
        let batch = [
            Submission::new(&mut good, row(0, 7, own)),
            Submission::new(other_model, feed),
        ];
        let run = || Decoder::run_batch(batch, Cancel::never());
        assert!(catch_unwind(AssertUnwindSafe(run)).is_err(), "case {i}");
        assert_eq!(bits(good.logits(0)), before, "case {i}");
        step(&mut good, &[0], &[7]);
        assert_eq!(bits(good.logits(0)), after, "case {i}");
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
            let asked = raw_after(&[2, 0]);
            let prompts = [(); 2].map(|()| Feed::Prompt {
                tokens: &prompt,
                want: &asked,
            });
            together(&mut models, prompts, cancel).expect("prompt");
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
                let steps: [(&[usize], &[u32]); 2] = [
                    if i >= 32 {
                        (&[], &[])
                    } else if i == 0 || i == 23 {
                        (&[0, 0], &[i, 39 - i])
                    } else {
                        (&[1, 0], &[i, 39 - i])
                    },
                    (&[0], &[i]),
                ];
                let feeds = steps.map(|(parents, tokens)| raw_rows(parents, tokens));
                together(&mut models, feeds, cancel).expect("step");
                for ((batch, single), (parents, tokens)) in models.iter().zip(&mut alone).zip(steps)
                {
                    if !tokens.is_empty() {
                        step(single, parents, tokens);
                        for row in 0..tokens.len() {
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
        for (block, kept) in [(vec![38, 35, 11, 29, 20], 25), (vec![4, 5, 6, 7], 28)] {
            let feed = Feed::Extend {
                tokens: block.clone(),
                selection: Selection::Raw,
            };
            draft.run(feed, Cancel::never()).expect("extension");
            for (i, token) in block[..3].iter().enumerate() {
                step(&mut greedy, &[0], &[*token]);
                assert_eq!(bits(draft.logits(i)), bits(greedy.logits(0)));
            }
            draft.rewind(kept);
        }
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
                used.run(raw_rows(&[0, 0], &[6, 7]), Cancel::when(&stop))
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
            let long = Encoded::of_rows(&tiny.network, &compute, &long);
            let made = Decoder::new(&long, &mut storage, 3, audio_cache, cancel).map(drop);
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
        let window = Encoded::of_rows(&tiny.network, &compute, &audio);
        Decoder::new(&window, &mut slot, 2, F32, cancel).map(drop)
    });
    assert!(made > 0);

    let asked = raw_after(&[1]);
    let feed = |prompt: bool| {
        if prompt {
            Feed::Prompt {
                tokens: &[9, 9],
                want: &asked,
            }
        } else {
            raw_rows(&[1, 1, 0], &[9, 8, 7])
        }
    };
    // All layers in one region, or each in its own.
    let finely = crate::kernels::tests::finely_cut(compute.isa(), 2);
    for (compute, regions) in [(&compute, 1), (&finely, reference::LAYERS)] {
        let mut slot = Storage::default();
        let mut decoder = with_storage(&tiny, compute, &mut slot, &audio, 3);
        let expected = scores(&mut decoder);
        for prompt in [true, false] {
            let stops = reference::stop_everywhere(|cancel| {
                assert_eq!(scores(&mut decoder), expected);
                let result = decoder.run(feed(prompt), cancel);
                if result.is_err() {
                    assert!(only_a_prompt_works(&mut decoder));
                }
                result
            });
            // Before each region of layers, and before scoring.
            assert_eq!(stops, regions + 1);
            // The caller's question can also panic.
            for at in 0..stops {
                assert_eq!(scores(&mut decoder), expected);
                let asked = std::cell::Cell::new(0);
                let question = || {
                    assert!(asked.replace(asked.get() + 1) < at, "the caller gives up");
                    false
                };
                let run = || decoder.run(feed(prompt), Cancel::when(&question));
                assert!(catch_unwind(AssertUnwindSafe(run)).is_err());
                assert!(only_a_prompt_works(&mut decoder));
            }
        }
    }
}

fn only_a_prompt_works(decoder: &mut Decoder<'_>) -> bool {
    let scores = catch_unwind(AssertUnwindSafe(|| {
        matches!(decoder.answer(0), Answer::Raw(_))
    }));
    let step = catch_unwind(AssertUnwindSafe(|| step(decoder, &[0], &[1])));
    let rewind = catch_unwind(AssertUnwindSafe(|| decoder.rewind(1)));
    scores.is_err() && step.is_err() && rewind.is_err()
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
    let steps: [(&[usize], &[u32]); 4] =
        [(&[], &[]), (&[2], &[1]), (&[0; 4], &[1; 4]), (&[0], &[40])];
    for (parents, tokens) in steps {
        scores(&mut decoder);
        let bad = catch_unwind(AssertUnwindSafe(|| step(&mut decoder, parents, tokens)));
        assert!(bad.is_err(), "{parents:?} {tokens:?}");
        intact(&mut decoder);
    }
}

/// Two direct passes together need strips, and one query tile straddles
/// the change of audio and causal origin. Check the stored histories too.
#[test]
fn paired_prefill_matches_direct_products_and_continues_both_histories() {
    for isa in Isa::all() {
        let team = crate::kernels::tests::finely_cut(isa, 3);
        for (format, _) in TestWeights::WITH_TOLERANCE {
            let tiny = Tiny::new(&team, format);
            let clips = [audio(9, 31), audio(4, 32)];
            let prompts: [&[u32]; 2] = [&[2, 4, 6, 8], &[9, 7, 5, 3, 1]];
            let mut storage = [(); 4].map(|()| Storage::default());
            let mut models: Vec<_> = storage
                .iter_mut()
                .zip(clips.iter().cycle())
                .map(|(slot, clip)| with_storage(&tiny, &team, slot, clip, 1))
                .collect();
            let (pair, singles) = models.split_at_mut(2);
            let want = raw_after(&[3, 0, 1]);
            together(
                &mut *pair,
                prompts.map(|tokens| Feed::Prompt {
                    tokens,
                    want: &want,
                }),
                Cancel::never(),
            )
            .expect("paired prompts");
            for ((paired, single), tokens) in pair.iter_mut().zip(singles).zip(prompts) {
                prefill(single, tokens, &[3, 0, 1]);
                for i in 0..3 {
                    assert_eq!(bits(paired.logits(i)), bits(single.logits(i)));
                }
                step(paired, &[0], &[11]);
                step(single, &[0], &[11]);
                assert_eq!(bits(paired.logits(0)), bits(single.logits(0)));
            }
        }
    }
}

#[cfg(feature = "bench")]
#[test]
fn independent_prefill_matches_strips() {
    let Ok(isa) = Isa::new(crate::KernelLevel::Avx) else {
        return;
    };
    for (format, _) in TestWeights::WITH_TOLERANCE {
        let run = |blocks, threads| {
            let mut team = crate::kernels::tests::compute(isa, threads);
            team.experiment.blocks = blocks;
            let mut tiny = Tiny::new(&team, format);
            extend_context(&mut tiny, 193, 17);
            let mut storage = Storage::default();
            let mut decoder = with_storage(&tiny, &team, &mut storage, &audio(11, 21), 1);
            let tokens: Vec<_> = (0..40).cycle().take(192).collect();
            [36, 37, 97, 192].map(|n| {
                prefill(&mut decoder, &tokens[..n], &[n - 1]);
                bits(decoder.logits(0))
            })
        };
        let expected = run(false, 1);
        assert_eq!(run(true, 3), expected);
        assert_eq!(run(false, 3), expected);
    }
}
