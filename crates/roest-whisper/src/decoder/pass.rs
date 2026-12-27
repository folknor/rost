//! One pass of the decoder over the rows of one or more windows.

use std::ops::Range;

use super::{Decoder, Scratch, open, recycle};
use crate::beams::Step;
use crate::encoder::Audio;
use crate::kernels::Compute;
use crate::model::Network;
use crate::token_model::scoring::Question;
use crate::token_model::{Answer, Feed, Selection, Submission};
use crate::{Cancel, Result};

/// A window with rows in the pass, and which of the pass's rows are its own.
pub(super) struct Stream<'s> {
    /// Its texts, which nobody can continue before the end of the pass.
    pub step: Step<'s>,
    pub audio: Audio<'s>,
    pub feed: Feed<'s>,
    /// Among the rows that go through the layers.
    pub rows: Range<usize>,
    /// How many of the questions are its own. They follow those of the streams before it.
    questions: usize,
    /// Empty until the end of the pass.
    answers: &'s mut Vec<Answer>,
    /// Where they are gathered meanwhile, in the allocation of the last ones.
    ready: Vec<Answer>,
}

/// The rows of every window in one numbering. It is made once, and everything after reads it.
pub(super) struct Pass<'s> {
    network: &'s Network,
    compute: &'s Compute,
    streams: Vec<Stream<'s>>,
    /// Lent by the first window.
    scratch: &'s mut Scratch,
    rows: usize,
    /// The rows that are projected onto the vocabulary, each once.
    wanted: Vec<usize>,
    /// In the order of the windows. The row of each is its place in `wanted`.
    questions: Vec<Question<'s>>,
    /// Where the raw scores go, one for each question that asks for them. Each comes from the window
    /// that asks, and what is in it means nothing.
    raw: Vec<Vec<f32>>,
}

impl<'s> Pass<'s> {
    /// Numbers the rows of the windows that are not idle, checks all of them, and only then opens
    /// their histories.
    pub fn open<'d: 's>(
        submissions: impl IntoIterator<Item = Submission<'s, Decoder<'d>>>,
    ) -> Self {
        let mut windows = Vec::new();
        let (mut rows, mut questions, mut wanted) = (0, Vec::new(), Vec::new());
        for submission in submissions {
            let (model, feed) = submission.into_parts();
            if feed.is_idle() {
                continue;
            }
            // The model checks that what a prompt wants is inside it.
            model.check(&feed);
            let (first, projected) = (rows, wanted.len());
            for (row, selection) in (0..feed.requests()).map(|i| feed.request(i)) {
                // Only among rows of its own, which have its audio.
                let own = &wanted[projected..];
                let known = own.iter().position(|&other| other == first + row);
                let place = projected + known.unwrap_or(own.len());
                if known.is_none() {
                    wanted.push(first + row);
                }
                let row = place;
                questions.push(Question { row, selection });
            }
            rows += feed.tokens();
            windows.push((model, feed, first..rows));
        }
        let (lender, ..) = windows.first().expect("a pass with rows");
        let (network, compute) = (lender.network, lender.compute);
        for (model, ..) in &windows {
            assert!(std::ptr::eq(model.network, network), "two models");
            assert!(std::ptr::eq(model.compute, compute), "two engines");
        }
        check_vocabulary(&questions, network);

        let mut lent = None;
        let mut raw = Vec::new();
        let streams = windows.into_iter().map(|(model, feed, rows)| {
            let Decoder {
                audio,
                text,
                answers,
                spare,
                scratch,
                ..
            } = model;
            let mut ready = std::mem::take(answers);
            recycle(&mut ready, spare);
            let selections = (0..feed.requests()).map(|i| feed.request(i).1);
            let asked = selections.filter(|selection| matches!(selection, Selection::Raw));
            raw.extend(asked.map(|_| spare.pop().unwrap_or_default()));
            lent.get_or_insert(&mut **scratch);
            Stream {
                step: open(compute, text, &feed),
                audio: *audio,
                rows,
                questions: feed.requests(),
                feed,
                answers,
                ready,
            }
        });
        let streams = streams.collect();
        let scratch = lent.expect("a pass with rows");
        Self {
            network,
            compute,
            streams,
            scratch,
            rows,
            wanted,
            questions,
            raw,
        }
    }

    /// Takes the rows through the layers and answers the questions about them.
    ///
    /// The caller is asked between regions of the pool, the last time before
    /// anything is scored. No answers or histories are visible until all are done.
    pub fn run(self, cancel: Cancel<'_>) -> Result<()> {
        let Self {
            network,
            compute,
            mut streams,
            scratch,
            rows,
            wanted,
            questions,
            raw,
        } = self;
        let block = network.layout().block(rows);
        scratch
            .activations
            .forward(&network.decoder, compute, block, &mut streams, cancel)?;
        cancel.check()?;
        #[cfg(feature = "bench")]
        crate::bench::stage("vocabulary scoring");
        let answers = compute
            .pool()
            .region(|| scratch.score(network, compute, block, &wanted, &questions, raw));
        hand_out(streams, answers);
        Ok(())
    }
}

/// Checks that the products for every question can be cut in the same way.
fn check_vocabulary(questions: &[Question<'_>], network: &Network) {
    let mut layouts = questions.iter().filter_map(|q| q.selection.layout());
    if let Some(layout) = layouts.next() {
        assert!(layouts.all(|other| other == layout), "two vocabularies");
        // Not that it is the vocabulary of these weights, only that the products can be ranked.
        let vocab = network.layout().dims().vocab;
        let [end, times] = layout;
        assert!(end < times && times < vocab, "another vocabulary");
    }
}

/// Gives each window its answers and its texts. All that can fail is done for every window before the
/// first gets anything, since only a finished history has answers.
fn hand_out(streams: Vec<Stream<'_>>, answers: Vec<Answer>) {
    let mut answers = answers.into_iter();
    let ready: Vec<_> = streams
        .into_iter()
        .map(|stream| {
            let mut own = stream.ready;
            own.extend(answers.by_ref().take(stream.questions));
            assert_eq!(own.len(), stream.questions, "answers are missing");
            (stream.step.finish(), stream.answers, own)
        })
        .collect();
    assert!(answers.next().is_none(), "answers to nobody");
    for (text, answers, own) in ready {
        *answers = own;
        text.publish();
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;
    use crate::decoder::Storage;
    use crate::encoder::Encoded;
    use crate::kernels::{CacheFormat, Isa, Rows};
    use crate::reference::{LAYERS, STATE, TestWeights, Tiny, VOCAB, bits, compute, noise};
    use crate::token_model::scoring::{Last, Progress, RankRequest, Rules};
    use crate::token_model::{Row, TokenModel, Want, Window};
    use crate::vocab::{SpecialTokens, Vocab};
    use crate::{BeamWidth, Frames};

    fn raw_after(position: usize) -> [Want<'static>; 1] {
        let selection = Selection::Raw;
        [Want {
            position,
            selection,
        }]
    }

    /// A row that several questions are about goes through the vocabulary once, and none of them sees
    /// what another masks. More different rows than the products take at a time without unpacking
    /// the weights change nothing either.
    #[test]
    fn questions_about_one_position_share_its_scores() {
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
        let window = Window {
            start: Frames::ZERO,
            length: 9_usize.try_into().expect("length"),
            remaining: Frames::new(18),
        };
        let rules = Rules::new(&vocab, window, true, false);
        let rank = |last| {
            Selection::Rank(RankRequest {
                rules: &rules,
                progress: Progress {
                    last,
                    ..Progress::default()
                },
                beam: BeamWidth::new(3).expect("width"),
            })
        };
        let silence = Selection::NoSpeech(&special);
        let (first, words) = (rank(Last::Nothing), rank(Last::Words));
        let one = [first, silence, Selection::Raw, words, silence].map(|selection| (0, selection));
        let many = (0..7).flat_map(|i| [(6 - i, words), (i, silence)]);
        let many: Vec<_> = many.chain([(3, first), (3, Selection::Raw)]).collect();
        let tokens = [21, 4, 1, 7, 7, 3, 9];
        let never = Cancel::never();
        for isa in Isa::all() {
            let compute = crate::kernels::tests::compute(isa, 3);
            for (format, _) in TestWeights::WITH_TOLERANCE {
                let tiny = Tiny::new(&compute, format);
                let rows = noise(4 * STATE, 45);
                let window = Encoded::of_rows(&tiny.network, &compute, &rows);
                let mut storage = [Storage::default(), Storage::default()];
                let [mut model, mut alone] = storage.each_mut().map(|storage| {
                    Decoder::new(&window, storage, 1, CacheFormat::F32, never).expect("a decoder")
                });
                for (tokens, asked, projected) in
                    [(&tokens[..1], &one[..], 1), (&tokens[..], &many[..], 7)]
                {
                    let want: Vec<_> = asked
                        .iter()
                        .map(|&(position, selection)| Want {
                            position,
                            selection,
                        })
                        .collect();
                    let feed = Feed::Prompt {
                        tokens,
                        want: &want,
                    };
                    let pass = Pass::open([Submission::new(&mut model, feed)]);
                    assert_eq!(pass.wanted.len(), projected);
                    pass.run(never).expect("not cancelled");
                    for (i, &(position, selection)) in asked.iter().enumerate() {
                        let want = &raw_after(position);
                        alone
                            .run(Feed::Prompt { tokens, want }, never)
                            .expect("not cancelled");
                        let expected = selection.whole(isa, alone.answer(0).raw());
                        match (model.answer(i), &expected) {
                            (Answer::Raw(got), Answer::Raw(expected)) => {
                                assert_eq!(bits(got), bits(expected));
                            }
                            (Answer::NoSpeech(got), Answer::NoSpeech(expected)) => {
                                let [got, expected] =
                                    [got, expected].map(|x| x.expect("valid").to_bits());
                                assert_eq!(got, expected);
                            }
                            (Answer::Ranked(Ok(got)), Answer::Ranked(Ok(expected))) => {
                                assert_eq!(got.total.to_bits(), expected.total.to_bits());
                                assert_eq!(got.best, expected.best);
                            }
                            _ => panic!("another kind of answer"),
                        }
                    }
                }
            }
        }
    }

    /// The second window lacks a layer when the first already has everything.
    #[test]
    fn no_window_gets_its_texts_before_all_can() {
        let compute = compute(1);
        let tiny = Tiny::new(&compute, TestWeights::F32);
        let rows = noise(4 * STATE, 41);
        let window = Encoded::of_rows(&tiny.network, &compute, &rows);
        let mut storage = [(); 3].map(|()| Storage::default());
        let mut models = storage.each_mut().map(|storage| {
            let never = Cancel::never();
            let mut model =
                Decoder::new(&window, storage, 2, CacheFormat::F32, never).expect("a decoder");
            let (tokens, want) = (&[2, 4, 1], &raw_after(2));
            model
                .run(Feed::Prompt { tokens, want }, never)
                .expect("a prompt");
            model
        });
        let row = |token| Row {
            parent: 0,
            token,
            selection: Selection::Raw,
        };
        let feeds = [vec![row(5), row(6)], vec![row(7)], vec![]];
        let before = bits(models[2].answer(0).raw());
        let submissions = models.iter_mut().zip(feeds);
        let mut pass =
            Pass::open(submissions.map(|(m, rows)| Submission::new(m, Feed::Rows(rows))));
        for (stream, layers) in pass.streams.iter_mut().zip([LAYERS, LAYERS - 1]) {
            for layer in 0..layers {
                let kv = noise(stream.rows.len() * 2 * STATE, 42);
                stream.step.layer(layer, Rows::dense(&kv, 2 * STATE));
            }
        }
        let scores = noise(3 * VOCAB, 43);
        let answers = scores.chunks(VOCAB).map(|row| Answer::Raw(row.to_vec()));
        let answers = answers.collect();
        let failed = catch_unwind(AssertUnwindSafe(|| {
            hand_out(pass.streams, answers);
        }));
        assert!(failed.is_err());

        let [left, right, idle] = &mut models;
        for model in [left, right] {
            for refused in [
                catch_unwind(AssertUnwindSafe(|| {
                    let _answer = model.answer(0);
                })),
                catch_unwind(AssertUnwindSafe(|| model.rewind(1))),
                catch_unwind(AssertUnwindSafe(|| {
                    drop(model.run(Feed::Rows(vec![row(1)]), Cancel::never()));
                })),
            ] {
                assert!(refused.is_err());
            }
            let (tokens, want) = (&[2, 4], &raw_after(1));
            let prompt = model.run(Feed::Prompt { tokens, want }, Cancel::never());
            assert!(prompt.is_ok());
        }
        assert_eq!(bits(idle.answer(0).raw()), before);
        idle.run(Feed::Rows(vec![row(1)]), Cancel::never())
            .expect("a step");
        idle.rewind(2);
    }
}
