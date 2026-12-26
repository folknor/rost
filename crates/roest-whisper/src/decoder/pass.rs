//! One pass of the decoder over the rows of one or more windows.

use std::ops::Range;

use super::{Decoder, Scratch, open};
use crate::beams::Step;
use crate::encoder::Audio;
use crate::kernels::Compute;
use crate::model::Network;
use crate::token_model::scoring::Output;
use crate::token_model::{Feed, Selection, Submission};
use crate::{Cancel, Result};

/// A window with rows in the pass, and which of the pass's rows are its own.
pub(super) struct Stream<'s> {
    /// Its texts, which nobody can continue before the end of the pass.
    pub step: Step<'s>,
    pub audio: Audio<'s>,
    pub feed: Feed<'s>,
    /// Among the rows that go through the layers.
    pub rows: Range<usize>,
    /// Among the requests.
    requests: Range<usize>,
    /// Empty until the end of the pass.
    answers: &'s mut Vec<Output>,
    /// Where they are made meanwhile, in the allocation of the last ones.
    ready: Vec<Output>,
    /// Where its raw scores go. The first window has none here: the pass scores in its logits.
    logits: Option<&'s mut Vec<f32>>,
}

/// The rows of every window in one numbering. It is made once, and everything after reads it.
pub(super) struct Pass<'s> {
    network: &'s Network,
    compute: &'s Compute,
    streams: Vec<Stream<'s>>,
    /// Lent by the first window, whose requests are the first of the pass. So what is raw
    /// among its answers is already in place.
    scratch: &'s mut Scratch,
    logits: &'s mut Vec<f32>,
    rows: usize,
    requests: Vec<Selection<'s>>,
    /// Which row each request is about.
    wanted: Vec<usize>,
}

impl<'s> Pass<'s> {
    /// Numbers the rows of the windows that are not idle, checks all of them, and only then opens
    /// their histories.
    pub fn open<'d: 's>(
        submissions: impl IntoIterator<Item = Submission<'s, Decoder<'d>>>,
    ) -> Self {
        let mut windows = Vec::new();
        let (mut rows, mut requests, mut wanted) = (0, Vec::new(), Vec::new());
        for submission in submissions {
            let (model, feed) = submission.into_parts();
            if feed.is_idle() {
                continue;
            }
            // The model checks that what a prompt wants is inside it.
            model.check(&feed);
            let (first, request) = (rows, requests.len());
            for (row, selection) in (0..feed.requests()).map(|i| feed.request(i)) {
                wanted.push(first + row);
                requests.push(selection);
            }
            rows += feed.tokens();
            windows.push((model, feed, first..rows, request..requests.len()));
        }
        let (lender, ..) = windows.first().expect("a pass with rows");
        let (network, compute) = (lender.network, lender.compute);
        for (model, ..) in &windows {
            assert!(std::ptr::eq(model.network, network), "two models");
            assert!(std::ptr::eq(model.compute, compute), "two engines");
        }
        check_vocabulary(&requests, network);

        let mut lent = None;
        let streams = windows.into_iter().map(|(model, feed, rows, requests)| {
            let Decoder {
                audio,
                text,
                answers,
                logits,
                scratch,
                ..
            } = model;
            let mut ready = std::mem::take(answers);
            ready.clear();
            let logits = if lent.is_none() {
                lent = Some((&mut **scratch, &mut **logits));
                None
            } else {
                Some(&mut **logits)
            };
            Stream {
                step: open(text, &feed),
                audio: *audio,
                feed,
                rows,
                requests,
                answers,
                ready,
                logits,
            }
        });
        let streams = streams.collect();
        let (scratch, logits) = lent.expect("a pass with rows");
        Self {
            network,
            compute,
            streams,
            scratch,
            logits,
            rows,
            requests,
            wanted,
        }
    }

    /// Takes the rows through the layers and scores them.
    ///
    /// The caller is asked between regions of the pool, the last time before
    /// anything is scored. No scores or histories are visible until all are done.
    pub fn run(self, cancel: Cancel<'_>) -> Result<()> {
        let Self {
            network,
            compute,
            mut streams,
            scratch,
            logits,
            rows,
            requests,
            wanted,
        } = self;
        let block = network.layout().block(rows);
        scratch
            .activations
            .forward(&network.decoder, compute, block, &mut streams, cancel)?;
        cancel.check()?;
        let answers = compute
            .pool()
            .region(|| scratch.score(network, compute, block, &wanted, &requests, logits));
        hand_out(streams, answers, logits, network.layout().dims().vocab);
        Ok(())
    }
}

/// Checks that the products of every request can be ranked together.
fn check_vocabulary(requests: &[Selection<'_>], network: &Network) {
    let mut layouts = requests.iter().filter_map(|request| match request {
        Selection::Raw => None,
        Selection::Rank(rank) => Some(rank.layout()),
    });
    if let Some(layout) = layouts.next() {
        assert!(layouts.all(|other| other == layout), "two vocabularies");
        // Not that it is the vocabulary of these weights, only that the products can be ranked.
        let vocab = network.layout().dims().vocab;
        let [end, times] = layout;
        assert!(end < times && times < vocab, "another vocabulary");
    }
}

/// Gives each window its answers and its texts. All that can fail is done for every window before the
/// first gets anything, since only a finished history has scores.
fn hand_out(streams: Vec<Stream<'_>>, answers: Vec<Output>, all: &[f32], vocab: usize) {
    let mut answers = answers.into_iter();
    let ready: Vec<_> = streams
        .into_iter()
        .map(|stream| {
            let mut own = stream.ready;
            own.extend(answers.by_ref().take(stream.requests.len()));
            assert_eq!(own.len(), stream.requests.len(), "answers are missing");
            if let Some(logits) = stream.logits {
                for (i, answer) in own.iter().enumerate() {
                    if matches!(answer, Output::Raw) {
                        let to = i * vocab;
                        if logits.len() < to + vocab {
                            logits.resize(to + vocab, 0.0);
                        }
                        let from = (stream.requests.start + i) * vocab;
                        logits[to..][..vocab].copy_from_slice(&all[from..][..vocab]);
                    }
                }
            }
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
    use crate::kernels::{CacheFormat, Rows};
    use crate::reference::{LAYERS, STATE, TestWeights, Tiny, VOCAB, bits, compute, noise};
    use crate::token_model::{Row, TokenModel};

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
            let (tokens, want) = (&[2, 4, 1], &[2]);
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
        let before = bits(models[2].scores(0).raw());
        let submissions = models.iter_mut().zip(feeds);
        let mut pass =
            Pass::open(submissions.map(|(m, rows)| Submission::new(m, Feed::Rows(rows))));
        for (stream, layers) in pass.streams.iter_mut().zip([LAYERS, LAYERS - 1]) {
            for layer in 0..layers {
                let kv = noise(stream.rows.len() * 2 * STATE, 42);
                stream.step.layer(layer, Rows::dense(&kv, 2 * STATE));
            }
        }
        let answers = (0..3).map(|_| Output::Raw).collect();
        let scores = noise(3 * VOCAB, 43);
        let failed = catch_unwind(AssertUnwindSafe(|| {
            hand_out(pass.streams, answers, &scores, VOCAB);
        }));
        assert!(failed.is_err());

        let [left, right, idle] = &mut models;
        for model in [left, right] {
            for refused in [
                catch_unwind(AssertUnwindSafe(|| {
                    let _scores = model.scores(0);
                })),
                catch_unwind(AssertUnwindSafe(|| model.rewind(1))),
                catch_unwind(AssertUnwindSafe(|| {
                    drop(model.run(Feed::Rows(vec![row(1)]), Cancel::never()));
                })),
            ] {
                assert!(refused.is_err());
            }
            let (tokens, want) = (&[2, 4], &[1]);
            let prompt = model.run(Feed::Prompt { tokens, want }, Cancel::never());
            assert!(prompt.is_ok());
        }
        assert_eq!(bits(idle.scores(0).raw()), before);
        idle.run(Feed::Rows(vec![row(1)]), Cancel::never())
            .expect("a step");
        idle.rewind(2);
    }
}
