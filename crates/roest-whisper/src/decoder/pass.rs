//! One pass of the decoder over the rows of one or more windows.

use std::ops::Range;

use super::{Decoder, Storage};
use crate::token_model::scoring::Output;
use crate::token_model::{Feed, Selection, Submission};
use crate::{Cancel, Result};

/// A window with rows in the pass, and which of the pass's rows are its own.
pub(super) struct Stream<'s, 'd> {
    pub model: &'s mut Decoder<'d>,
    pub feed: Feed<'s>,
    /// Among the rows that go through the layers.
    pub rows: Range<usize>,
    /// Among the requests.
    answers: Range<usize>,
}

/// The rows of every window in one numbering. It is made once, and everything after reads it.
pub(super) struct Pass<'s, 'd> {
    /// The first one lends its buffers to all.
    streams: Vec<Stream<'s, 'd>>,
    rows: usize,
    requests: Vec<Selection<'s>>,
    /// Which row each request is about.
    wanted: Vec<usize>,
}

impl<'s, 'd> Pass<'s, 'd> {
    /// Numbers the rows of the windows that are not idle, checks all of them, and only then opens
    /// their histories.
    pub fn open(submissions: impl IntoIterator<Item = Submission<'s, Decoder<'d>>>) -> Self {
        let mut pass = Self {
            streams: Vec::new(),
            rows: 0,
            requests: Vec::new(),
            wanted: Vec::new(),
        };
        for submission in submissions {
            let (model, feed) = submission.into_parts();
            if feed.is_idle() {
                continue;
            }
            // The model checks that what a prompt wants is inside it.
            model.check(&feed);
            let (first, answer) = (pass.rows, pass.requests.len());
            for (row, selection) in (0..feed.requests()).map(|i| feed.request(i)) {
                pass.wanted.push(first + row);
                pass.requests.push(selection);
            }
            pass.rows += feed.tokens();
            pass.streams.push(Stream {
                model,
                feed,
                rows: first..pass.rows,
                answers: answer..pass.requests.len(),
            });
        }
        pass.check_shared();
        for Stream { model, feed, .. } in &mut pass.streams {
            model.open(feed);
        }
        pass
    }

    /// Checks what the windows need to have in common to share products.
    fn check_shared(&self) {
        let lender = &*self.streams.first().expect("a pass with rows").model;
        for Stream { model, .. } in &self.streams {
            assert!(std::ptr::eq(model.weights, lender.weights), "two models");
            assert!(std::ptr::eq(model.compute, lender.compute), "two engines");
        }
        let mut layouts = self.requests.iter().filter_map(|request| match request {
            Selection::Raw => None,
            Selection::Rank(rank) => Some(rank.layout()),
        });
        if let Some(layout) = layouts.next() {
            assert!(layouts.all(|other| other == layout), "two vocabularies");
            // Not that it is the vocabulary of these weights, only that the products can be ranked.
            let vocab = lender.weights.layout.dims().vocab;
            let [end, times] = layout;
            assert!(end < times && times < vocab, "another vocabulary");
        }
    }

    /// Takes the rows through the layers and scores them.
    ///
    /// The caller is asked between regions of the pool, the last time before
    /// anything is scored. No scores or histories are visible until all are done.
    pub fn run(self, cancel: Cancel<'_>) -> Result<()> {
        let Self {
            mut streams,
            rows,
            requests,
            wanted,
        } = self;
        let Decoder {
            weights, compute, ..
        } = *streams[0].model;
        let vocab = weights.layout.dims().vocab;
        let block = weights.layout.block(rows);
        let mut activations = std::mem::take(&mut streams[0].model.storage.activations);
        let result = activations.forward(weights, compute, block, &mut streams, cancel);
        streams[0].model.storage.activations = activations;
        result?;
        cancel.check()?;

        let storage = &mut *streams[0].model.storage;
        let answers = compute
            .pool()
            .region(|| storage.score(weights, compute, block, &wanted, &requests));

        // Only a finished history has scores.
        for Stream { model, feed, .. } in &mut streams {
            model.text().commit(feed.growth());
        }
        let mut answers = answers.into_iter().enumerate();
        let (lender, others) = streams.split_first_mut().expect("checked");
        // Its answers are the first, so what is raw among them is in place.
        let Storage { rows, logits, .. } = &mut *lender.model.storage;
        let own = answers.by_ref().take(lender.answers.len());
        rows.extend(own.map(|(_, answer)| answer));
        for stream in others {
            let storage = &mut *stream.model.storage;
            for (i, answer) in answers.by_ref().take(stream.answers.len()) {
                if matches!(answer, Output::Raw) {
                    let start = storage.rows.len() * vocab;
                    if storage.logits.len() < start + vocab {
                        storage.logits.resize(start + vocab, 0.0);
                    }
                    storage.logits[start..][..vocab].copy_from_slice(&logits[i * vocab..][..vocab]);
                }
                storage.rows.push(answer);
            }
        }
        Ok(())
    }
}
