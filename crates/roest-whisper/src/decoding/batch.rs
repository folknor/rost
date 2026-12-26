//! Each window has its own search, prompt checkpoint and retry order.
//! Only the model passes are shared. Temperatures of one window start
//! together and use the same cache layout as branching beams.

use super::search::{Attempt, Choice, Random, Search, Text};
use super::{DecodedWindow, Plan, Rules, Window, probability, segments};
use crate::decoder::Decoder;
use crate::report::WindowSegment;
use crate::token_model::{Scored, Selection, Step, TokenModel};
use crate::{BeamWidth, Cancel, Frames, Result, vocab::Vocab};

/// A shared model pass can be cancelled before either half has scores.
#[derive(Debug)]
pub(crate) enum PairError {
    Left(crate::Error),
    Right(crate::Error),
    Shared(crate::Error),
}

/// Two windows of independent audio with a common model and options. A short search
/// can start sampling while the other is still doing beam search.
pub(crate) fn decode_pair(
    models: &mut [Decoder<'_>; 2],
    vocab: &Vocab,
    plan: &Plan,
    windows: [Window; 2],
    cancel: Cancel<'_>,
) -> Result<[DecodedWindow; 2], PairError> {
    let prompt = &plan.prompt;
    let len = prompt.tokens.len();
    Decoder::prefill_batch(models, &prompt.tokens, &[len - 1, prompt.start], cancel)
        .map_err(PairError::Shared)?;
    let mut left = Session::new(&models[0], vocab, plan, windows[0]).map_err(PairError::Left)?;
    let mut right = Session::new(&models[1], vocab, plan, windows[1]).map_err(PairError::Right)?;
    loop {
        let steps = [
            left.next(&mut models[0], cancel).map_err(PairError::Left)?,
            right
                .next(&mut models[1], cancel)
                .map_err(PairError::Right)?,
        ];
        if steps.iter().all(|s| s.tokens.is_empty()) {
            break;
        }
        let requests: Vec<_> = left.selections().chain(right.selections()).collect();
        Decoder::step_batch(models, &steps, &requests, cancel).map_err(PairError::Shared)?;
    }
    // A search that failed keeps its error until both are over.
    Ok([
        left.finish().map_err(PairError::Left)?,
        right.finish().map_err(PairError::Right)?,
    ])
}

pub(super) struct Session<'a> {
    search: Search<'a>,
    no_speech_prob: f32,
    // First-token scores survive the first attempt, just like the
    // prompt rows in the cache. No more no-speech checks are needed.
    first: Vec<f32>,
    scores: Vec<f32>,
    active: Vec<Attempt>,
    started: usize,
    winner: Option<Result<Text>>,
}

impl<'a> Session<'a> {
    pub fn new(
        model: &dyn TokenModel,
        vocab: &'a Vocab,
        plan: &'a Plan,
        window: Window,
    ) -> Result<Self> {
        assert!(window.longest_advance() > Frames::ZERO);
        debug_assert!(model.max_beams() >= plan.capacity());
        let first = if plan.fallback.as_slice().is_empty() {
            Vec::new()
        } else {
            model.scores(0).raw().to_vec()
        };
        let reductions = model.reductions();
        Ok(Self {
            search: Search {
                reductions,
                rules: Rules::new(vocab, window, plan.timestamps, plan.suppress_non_speech),
                plan,
            },
            // Row one scores the start-of-transcript position, after
            // the static vocabulary prompt and before any draft.
            no_speech_prob: probability(
                reductions,
                model.scores(1).raw(),
                vocab.special().no_speech,
            )
            .map_err(|_| crate::Error::NoSpeechScores {
                window_start: window.start,
            })?,
            first,
            scores: Vec::new(),
            active: vec![Attempt::new(Choice::Likeliest(plan.beam))],
            started: 0,
            winner: None,
        })
    }

    /// The causal prefill has scored the whole draft. Read only as far
    /// as ordinary greedy choices agree. The step after a mismatch must
    /// write the model's choice at the rejected position.
    pub fn verify(
        &mut self,
        model: &mut dyn TokenModel,
        draft: &[u32],
        cancel: Cancel<'_>,
    ) -> Result<Step> {
        if draft.is_empty() {
            return self.next(model, cancel);
        }
        let plan = self.search.plan;
        assert!(
            plan.beam == BeamWidth::GREEDY
                && plan.fallback.as_slice().is_empty()
                && !plan.timestamps,
            "only the search of a preview can verify a draft"
        );
        for accepted in 0..=draft.len() {
            cancel.check()?;
            let row = if accepted == 0 { 0 } else { accepted + 1 };
            let mut step = Step::default();
            if let Some(text) = self.active[0].pick(
                &self.search,
                row,
                |_| model.scores(row),
                &mut self.scores,
                &mut step,
            )? {
                self.winner = Some(Ok(text));
                model.rewind(self.search.plan.prompt.tokens.len() + accepted);
                return Ok(step);
            }
            if draft.get(accepted) != step.tokens.first() {
                model.rewind(self.search.plan.prompt.tokens.len() + accepted);
                return Ok(step);
            }
        }
        unreachable!("one more score than draft tokens")
    }

    pub fn selections(&self) -> impl Iterator<Item = Selection<'_>> {
        self.active
            .iter()
            .flat_map(|a| a.selections(&self.search.rules))
    }

    fn silent(&self) -> bool {
        self.no_speech_prob > self.search.plan.thresholds.no_speech_prob.get()
    }

    fn unlikely(&self, text: &Text) -> bool {
        text.avg_logprob() < f64::from(self.search.plan.thresholds.avg_logprob.get())
    }

    /// In ladder order, retain an acceptable finish only until an earlier
    /// attempt succeeds. Later rows (even errors) cannot then affect it.
    pub fn next(&mut self, model: &mut dyn TokenModel, cancel: Cancel<'_>) -> Result<Step> {
        let mut step = Step::default();
        let temperatures = self.search.plan.fallback.as_slice();
        let mut restarting = false;
        while !self.active.is_empty() {
            let mut attempts = std::mem::take(&mut self.active).into_iter();
            while let Some(mut attempt) = attempts.next() {
                cancel.check()?;
                let row = attempt.row;
                let scores = |parent| {
                    if restarting {
                        Scored::Raw(&self.first)
                    } else {
                        model.scores(row + parent)
                    }
                };
                match attempt.pick(
                    &self.search,
                    if restarting { 0 } else { row },
                    scores,
                    &mut self.scores,
                    &mut step,
                ) {
                    Ok(None) => self.active.push(attempt),
                    Ok(Some(text)) => {
                        let last = attempts.len() == 0
                            && self.started == temperatures.len()
                            && self.winner.is_none();
                        if last
                            || !(self.search.is_loop(&text)
                                || self.unlikely(&text) && !self.silent())
                        {
                            self.winner = Some(Ok(text));
                            break;
                        }
                    }
                    Err(error) => {
                        self.winner = Some(Err(error));
                        break;
                    }
                }
            }
            if !self.active.is_empty() || self.winner.is_some() {
                break;
            }
            model.rewind(self.search.plan.prompt.tokens.len());
            restarting = true;
            let end = (self.started + self.search.plan.retry_batch).min(temperatures.len());
            for (i, &temperature) in temperatures.iter().enumerate().take(end).skip(self.started) {
                self.active.push(Attempt::new(Choice::Draw {
                    attempt: i + 1,
                    temperature,
                    random: Random::for_attempt(i, self.search.plan.context),
                }));
            }
            self.started = end;
        }
        Ok(step)
    }

    pub fn finish(mut self) -> Result<DecodedWindow> {
        let text = self.winner.take().expect("a finished search")?;
        let vocab = self.search.rules.vocab;
        let window = self.search.rules.window;
        let dropped_as_silence = self.silent() && self.unlikely(&text);
        let (segments, advance) = if dropped_as_silence {
            (Vec::new(), window.longest_advance())
        } else {
            #[allow(clippy::cast_possible_truncation)]
            let avg_logprob = text.avg_logprob() as f32;
            segments::cut(text.counted(), vocab, window, |start, end, text| {
                WindowSegment {
                    start,
                    end,
                    text,
                    no_speech_prob: self.no_speech_prob,
                    avg_logprob,
                }
            })
        };
        Ok(DecodedWindow {
            report: crate::WindowReport {
                start: window.start.duration(),
                dropped_as_silence,
                stop: text.stop,
                winning_temperature: text.temperature,
                fallbacks: self.started,
                ..Default::default()
            },
            segments,
            tokens: text.tokens,
            advance,
        })
    }
}
