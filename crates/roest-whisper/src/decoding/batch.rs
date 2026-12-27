//! Each window has its own search, prompt checkpoint and retry order.
//! Only the model passes are shared. Temperatures of one window start
//! together and use the same cache layout as branching beams.

use super::draft::{Opening, Speculation};
use super::search::{Attempt, Choice, Random, Sampling, Search, Text};
use super::{DecodedWindow, Plan, Window, segments};
use crate::decoder::Decoder;
use crate::report::WindowSegment;
use crate::token_model::{Answer, Row, Submission, TokenModel};
use crate::{Cancel, Frames, Result, vocab::Vocab};

/// Why a pair did not give two usable texts. A rejection is a decision, not a model error.
#[derive(Debug)]
pub(crate) enum PairStop {
    Rejected { fallbacks: usize },
    Left(crate::Error),
    Right(crate::Error),
    Shared(crate::Error),
}

/// Two windows of independent audio, each with its own decoder, and with a common model and options.
/// A short search can start sampling while the other is still doing beam search.
pub(crate) fn decode_pair(
    [(left, first), (right, second)]: &mut [(Decoder<'_>, Window); 2],
    vocab: &Vocab,
    plan: &Plan,
    credible: impl Fn(&DecodedWindow, Frames) -> bool,
    cancel: Cancel<'_>,
) -> Result<[DecodedWindow; 2], PairStop> {
    let [one, other] =
        [*first, *second].map(|window| Search::new(left.reductions(), vocab, window, plan));
    {
        let openings = [&one, &other].map(|search| Opening::new(search, &[]));
        let prompts = [
            Submission::new(&mut *left, openings[0].feed()),
            Submission::new(&mut *right, openings[1].feed()),
        ];
        Decoder::run_batch(prompts, cancel).map_err(PairStop::Shared)?;
    }
    let left = Session::new(left, one, &[]).map_err(PairStop::Left)?;
    let right = Session::new(right, other, &[]).map_err(PairStop::Right)?;
    together(left, right, credible, cancel, |steps| {
        Decoder::run_batch(steps, cancel)
    })
}

/// Only an idle search has a definitive winner. An earlier temperature can still displace
/// a provisional one. Read both sets of scores before deciding whether to run another pass.
pub(super) fn together<M: TokenModel>(
    mut left: Session<'_, M>,
    mut right: Session<'_, M>,
    credible: impl Fn(&DecodedWindow, Frames) -> bool,
    cancel: Cancel<'_>,
    mut batch: impl FnMut([Submission<'_, M>; 2]) -> Result<()>,
) -> Result<[DecodedWindow; 2], PairStop> {
    let mut winners = [None, None];
    loop {
        let a = left.next(cancel).map_err(PairStop::Left)?;
        let b = right.next(cancel).map_err(PairStop::Right)?;
        let fallbacks = a.started + b.started;
        for (slot, winner) in winners.iter_mut().zip([a.winner, b.winner]) {
            if let Some((text, frames)) = winner {
                if !credible(&text, frames) {
                    return Err(PairStop::Rejected { fallbacks });
                }
                *slot = Some(text);
            }
        }
        if a.step.is_idle() && b.step.is_idle() {
            return Ok(winners.map(|winner| winner.expect("both searches finished")));
        }
        batch([a.step, b.step]).map_err(PairStop::Shared)?;
    }
}

struct Progress<'a, M: ?Sized> {
    step: Submission<'a, M>,
    started: usize,
    /// Given once, on the first idle step.
    winner: Option<(DecodedWindow, Frames)>,
}

/// The search for the text of one window, with the model that holds its audio.
pub(super) struct Session<'a, M: ?Sized> {
    model: &'a mut M,
    search: Search<'a>,
    speculation: Speculation<'a>,
    attempts: Attempts,
}

impl<'a, M: TokenModel + ?Sized> Session<'a, M> {
    /// `model` has just answered the [`Opening`] of `search` with `draft`.
    pub fn new(model: &'a mut M, search: Search<'a>, draft: &'a [u32]) -> Result<Self> {
        let plan = search.plan;
        let window = search.rules.window;
        assert!(window.longest_advance() > Frames::ZERO);
        debug_assert!(model.max_beams() >= plan.capacity());
        let silence = model.answer(Opening::NO_SPEECH).no_speech();
        let no_speech_prob = silence.map_err(|_| crate::Error::NoSpeechScores {
            window_start: window.start,
        })?;
        let first =
            Opening::first_scores(plan, draft).map(|i| Answer::Raw(model.answer(i).raw().to_vec()));
        Ok(Self {
            model,
            search,
            speculation: Speculation::new(plan, draft),
            attempts: Attempts {
                no_speech_prob,
                first,
                sampling: Sampling::default(),
                active: vec![Attempt::new(Choice::Likeliest(plan.beam))],
                started: 0,
                winner: None,
            },
        })
    }

    /// Reads the answers of the last pass and goes on as far as it can without another. What it returns
    /// is what it needs next, and it is idle once the search is over.
    fn next(&mut self, cancel: Cancel<'_>) -> Result<Progress<'_, M>> {
        let Self {
            model,
            search,
            speculation,
            attempts,
        } = self;
        let search = &*search;
        let rows = loop {
            // The rows are judged when every attempt is done with them, since an attempt can take
            // back what it asked for.
            let rows = attempts.next(search, *model, speculation, cancel)?;
            if !speculation.accept(&rows) {
                break rows;
            }
        };
        let feed = speculation.feed(*model, search.plan, rows);
        let winner = if feed.is_idle() && attempts.winner.is_some() {
            Some((attempts.finish(search)?, search.rules.window.remaining))
        } else {
            None
        };
        Ok(Progress {
            step: Submission::new(*model, feed),
            started: attempts.started,
            winner,
        })
    }

    pub fn run(mut self, cancel: Cancel<'_>) -> Result<DecodedWindow> {
        loop {
            let progress = self.next(cancel)?;
            if let Some((winner, _)) = progress.winner {
                return Ok(winner);
            }
            progress.step.run(cancel)?;
        }
    }
}

/// The first search of a window, and the retries at higher temperatures.
struct Attempts {
    no_speech_prob: f32,
    // First-token scores for the retries, if there can be any. They survive the first
    // attempt, just like the prompt rows in the cache.
    first: Option<Answer>,
    sampling: Sampling,
    active: Vec<Attempt>,
    started: usize,
    winner: Option<Result<Text>>,
}

impl Attempts {
    fn silent(&self, plan: &Plan) -> bool {
        self.no_speech_prob > plan.thresholds.no_speech_prob.get()
    }

    /// In ladder order, retain an acceptable finish only until an earlier
    /// attempt succeeds. Later rows (even errors) cannot then affect it.
    fn next<'r, M: TokenModel + ?Sized>(
        &mut self,
        search: &'r Search<'_>,
        model: &mut M,
        speculation: &mut Speculation<'_>,
        cancel: Cancel<'_>,
    ) -> Result<Vec<Row<'r>>> {
        let silent = self.silent(search.plan);
        let temperatures = search.plan.fallback.as_slice();
        let mut rows = Vec::new();
        while !self.active.is_empty() {
            self.sampling.begin_step();
            let mut attempts = std::mem::take(&mut self.active).into_iter();
            while let Some(mut attempt) = attempts.next() {
                cancel.check()?;
                #[cfg(feature = "bench")]
                crate::bench::stage("search");
                let first = self.first.as_ref().filter(|_| attempt.starts_over());
                let row = attempt.row;
                let answer = |parent| {
                    first.unwrap_or_else(|| {
                        model.answer(speculation.answer().unwrap_or(row + parent))
                    })
                };
                match attempt.pick(search, answer, &mut self.sampling, &mut rows) {
                    Ok(None) => self.active.push(attempt),
                    Ok(Some(text)) => {
                        let last = attempts.len() == 0
                            && self.started == temperatures.len()
                            && self.winner.is_none();
                        if last || !(search.is_loop(&text) || search.is_unlikely(&text) && !silent)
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
            speculation.abandon();
            model.rewind(search.plan.prompt.tokens.len());
            let end = (self.started + search.plan.retry_batch).min(temperatures.len());
            for (i, &temperature) in temperatures.iter().enumerate().take(end).skip(self.started) {
                self.active.push(Attempt::new(Choice::Draw {
                    attempt: i + 1,
                    temperature,
                    random: Random::for_attempt(i, search.plan.context),
                }));
            }
            self.started = end;
        }
        Ok(rows)
    }

    fn finish(&mut self, search: &Search<'_>) -> Result<DecodedWindow> {
        let text = self.winner.take().expect("a finished search")?;
        let vocab = search.rules.vocab;
        let window = search.rules.window;
        let dropped_as_silence = self.silent(search.plan) && search.is_unlikely(&text);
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
