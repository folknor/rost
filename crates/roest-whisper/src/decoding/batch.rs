//! Each window has its own search, prompt checkpoint and retry order.
//! Only the model passes are shared. Temperatures of one window start
//! together and use the same cache layout as branching beams.

use super::draft::Speculation;
use super::plan::PromptRow;
use super::search::{Attempt, Choice, Random, Search, Text};
use super::{DecodedWindow, Plan, Rules, Window, probability, segments};
use crate::decoder::Decoder;
use crate::report::WindowSegment;
use crate::token_model::{Feed, Row, Scored, Submission, TokenModel};
use crate::{Cancel, Frames, Result, vocab::Vocab};

/// A shared model pass can be cancelled before either half has scores.
#[derive(Debug)]
pub(crate) enum PairError {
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
    cancel: Cancel<'_>,
) -> Result<[DecodedWindow; 2], PairError> {
    let want = plan.prompt.wanted();
    let prompt = || Feed::Prompt {
        tokens: &plan.prompt.tokens,
        want: &want,
    };
    let prompts = [
        Submission::new(&mut *left, prompt()),
        Submission::new(&mut *right, prompt()),
    ];
    Decoder::run_batch(prompts, cancel).map_err(PairError::Shared)?;
    let undrafted = Speculation::default;
    let mut left = Session::new(left, vocab, plan, *first, undrafted()).map_err(PairError::Left)?;
    let mut right =
        Session::new(right, vocab, plan, *second, undrafted()).map_err(PairError::Right)?;
    loop {
        let steps = [
            left.next(cancel).map_err(PairError::Left)?,
            right.next(cancel).map_err(PairError::Right)?,
        ];
        if steps.iter().all(Submission::is_idle) {
            break;
        }
        Decoder::run_batch(steps, cancel).map_err(PairError::Shared)?;
    }
    // A search that failed keeps its error until both are over.
    Ok([
        left.finish().map_err(PairError::Left)?,
        right.finish().map_err(PairError::Right)?,
    ])
}

/// The search for the text of one window, with the model that holds its audio.
pub(super) struct Session<'a, M: ?Sized> {
    model: &'a mut M,
    search: Search<'a>,
    speculation: Speculation<'a>,
    attempts: Attempts,
}

impl<'a, M: TokenModel + ?Sized> Session<'a, M> {
    /// `model` has just read the prompt of `plan`, with the draft of `speculation` after it.
    pub fn new(
        model: &'a mut M,
        vocab: &'a Vocab,
        plan: &'a Plan,
        window: Window,
        speculation: Speculation<'a>,
    ) -> Result<Self> {
        assert!(window.longest_advance() > Frames::ZERO);
        debug_assert!(model.max_beams() >= plan.capacity());
        let reductions = model.reductions();
        let silence = model.scores(PromptRow::NoSpeech.index()).raw();
        let no_speech_prob =
            probability(reductions, silence, vocab.special().no_speech).map_err(|_| {
                crate::Error::NoSpeechScores {
                    window_start: window.start,
                }
            })?;
        let first = model.scores(PromptRow::Next.index()).raw().to_vec();
        Ok(Self {
            model,
            search: Search {
                reductions,
                rules: Rules::new(vocab, window, plan.timestamps, plan.suppress_non_speech),
                plan,
            },
            speculation,
            attempts: Attempts {
                no_speech_prob,
                first,
                buffer: Vec::new(),
                active: vec![Attempt::new(Choice::Likeliest(plan.beam))],
                started: 0,
                winner: None,
            },
        })
    }

    /// Reads the scores of the last pass and goes on as far as it can without another. What it returns
    /// is what it needs next, and it is idle once the search is over.
    pub fn next(&mut self, cancel: Cancel<'_>) -> Result<Submission<'_, M>> {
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
        speculation.end(*model);
        Ok(Submission::new(*model, Feed::Rows(rows)))
    }

    pub fn finish(self) -> Result<DecodedWindow> {
        self.attempts.finish(&self.search)
    }
}

/// The first search of a window, and the retries at higher temperatures.
struct Attempts {
    no_speech_prob: f32,
    // First-token scores survive the first attempt, just like the
    // prompt rows in the cache. No more no-speech checks are needed.
    first: Vec<f32>,
    /// Scores to work on, kept for its allocation.
    buffer: Vec<f32>,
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
            let mut attempts = std::mem::take(&mut self.active).into_iter();
            while let Some(mut attempt) = attempts.next() {
                cancel.check()?;
                let (starts, row) = (attempt.depth == 0, attempt.row);
                let scored = |parent| {
                    if starts {
                        Scored::Raw(&self.first)
                    } else {
                        model.scores(speculation.row().unwrap_or(row + parent))
                    }
                };
                match attempt.pick(search, scored, &mut self.buffer, &mut rows) {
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
            speculation.end(model);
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

    fn finish(mut self, search: &Search<'_>) -> Result<DecodedWindow> {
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
