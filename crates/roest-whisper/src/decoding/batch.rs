//! Each window has its own search, prompt checkpoint and retry order.
//! Only the model passes are shared. Temperatures of one window start
//! together and use the same cache layout as branching beams.

use super::search::{Attempt, Choice, Random, Search, Text};
use super::{DecodedWindow, Prepared, Rules, Window, probability, segments};
use crate::decoder::Decoder;
use crate::kernels::Isa;
use crate::token_model::{Step, TokenModel};
use crate::{Cancel, Result, Segment, TranscribeOptions, vocab::Vocab};

/// Independent audio with a common model and options. A short search
/// can start sampling while another is still doing beam search.
pub(crate) fn decode_batch(
    models: &mut [Decoder<'_>],
    vocab: &Vocab,
    isa: Isa,
    prepared: &Prepared<'_>,
    windows: &[Window],
    cancel: Cancel<'_>,
) -> Result<Vec<(DecodedWindow, usize)>> {
    assert_eq!(models.len(), windows.len());
    let prompt = prepared.prompt;
    let len = prompt.tokens.len();
    Decoder::prefill_batch(models, &prompt.tokens, &[len - 1, prompt.start], cancel)?;
    let mut sessions = models
        .iter()
        .zip(windows)
        .map(|(model, &window)| Session::new(model, vocab, isa, prepared.options, window, len))
        .collect::<Result<Vec<_>>>()?;
    loop {
        let steps = sessions
            .iter_mut()
            .zip(models.iter_mut())
            .map(|(session, model)| session.next(model, cancel))
            .collect::<Result<Vec<_>>>()?;
        if steps.iter().all(|s| s.tokens.is_empty()) {
            break;
        }
        let mut requests: Vec<_> = sessions.iter_mut().flat_map(Session::selections).collect();
        Decoder::step_batch(models, &steps, &mut requests, cancel)?;
    }
    sessions
        .into_iter()
        .map(|session| session.finish(vocab))
        .collect()
}

pub(super) struct Session<'a> {
    search: Search<'a>,
    window: Window,
    no_speech_prob: f32,
    prompt: usize,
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
        isa: Isa,
        options: &'a TranscribeOptions,
        window: Window,
        prompt: usize,
    ) -> Result<Self> {
        assert!(window.longest_advance() > 0);
        let width = options.search.width();
        if !(1..=model.max_beams()).contains(&width) {
            return Err(crate::Error::Options(crate::OptionError::BeamWidth {
                width,
                capacity: model.max_beams(),
            }));
        }
        let first = if options.fallback_temperatures.is_empty() {
            Vec::new()
        } else {
            model.logits(0).to_vec()
        };
        Ok(Self {
            search: Search {
                isa,
                rules: Rules::new(vocab, options, window),
                options,
                room: model.context_limit() - prompt,
            },
            window,
            // Row one scores the start-of-transcript position, after
            // the static vocabulary prompt and before any draft.
            no_speech_prob: probability(isa, model.logits(1), vocab.special().no_speech)
                .map_err(|error| error.at(window.start, 0, 1))?,
            prompt,
            first,
            scores: Vec::new(),
            active: vec![Attempt::new(Choice::Likeliest { width })],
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
        for accepted in 0..=draft.len() {
            cancel.check()?;
            let row = if accepted == 0 { 0 } else { accepted + 1 };
            let mut step = Step::default();
            if let Some(text) = self.active[0].pick(
                &self.search,
                row,
                |_| model.logits(row),
                &mut self.scores,
                &mut step,
            )? {
                self.winner = Some(Ok(text));
                model.rewind(self.prompt + accepted);
                return Ok(step);
            }
            if draft.get(accepted) != step.tokens.first() {
                model.rewind(self.prompt + accepted);
                return Ok(step);
            }
        }
        unreachable!("one more score than draft tokens")
    }

    pub fn selections(&mut self) -> impl Iterator<Item = super::Selection<'_>> {
        self.active
            .iter_mut()
            .flat_map(|a| a.selections(&self.search.rules, self.search.isa))
    }

    fn silent(&self) -> bool {
        self.no_speech_prob > self.search.options.thresholds.no_speech_prob
    }

    fn unlikely(&self, text: &Text) -> bool {
        text.avg_logprob() < f64::from(self.search.options.thresholds.avg_logprob)
    }

    /// In ladder order, retain an acceptable finish only until an earlier
    /// attempt succeeds. Later rows (even errors) cannot then affect it.
    pub fn next(&mut self, model: &mut dyn TokenModel, cancel: Cancel<'_>) -> Result<Step> {
        let mut step = Step::default();
        let temperatures = &self.search.options.fallback_temperatures;
        let mut restarting = false;
        while !self.active.is_empty() {
            let mut attempts = std::mem::take(&mut self.active).into_iter();
            while let Some(mut attempt) = attempts.next() {
                cancel.check()?;
                let row = attempt.row;
                let scores = |parent| {
                    if restarting {
                        &self.first[..]
                    } else {
                        model.logits(row + parent)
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
            model.rewind(self.prompt);
            restarting = true;
            let end = (self.started + model.max_beams()).min(temperatures.len());
            for (i, &temperature) in temperatures.iter().enumerate().take(end).skip(self.started) {
                self.active.push(Attempt::new(Choice::Draw {
                    temperature,
                    random: Random::for_attempt(i, model.context_limit()),
                }));
            }
            self.started = end;
        }
        Ok(step)
    }

    pub fn finish(mut self, vocab: &Vocab) -> Result<(DecodedWindow, usize)> {
        let text = self.winner.take().expect("a finished search")?;
        let window = self.window;
        let rules = &self.search.rules;
        let dropped_as_silence = self.silent() && self.unlikely(&text);
        let (segments, advance) = if dropped_as_silence {
            (Vec::new(), window.longest_advance())
        } else {
            #[allow(clippy::cast_possible_truncation)]
            let avg_logprob = text.avg_logprob() as f32;
            segments::cut(
                text.counted(rules),
                rules,
                vocab,
                window,
                |start, end, text| Segment {
                    start,
                    end,
                    text,
                    no_speech_prob: self.no_speech_prob,
                    avg_logprob,
                },
            )
        };
        Ok((
            DecodedWindow {
                report: crate::WindowReport {
                    dropped_as_silence,
                    stop: text.stop,
                    winning_temperature: text.temperature,
                    ..Default::default()
                },
                segments,
                tokens: text.tokens,
                advance,
            },
            self.started,
        ))
    }
}
