//! Resolve the search once, before the first window or recovery pair.

use crate::error::{Error, OptionError, Result};
use crate::vocab::Vocab;
use crate::{
    AudioContext, BeamWidth, StopReason, TemperatureLadder, Thresholds, Timing, TranscribeOptions,
};

pub(crate) struct Plan {
    pub audio_context: AudioContext,
    pub recover: bool,
    pub(super) prompt: PromptTokens,
    pub beam: BeamWidth,
    /// How many temperatures may start together, even with a wider beam.
    pub(super) retry_batch: usize,
    pub(super) context: usize,
    /// The most tokens of a draft that this prompt and limit have room to verify.
    pub(super) draft_tokens: usize,
    pub fallback: TemperatureLadder,
    pub thresholds: Thresholds,
    pub stop_on_repetition: bool,
    pub timestamps: bool,
    pub suppress_non_speech: bool,
    pub(super) limit: TokenLimit,
}

impl Plan {
    pub fn new(vocab: &Vocab, options: TranscribeOptions, context: usize) -> Result<Self> {
        let prompt = prompt(vocab, &options, context)?;
        let limit = TokenLimit::new(options.timing, context - prompt.tokens.len());
        Ok(Self {
            audio_context: options.audio_context,
            recover: options.timing == Timing::Recover,
            prompt,
            beam: options.beam,
            retry_batch: options.fallback.batch_size(),
            context,
            // The last possible output never has to go back into the model.
            draft_tokens: limit.count - 1,
            fallback: options.fallback,
            thresholds: options.thresholds,
            stop_on_repetition: options.stop_on_repetition,
            timestamps: options.timing.timestamps(),
            suppress_non_speech: options.suppress_non_speech,
            limit,
        })
    }

    /// Rows shared by the initial beam and subsequent temperature batches.
    pub fn capacity(&self) -> usize {
        usize::from(self.beam.get()).max(self.retry_batch)
    }

    // The engine allocates exactly the planned capacity. An independently
    // supplied TokenModel can have fewer rows, even for a valid beam width.
    #[cfg(test)]
    pub(super) fn for_model(
        model: &dyn super::TokenModel,
        vocab: &Vocab,
        options: TranscribeOptions,
    ) -> Result<Self> {
        let mut plan = Self::new(vocab, options, model.context_limit())?;
        let width = usize::from(plan.beam.get());
        if width > model.max_beams() {
            return Err(Error::Options(OptionError::BeamWidth {
                width,
                capacity: model.max_beams(),
            }));
        }
        plan.retry_batch = plan.retry_batch.min(model.max_beams());
        Ok(plan)
    }
}

pub(super) struct TokenLimit {
    count: usize,
    reason: StopReason,
}

impl TokenLimit {
    fn new(timing: Timing, room: usize) -> Self {
        // The last cached token still scores one more token. At a tie
        // the model context has always taken precedence in the report.
        match timing.max_tokens() {
            Some(max) if max.get() <= room => Self {
                count: max.get(),
                reason: StopReason::TokenLimit,
            },
            _ => Self {
                count: room + 1,
                reason: StopReason::ContextLimit,
            },
        }
    }

    pub fn stop(&self, count: usize) -> Option<StopReason> {
        (count >= self.count).then_some(self.reason)
    }
}

/// What the model is given before its first token of text: the caller's
/// prompt, if any, and the tokens that start a transcript.
pub(super) struct PromptTokens {
    pub tokens: Vec<u32>,
    /// Where the start of the transcript is in `tokens`, after the caller's text.
    pub start: usize,
}

/// The scores wanted from the pass that reads the prompt, by their row.
#[derive(Clone, Copy)]
pub(super) enum PromptRow {
    /// What follows the whole prompt: the first token of the text.
    Next,
    /// What follows the start-of-transcript token, where the model says whether anyone speaks.
    NoSpeech,
}

impl PromptRow {
    pub const COUNT: usize = 2;

    pub fn index(self) -> usize {
        self as usize
    }
}

impl PromptTokens {
    /// The position in the prompt that each [`PromptRow`] is about.
    pub fn wanted(&self) -> [usize; PromptRow::COUNT] {
        let mut want = [0; PromptRow::COUNT];
        want[PromptRow::Next.index()] = self.tokens.len() - 1;
        want[PromptRow::NoSpeech.index()] = self.start;
        want
    }
}

/// Prefix the transcript with the caller's text as OpenAI does (see
/// `THIRD-PARTY-NOTICES.md`). Check the language and both prompt limits here.
pub(super) fn prompt(
    vocab: &Vocab,
    options: &TranscribeOptions,
    limit: usize,
) -> Result<PromptTokens> {
    let special = vocab.special();
    let mut prompt = Vec::new();
    if let Some(text) = &options.prompt {
        let most = (limit / 2).saturating_sub(1);
        let fits = |tokens| {
            if tokens > most {
                return Err(Error::Options(OptionError::PromptLength {
                    tokens,
                    maximum: most,
                }));
            }
            Ok(())
        };
        // Neither copy nor split a text that cannot fit however it is split.
        fits(vocab.fewest_tokens(text.as_str()))?;
        let tokens = vocab.encode(&format!(" {}", text.as_str()));
        fits(tokens.len())?;
        prompt.push(special.previous_text);
        prompt.extend(tokens);
    }
    let start = prompt.len();
    prompt.extend(special.transcription_prompt(options.language, options.timing.timestamps())?);
    // Loaded models already fit either bare prefix. Keep scripted models able to
    // exercise the last position with just the transcript start.
    let required = if start == 0 {
        prompt.len()
    } else {
        start + special.prefix_len()
    };
    if required > limit {
        return Err(Error::Options(OptionError::TextContext {
            required,
            available: limit,
        }));
    }
    Ok(PromptTokens {
        tokens: prompt,
        start,
    })
}

#[test]
fn a_prompt_over_the_limit_is_refused_with_a_count() {
    use crate::vocab::SpecialTokens;
    use crate::{Language, Prompt};

    let special = SpecialTokens::for_vocab_size(51_865).expect("a Whisper size");
    let bytes = (0..=u8::MAX).map(|b| vec![b]).collect();
    let vocab = Vocab::new(bytes, special).expect("a piece for every byte");
    let mut options = TranscribeOptions::new(Language::ENGLISH);
    // Of 20 positions a prompt gets 9, and the space in front takes one.
    for (letters, expected) in [
        (8, None),
        (9, Some(10)),
        (10, Some(10)),
        (1 << 20, Some(1 << 20)),
    ] {
        options.prompt = Prompt::new(&"a".repeat(letters));
        match (prompt(&vocab, &options, 20), expected) {
            (Ok(_), None) => {}
            (
                Err(Error::Options(OptionError::PromptLength { tokens, maximum: 9 })),
                Some(expected),
            ) => assert_eq!(tokens, expected),
            _ => panic!("{letters} letters"),
        }
    }
}

#[test]
fn caller_text_must_fit_with_either_timing() {
    use crate::vocab::SpecialTokens;
    use crate::{Language, Prompt};

    let special = SpecialTokens::for_vocab_size(51_865).expect("a Whisper size");
    let bytes = (0..=u8::MAX).map(|b| vec![b]).collect();
    let vocab = Vocab::new(bytes, special).expect("a piece for every byte");
    for timing in [Timing::Recover, Timing::Untimed { max_tokens: None }] {
        let mut options = TranscribeOptions::new(Language::ENGLISH);
        options.timing = timing;
        options.prompt = Prompt::new("a");
        assert!(matches!(
            prompt(&vocab, &options, 6),
            Err(Error::Options(OptionError::TextContext {
                required: 7,
                available: 6,
            }))
        ));
        let prefix = prompt(&vocab, &options, 7).expect("both modes fit");
        assert_eq!(prefix.tokens.len(), 7 - usize::from(timing.timestamps()));
    }
}
