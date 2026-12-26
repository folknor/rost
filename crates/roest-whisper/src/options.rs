//! Model-independent settings for one clip. Only the language and prompt
//! need a loaded model to tell whether they can be used.

use std::borrow::Cow;
use std::num::NonZeroUsize;
use std::{fmt, str::FromStr};

use crate::error::{Error, OptionError, Result};
use crate::{ContextLength, Frames, Language, Positions};

mod thresholds;
pub use thresholds::{AverageLogProb, Entropy, NoSpeechProb, Thresholds};

// A scheduling limit independent of BeamWidth::MAX. A wider beam can
// reserve more rows without starting more speculative retries.
const FALLBACK_BATCH_CAP: usize = 8;
const DEFAULT_AVG_LOGPROB: f32 = -1.0;
const DEFAULT_NO_SPEECH_PROB: f32 = 0.6;
const DEFAULT_ENTROPY: f32 = 2.4;
const DEFAULT_FALLBACK_TEMPERATURES: [f32; 5] = [0.2, 0.4, 0.6, 0.8, 1.0];
const _: () = assert!(DEFAULT_FALLBACK_TEMPERATURES.len() <= FALLBACK_BATCH_CAP);

/// How to transcribe one clip. Each window starts afresh with the same
/// prompt. Carrying the previous window's text can spread hallucinations.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscribeOptions {
    pub language: Language,
    pub prompt: Option<Prompt>,
    pub beam: BeamWidth,
    pub audio_context: AudioContext,
    pub timing: Timing,
    /// Never produce tokens that only describe sounds, such as brackets and music notes.
    pub suppress_non_speech: bool,
    /// Stop a window early when the text repeats itself.
    pub stop_on_repetition: bool,
    pub fallback: TemperatureLadder,
    pub thresholds: Thresholds,
}

impl TranscribeOptions {
    /// Greedy decoding over the full audio context with whisper.cpp's fallback and thresholds.
    pub fn new(language: Language) -> Self {
        Self {
            language,
            prompt: None,
            beam: BeamWidth::GREEDY,
            audio_context: AudioContext::Full,
            timing: Timing::Recover,
            suppress_non_speech: false,
            stop_on_repetition: true,
            fallback: TemperatureLadder::default(),
            thresholds: Thresholds::default(),
        }
    }
}

/// The options that a preview has. It is always greedy, without timestamps or temperature retries.
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewOptions {
    pub language: Language,
    pub prompt: Option<Prompt>,
    pub audio_context: AudioContext,
    pub suppress_non_speech: bool,
    pub stop_on_repetition: bool,
    pub max_tokens: Option<NonZeroUsize>,
    pub thresholds: Thresholds,
}

impl From<&TranscribeOptions> for PreviewOptions {
    fn from(options: &TranscribeOptions) -> Self {
        Self {
            language: options.language,
            prompt: options.prompt.clone(),
            audio_context: options.audio_context,
            suppress_non_speech: options.suppress_non_speech,
            stop_on_repetition: options.stop_on_repetition,
            max_tokens: options.timing.max_tokens(),
            thresholds: options.thresholds,
        }
    }
}

impl PreviewOptions {
    pub(crate) fn into_options(self) -> TranscribeOptions {
        TranscribeOptions {
            language: self.language,
            prompt: self.prompt,
            beam: BeamWidth::GREEDY,
            audio_context: self.audio_context,
            timing: Timing::Untimed {
                max_tokens: self.max_tokens,
            },
            suppress_non_speech: self.suppress_non_speech,
            stop_on_repetition: self.stop_on_repetition,
            fallback: TemperatureLadder::OFF,
            thresholds: self.thresholds,
        }
    }
}

/// Text the model reads before every window, to encourage its words. It goes
/// after `<|startofprev|>` with a leading space. Preparing the options refuses
/// one that takes more than half the model's text context less one token.
#[derive(Clone, PartialEq, Eq)]
pub struct Prompt(String);

impl std::fmt::Debug for Prompt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Prompt").finish_non_exhaustive()
    }
}

impl Prompt {
    /// `text` without the white space around it. Blank text is no prompt.
    pub fn new(text: &str) -> Option<Self> {
        let text = text.trim();
        (!text.is_empty()).then(|| Self(text.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A window's token limit counts text and timestamps, excluding the prompt
/// and end token. The model's text context always limits decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Timing {
    /// Time the text and retry windows that may have missed speech. With Full or Fit context,
    /// look for a pause to avoid a short last window. Without a suitable pause the short
    /// window remains. See [`crate::Engine::transcribe`].
    Recover,
    /// Time the text without moving window boundaries to pauses or retrying in halves.
    Timed { max_tokens: Option<NonZeroUsize> },
    /// One segment per window.
    Untimed { max_tokens: Option<NonZeroUsize> },
}

impl Timing {
    pub fn timestamps(self) -> bool {
        !matches!(self, Self::Untimed { .. })
    }

    pub fn max_tokens(self) -> Option<NonZeroUsize> {
        match self {
            Self::Recover => None,
            Self::Timed { max_tokens } | Self::Untimed { max_tokens } => max_tokens,
        }
    }
}

/// Texts kept side by side. Width one is greedy. Wider beams follow
/// the likeliest continuations. At the same width, whisper.cpp can
/// return different text because it draws candidates with replacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BeamWidth(u8);

impl BeamWidth {
    // The library defaults to greedy. Dictation chooses its own width.
    // Examples can request any supported width, and the packed decoder
    // kernels select their fast paths by actual row count, which varies
    // even within one search as paths branch and finish.
    pub const GREEDY: Self = Self(1);

    /// The widest the engine takes, to bound its decoder cache.
    pub const MAX: Self = Self(8);

    pub const fn new(width: u8) -> Option<Self> {
        if width >= Self::GREEDY.0 && width <= Self::MAX.0 {
            Some(Self(width))
        } else {
            None
        }
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

impl TryFrom<u8> for BeamWidth {
    type Error = Error;

    fn try_from(width: u8) -> Result<Self> {
        Self::new(width).ok_or(Error::Options(OptionError::BeamWidth {
            width: width.into(),
            capacity: Self::MAX.0.into(),
        }))
    }
}

impl FromStr for BeamWidth {
    type Err = String;

    fn from_str(text: &str) -> std::result::Result<Self, String> {
        text.parse()
            .ok()
            .and_then(Self::new)
            .ok_or_else(|| format!("expected 1 to {} beams", Self::MAX))
    }
}

impl fmt::Display for BeamWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Retry a bad decode in order, keeping the first good sample or the last.
/// Every window of every clip starts the same deterministic sequence of random draws.
/// Each retry reserves one full text context of random draws in ladder order.
/// Changing the model's text context length shifts the draws for every retry
/// after the first. Batching has no effect on the draws.
#[derive(Clone, Debug, PartialEq)]
pub struct TemperatureLadder(Cow<'static, [f32]>);

impl TemperatureLadder {
    pub const OFF: Self = Self(Cow::Borrowed(&[]));

    /// Each temperature must be positive and finite. An empty list disables retries.
    pub fn new(temperatures: Vec<f32>) -> Result<Self> {
        for &t in &temperatures {
            if !t.is_finite() || t <= 0.0 {
                return Err(Error::Options(OptionError::FallbackTemperature(t)));
            }
        }
        Ok(Self(Cow::Owned(temperatures)))
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.0
    }

    pub(crate) fn batch_size(&self) -> usize {
        self.0.len().min(FALLBACK_BATCH_CAP)
    }
}

impl Default for TemperatureLadder {
    fn default() -> Self {
        Self(Cow::Borrowed(&DEFAULT_FALLBACK_TEMPERATURES))
    }
}

/// How much of the encoder's 30 s window to compute. Short clips gain
/// from a short context, but too little silence after the audio hurts accuracy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioContext {
    Full,
    /// Audio up to the clip end or an earlier planned cut, plus a margin and bounded
    /// by the full window.
    Fit {
        margin: Positions,
        minimum: Option<ContextLength>,
    },
    /// The same even if the audio takes several windows.
    Fixed(ContextLength),
}

impl AudioContext {
    /// What to encode for this much audio up to the clip end or an earlier planned cut.
    pub fn length(self, remaining: Frames) -> ContextLength {
        match self {
            Self::Full => ContextLength::FULL,
            Self::Fit { margin, minimum } => ContextLength::fitting(
                Positions::covering(remaining).saturating_add(margin),
                minimum,
            ),
            Self::Fixed(length) => length,
        }
    }

    /// Whether both give the same length for any audio. It can say no when they do.
    pub(crate) fn always_as(self, other: Self) -> bool {
        // No length is longer than the full one, and more audio never gives a shorter one.
        let always_full = |context: Self| context.length(Frames::ZERO) == ContextLength::FULL;
        self == other || (always_full(self) && always_full(other))
    }
}

#[cfg(test)]
mod tests;
