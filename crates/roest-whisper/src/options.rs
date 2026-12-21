//! Model-independent settings for one clip. Only the language and prompt
//! need a loaded model to tell whether they can be used.

use std::borrow::Cow;
use std::num::NonZeroUsize;
use std::{fmt, str::FromStr};

use crate::error::{Error, OptionError, Result};
use crate::{FRAMES_PER_POSITION, Language, WINDOW_POSITIONS};

mod thresholds;
pub use thresholds::{AverageLogProb, Entropy, NoSpeechProb, Thresholds};

/// Maximum beam width accepted by the engine, to bound its decoder cache.
pub const MAX_BEAM_WIDTH: u8 = 8;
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
    /// Words to encourage, given after `<|startofprev|>` with a leading space.
    /// Blank text gives no prompt. At most half the model's text context
    /// less one token. Longer prompts are refused.
    pub prompt: String,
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
            prompt: String::new(),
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

/// Only greedy, untimed decoding without temperature retries can verify a draft.
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewOptions {
    pub language: Language,
    pub prompt: String,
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

/// A window's token limit counts text and timestamps, excluding the prompt
/// and end token. The model's text context always limits decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Timing {
    /// Time the text and retry windows that may have missed speech.
    Recover,
    /// Time the text without recovery.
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
/// the likeliest continuations, unlike whisper.cpp's random draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BeamWidth(u8);

impl BeamWidth {
    pub const GREEDY: Self = Self(1);

    pub const fn new(width: u8) -> Option<Self> {
        if width >= 1 && width <= MAX_BEAM_WIDTH {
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
            capacity: MAX_BEAM_WIDTH.into(),
        }))
    }
}

impl FromStr for BeamWidth {
    type Err = String;

    fn from_str(text: &str) -> std::result::Result<Self, String> {
        text.parse()
            .ok()
            .and_then(Self::new)
            .ok_or_else(|| format!("expected 1 to {MAX_BEAM_WIDTH} beams"))
    }
}

impl fmt::Display for BeamWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Retry a bad decode in order, keeping the first good sample or the last.
/// Each ladder index seeds its own sampler, independent of batching.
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

/// A nonempty part of the encoder window, in positions of 20 ms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Positions(usize);

impl Positions {
    pub fn get(self) -> usize {
        self.0
    }
}

impl TryFrom<usize> for Positions {
    type Error = Error;

    fn try_from(positions: usize) -> Result<Self> {
        if (1..=WINDOW_POSITIONS).contains(&positions) {
            Ok(Self(positions))
        } else {
            Err(Error::Options(OptionError::AudioContext { positions }))
        }
    }
}

/// How much of the encoder's 30 s window to compute. Short clips gain
/// from a short context, but too little silence after the audio hurts accuracy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioContext {
    Full,
    /// Audio left plus a margin in positions, bounded by the full window.
    Fit {
        margin: usize,
        minimum: Option<Positions>,
    },
    /// Fixed size even if the audio takes several windows.
    Positions(Positions),
}

impl AudioContext {
    /// Encoder positions for the remaining mel frames.
    pub fn positions(self, frames: usize) -> Positions {
        match self {
            Self::Full => Positions(WINDOW_POSITIONS),
            Self::Fit { margin, minimum } => Positions(
                frames
                    .div_ceil(FRAMES_PER_POSITION)
                    .saturating_add(margin)
                    .clamp(minimum.map_or(1, Positions::get), WINDOW_POSITIONS),
            ),
            Self::Positions(n) => n,
        }
    }
}

#[cfg(test)]
mod tests;
