use crate::{Error, OptionError, Result};

/// When a decoded window counts as bad or as silence. Defaults follow whisper.cpp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    /// Below this average log-probability per token, fall back unless the window looks silent.
    pub avg_logprob: AverageLogProb,
    /// Above this probability of no speech, drop the window if the text is suspect too.
    pub no_speech_prob: NoSpeechProb,
    /// Below this entropy of the last 32 tokens in nats, a longer text is a loop.
    pub entropy: Entropy,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            avg_logprob: AverageLogProb(super::DEFAULT_AVG_LOGPROB),
            no_speech_prob: NoSpeechProb(super::DEFAULT_NO_SPEECH_PROB),
            entropy: Entropy(super::DEFAULT_ENTROPY),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AverageLogProb(f32);

impl AverageLogProb {
    /// Treat every text as suspect, even one with certainty at each step.
    pub const ALWAYS_SUSPECT: Self = Self(f32::INFINITY);

    pub const NEVER_SUSPECT: Self = Self(f32::NEG_INFINITY);

    pub fn new(value: f32) -> Result<Self> {
        if value.is_finite() && value <= 0.0 {
            Ok(Self(value))
        } else {
            Err(Error::Options(OptionError::AverageLogProb(value)))
        }
    }

    pub fn get(self) -> f32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoSpeechProb(f32);

impl NoSpeechProb {
    pub const NEVER_DROP: Self = Self(1.0);

    pub fn new(value: f32) -> Result<Self> {
        if (0.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(Error::Options(OptionError::NoSpeechProb(value)))
        }
    }

    pub fn get(self) -> f32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entropy(f32);

impl Entropy {
    pub fn new(value: f32) -> Result<Self> {
        if value >= 0.0 && value.is_finite() {
            Ok(Self(value))
        } else {
            Err(Error::Options(OptionError::Entropy(value)))
        }
    }

    pub fn get(self) -> f32 {
        self.0
    }
}
