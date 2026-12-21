use crate::FRAMES_PER_POSITION;
use crate::error::{Error, OptionError, Result};
use crate::language::Language;

/// Maximum beam width accepted by the engine, to bound its decoder cache.
pub const MAX_BEAM_WIDTH: usize = 8;

pub(crate) const FALLBACK_BATCH_CAP: usize = 8;
const DEFAULT_FALLBACK_TEMPERATURES: [f32; 5] = [0.2, 0.4, 0.6, 0.8, 1.0];
const _: () = assert!(DEFAULT_FALLBACK_TEMPERATURES.len() <= FALLBACK_BATCH_CAP);

/// How to transcribe one clip.
///
/// Text is never carried from one window of a clip to the next, nor between clips: that spreads
/// hallucinations, and a dictation clip has no history worth keeping. [`Self::prompt`] is not
/// such text: it is the caller's, and every window gets the same.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscribeOptions {
    pub language: Language,
    /// Text the model reads before the speech of every window, as if it had been said just before.
    /// Names and words in it are spelled as here more often, and the style of it is followed. Empty
    /// or blank text gives the model nothing, exactly as if there were no prompt.
    ///
    /// It is given to the model as OpenAI does, after `<|startofprev|>` and with a space in front.
    /// At most the model's text context halved, less one, in tokens: longer is refused, not
    /// shortened. Every attempt at a window gets it, also at the fallback temperatures.
    pub prompt: String,
    pub search: Search,
    pub audio_context: AudioContext,
    /// Let the model time its text. Without it a window gives one segment
    /// and the engine does not retry a window for missed speech.
    pub timestamps: bool,
    /// Retry timed windows that may have omitted speech. Requires timestamps and no token limit.
    pub recover_missed_speech: bool,
    /// Never produce tokens that only describe sounds, such as brackets and music notes.
    pub suppress_non_speech: bool,
    /// The most tokens to decode per window. Text and timestamps count, the prompt and the token
    /// that ends the text do not. The model's text context always limits it.
    pub max_tokens: Option<usize>,
    /// Stop a window early when the text repeats itself.
    pub stop_on_repetition: bool,
    /// When a window decodes badly by [`Thresholds`], decode it again by sampling one sequence at
    /// each of these temperatures. Keep the first good one in list order, or the last.
    /// Empty disables temperature fallback. Each ladder index seeds its own sampler,
    /// independent of other attempts, batch size and thread count.
    pub fallback_temperatures: Vec<f32>,
    pub thresholds: Thresholds,
}

impl TranscribeOptions {
    /// Greedy decoding over the full audio context, with whisper.cpp's fallback and thresholds.
    pub fn new(language: Language) -> Self {
        Self {
            language,
            prompt: String::new(),
            search: Search::Greedy,
            audio_context: AudioContext::Full,
            timestamps: true,
            recover_missed_speech: true,
            suppress_non_speech: false,
            max_tokens: None,
            stop_on_repetition: true,
            fallback_temperatures: DEFAULT_FALLBACK_TEMPERATURES.to_vec(),
            thresholds: Thresholds::default(),
        }
    }

    /// Refuses values that cannot work with any model.
    pub fn validate(&self) -> Result<()> {
        let width = self.search.width();
        if !(1..=MAX_BEAM_WIDTH).contains(&width) {
            return Err(Error::Options(OptionError::BeamWidth {
                width,
                capacity: MAX_BEAM_WIDTH,
            }));
        }
        if self.max_tokens == Some(0) {
            return Err(Error::Options(OptionError::ZeroTokenLimit));
        }
        if self.audio_context == AudioContext::Positions(0) {
            return Err(Error::Options(OptionError::AudioContext {
                positions: 0,
                full: None,
            }));
        }
        if let Some(t) = self
            .fallback_temperatures
            .iter()
            .find(|t| !(t.is_finite() && **t > 0.0))
        {
            return Err(Error::Options(OptionError::FallbackTemperature(*t)));
        }
        let t = &self.thresholds;
        for (name, value) in [
            ("avg_logprob", t.avg_logprob),
            ("no_speech_prob", t.no_speech_prob),
            ("entropy", t.entropy),
        ] {
            if value.is_nan() {
                return Err(Error::Options(OptionError::Threshold(name)));
            }
        }
        Ok(())
    }
}

/// How the first attempt at a window looks for its text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Search {
    /// Take the likeliest token each time.
    Greedy,
    /// Keep the `width` likeliest texts so far, up to [`MAX_BEAM_WIDTH`]. Candidates are the
    /// likeliest continuations, not
    /// random draws as in whisper.cpp.
    Beam { width: usize },
}

impl Search {
    /// Texts decoded side by side.
    pub fn width(self) -> usize {
        match self {
            Self::Greedy => 1,
            Self::Beam { width } => width,
        }
    }
}

/// How much of the encoder's 30 s window to compute, in positions of 20 ms.
///
/// The encoder's cost grows faster than its context, so short clips gain much from a short one.
/// Too short a context hurts accuracy, so leave a margin after the audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioContext {
    /// What the model was trained with.
    Full,
    /// The audio that is left plus `margin` positions, but at least `minimum` and at most the
    /// model's full context.
    Fit { margin: usize, minimum: usize },
    /// Exactly this many. If the audio is longer, it takes several windows.
    Positions(usize),
}

impl AudioContext {
    /// Positions to encode for `frames` mel frames of remaining audio, with a model whose full
    /// context is `full`.
    pub fn positions(self, frames: usize, full: usize) -> Result<usize> {
        if full == 0 {
            return Err(Error::Options(OptionError::ZeroFullAudioContext));
        }
        match self {
            Self::Full => Ok(full),
            Self::Fit { margin, minimum } => Ok(frames
                .div_ceil(FRAMES_PER_POSITION)
                .saturating_add(margin)
                .max(minimum)
                .clamp(1, full)),
            Self::Positions(n) if (1..=full).contains(&n) => Ok(n),
            Self::Positions(n) => Err(Error::Options(OptionError::AudioContext {
                positions: n,
                full: Some(full),
            })),
        }
    }
}

/// When a decoded window counts as bad or as silence. The defaults are whisper.cpp's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    /// Below this average log-probability per token the text is suspect. It then falls back to
    /// the next temperature, unless the window looks like silence.
    pub avg_logprob: f32,
    /// Above this probability of no speech the window looks like silence. It is dropped if the
    /// text is suspect too.
    pub no_speech_prob: f32,
    /// Below this entropy of its last 32 tokens, in nats, a longer text is a repetition loop. It
    /// then falls back.
    pub entropy: f32,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            avg_logprob: -1.0,
            no_speech_prob: 0.6,
            entropy: 2.4,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_context_counts_positions_not_frames() {
        let fit = AudioContext::Fit {
            margin: 0,
            minimum: 0,
        };
        // Five seconds are 500 frames and 250 positions.
        assert_eq!(fit.positions(500, 1500).ok(), Some(250));
        assert_eq!(fit.positions(501, 1500).ok(), Some(251));
        assert_eq!(fit.positions(9000, 1500).ok(), Some(1500));
        assert_eq!(fit.positions(0, 1500).ok(), Some(1));
        let wide = AudioContext::Fit {
            margin: 64,
            minimum: 300,
        };
        assert_eq!(wide.positions(500, 1500).ok(), Some(314));
        assert_eq!(wide.positions(100, 1500).ok(), Some(300));
        assert_eq!(wide.positions(100, 200).ok(), Some(200));
        assert_eq!(AudioContext::Full.positions(1, 1500).ok(), Some(1500));
        assert_eq!(AudioContext::Positions(7).positions(1, 1500).ok(), Some(7));
        assert!(AudioContext::Positions(1501).positions(1, 1500).is_err());
        for context in [AudioContext::Full, fit, AudioContext::Positions(1)] {
            assert!(matches!(context.positions(1, 0), Err(Error::Options(_))));
        }
    }

    #[test]
    fn impossible_options_are_refused() {
        let good = TranscribeOptions::new(Language::NORWEGIAN);
        assert!(good.validate().is_ok());
        let bad = [
            TranscribeOptions {
                search: Search::Beam {
                    width: MAX_BEAM_WIDTH + 1,
                },
                ..good.clone()
            },
            TranscribeOptions {
                search: Search::Beam { width: 0 },
                ..good.clone()
            },
            TranscribeOptions {
                max_tokens: Some(0),
                ..good.clone()
            },
            TranscribeOptions {
                audio_context: AudioContext::Positions(0),
                ..good.clone()
            },
            TranscribeOptions {
                fallback_temperatures: vec![0.2, 0.0],
                ..good.clone()
            },
            TranscribeOptions {
                thresholds: Thresholds {
                    entropy: f32::NAN,
                    ..Thresholds::default()
                },
                ..good
            },
        ];
        for options in bad {
            assert!(matches!(options.validate(), Err(Error::Options(_))));
        }
    }
}
