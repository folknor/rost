//! Shared engine settings for the speech benchmarks. Timed commands receive
//! their parameters from bench.toml. Only standalone scoring has CLI defaults.

use std::num::NonZeroU8;

use clap::ValueEnum;
use roest::transcribe::policy;
use roest_whisper::kernels::CacheFormat;
use roest_whisper::options::MAX_BEAM_WIDTH;
use roest_whisper::{AudioContext, Language, SAMPLES_PER_FRAME, TranscribeOptions, WeightFormat};

pub fn beam(text: &str) -> Result<NonZeroU8, String> {
    text.parse::<NonZeroU8>()
        .ok()
        .filter(|n| usize::from(n.get()) <= MAX_BEAM_WIDTH)
        .ok_or_else(|| format!("expected 1 to {MAX_BEAM_WIDTH} beams"))
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Switch {
    On,
    Off,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Cache {
    F32,
    Bf16,
}

impl From<Cache> for CacheFormat {
    fn from(cache: Cache) -> Self {
        match cache {
            Cache::F32 => Self::F32,
            Cache::Bf16 => Self::Bf16,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Weights {
    AsStored,
    F32,
}

impl From<Weights> for WeightFormat {
    fn from(weights: Weights) -> Self {
        match weights {
            Weights::AsStored => Self::AsStored,
            Weights::F32 => Self::F32,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Window {
    Fit,
    Full,
}

impl Window {
    pub fn context(self, margin: u16) -> AudioContext {
        match self {
            Self::Fit => policy::fit(margin),
            Self::Full => AudioContext::Full,
        }
    }
}

/// whisper.cpp takes one size for all windows. Use that same size in
/// transcribe and encode, counting only complete mel frames in the clip.
pub fn positions(
    context: AudioContext,
    samples: usize,
    full: usize,
) -> roest_whisper::Result<usize> {
    context.positions(samples / SAMPLES_PER_FRAME, full)
}

pub fn options(
    language: Language,
    beam: NonZeroU8,
    prompt: String,
    fallback: Switch,
    context: AudioContext,
) -> TranscribeOptions {
    let mut options = policy::options(language, beam, prompt);
    options.audio_context = context;
    if fallback == Switch::Off {
        options.fallback_temperatures.clear();
    }
    options
}

pub fn live_options() -> TranscribeOptions {
    policy::options(policy::LANGUAGE, policy::BEAM, String::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use roest_whisper::{SAMPLE_RATE, WINDOW_POSITIONS};

    #[test]
    fn fixed_context_counts_only_complete_frames() {
        let samples = 308 * SAMPLES_PER_FRAME;
        let fitted = |samples| {
            positions(Window::Fit.context(50), samples, WINDOW_POSITIONS).expect("context")
        };
        assert_eq!(fitted(samples + 112), 204);
        assert_eq!(fitted(samples + SAMPLES_PER_FRAME), 205);
        assert_eq!(fitted(60 * SAMPLE_RATE), WINDOW_POSITIONS);
        assert_eq!(
            positions(Window::Full.context(0), samples, WINDOW_POSITIONS).ok(),
            Some(WINDOW_POSITIONS)
        );
    }

    #[test]
    fn benchmark_defaults_follow_the_transcription_policy() {
        let config: toml::Table =
            toml::from_str(include_str!("../../../brokkr.d/bench.toml")).expect("bench config");
        let window = &config["bench_params"]["window"];
        let defaults = live_options();
        let width = beam(window["beam"]["default"].as_str().expect("beam")).expect("valid width");
        assert_eq!(usize::from(width.get()), defaults.search.width());
        assert_eq!(
            window["beam"]["max"].as_integer(),
            i64::try_from(MAX_BEAM_WIDTH).ok()
        );
        let margin = window["margin"]["default"]
            .as_str()
            .expect("margin")
            .parse()
            .expect("number");
        assert_eq!(policy::fit(margin), defaults.audio_context);
        let fallback = &config["bench"]["transcribe"]["params"]["fallback"]["default"];
        assert_eq!(
            fallback.as_str() == Some("on"),
            !defaults.fallback_temperatures.is_empty()
        );
    }

    #[test]
    fn benchmark_beams_stay_within_the_engine_limit() {
        assert!(beam("0").is_err());
        assert!(beam(&MAX_BEAM_WIDTH.to_string()).is_ok());
        assert!(beam(&(MAX_BEAM_WIDTH + 1).to_string()).is_err());
    }
}
