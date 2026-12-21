//! Shared engine settings for the speech benchmarks. Timed commands receive
//! their parameters from bench.toml. Only standalone scoring has CLI defaults.

use clap::ValueEnum;
use roest::transcribe::policy;
use roest_whisper::kernels::CacheFormat;
use roest_whisper::{
    AudioContext, Positions, SAMPLES_PER_FRAME, TemperatureLadder, TranscribeOptions, WeightFormat,
};

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Switch {
    On,
    Off,
}

impl From<Switch> for TemperatureLadder {
    fn from(value: Switch) -> Self {
        match value {
            Switch::On => Self::default(),
            Switch::Off => Self::OFF,
        }
    }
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
    /// whisper.cpp takes one size for all windows. Use that same size in
    /// transcribe and encode, counting only complete mel frames in the clip.
    pub fn fixed(self, margin: u16, samples: usize) -> Positions {
        let context = match self {
            Self::Fit => policy::fit(margin),
            Self::Full => AudioContext::Full,
        };
        context.positions(samples / SAMPLES_PER_FRAME)
    }
}

pub fn live_options() -> TranscribeOptions {
    policy::Policy::default().options()
}

#[cfg(test)]
mod tests {
    use super::*;
    use roest_whisper::{SAMPLE_RATE, WINDOW_POSITIONS};

    #[test]
    fn fixed_context_counts_only_complete_frames() {
        let samples = 308 * SAMPLES_PER_FRAME;
        let fitted = |samples| Window::Fit.fixed(50, samples).get();
        assert_eq!(fitted(samples + 112), 204);
        assert_eq!(fitted(samples + SAMPLES_PER_FRAME), 205);
        assert_eq!(fitted(60 * SAMPLE_RATE), WINDOW_POSITIONS);
        assert_eq!(Window::Full.fixed(0, samples).get(), WINDOW_POSITIONS);
    }

    #[test]
    fn benchmark_defaults_follow_the_transcription_policy() {
        let config: toml::Table =
            toml::from_str(include_str!("../../../brokkr.d/bench.toml")).expect("bench config");
        let window = &config["bench_params"]["window"];
        let beam = &window["beam"];
        // Brokkr validates its static parameters before running the binary.
        // Check both bounds here against the parser used by all three commands.
        let max = i64::from(roest_whisper::options::MAX_BEAM_WIDTH);
        assert_eq!(beam["min"].as_integer(), Some(1));
        assert_eq!(beam["max"].as_integer(), Some(max));
        let margin = window["margin"]["default"]
            .as_str()
            .expect("margin")
            .parse()
            .expect("number");
        let fallback = &config["bench"]["transcribe"]["params"]["fallback"]["default"];
        let policy = policy::Policy {
            beam: beam["default"]
                .as_str()
                .expect("beam")
                .parse()
                .expect("valid width"),
            audio_context: policy::fit(margin),
            fallback: Switch::from_str(fallback.as_str().expect("fallback"), false)
                .expect("switch")
                .into(),
            ..Default::default()
        };
        assert_eq!(policy, policy::Policy::default());
    }
}
