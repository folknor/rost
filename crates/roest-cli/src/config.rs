use std::num::NonZeroU8;

use roest::transcribe::policy;
use roest::vad::{EndpointOptions, Threshold};
use serde::de::Error;
use serde::{Deserialize, Deserializer};

#[derive(Deserialize)]
pub(crate) struct WakeConfig {
    pub wake_word: WakeWordConfig,
    pub submit_word: Option<WakeWordConfig>,
    pub cancel_word: Option<WakeWordConfig>,
}

#[derive(Deserialize)]
pub(crate) struct EnrollmentConfig {
    pub audio: AudioConfig,
    pub wake_word: Option<EmbeddingConfig>,
}

#[derive(Deserialize)]
pub(crate) struct EmbeddingConfig {
    #[serde(default = "default_models_dir")]
    pub models_dir: String,
}

#[derive(Deserialize)]
pub(crate) struct EnrollmentVadConfig {
    #[serde(default = "default_vad_model")]
    pub model_path: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub audio: AudioConfig,
    pub wake_word: WakeWordConfig,
    /// Optional submit word - detected during listening to immediately submit speech.
    pub submit_word: Option<WakeWordConfig>,
    /// Optional cancel word - detected during listening to discard speech and return to idle.
    pub cancel_word: Option<WakeWordConfig>,
    pub vad: VadConfig,
    pub stt: SttConfig,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioConfig {
    #[serde(default, deserialize_with = "device_choice")]
    pub input_device: DeviceChoice,
    #[serde(default, deserialize_with = "device_choice")]
    pub output_device: DeviceChoice,
    /// Path to a WAV, MP3, Ogg, FLAC, MP4 or AAC sound played on wake word detection.
    pub wake_sound: Option<String>,
    /// Volume for sound effects (wake) (0.0-1.0)
    #[serde(default = "default_volume", deserialize_with = "volume")]
    pub sound_volume: f32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WakeWordConfig {
    pub model: String,
    /// Confidence cutoff used when the classifier has no manifest cutoff.
    pub threshold: Option<Probability>,
    /// Directory holding the classifier. The shared mel and embedding models
    /// are loaded from the wake word's directory only.
    #[serde(default = "default_models_dir")]
    pub models_dir: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VadConfig {
    #[serde(default = "default_vad_model")]
    pub model_path: String,
    #[serde(default, deserialize_with = "threshold")]
    pub speech_threshold: Threshold,
    #[serde(default = "default_silence_ms", deserialize_with = "positive_duration")]
    pub silence_duration_ms: u32,
    #[serde(
        default = "default_min_speech_ms",
        deserialize_with = "positive_duration"
    )]
    pub min_speech_duration_ms: u32,
    /// Stop listening when no speech has begun this long after the wake word.
    #[serde(
        default = "default_no_speech_timeout_ms",
        deserialize_with = "positive_duration"
    )]
    pub no_speech_timeout_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            model_path: default_vad_model(),
            speech_threshold: Threshold::default(),
            silence_duration_ms: default_silence_ms(),
            min_speech_duration_ms: default_min_speech_ms(),
            no_speech_timeout_ms: default_no_speech_timeout_ms(),
        }
    }
}

impl VadConfig {
    /// VAD config tuned for enrollment: shorter silence window since we're
    /// recording isolated words. Dictation endpoint settings do not carry over.
    pub fn for_enrollment(model_path: &str) -> Self {
        Self {
            model_path: model_path.into(),
            speech_threshold: Threshold::default(),
            silence_duration_ms: 600,
            min_speech_duration_ms: 200,
            no_speech_timeout_ms: default_no_speech_timeout_ms(),
        }
    }

    /// When a recording of at most `max_seconds` is over.
    pub fn endpoint(&self, max_seconds: u32) -> EndpointOptions {
        EndpointOptions {
            threshold: self.speech_threshold,
            silence_ms: self.silence_duration_ms,
            min_speech_ms: self.min_speech_duration_ms,
            no_speech_timeout_ms: self.no_speech_timeout_ms,
            max_ms: max_seconds.saturating_mul(1000),
        }
    }
}

fn threshold<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Threshold, D::Error> {
    Threshold::new(f32::deserialize(deserializer)?).map_err(D::Error::custom)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SttConfig {
    pub model_path: String,
    /// Whisper's code for it.
    #[serde(default = "default_language")]
    pub language: String,
    #[serde(default = "default_beam_size")]
    /// Texts that the search keeps at a time. 1 is greedy decoding.
    pub beam_size: NonZeroU8,
    /// Names and words whisper should expect, spelled as they should be typed.
    #[serde(default, deserialize_with = "vocabulary")]
    pub vocabulary: Vec<String>,
}

fn default_volume() -> f32 {
    1.0
}
#[derive(Debug, Default)]
pub enum DeviceChoice {
    #[default]
    ServerDefault,
    Named(String),
}

impl From<String> for DeviceChoice {
    fn from(name: String) -> Self {
        // The legacy string syntax reserves "default" for server selection.
        if name == "default" {
            Self::ServerDefault
        } else {
            Self::Named(name)
        }
    }
}

fn device_choice<'de, D: Deserializer<'de>>(deserializer: D) -> Result<DeviceChoice, D::Error> {
    String::deserialize(deserializer).map(DeviceChoice::from)
}
pub(crate) const DEFAULT_MODELS_DIR: &str = "./models/wake_word";

fn default_models_dir() -> String {
    DEFAULT_MODELS_DIR.into()
}
pub(crate) fn default_vad_model() -> String {
    "./models/vad/silero_vad.onnx".into()
}
fn default_silence_ms() -> u32 {
    2000
}
fn default_min_speech_ms() -> u32 {
    250
}
fn default_no_speech_timeout_ms() -> u32 {
    5000
}
fn default_language() -> String {
    policy::LANGUAGE.code().into()
}
fn default_beam_size() -> NonZeroU8 {
    policy::BEAM
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Probability(f32);

impl Probability {
    pub fn get(self) -> f32 {
        self.0
    }
}

impl<'de> Deserialize<'de> for Probability {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = f32::deserialize(deserializer)?;
        if (0.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(D::Error::custom("expected a value between 0 and 1"))
        }
    }
}

fn volume<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f32, D::Error> {
    Probability::deserialize(deserializer).map(Probability::get)
}

fn positive_duration<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
    std::num::NonZeroU32::deserialize(deserializer).map(std::num::NonZeroU32::get)
}

fn vocabulary<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    let words = Vec::<String>::deserialize(deserializer)?;
    for (index, word) in words.iter().enumerate() {
        let word = word.trim();
        if word.is_empty() || word.starts_with(',') || word.ends_with(',') {
            return Err(D::Error::custom(format!(
                "vocabulary entry {} must contain text and have no leading or trailing comma",
                index + 1
            )));
        }
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_config_parses() {
        toml::from_str::<Config>(include_str!("../../../config.toml")).expect("shipped config");
    }

    #[test]
    fn invalid_config_values_are_rejected() {
        for input in [
            "sound_volume = nan",
            "sound_volume = -1",
            "sound_volume = 1.1",
        ] {
            assert!(toml::from_str::<AudioConfig>(input).is_err());
        }
        for input in [
            "silence_ms = 1500",
            "silence_duration_ms = 0",
            "min_speech_duration_ms = 0",
            "no_speech_timeout_ms = 0",
        ] {
            assert!(toml::from_str::<VadConfig>(input).is_err());
        }
        assert!(toml::from_str::<WakeWordConfig>("model = 'word'\nthreshold = 5").is_err());
        assert!(toml::from_str::<SttConfig>("model_path = 'model'\nvocabulary = ['a,']").is_err());
    }
}
