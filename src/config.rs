use std::num::NonZeroU8;

use rost_vad::{EndpointOptions, Threshold};
use serde::de::Error;
use serde::{Deserialize, Deserializer};

#[derive(Debug, Deserialize)]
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
pub struct AudioConfig {
    #[serde(default = "default_str")]
    pub input_device: String,
    #[serde(default = "default_str")]
    pub output_device: String,
    /// Path to WAV file played on wake word detection
    pub wake_sound: Option<String>,
    /// Volume for sound effects (wake) (0.0-1.0)
    #[serde(default = "default_volume")]
    pub sound_volume: f32,
}

#[derive(Debug, Deserialize)]
pub struct WakeWordConfig {
    pub model: String,
    /// Confidence cutoff used when the classifier has no manifest cutoff.
    #[serde(default = "default_wakeword_threshold")]
    pub threshold: f32,
    /// Directory holding the classifier. The shared mel and embedding models
    /// are loaded from the wake word's directory only.
    #[serde(default = "default_models_dir")]
    pub models_dir: String,
}

#[derive(Debug, Deserialize)]
pub struct VadConfig {
    #[serde(default = "default_vad_model")]
    pub model_path: String,
    #[serde(default, deserialize_with = "threshold")]
    pub speech_threshold: Threshold,
    #[serde(default = "default_silence_ms")]
    pub silence_duration_ms: u32,
    #[serde(default = "default_min_speech_ms")]
    pub min_speech_duration_ms: u32,
    /// Stop listening when no speech has begun this long after the wake word.
    #[serde(default = "default_no_speech_timeout_ms")]
    pub no_speech_timeout_ms: u32,
}

impl VadConfig {
    /// VAD config tuned for enrollment: shorter silence window since we're
    /// recording isolated words, not continuous speech.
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
pub struct SttConfig {
    pub model_path: String,
    /// Whisper's code for it.
    #[serde(default = "default_language")]
    pub language: String,
    #[serde(default = "default_beam_size")]
    /// Texts that the search keeps at a time. 1 is greedy decoding.
    pub beam_size: NonZeroU8,
    /// Names and words whisper should expect, spelled as they should be typed.
    #[serde(default)]
    pub vocabulary: Vec<String>,
}

fn default_volume() -> f32 {
    1.0
}
fn default_str() -> String {
    "default".into()
}
fn default_wakeword_threshold() -> f32 {
    0.5
}
fn default_models_dir() -> String {
    "./models/wake_word".into()
}
fn default_vad_model() -> String {
    "./models/vad/silero_vad.onnx".into()
}
fn default_silence_ms() -> u32 {
    3000
}
fn default_min_speech_ms() -> u32 {
    250
}
fn default_no_speech_timeout_ms() -> u32 {
    5000
}
fn default_language() -> String {
    "no".into()
}
fn default_beam_size() -> NonZeroU8 {
    const { NonZeroU8::new(5).expect("not zero") }
}
