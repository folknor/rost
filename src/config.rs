use serde::Deserialize;
use std::collections::HashMap;

#[derive(Debug, Deserialize)]
pub struct Config {
    pub audio: AudioConfig,
    pub wake_word: WakeWordConfig,
    /// Optional submit word — detected during listening to immediately submit speech.
    pub submit_word: Option<WakeWordConfig>,
    /// Optional cancel word — detected during listening to discard speech and return to idle.
    pub cancel_word: Option<WakeWordConfig>,
    pub vad: VadConfig,
    pub stt: SttConfig,
    pub tts: TtsConfig,
    pub claude: ClaudeConfig,
    #[serde(default)]
    pub projects: HashMap<String, ProjectConfig>,
    #[serde(default)]
    pub commands: Vec<CommandConfig>,
}

#[derive(Debug, Deserialize)]
pub struct AudioConfig {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_str")]
    pub input_device: String,
    #[serde(default = "default_str")]
    pub output_device: String,
    /// Path to WAV file played on wake word detection
    pub wake_sound: Option<String>,
    /// Path to WAV file played on command failure / error
    pub failure_sound: Option<String>,
    /// Volume for TTS speech output (0.0–1.0)
    #[serde(default = "default_volume")]
    pub speech_volume: f32,
    /// Volume for sound effects (wake, failure) (0.0–1.0)
    #[serde(default = "default_volume")]
    pub sound_volume: f32,
}

#[derive(Debug, Deserialize)]
pub struct WakeWordConfig {
    pub model: String,
    #[serde(default = "default_wakeword_threshold")]
    pub threshold: f32,
    #[serde(default = "default_models_dir")]
    pub models_dir: String,
}

#[derive(Debug, Deserialize)]
pub struct VadConfig {
    #[serde(default = "default_vad_model")]
    pub model_path: String,
    #[serde(default = "default_vad_threshold")]
    pub speech_threshold: f32,
    #[serde(default = "default_silence_ms")]
    pub silence_duration_ms: u32,
    #[serde(default = "default_min_speech_ms")]
    pub min_speech_duration_ms: u32,
}

impl VadConfig {
    /// VAD config tuned for enrollment: shorter silence window since we're
    /// recording isolated words, not continuous speech.
    pub fn for_enrollment() -> Self {
        Self {
            model_path: default_vad_model(),
            speech_threshold: default_vad_threshold(),
            silence_duration_ms: 600,
            min_speech_duration_ms: 200,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct SttConfig {
    pub model_path: String,
    #[serde(default = "default_language")]
    pub language: String,
    #[serde(default = "default_beam_size")]
    pub beam_size: i32,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct TtsConfig {
    #[serde(default = "default_tts_engine")]
    pub engine: String,
    pub model_path: String,
    #[serde(default)]
    pub speaker_id: u32,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct ClaudeConfig {
    #[serde(default = "default_lobby_mode")]
    pub lobby_permission_mode: String,
    #[serde(default = "default_allowed_tools")]
    pub default_allowed_tools: Vec<String>,
    #[serde(default = "default_timeout")]
    pub timeout_seconds: u64,
}

#[derive(Debug, Deserialize)]
pub struct ProjectConfig {
    pub path: String,
    #[serde(default = "default_allowed_tools")]
    pub allowed_tools: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct CommandConfig {
    pub patterns: Vec<String>,
    pub action: String,
    /// Shell command to run (for action = "run")
    pub run: Option<String>,
    /// TTS response after running
    pub response: Option<String>,
}

fn default_volume() -> f32 { 1.0 }
fn default_sample_rate() -> u32 { 16000 }
fn default_str() -> String { "default".into() }
fn default_wakeword_threshold() -> f32 { 0.5 }
fn default_models_dir() -> String { "./models/wake_word".into() }
fn default_vad_model() -> String { "./models/vad/silero_vad.onnx".into() }
fn default_vad_threshold() -> f32 { 0.5 }
fn default_silence_ms() -> u32 { 3000 }
fn default_min_speech_ms() -> u32 { 250 }
fn default_language() -> String { "no".into() }
fn default_beam_size() -> i32 { 5 }
fn default_tts_engine() -> String { "piper".into() }
fn default_lobby_mode() -> String { "plan".into() }
fn default_timeout() -> u64 { 300 }
fn default_allowed_tools() -> Vec<String> {
    vec!["Bash", "Read", "Edit", "Write", "Glob", "Grep"]
        .into_iter().map(String::from).collect()
}
