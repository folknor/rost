use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use std::time::Duration;

use roest::diagnostic;
use roest::roest_whisper::{BeamWidth, Language};
use roest::transcribe::policy;
use roest::vad::{EndpointOptions, Threshold};
use serde::de::Error;
use serde::{Deserialize, Deserializer};

/// Far above any config file, long word lists included.
const MAX_BYTES: usize = 1 << 20;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    audio: Option<AudioConfig>,
    words: Option<WordsConfig>,
    vad: Option<VadConfig>,
    stt: Option<SttConfig>,
    #[serde(skip)]
    default_vad: VadConfig,
}

pub(crate) struct ListenConfig<'a> {
    pub vad: &'a VadConfig,
    pub words: &'a WordsConfig,
}

fn installed_config(env: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    let absolute = |name| {
        env(name)
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    };
    absolute("XDG_CONFIG_HOME")
        .or_else(|| absolute("HOME").map(|home| home.join(".config")))
        .map(|dir| dir.join("rost/config.toml"))
}

impl Config {
    /// Check that the sections this command needs are there. The program's readme
    /// has the same table, and a test compares the two.
    pub(crate) fn validate_for(&self, command: Option<&crate::Command>) -> Result<()> {
        use crate::Command;
        match command {
            Some(Command::Devices) => {}
            Some(Command::ProbeWakeword { .. }) => {
                self.words()?;
            }
            Some(Command::ProbeVad { .. }) => {
                self.vad()?;
            }
            Some(Command::Transcribe { .. }) => {
                self.stt()?;
            }
            Some(Command::ProbeDictation { .. }) => {
                self.listen()?;
                self.stt()?;
            }
            Some(Command::LiveTest { .. }) | None => {
                self.audio()?;
                self.listen()?;
                self.stt()?;
            }
        }
        Ok(())
    }

    pub fn load(explicit: Option<&Path>) -> Result<Self> {
        let installed = match explicit {
            Some(_) => None,
            None => installed_config(crate::env::var),
        };
        let (file, contents) = Self::read(explicit, installed.as_deref())?;
        let mut config: Self = toml::from_str(&contents)
            .map_err(|error| config_error(&contents, error))
            .with_context(|| format!("Failed to parse {}", diagnostic::path(&file)))?;
        let base = file.parent().expect("absolute config file has a parent");
        if let Some(words) = &mut config.words {
            words.models_dir = base.join(&words.models_dir);
        }
        if let Some(sound) = config
            .audio
            .as_mut()
            .and_then(|audio| audio.wake_sound.as_mut())
        {
            *sound = base.join(&*sound);
        }
        if let Some(vad) = &mut config.vad {
            vad.resolve(base);
        }
        if let Some(stt) = &mut config.stt {
            stt.model_path = base.join(&stt.model_path);
        }
        // Keep an optional VAD section for commands that require the user to supply it.
        config.default_vad.resolve(base);
        // The local log identifies the config and its model base when several installs coexist.
        tracing::info!(path = %diagnostic::path(&file), "Loaded configuration");
        Ok(config)
    }

    fn read(explicit: Option<&Path>, installed: Option<&Path>) -> Result<(PathBuf, String)> {
        fn read_file(path: &Path) -> Result<(PathBuf, String)> {
            let path = std::path::absolute(path)?;
            let failed = || format!("Failed to read {}", diagnostic::path(&path));
            let bytes = roest::input::read(&path, MAX_BYTES).with_context(failed)?;
            // Only where it goes wrong, since the whole error holds the contents.
            let contents = String::from_utf8(bytes)
                .map_err(|error| error.utf8_error())
                .with_context(failed)?;
            Ok((path, contents))
        }

        if let Some(path) = explicit {
            return read_file(path);
        }
        if let Some(path) = installed {
            match read_file(path) {
                Err(error)
                    if error
                        .downcast_ref::<std::io::Error>()
                        .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) => {}
                result => return result,
            }
        }
        let local = read_file(Path::new("config.toml"));
        match installed {
            Some(path) => local.with_context(|| {
                format!(
                    "There is no {}, and config.toml in the current directory cannot be used either",
                    diagnostic::path(path)
                )
            }),
            None => local,
        }
    }

    pub fn audio(&self) -> Result<&AudioConfig> {
        self.audio.as_ref().context("Missing [audio] section")
    }

    pub fn stt(&self) -> Result<&SttConfig> {
        self.stt.as_ref().context("Missing [stt] section")
    }

    pub fn vad(&self) -> Result<&VadConfig> {
        self.vad.as_ref().context("Missing [vad] section")
    }

    pub fn transcribe_vad(&self) -> &VadConfig {
        self.vad.as_ref().unwrap_or(&self.default_vad)
    }

    pub(crate) fn words(&self) -> Result<&WordsConfig> {
        self.words.as_ref().context("Missing [words.wake] section")
    }

    pub(crate) fn listen(&self) -> Result<ListenConfig<'_>> {
        Ok(ListenConfig {
            vad: self.vad()?,
            words: self.words()?,
        })
    }
}

// Drop the original error before anyhow can print its source excerpt. Even the
// reason can quote a string when serde expected a different type.
fn config_error(contents: &str, mut error: toml::de::Error) -> anyhow::Error {
    let position = error.span().map_or_else(String::new, |span| {
        let prefix = &contents[..contents.floor_char_boundary(span.start)];
        let line = prefix.bytes().filter(|&byte| byte == b'\n').count() + 1;
        let current = prefix.rsplit('\n').next().unwrap_or_default();
        let column = current.chars().count() + 1;
        format!(" at line {line}, column {column}")
    });
    error.set_input(None);
    if error.message().starts_with("invalid type: string") {
        let key = error.to_string();
        let path = key.strip_prefix(error.message()).unwrap_or_default();
        return anyhow::anyhow!("Unexpected string{position}{path}");
    }
    anyhow::anyhow!("Configuration error{position}: {error}")
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioConfig {
    #[serde(default, deserialize_with = "device_choice")]
    pub input_device: DeviceChoice,
    #[serde(default, deserialize_with = "device_choice")]
    pub output_device: DeviceChoice,
    /// Path to a WAV, MP3, Ogg, FLAC, MP4 or AAC sound played on wake word detection.
    pub wake_sound: Option<PathBuf>,
    /// Volume for sound effects (wake) (0.0-1.0)
    #[serde(default = "default_volume", deserialize_with = "unit_interval")]
    pub sound_volume: f32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WordsConfig {
    /// Shared mel and embedding models and the base for classifier paths.
    #[serde(default = "default_models_dir")]
    pub models_dir: PathBuf,
    pub wake: WordConfig,
    pub submit: Option<WordConfig>,
    pub cancel: Option<WordConfig>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WordConfig {
    pub model: String,
    /// Confidence cutoff used when the classifier has no manifest cutoff.
    #[serde(default, deserialize_with = "crate::wakeword::probability")]
    pub threshold: Option<roest::Probability>,
}

impl WordsConfig {
    pub fn classifiers(&self) -> roest::listen::Words<&WordConfig> {
        roest::listen::Words {
            wake: &self.wake,
            submit: self.submit.as_ref(),
            cancel: self.cancel.as_ref(),
        }
    }
}

impl WordConfig {
    pub fn path_in(&self, models_dir: &Path) -> PathBuf {
        // Dots in a name like hey_jarvis_v0.1 belong to the model.
        models_dir.join(format!("{}.onnx", self.model))
    }
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VadConfig {
    pub model_path: PathBuf,
    #[serde(deserialize_with = "threshold")]
    pub speech_threshold: Threshold,
    #[serde(rename = "silence_duration_ms", deserialize_with = "positive_ms")]
    silence: Duration,
    #[serde(rename = "min_speech_duration_ms", deserialize_with = "positive_ms")]
    min_speech: Duration,
    /// Stop listening when no speech has begun this long after the wake word.
    #[serde(rename = "no_speech_timeout_ms", deserialize_with = "positive_ms")]
    no_speech_timeout: Duration,
}

impl Default for VadConfig {
    fn default() -> Self {
        let endpoint = EndpointOptions::default();
        Self {
            model_path: "models/vad/silero_vad.onnx".into(),
            speech_threshold: endpoint.threshold,
            silence: endpoint.silence,
            min_speech: endpoint.min_speech,
            no_speech_timeout: endpoint.no_speech_timeout,
        }
    }
}

impl VadConfig {
    fn resolve(&mut self, base: &Path) {
        self.model_path = base.join(&self.model_path);
    }

    pub fn endpoint(&self) -> EndpointOptions {
        EndpointOptions {
            threshold: self.speech_threshold,
            silence: self.silence,
            min_speech: self.min_speech,
            no_speech_timeout: self.no_speech_timeout,
            ..EndpointOptions::default()
        }
    }
}

/// A number from 0 to 1. Checked before narrowing, so that a value just outside
/// cannot round to one inside. The range excludes NaN too.
pub(crate) fn unit_interval<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f32, D::Error> {
    let value = f64::deserialize(deserializer)?;
    if !(0.0..=1.0).contains(&value) {
        return Err(D::Error::custom("expected a value between 0 and 1"));
    }
    #[allow(clippy::cast_possible_truncation)]
    Ok(value as f32)
}

fn threshold<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Threshold, D::Error> {
    Threshold::new(unit_interval(deserializer)?).map_err(D::Error::custom)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SttConfig {
    pub model_path: PathBuf,
    /// Whisper's code for it.
    #[serde(default = "default_language", deserialize_with = "language")]
    pub language: Language,
    /// Texts that the search keeps at a time. 1 is greedy decoding.
    #[serde(default = "default_beam_size", deserialize_with = "beam_size")]
    pub beam_size: BeamWidth,
    /// Names and words whisper should expect, spelled as they should be typed.
    /// Trimmed, and none is blank or has a comma at either end.
    #[serde(default, deserialize_with = "vocabulary")]
    pub vocabulary: Vec<String>,
}

fn default_volume() -> f32 {
    1.0
}

/// User text can match a description as well as a server name.
#[derive(Debug, Clone)]
pub struct DevicePattern(String);

impl DevicePattern {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Default, Clone)]
pub enum DeviceChoice {
    #[default]
    ServerDefault,
    Named(DevicePattern),
}

impl From<String> for DeviceChoice {
    fn from(name: String) -> Self {
        // The legacy string syntax reserves "default" for server selection.
        if name == "default" {
            Self::ServerDefault
        } else {
            Self::Named(DevicePattern(name))
        }
    }
}

fn device_choice<'de, D: Deserializer<'de>>(deserializer: D) -> Result<DeviceChoice, D::Error> {
    let name = String::deserialize(deserializer)?;
    if name.is_empty() {
        return Err(D::Error::custom("expected a device name or default"));
    }
    Ok(DeviceChoice::from(name))
}

fn default_models_dir() -> PathBuf {
    "models/wake_word".into()
}
fn default_language() -> Language {
    policy::LANGUAGE
}
fn default_beam_size() -> BeamWidth {
    policy::DEFAULT_BEAM
}

fn language<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Language, D::Error> {
    String::deserialize(deserializer)?
        .parse()
        .map_err(D::Error::custom)
}

fn beam_size<'de, D: Deserializer<'de>>(deserializer: D) -> Result<BeamWidth, D::Error> {
    BeamWidth::try_from(u8::deserialize(deserializer)?).map_err(D::Error::custom)
}

fn positive_ms<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Duration, D::Error> {
    let ms = std::num::NonZeroU32::deserialize(deserializer)?;
    let duration = Duration::from_millis(ms.get().into());
    if duration > EndpointOptions::default().max {
        return Err(D::Error::custom(
            "duration exceeds the recording limit of 300000 ms",
        ));
    }
    Ok(duration)
}

fn vocabulary<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    let mut words = Vec::<String>::deserialize(deserializer)?;
    for (index, word) in words.iter_mut().enumerate() {
        *word = word.trim().to_owned();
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
    fn config_errors_keep_the_location_without_the_word_list() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let file = folder.path().join("custom.toml");
        for value in [
            "['PrivateOrchid', ' ']",
            "'PrivateOrchid'",
            "['PrivateOrchid' 1]",
        ] {
            let input = format!("[stt]\nmodel_path = 'model'\nvocabulary = {value}");
            std::fs::write(&file, input)?;
            let error = Config::load(Some(&file)).expect_err("invalid vocabulary");
            let report = format!("{error:?}");
            assert!(report.contains("line 3, column"), "{report}");
            assert!(!report.contains("PrivateOrchid"), "{report}");
            if value.contains("' '") {
                assert!(report.contains("vocabulary entry 2"), "{report}");
            }
        }
        Ok(())
    }

    #[test]
    fn shipped_and_documented_endpoints_agree() -> Result<()> {
        let readme = include_str!("../README.md");
        let example = readme
            .split_once("```toml\n[vad]\n")
            .context("VAD example")?
            .1;
        let example = example.split_once("```").context("end of example")?.0;
        let mut configs = vec![toml::from_str::<VadConfig>(example)?];
        // The published crate has no config.toml beside it, and its tests must still build. In the
        // repository, which brokkr.toml marks, the file has to be there.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if root.join("brokkr.toml").exists() {
            let shipped = std::fs::read_to_string(root.join("config.toml"))?;
            let shipped: Config = toml::from_str(&shipped)?;
            configs.push(shipped.vad.context("[vad] in config.toml")?);
        }
        for vad in configs {
            let policy = vad.endpoint().effective();
            assert_eq!(policy.min_speech.as_millis(), 224);
            assert_eq!(policy.silence.as_millis(), 1984);
            assert_eq!(policy.no_speech_timeout.as_millis(), 4992);
            assert_eq!(policy.max.as_millis(), 300000);
        }
        Ok(())
    }

    #[test]
    fn the_guide_shows_the_default_language_and_beam() -> Result<()> {
        let example = include_str!("../README.md")
            .split("```toml\n")
            .find(|block| block.starts_with("[stt]\n"))
            .context("STT example")?;
        let example = example.split_once("```").context("end of example")?.0;
        assert!(example.contains("beam_size ="), "{example}");
        let config: Config = toml::from_str(example)?;
        let documented = config.stt()?;
        assert_eq!(documented.beam_size, policy::DEFAULT_BEAM);
        assert_eq!(documented.language, policy::LANGUAGE);
        Ok(())
    }

    #[test]
    fn explicit_config_resolves_paths_and_rejects_unknown_sections() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let file = folder.path().join("custom.toml");
        let contents = "[audio]\nwake_sound = 'chime.wav'\n[stt]\nmodel_path = '/whisper.bin'\n\
                        [words.wake]\nmodel = 'hey_jarvis_v0.1'";
        std::fs::write(&file, contents)?;
        let config = Config::load(Some(&file))?;
        assert_eq!(
            config.audio()?.wake_sound.as_deref(),
            Some(folder.path().join("chime.wav").as_path())
        );
        assert_eq!(config.stt()?.model_path, Path::new("/whisper.bin"));
        let words = config.words()?;
        assert_eq!(words.models_dir, folder.path().join("models/wake_word"));
        assert_eq!(
            words.wake.path_in(&words.models_dir),
            words.models_dir.join("hey_jarvis_v0.1.onnx")
        );
        assert!(config.vad().is_err());
        assert_eq!(
            config.transcribe_vad().model_path,
            folder.path().join("models/vad/silero_vad.onnx")
        );
        std::fs::write(&file, format!("{contents}\n[wake_word]\nmodel = 'old'"))?;
        assert!(Config::load(Some(&file)).is_err());
        Ok(())
    }

    #[test]
    fn words_share_a_directory_but_allow_absolute_model_paths() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let file = folder.path().join("custom.toml");
        std::fs::write(
            &file,
            "
            [words]
            models_dir = 'detectors'
            [words.wake]
            model = 'wake'
            [words.submit]
            model = 'custom/thank_you'
            [words.cancel]
            model = '/elsewhere/cancel'
        ",
        )?;
        let config = Config::load(Some(&file))?;
        let words = config.words()?;
        let dir = &words.models_dir;
        assert_eq!(*dir, folder.path().join("detectors"));
        let submit = words.submit.as_ref().context("missing submit word")?;
        let cancel = words.cancel.as_ref().context("missing cancel word")?;
        assert_eq!(submit.path_in(dir), dir.join("custom/thank_you.onnx"));
        assert_eq!(cancel.path_in(dir), Path::new("/elsewhere/cancel.onnx"));
        Ok(())
    }

    #[test]
    fn words_are_optional_but_must_be_valid_even_for_transcribe() -> Result<()> {
        let stt = "[stt]\nmodel_path = 'model'";
        let config: Config = toml::from_str(stt)?;
        assert!(config.words().is_err());
        for input in [
            "[words.submit]\nmodel = 'submit'",
            "[words]\nmodel_dir = 'typo'\n[words.wake]\nmodel = 'wake'",
            "[words.wake]\nmodel = 'wake'\nmodels_dir = 'old'",
        ] {
            assert!(
                toml::from_str::<Config>(&format!("{stt}\n{input}")).is_err(),
                "{input}"
            );
        }
        Ok(())
    }

    #[test]
    fn vad_settings_override_only_the_supplied_endpoint_fields() -> Result<()> {
        let defaults = EndpointOptions::default();
        for input in ["", "[vad]"] {
            let config: Config = toml::from_str(input)?;
            assert_eq!(config.transcribe_vad().endpoint(), defaults);
        }
        let vad: VadConfig = toml::from_str("silence_duration_ms = 1234")?;
        assert_eq!(
            vad.endpoint(),
            EndpointOptions {
                silence: Duration::from_millis(1234),
                ..defaults
            }
        );
        Ok(())
    }

    #[test]
    fn installed_config_uses_one_absolute_root() {
        for (xdg, home, expected) in [
            ("/x", "/h", Some("/x/rost/config.toml")),
            ("relative", "/h", Some("/h/.config/rost/config.toml")),
            ("", "relative", None),
        ] {
            let path = installed_config(|name| match name {
                "XDG_CONFIG_HOME" => Some(xdg.into()),
                "HOME" => Some(home.into()),
                _ => None,
            });
            assert_eq!(path.as_deref(), expected.map(Path::new));
        }
    }

    #[test]
    fn explicit_path_takes_priority_over_installed_config() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let installed = folder.path().join("installed.toml");
        let explicit = folder.path().join("explicit.toml");
        std::fs::write(&installed, "installed")?;
        assert_eq!(
            Config::read(None, Some(&installed))?,
            (installed.clone(), "installed".into())
        );
        assert!(Config::read(Some(&explicit), Some(&installed)).is_err());
        std::fs::write(&explicit, "explicit")?;
        assert_eq!(
            Config::read(Some(&explicit), Some(&installed))?,
            (explicit, "explicit".into())
        );
        Ok(())
    }

    #[test]
    fn invalid_config_values_are_rejected() {
        for input in [
            "input_device = ''",
            "output_device = ''",
            "sound_volume = nan",
            "sound_volume = -1",
            "sound_volume = 1.1",
            "sound_volume = 1.00000001",
        ] {
            assert!(toml::from_str::<AudioConfig>(input).is_err());
        }
        for input in [
            "silence_ms = 1500",
            "silence_duration_ms = 0",
            "silence_duration_ms = 300001",
            "min_speech_duration_ms = 300001",
            "no_speech_timeout_ms = 300001",
            "min_speech_duration_ms = 0",
            "no_speech_timeout_ms = 0",
            "speech_threshold = 0",
            "speech_threshold = 1.00000001",
        ] {
            assert!(toml::from_str::<VadConfig>(input).is_err());
        }
        assert!(toml::from_str::<WordConfig>("model = 'word'\nthreshold = 5").is_err());
        for input in ["language = 'nb'", "beam_size = 0", "beam_size = 9"] {
            assert!(stt(input).is_err(), "{input}");
        }
        for word in ["' '", "' ,a'", "'a, '"] {
            let error = stt(&format!("vocabulary = ['Bergen', {word}]")).expect_err(word);
            assert!(error.to_string().contains("vocabulary entry 2"), "{error}");
        }
    }

    fn stt(settings: &str) -> Result<SttConfig, toml::de::Error> {
        toml::from_str(&format!("model_path = 'model'\n{settings}"))
    }

    #[test]
    fn stt_settings_are_stored_as_whisper_takes_them() -> Result<()> {
        let config = stt("language = 'nn'\nvocabulary = ['Horpestad', ' Undheim ']")?;
        assert_eq!(config.language, Language::NYNORSK);
        assert_eq!(config.vocabulary, ["Horpestad", "Undheim"]);
        assert_eq!(stt("beam_size = 1")?.beam_size, BeamWidth::GREEDY);
        assert_eq!(stt("beam_size = 8")?.beam_size.get(), 8);
        Ok(())
    }

    #[test]
    fn sound_volume_includes_both_ends() -> Result<()> {
        for (input, volume) in [("0.0", 0.0), ("1.0", 1.0)] {
            let audio: AudioConfig = toml::from_str(&format!("sound_volume = {input}"))?;
            assert_eq!(audio.sound_volume.to_bits(), f32::to_bits(volume));
        }
        Ok(())
    }
}

#[cfg(test)]
mod command_sections {
    use super::*;
    use crate::Command::*;

    #[test]
    fn guide_matches_section_requirements() -> Result<()> {
        let path = PathBuf::new();
        let commands = [
            ("rost", None),
            ("live-test", Some(LiveTest { quiet: false })),
            (
                "probe-dictation",
                Some(ProbeDictation {
                    path: path.clone(),
                    show_text: false,
                }),
            ),
            ("probe-wakeword", Some(ProbeWakeword { path: path.clone() })),
            ("probe-vad", Some(ProbeVad { path: path.clone() })),
            ("transcribe", Some(Transcribe { path })),
            ("devices", Some(Devices)),
        ];
        let sections = [
            "[audio]",
            "[words.wake]\nmodel = 'word'",
            "[vad]",
            "[stt]\nmodel_path = 'model'",
        ];
        let mut table =
            String::from("| Command | audio | words.wake | vad | stt |\n|---|---|---|---|---|");
        for (name, command) in commands {
            table.push_str(&format!("\n| {name} |"));
            for omitted in 0..sections.len() {
                let mut input = sections;
                input[omitted] = "";
                let config: Config = toml::from_str(&input.join("\n"))?;
                let cell = if config.validate_for(command.as_ref()).is_err() {
                    "required"
                } else if matches!(command, Some(Transcribe { .. })) && omitted == 2 {
                    "optional"
                } else {
                    "ignored"
                };
                table.push_str(&format!(" {cell} |"));
            }
        }
        assert!(include_str!("../README.md").contains(&table), "{table}");
        Ok(())
    }
}
