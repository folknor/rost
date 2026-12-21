use std::path::Path;

use anyhow::{Context, Result};
use roest::live::filter::{self, Cleaner, Note};
use roest::live::policy;
use roest_whisper::{
    Cancel, Engine, EngineOptions, PreparedOptions, SAMPLE_RATE, TranscribeOptions,
};
use tracing::{debug, info, warn};

use crate::config::SttConfig;

/// Speech-to-text with the engine in `roest-whisper`, and the filters in `roest::live::filter`.
pub struct Transcriber {
    engine: Engine,
    options: PreparedOptions,
    cleaner: Cleaner,
}

impl Transcriber {
    /// Load a GGML whisper model and try it on a second of silence.
    ///
    /// That runs the same code with the same settings as a short dictation. If
    /// it fails, røst does not start, and the first dictation does not wait for
    /// anything that is only set up once.
    pub fn new(config: &SttConfig) -> Result<Self> {
        let options = options(config)?;
        let model_path = &config.model_path;
        info!("Loading whisper model from {model_path}");
        let engine = Engine::load(Path::new(model_path), &EngineOptions::default())
            .context("Failed to load whisper model")?;
        info!(compute = %engine.compute(), "Whisper compute");
        let cleaner =
            Cleaner::new(&engine, &options).context("Cannot prepare full-context whisper retry")?;
        let options = engine
            .prepare_options(options)
            .context("Cannot prepare whisper options")?;
        let transcriber = Self {
            engine,
            options,
            cleaner,
        };

        info!("Warming up whisper model with 1s of silence");
        // One decode, without the retry, as a short dictation's first decode.
        let report = transcriber
            .engine
            .transcribe(&[0.0; SAMPLE_RATE], &transcriber.options, Cancel::never())
            .context("The whisper model does not work")?;
        for window in &report.windows {
            log(Note::Window(window));
        }
        filter::join_and_filter(&report.transcript.segments, &mut log);
        info!("Whisper model ready");
        Ok(transcriber)
    }

    /// Transcribe 16kHz mono f32 audio samples to text, cleaned by [`Cleaner`]:
    /// without hallucinations and repetition loops, and decoded again with the
    /// full context if there is more text than fits in the audio.
    ///
    /// Fails with `Error::Cancelled` if `cancel` stops it. It can also succeed
    /// just after the caller has changed its mind.
    pub fn transcribe(&self, audio: &[f32], cancel: Cancel<'_>) -> roest_whisper::Result<String> {
        self.cleaner
            .transcribe(&self.engine, audio, &self.options, cancel, &mut log)
    }
}

/// The log lines of the filters.
#[allow(clippy::needless_pass_by_value)] // The observer's signature takes the note by value.
pub(crate) fn log(note: Note<'_>) {
    match note {
        Note::Window(window) => debug!(?window, "Whisper window"),
        Note::Hallucination { bytes } => debug!(bytes, "Filtered hallucination"),
        Note::TooLong => warn!("More text than fits in the audio, transcribing it again"),
        Note::RetryFailed(e) => warn!("The second transcription failed: {e}"),
        Note::Loop { words, repetitions } => {
            debug!(words, repetitions, "Collapsed repetition loop");
        }
    }
}

pub fn options(config: &SttConfig) -> Result<TranscribeOptions> {
    let language = config
        .language
        .parse()
        .context("Cannot use the language in [stt]")?;
    let options = policy::options(language, config.beam_size, prompt(&config.vocabulary));
    // Reject invalid configuration before loading the model.
    options
        .validate()
        .context("Cannot use the options in [stt]")?;
    Ok(options)
}

/// The text whisper reads before every window: the names and words of
/// `[stt] vocabulary` as a list, "Horpestad, Pollestad, Vigrestad.". Nothing if
/// the list is empty, so that whisper then gets no prompt at all.
fn prompt(vocabulary: &[String]) -> String {
    let words: Vec<&str> = vocabulary
        .iter()
        .map(|word| word.trim())
        .filter(|word| !word.is_empty())
        .collect();
    if words.is_empty() {
        String::new()
    } else {
        format!("{}.", words.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(language: &str, beam_size: u8) -> SttConfig {
        SttConfig {
            model_path: String::new(),
            language: language.into(),
            beam_size: beam_size.try_into().expect("not zero"),
            vocabulary: Vec::new(),
        }
    }

    #[test]
    fn the_vocabulary_is_a_list_or_nothing() {
        let list =
            |words: &[&str]| prompt(&words.iter().map(|w| (*w).to_owned()).collect::<Vec<_>>());
        assert_eq!(list(&[]), "");
        assert_eq!(list(&[" ", ""]), "");
        assert_eq!(list(&["Horpestad", " Undheim ", ""]), "Horpestad, Undheim.");
    }

    #[test]
    fn config_is_checked_before_loading_a_model() {
        let default: SttConfig = toml::from_str("model_path = 'model'").expect("config");
        assert_eq!(
            options(&default).expect("options"),
            policy::options(policy::LANGUAGE, policy::BEAM, String::new())
        );
        assert!(options(&config("nb", 1)).is_err());
        assert!(options(&config("no", u8::MAX)).is_err());
    }
}
