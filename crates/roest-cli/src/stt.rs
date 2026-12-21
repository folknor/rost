use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use roest::live::{Decoders, Dictation, Settings, Source, Update};
use roest::transcribe::{Note, policy};
use roest_whisper::{Cancel, Engine, EngineOptions, SAMPLE_RATE, TranscribeOptions};
use tracing::{debug, info, warn};

use crate::config::SttConfig;

/// Where a piece of a dictation could not be transcribed, so that the gap is
/// visible in the text.
pub const GAP_MARK: &str = "[...]";

/// Load a GGML whisper model, prepare the finals and, with `previews`, the
/// previews, and try them on a second of silence.
///
/// That runs the same code with the same settings as a short dictation. If
/// it fails, the command does not start, and the first dictation does not wait
/// for anything that is only set up once.
pub fn decoders(config: &SttConfig, previews: bool) -> Result<Arc<Decoders>> {
    let options = options(config)?;
    let model_path = &config.model_path;
    info!("Loading whisper model from {model_path}");
    let engine = Engine::load(Path::new(model_path), &EngineOptions::default())
        .context("Failed to load whisper model")?;
    info!(compute = %engine.compute(), "Whisper compute");
    let decoders = Decoders::new(Arc::new(engine), options, previews)
        .context("Cannot prepare whisper options")?;

    info!("Warming up whisper model with 1s of silence");
    // One decode, without the retry, as a short dictation's first decode.
    let report = decoders
        .engine()
        .transcribe(
            &[0.0; SAMPLE_RATE],
            decoders.final_options(),
            Cancel::never(),
        )
        .context("The whisper model does not work")?;
    for window in &report.windows {
        log(Note::Window(window));
    }
    info!("Whisper model ready");
    Ok(Arc::new(decoders))
}

/// The driver's settings for a program that logs what the cleaner did.
pub fn settings(shutdown: Arc<std::sync::atomic::AtomicBool>) -> Settings {
    Settings {
        shutdown,
        diagnostics: None,
        notes: log,
    }
}

/// Run all of `samples` through `source`, as røst would hear them, and hand
/// each update to `each` until every dictation in it has ended.
pub fn run_file(
    source: Source,
    decoders: Arc<Decoders>,
    samples: &[f32],
    mut each: impl FnMut(Update),
) {
    let (mut dictation, updates) = Dictation::start(source, decoders, settings(Arc::default()));
    // Read the updates while the file goes in, so that they never pile up.
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for chunk in samples.chunks(crate::CHUNK_SAMPLES) {
                dictation.feed(chunk);
            }
            dictation.end_of_input();
        });
        for update in &updates {
            each(update);
        }
    });
    dictation.join();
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
    let beam = config
        .beam_size
        .get()
        .try_into()
        .context("Cannot use beam_size in [stt]")?;
    Ok(policy::Policy {
        language,
        beam,
        prompt: prompt(&config.vocabulary),
        ..Default::default()
    }
    .options())
}

/// The text whisper reads before every window: the names and words of
/// `[stt] vocabulary` as a list, "Horpestad, Pollestad, Vigrestad.". Nothing if
/// the list is empty, so that whisper then gets no prompt at all.
fn prompt(vocabulary: &[String]) -> String {
    // The deserializer rejects blank words but keeps the original spacing.
    let words: Vec<&str> = vocabulary.iter().map(|word| word.trim()).collect();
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
        let parse = |words: &str| {
            toml::from_str::<SttConfig>(&format!("model_path = 'model'\nvocabulary = {words}"))
        };
        let list = |words| {
            options(&parse(words).expect("config"))
                .expect("options")
                .prompt
        };
        assert_eq!(list("[]"), "");
        assert!(parse("[' ', '']").is_err());
        assert_eq!(list("['Horpestad', ' Undheim ']"), "Horpestad, Undheim.");
    }

    #[test]
    fn config_is_checked_before_loading_a_model() {
        let default: SttConfig = toml::from_str("model_path = 'model'").expect("config");
        assert_eq!(
            options(&default).expect("options"),
            policy::Policy::default().options()
        );
        assert!(options(&config("nb", 1)).is_err());
        assert!(options(&config("no", u8::MAX)).is_err());
    }
}
