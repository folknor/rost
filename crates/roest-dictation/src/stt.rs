use std::sync::Arc;

use anyhow::{Context, Result};
use roest::live::{Decoders, Dictation, PreviewPolicy, Settings, Source, Update};
use roest::transcribe::{Note, policy};
use roest_whisper::{Cancel, Engine, EngineOptions, Prompt, TranscribeOptions};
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
    let model_path = &config.model_path;
    info!(path = %model_path.display(), "Loading whisper model");
    let engine = Engine::load(model_path, &EngineOptions::default())
        .context("Failed to load whisper model")?;
    info!(
        kernels = engine.level().name(),
        threads = engine.threads(),
        "Whisper compute"
    );
    let previews = previews.then(PreviewPolicy::default);
    let decoders = Decoders::new(Arc::new(engine), options(config), previews)
        .context("Cannot prepare whisper options")?;

    info!("Warming up whisper model with 1s of silence");
    // One decode, without the retry, as a short dictation's first decode.
    let report = decoders
        .engine()
        .transcribe(
            &[0.0; crate::SAMPLE_RATE],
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

fn options(config: &SttConfig) -> TranscribeOptions {
    policy::Policy {
        language: config.language,
        beam: config.beam_size,
        prompt: prompt(&config.vocabulary),
        ..Default::default()
    }
    .options()
}

/// The text whisper reads before every window: the names and words of
/// `[stt] vocabulary` as a list, "Horpestad, Pollestad, Vigrestad.". An empty
/// list is no prompt rather than a lone period.
fn prompt(vocabulary: &[String]) -> Option<Prompt> {
    if vocabulary.is_empty() {
        None
    } else {
        Prompt::new(&format!("{}.", vocabulary.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(settings: &str) -> TranscribeOptions {
        options(&toml::from_str(&format!("model_path = 'model'\n{settings}")).expect("config"))
    }

    #[test]
    fn the_vocabulary_is_a_list_or_nothing() {
        assert_eq!(parse("vocabulary = []").prompt, None);
        assert_eq!(
            parse("vocabulary = ['Horpestad', ' Undheim ']").prompt,
            Prompt::new("Horpestad, Undheim.")
        );
    }

    #[test]
    fn settings_override_the_policy() {
        assert_eq!(parse(""), policy::Policy::default().options());
        let policy = policy::Policy {
            language: roest_whisper::Language::NYNORSK,
            beam: roest_whisper::BeamWidth::GREEDY,
            ..Default::default()
        };
        assert_eq!(parse("language = 'nn'\nbeam_size = 1"), policy.options());
    }
}
