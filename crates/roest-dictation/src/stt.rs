use std::sync::Arc;

use anyhow::{Context, Result};
use roest::live::{Decoders, Dictation, PreviewPolicy, Settings, Source, Update};
use roest::roest_whisper::{Cancel, Engine, EngineOptions, GrowingClip, Prompt, TranscribeOptions};
use roest::transcribe::{FinalText, Note, policy};
use tracing::{debug, info, warn};

use crate::config::SttConfig;

/// Where a piece of a dictation could not be transcribed, so that the gap is
/// visible in the text.
pub const GAP_MARK: &str = "[...]";

/// Load a GGML whisper model, prepare the finals and, with `previews`, the
/// previews, and try them on a second of silence.
///
/// A failed decode stops startup. Silence may leave no draft to verify.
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
    // The release smoke check reads a separate JSON event, independent of log formatting.
    if let Some(path) = crate::env::var("ROST_COMPUTE_EVENT") {
        let event = serde_json::json!({
            "kernels": engine.level().name(),
            "threads": engine.threads(),
        });
        let mut file = std::fs::File::options()
            .append(true)
            .create(true)
            .open(path)
            .context("Cannot open the compute event file")?;
        serde_json::to_writer(&mut file, &event).context("Cannot write the compute event")?;
    }
    let previews = previews.then(PreviewPolicy::default);
    let decoders = Decoders::new(Arc::new(engine), options(config), previews)
        .context("Cannot prepare whisper options")?;

    info!("Warming up whisper model with 1s of silence");
    let silence = [0.0; crate::SAMPLE_RATE];
    if let Some(options) = decoders.preview_options() {
        // Twice on one clip, as when it grows.
        let mut clip = GrowingClip::default();
        for chunk in silence.chunks(crate::SAMPLE_RATE / 2) {
            clip.append(chunk);
            let preview = decoders
                .engine()
                .preview(&clip, 0..clip.samples().len(), options, Cancel::never())
                .context("The whisper preview failed")?;
            for window in &preview.windows {
                log(Note::Window(window));
            }
        }
    }
    // One decode, without the retry, as a short dictation's first decode.
    let report = decoders
        .engine()
        .transcribe(&silence, decoders.final_options(), Cancel::never())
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
                if dictation.stopped() || crate::report::failed() {
                    break;
                }
            }
            dictation.end_of_input();
        });
        for update in &updates {
            if let Update::Done { id, text, .. } = &update {
                log_failures(id.get(), text);
            }
            each(update);
        }
    });
    dictation.join();
}

/// Report only failures that left gaps. A speculative decode may have
/// failed and then succeeded once the cut was known.
pub fn log_failures(dictation_id: u64, text: &FinalText) -> bool {
    let mut failed = false;
    for (piece, error) in text.failures() {
        warn!(dictation_id, piece, %error, "Final transcription failed");
        failed = true;
    }
    failed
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

    #[test]
    fn only_failed_pieces_warn_with_their_cause() {
        use roest::roest_whisper::{Error, Frames};
        use roest::transcribe::PieceText;

        let (read, write) = std::io::pipe().expect("log pipe");
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(Arc::new(write))
            .finish();
        let failure = PieceText::Failed(Arc::new(Error::Scores {
            window_start: Frames::ZERO,
            step: 7,
            row: 2,
        }));
        let mut text = FinalText::default();
        tracing::subscriber::with_default(subscriber, || {
            assert!(!log_failures(1, &text));
            text.pieces.push(failure.clone());
            assert!(log_failures(2, &text));
            text.pieces = vec![PieceText::Text("Hei".into()), failure];
            assert!(log_failures(3, &text));
        });
        let log = std::io::read_to_string(read).expect("warning log");
        let lines: Vec<_> = log.lines().collect();
        assert_eq!(lines.len(), 2, "{log}");
        for (line, id, piece) in [(lines[0], 2, 0), (lines[1], 3, 1)] {
            assert!(line.contains("WARN"), "{line}");
            assert!(line.contains(&format!("dictation_id={id}")), "{line}");
            assert!(line.contains(&format!("piece={piece}")), "{line}");
            assert!(line.contains("step 7, row 2"), "{line}");
        }
    }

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
            language: roest::roest_whisper::Language::NYNORSK,
            beam: roest::roest_whisper::BeamWidth::GREEDY,
            ..Default::default()
        };
        assert_eq!(parse("language = 'nn'\nbeam_size = 1"), policy.options());
    }
}
