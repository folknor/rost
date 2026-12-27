use std::ops::{ControlFlow, Range};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};

use anyhow::{Context, Result};
use roest::diagnostic;
use roest::live::{
    Decoders, Diagnostic, Dictation, JobInfo, JobOutcome, Phase, PreviewPolicy, Settings, Source,
    Update,
};
use roest::roest_whisper::{Cancel, Engine, EngineOptions, GrowingClip, TranscribeOptions};
use roest::transcribe::{FinalText, Note, policy};
use tracing::{debug, info, warn};

use crate::config::SttConfig;

/// Where a piece of a dictation could not be transcribed, so that the gap is
/// visible in the text.
pub const GAP_MARK: &str = "[...]";

/// Finished jobs that can wait to be logged. The driver runs one at a time, and
/// the microphone loop looks at every chunk of audio.
pub const JOBS_WAITING: usize = 64;

/// Load a GGML whisper model, prepare the finals and, with `previews`, the
/// previews, and try them on a second of silence.
///
/// A failed decode stops startup. Silence may leave no draft to verify.
pub fn decoders(config: &SttConfig, previews: bool) -> Result<Arc<Decoders>> {
    let model_path = &config.model_path;
    info!(path = %diagnostic::path(model_path), "Loading whisper model");
    let compute = EngineOptions::default();
    let engine = Engine::load(model_path, &compute).context("Failed to load whisper model")?;
    // Nothing here is configured. The engine picks the kernels and the threads
    // from the CPU and the affinity of this thread.
    info!(
        kernels = engine.level().name(),
        threads = engine.threads(),
        chosen_by = "engine",
        encoder_weights = ?compute.encoder_weights,
        decoder_weights = ?compute.decoder_weights,
        audio_cache = ?compute.audio_cache,
        beam_size = config.beam_size.get(),
        language = %config.language,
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
                log(WARM_UP, Note::Window(window));
            }
        }
    }
    // One decode, without the retry, as a short dictation's first decode.
    let report = decoders
        .engine()
        .transcribe(&silence, decoders.final_options(), Cancel::never())
        .context("The whisper model does not work")?;
    for window in &report.windows {
        log(WARM_UP, Note::Window(window));
    }
    info!("Whisper model ready");
    Ok(Arc::new(decoders))
}

/// Have the driver of `settings` log what the cleaner did, and give the reader
/// that logs its jobs. `waiting` jobs can be over before the reader looks, and
/// those beyond are left out of the log.
pub fn log_jobs(mut settings: Settings, waiting: usize) -> (Settings, JobLog) {
    let (send, jobs) = mpsc::sync_channel(waiting);
    settings.diagnostics = Some(send);
    settings.notes = |job, note| log(job.into(), note);
    let log = JobLog {
        jobs,
        failed_previews: 0,
    };
    (settings, log)
}

/// What a line is about. The warm-up belongs to no dictation.
#[derive(Clone, Copy)]
struct About {
    dictation_id: Option<u64>,
    piece: Option<usize>,
    phase: Option<Phase>,
}

const WARM_UP: About = About {
    dictation_id: None,
    piece: None,
    phase: None,
};

impl About {
    fn phase(self) -> &'static str {
        self.phase.map_or("warm-up", Phase::name)
    }
}

impl From<JobInfo> for About {
    fn from(job: JobInfo) -> Self {
        Self {
            dictation_id: Some(job.dictation.get()),
            piece: Some(job.piece),
            phase: Some(job.phase),
        }
    }
}

/// The log lines of the driver's jobs. Failed finals are left to
/// [`log_failures`], and failed retries to the note that comes with them.
pub struct JobLog {
    jobs: Receiver<Diagnostic>,
    /// Since the last preview that worked. One fault can fail many in a row.
    failed_previews: usize,
}

impl JobLog {
    /// Log what has come so far. Never waits.
    pub fn drain(&mut self) {
        while let Ok(event) = self.jobs.try_recv() {
            self.observe(&event);
        }
    }

    /// Log the rest, and the previews that failed last.
    pub fn finish(&mut self) {
        self.drain();
        self.previews_over(false);
    }

    fn observe(&mut self, event: &Diagnostic) {
        match event {
            Diagnostic::Job {
                job,
                range,
                took,
                outcome,
                ..
            } => {
                let about = About::from(*job);
                let (result, error) = match outcome {
                    JobOutcome::Done { .. } => ("done", None),
                    JobOutcome::Cancelled => ("cancelled", None),
                    JobOutcome::Failed(error) => ("failed", Some(tracing::field::display(error))),
                };
                debug!(
                    dictation_id = about.dictation_id,
                    piece = about.piece,
                    phase = about.phase(),
                    start = range.start,
                    end = range.end,
                    ms = took.as_millis(),
                    result,
                    error,
                    "Transcription job"
                );
                if job.phase == Phase::Preview {
                    self.preview(about, range, outcome);
                }
            }
            // Our listeners log these themselves, with the dictation number.
            Diagnostic::VadFailed { .. } => {}
        }
    }

    fn preview(&mut self, about: About, range: &Range<usize>, outcome: &JobOutcome) {
        match outcome {
            JobOutcome::Failed(error) => {
                self.failed_previews += 1;
                if self.failed_previews == 1 {
                    warn!(
                        dictation_id = about.dictation_id,
                        piece = about.piece,
                        start = range.start,
                        end = range.end,
                        %error,
                        "Whisper preview failed"
                    );
                }
            }
            JobOutcome::Done { .. } => self.previews_over(true),
            JobOutcome::Cancelled => {}
        }
    }

    fn previews_over(&mut self, recovered: bool) {
        let failed_previews = std::mem::take(&mut self.failed_previews);
        if failed_previews > 0 {
            warn!(failed_previews, recovered, "Whisper preview failures");
        }
    }
}

/// Stream the recording through `source`, as røst would hear it, and hand
/// each update to `each` until every dictation in it has ended.
pub fn run_file(
    source: Source,
    decoders: Arc<Decoders>,
    mut reader: roest::wav::Reader,
    mut each: impl FnMut(Update),
) -> Result<()> {
    // A file is heard long before it is transcribed, and no update comes from
    // the end of a dictation until its text is done. The jobs of all its pieces
    // can wait meanwhile, and a piece is at least several seconds long.
    let waiting = JOBS_WAITING + reader.remaining() / crate::SAMPLE_RATE;
    let (settings, mut jobs) = log_jobs(Settings::default(), waiting);
    Dictation::run_blocks(
        source,
        decoders,
        settings,
        |out| reader.read_samples(out),
        |update| {
            jobs.drain();
            if let Update::Done { id, text, .. } = &update {
                log_failures(id.get(), text);
            }
            each(update);
            // Nobody reads the rest once the output is gone.
            if crate::report::failed() {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    )?;
    jobs.finish();
    Ok(())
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

/// The log lines of the filters. Fields are named one by one, so that nothing
/// a report may hold one day, such as text, ends up in the log unnoticed.
#[allow(clippy::needless_pass_by_value)] // The observer's signature takes the note by value.
fn log(about: About, note: Note<'_>) {
    let About {
        dictation_id,
        piece,
        ..
    } = about;
    let phase = about.phase();
    match note {
        Note::Window(window) => debug!(
            dictation_id,
            piece,
            phase,
            start_ms = window.start.as_millis(),
            overlap_frames = window.overlap_frames,
            dropped_as_silence = window.dropped_as_silence,
            stop = ?window.stop,
            temperature = window.winning_temperature,
            fallbacks = window.fallbacks,
            recovery = ?window.recovery,
            "Whisper window"
        ),
        Note::Hallucination { bytes } => {
            debug!(dictation_id, piece, phase, bytes, "Filtered hallucination");
        }
        Note::TooLong { again: true } => warn!(
            dictation_id,
            piece, phase, "More text than fits in the audio, transcribing it again"
        ),
        Note::TooLong { again: false } => warn!(
            dictation_id,
            piece, phase, "More text than fits in the audio, already with the full context"
        ),
        Note::RetryFailed(error) => {
            warn!(dictation_id, piece, phase, %error, "The second transcription failed");
        }
        Note::Loop { words, repetitions } => debug!(
            dictation_id,
            piece, phase, words, repetitions, "Collapsed repetition loop"
        ),
    }
}

fn options(config: &SttConfig) -> TranscribeOptions {
    policy::Policy {
        language: config.language,
        beam: config.beam_size,
        prompt: config.vocabulary.clone(),
        ..Default::default()
    }
    .options()
}

#[cfg(test)]
mod tests {
    use super::*;
    use roest::roest_whisper::Prompt;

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

    #[test]
    fn failed_previews_are_counted_until_a_successful_preview() {
        use roest::roest_whisper::Error;

        let (_settings, mut log) = log_jobs(Settings::default(), JOBS_WAITING);
        let about = About {
            dictation_id: Some(1),
            piece: Some(3),
            phase: Some(Phase::Preview),
        };
        let failed = || JobOutcome::Failed(Arc::new(Error::NonFiniteAudio));
        let done = || JobOutcome::Done {
            work: Default::default(),
            retry_failure: None,
        };
        let outcomes = [
            failed(),
            JobOutcome::Cancelled,
            failed(),
            done(),
            done(),
            failed(),
        ];
        let text = crate::sink::capture(tracing::Level::WARN, || {
            for outcome in &outcomes {
                log.preview(about, &(100..200), outcome);
            }
            log.finish();
        });
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 4, "{text}");
        for part in [
            "dictation_id=1",
            "piece=3",
            "start=100",
            "end=200",
            "nonfinite",
        ] {
            assert!(lines[0].contains(part), "{part}: {text}");
        }
        assert!(lines[1].contains("failed_previews=2") && lines[1].contains("recovered=true"));
        assert!(lines[3].contains("failed_previews=1") && lines[3].contains("recovered=false"));
    }

    fn parse(settings: &str) -> TranscribeOptions {
        options(&toml::from_str(&format!("model_path = 'model'\n{settings}")).expect("config"))
    }

    #[test]
    fn the_vocabulary_is_a_list_or_nothing() {
        assert_eq!(parse("vocabulary = []").prompt, None);
        assert_eq!(
            parse("vocabulary = ['Horpestad', ' Undheim. ']").prompt,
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
