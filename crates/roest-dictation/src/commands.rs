pub(crate) mod probe;
mod run;
pub(crate) mod transcribe;

pub(crate) use run::run;

/// A whole recording, however long. Our own dump can fill a WAV file, and the
/// commands that take one are run by hand to look into it. The library's
/// default limit would refuse that after a little over two hours.
fn read_wav(path: &std::path::Path) -> Result<Vec<f32>, roest::wav::ReadError> {
    let samples = roest::wav::read_with_limit(path, roest::wav::MAX_MONO_SAMPLES as usize)?;
    tracing::info!(
        path = %roest::diagnostic::path(path),
        samples = samples.len(),
        seconds = roest::audio::duration(samples.len()).as_secs_f32(),
        "Loaded WAV"
    );
    Ok(samples)
}

pub(crate) fn start(
    (listener, idle): (roest::listen::Listener, crate::microphone::Idle),
    config: &crate::config::SttConfig,
    previews: bool,
    settings: roest::live::Settings,
) -> anyhow::Result<(crate::microphone::Driver, roest::live::Updates)> {
    use anyhow::Context;
    use roest::live::{Dictation, Source};

    let decoders = crate::stt::decoders(config, previews).context("Failed to initialize STT")?;
    let (settings, jobs) = crate::stt::log_jobs(settings, crate::stt::JOBS_WAITING);
    let (dictation, updates) = Dictation::start(Source::Listener(listener), decoders, settings)?;
    Ok((
        crate::microphone::Driver {
            dictation,
            jobs,
            idle,
        },
        updates,
    ))
}

pub(crate) fn cut(forced: bool) -> &'static str {
    if forced {
        "without a pause"
    } else {
        "in a pause"
    }
}

/// What røst types for a dictation, if anything. The one place that decides
/// it, for the program and for the commands that show what it would do. A
/// diagnostic can show gaps even when there is nothing to type.
pub(crate) fn to_type(text: &roest::transcribe::FinalText) -> Option<String> {
    text.has_text().then(|| text.render(crate::stt::GAP_MARK))
}

/// Each command follows a single driver, so it can use the local number
/// throughout. Only a command that shows previews needs to handle text.
pub(crate) trait Presentation {
    fn started(&mut self, id: u64);
    fn text(&mut self, _id: u64, _view: &roest::live::Snapshot) {}
    fn cut(&mut self, id: u64, end: usize, forced: bool);
    fn ended(&mut self, id: u64, reason: roest::live::Kept, length: std::time::Duration);
    fn abandoned(&mut self, id: u64, reason: roest::live::Dropped);
    fn done(
        &mut self,
        id: u64,
        text: &roest::transcribe::FinalText,
        shown: Option<&roest::live::Snapshot>,
    );

    fn handle(&mut self, update: &roest::live::Update) {
        use roest::live::Update;
        match update {
            Update::Started { id } => self.started(id.get()),
            Update::Text { id, view } => self.text(id.get(), view),
            Update::Cut { id, range, forced } => self.cut(id.get(), range.end, *forced),
            Update::Ended { id, reason, length } => self.ended(id.get(), *reason, *length),
            Update::Abandoned { id, reason } => {
                log_abandonment(id.get(), *reason);
                self.abandoned(id.get(), *reason);
            }
            Update::Done { id, text, shown } => self.done(id.get(), text, shown.as_ref()),
        }
    }
}

// A dead thread costs a dictation. Ordinary cancellations are expected. The
// listener already warns about audio loss and VAD faults.
fn log_abandonment(dictation_id: u64, reason: roest::live::Dropped) {
    use roest::live::Dropped;
    match reason {
        Dropped::OwnerDied | Dropped::WorkerDied => {
            tracing::error!(dictation_id, %reason, "Dictation abandoned");
        }
        _ => tracing::info!(dictation_id, %reason, "Dictation abandoned"),
    }
}

#[cfg(test)]
pub(crate) fn overlap(command: &mut impl Presentation) {
    use roest::live::{Dropped, Kept, Snapshot};
    use roest::transcribe::{FinalText, PieceText};
    let preview = |word: &str| Snapshot {
        tentative: word.into(),
        ..Snapshot::default()
    };
    let final_text = |word: &str| FinalText {
        pieces: vec![PieceText::Text(word.into())],
    };
    let first = preview("draft");
    let length = std::time::Duration::from_millis(3200);
    command.started(1);
    command.text(1, &first);
    command.cut(1, crate::SAMPLE_RATE, false);
    command.ended(1, Kept::Silence, length);
    command.started(2);
    command.ended(2, Kept::Limit, length);
    command.started(3);
    let latest = preview("latest");
    command.text(3, &latest);
    command.done(1, &final_text("first"), Some(&first));
    command.abandoned(2, Dropped::Cancelled);
    command.ended(3, Kept::Silence, length);
    command.done(3, &final_text("latest"), Some(&latest));
}

#[test]
fn the_probe_shows_only_completed_text_when_asked() {
    let run = |show_text| crate::report::capture(|| overlap(&mut probe::Probe { show_text }));
    let hidden = run(false);
    assert_eq!(
        hidden.lines().collect::<Vec<_>>(),
        [
            "dictation 1: wake word",
            "dictation 1: cut in a pause at dictation offset 1.000s",
            "dictation 1: finished: silence",
            "dictation 2: wake word",
            "dictation 2: finished: it reached the maximum length",
            "dictation 3: wake word",
            "dictation 1: 1 pieces",
            "dictation 2: abandoned: cancelled",
            "dictation 3: finished: silence",
            "dictation 3: 1 pieces",
        ]
    );
    let shown = run(true);
    assert!(!shown.contains("draft"));
    assert_eq!(
        shown
            .lines()
            .filter(|line| line.contains("typed:"))
            .collect::<Vec<_>>(),
        [
            "dictation 1: typed: \"first\"",
            "dictation 3: typed: \"latest\""
        ]
    );
}

#[test]
fn dictations_lost_to_a_dead_thread_are_visible_at_warn() {
    use roest::live::Dropped;
    let log = crate::sink::capture(tracing::Level::WARN, || {
        log_abandonment(1, Dropped::Cancelled);
        log_abandonment(2, Dropped::WorkerDied);
        log_abandonment(3, Dropped::OwnerDied);
    });
    assert_eq!(log.lines().count(), 2, "{log}");
    for (line, id) in log.lines().zip(2..=3) {
        assert!(
            line.contains("ERROR") && line.contains(&format!("dictation_id={id}")),
            "{line}"
        );
    }
}
