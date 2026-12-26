use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use roest::live::{
    Decoders, Diagnostic, Dictation, JobOutcome, Settings, Snapshot, Source, Update,
};
use roest::vad::{Silero, Threshold};

use super::screen::observe;
use super::{Replay, complete_text};

/// Drain after timing to keep collection off the replay path. Our recordings fit
/// comfortably here, and the replay fails if join reports any dropped diagnostics.
const DIAGNOSTICS: usize = 1 << 16;

/// A time on the clock of a replay, or between two of them, in seconds. The audio arrives in real
/// time on this clock, which runs faster than the machine's by the slowdown.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub(super) struct ClockTime(f64);

impl ClockTime {
    /// When this many samples have arrived.
    pub(super) fn of_audio(samples: usize) -> Self {
        Self(samples as f64 / roest::audio::SAMPLE_RATE as f64)
    }

    pub(super) fn seconds(self) -> f64 {
        self.0
    }

    pub(super) fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }
}

impl std::ops::Sub for ClockTime {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0)
    }
}

/// Turns the machine's time into the replay's and back.
struct Clock {
    start: Instant,
    slowdown: f64,
}

impl Clock {
    fn now(&self) -> ClockTime {
        self.on_clock(self.start.elapsed())
    }

    fn on_clock(&self, machine: Duration) -> ClockTime {
        ClockTime(machine.as_secs_f64() * self.slowdown)
    }

    /// How long the machine has to wait for `time`.
    fn until(&self, time: ClockTime) -> Duration {
        Duration::from_secs_f64((time - self.now()).0.max(0.0) / self.slowdown)
    }
}

/// Deadlines are absolute, so late wakeups do not stretch the recording.
pub(super) fn replay(
    slowdown: f64,
    show_text: bool,
    decoders: &Arc<Decoders>,
    silero: &Silero,
    samples: &[f32],
) -> Result<Replay> {
    // Without a sample no dictation begins, so there would be no end to wait for.
    ensure!(!samples.is_empty(), "the recording is empty");
    let (diagnostics, jobs) = mpsc::sync_channel(DIAGNOSTICS);
    let mut settings = Settings::default();
    settings.diagnostics = Some(diagnostics);
    let (mut dictation, updates) = Dictation::start(
        Source::Whole {
            vad: silero.stream(),
            threshold: Threshold::default(),
        },
        Arc::clone(decoders),
        settings,
    )?;
    let mut replay = Replay {
        length: ClockTime::of_audio(samples.len()),
        changes: Vec::new(),
        done: ClockTime::default(),
        busy: Duration::ZERO,
        busy_on_clock: ClockTime::default(),
        jobs: 0,
        work: roest_whisper::Work::default(),
        cancelled: 0,
        pieces: 0,
        text: String::new(),
    };
    let clock = Clock {
        start: Instant::now(),
        slowdown,
    };
    let mut pushed = 0;
    let mut before = Snapshot::default();
    let mut finished = false;
    while !finished {
        while pushed < samples.len() {
            let next = (pushed + roest::vad::FRAME_SAMPLES).min(samples.len());
            if ClockTime::of_audio(next) > clock.now() {
                break;
            }
            pushed += dictation.feed(&samples[pushed..next])?;
            ensure!(pushed == next, "driver stopped after {pushed} samples");
            if pushed == samples.len() {
                dictation.end_of_input();
            }
        }
        let wait = if pushed < samples.len() {
            let next = (pushed + roest::vad::FRAME_SAMPLES).min(samples.len());
            clock.until(ClockTime::of_audio(next))
        } else {
            Duration::from_secs(u32::MAX.into())
        };
        let update = match updates.recv_timeout(wait) {
            Ok(update) => update,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => anyhow::bail!("the driver stopped early"),
        };
        match update {
            Update::Text { view, .. } => {
                observe(&mut replay.changes, &before, &view, clock.now(), show_text)?;
                before = view;
            }
            Update::Done { text, .. } => {
                replay.done = clock.now();
                replay.pieces = text.pieces.len();
                replay.text = complete_text(&text)?;
                finished = true;
            }
            Update::Abandoned { reason, .. } => {
                anyhow::bail!("the dictation was abandoned: {reason}")
            }
            Update::Started { .. } | Update::Cut { .. } | Update::Ended { .. } => {}
        }
    }
    // Wait for the driver, so that a preview still stopping is counted too.
    ensure!(
        dictation.join() == 0,
        "diagnostics were lost, so the job counts are wrong"
    );
    count_jobs(&mut replay, jobs.try_iter())?;
    replay.busy_on_clock = clock.on_clock(replay.busy);
    Ok(replay)
}

/// Add what every transcription job cost. A job that failed fails the replay.
fn count_jobs(replay: &mut Replay, jobs: impl Iterator<Item = Diagnostic>) -> Result<()> {
    for event in jobs {
        let (job, range, took, outcome) = match event {
            Diagnostic::Job {
                job,
                range,
                took,
                outcome,
            } => (job, range, took, outcome),
            Diagnostic::VadFailed { at, error } => {
                anyhow::bail!("speech detection failed at sample {at}: {error}")
            }
        };
        let what = || {
            let phase = job.phase.name();
            format!("the {phase} job of piece {}, samples {range:?},", job.piece)
        };
        replay.jobs += 1;
        replay.busy += took;
        match outcome {
            JobOutcome::Done {
                work,
                retry_failure: None,
            } => replay.work += work,
            // The work of the decode that failed is unknown.
            JobOutcome::Done {
                retry_failure: Some(error),
                ..
            } => anyhow::bail!("{} failed at the full context: {error}", what()),
            JobOutcome::Cancelled => replay.cancelled += 1,
            JobOutcome::Failed(error) => anyhow::bail!("{} failed: {error}", what()),
        }
    }
    Ok(())
}
