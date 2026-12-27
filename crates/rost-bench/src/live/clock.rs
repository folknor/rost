use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use roest::audio::NotAudio;
use roest::live::{
    Decoders, Diagnostic, Dictation, JobOutcome, PushError, Settings, Snapshot, Source, Update,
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

/// How many times faster than real time the audio arrives.
#[derive(Clone, Copy, Debug)]
pub(super) struct Slowdown(f64);

impl Slowdown {
    /// A detector frame then lasts a third of a millisecond. The shorter it is, the more of it is
    /// lost to a thread that is woken a little late.
    pub(super) const MAX: f64 = 100.0;

    pub(super) fn parse(text: &str) -> Result<Self, String> {
        let value: f64 = text.parse().map_err(|_| "not a number".to_owned())?;
        // Not a number is not in any range.
        if (1.0..=Self::MAX).contains(&value) {
            Ok(Self(value))
        } else {
            Err(format!("not between 1 and {}", Self::MAX))
        }
    }

    pub(super) fn get(self) -> f64 {
        self.0
    }
}

/// Turns the machine's time into the replay's and back.
#[derive(Clone, Copy)]
struct Clock {
    start: Instant,
    slowdown: Slowdown,
}

impl Clock {
    /// What the clock showed at this moment of the machine.
    fn at(&self, moment: Instant) -> ClockTime {
        self.on_clock(moment.saturating_duration_since(self.start))
    }

    fn on_clock(&self, machine: Duration) -> ClockTime {
        ClockTime(machine.as_secs_f64() * self.slowdown.get())
    }

    /// How long the machine has to wait for `time`.
    fn until(&self, time: ClockTime) -> Duration {
        let left = (time - self.at(Instant::now())).0.max(0.0);
        Duration::from_secs_f64(left / self.slowdown.get())
    }
}

/// Speaks the recording, one frame each time all of it has been said. Deadlines are absolute, so
/// late wakeups do not stretch the recording. Returns the clock it went by and how many
/// diagnostics were lost.
///
/// It pushes as røst does, so a driver that falls too far behind loses audio. A replay of the rest
/// would measure less work, so it fails instead.
fn speak(mut dictation: Dictation, samples: &[f32], slowdown: Slowdown) -> Result<(Clock, usize)> {
    let clock = Clock {
        start: Instant::now(),
        slowdown,
    };
    let mut pushed = 0;
    for frame in samples.chunks(roest::vad::FRAME_SAMPLES) {
        let end = pushed + frame.len();
        std::thread::sleep(clock.until(ClockTime::of_audio(end)));
        match dictation.push(frame) {
            Ok(()) => pushed = end,
            // Why it stopped is in the updates, or a panic that the join passes on.
            Err(PushError::Stopped) => break,
            // It is counted from the start of the frame.
            Err(PushError::NotAudio(bad)) => anyhow::bail!(NotAudio {
                at: pushed + bad.at
            }),
            Err(error @ PushError::Overflow) => anyhow::bail!(
                "the driver fell behind and refused the audio from sample {pushed} on: {error}. Try a lower slowdown"
            ),
        }
    }
    // Wait for the driver, so that a preview still stopping is counted too.
    Ok((clock, dictation.join()))
}

/// One thread speaks and this one reads, so that neither holds up the other. While it is going on,
/// the updates are only kept. Counting words or printing would make the reader late, and a text
/// that is replaced before it is read never shows.
///
/// The speaking thread owns the driver. However it ends, the driver ends with it, and then the
/// updates do. The driver never waits for this thread. So the wait for the end here has no time
/// limit, and lasts longer than the replay only if the driver itself hangs.
pub(super) fn replay(
    slowdown: Slowdown,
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
    let (dictation, updates) = Dictation::start(
        Source::Whole {
            vad: silero.stream(),
            threshold: Threshold::default(),
        },
        Arc::clone(decoders),
        settings,
    )?;
    let (spoken, sent) = std::thread::scope(|scope| {
        let speaker = std::thread::Builder::new()
            .name("speaker".into())
            .spawn_scoped(scope, move || speak(dictation, samples, slowdown))
            .context("Cannot start the speaking thread")?;
        // Every text is kept whole, so this grows faster than the recording. Ours are short.
        let sent: Vec<_> = std::iter::from_fn(|| updates.recv_sent(None).ok()).collect();
        anyhow::Ok((speaker.join(), sent))
    })?;
    // What went wrong on that side comes first. An end of the dictation can follow from it.
    let (clock, lost) = spoken.unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
    let mut replay = Replay {
        length: ClockTime::of_audio(samples.len()),
        changes: Vec::new(),
        done: ClockTime::default(),
        busy: Duration::ZERO,
        busy_on_clock: ClockTime::default(),
        last_job: ClockTime::default(),
        jobs: 0,
        work: roest_whisper::Work::default(),
        cancelled: 0,
        pieces: 0,
        text: String::new(),
    };
    let mut before = Snapshot::default();
    let mut finished = false;
    for (moment, update) in sent {
        let at = clock.at(moment);
        match update {
            Update::Text { view, .. } => {
                observe(&mut replay.changes, &before, &view, at, show_text)?;
                before = view;
            }
            Update::Done { text, .. } => {
                replay.done = at;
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
    ensure!(finished, "the driver stopped early");
    ensure!(
        lost == 0,
        "diagnostics were lost, so the job counts are wrong"
    );
    count_jobs(&mut replay, jobs.try_iter(), clock)?;
    replay.busy_on_clock = clock.on_clock(replay.busy);
    Ok(replay)
}

/// Add what every transcription job cost. A job that failed fails the replay.
fn count_jobs(
    replay: &mut Replay,
    jobs: impl Iterator<Item = Diagnostic>,
    clock: Clock,
) -> Result<()> {
    for event in jobs {
        let (job, range, took, outcome) = match event {
            Diagnostic::Job {
                job,
                range,
                took,
                outcome,
                started,
                ..
            } => {
                replay.last_job = clock.at(started + took);
                (job, range, took, outcome)
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_slowdown_with_usable_times_is_taken() {
        for text in ["0.99", "100.1", "1e300", "inf", "NaN", "-1", "", "fast"] {
            assert!(Slowdown::parse(text).is_err(), "{text}");
        }
        for (text, value) in [("1", 1.0), ("2.5", 2.5), ("100", Slowdown::MAX)] {
            let slowdown = Slowdown::parse(text).expect(text);
            assert_eq!(slowdown.get().to_bits(), f64::to_bits(value));
        }
    }

    #[test]
    fn a_moment_of_the_machine_is_a_time_on_the_clock() {
        let start = Instant::now();
        let clock = Clock {
            start,
            slowdown: Slowdown::parse("4").expect("valid"),
        };
        let second = roest::audio::SAMPLE_RATE;
        assert_eq!(clock.at(start), ClockTime::of_audio(0));
        assert_eq!(
            clock.at(start + Duration::from_millis(500)),
            ClockTime::of_audio(2 * second)
        );
        // What is due already is not waited for.
        assert_eq!(clock.until(ClockTime::of_audio(0)), Duration::ZERO);
        // Before its start a clock stands at zero, so the time this test takes does not matter.
        let later = Clock {
            start: start + Duration::from_secs(3600),
            ..clock
        };
        let left = later.until(ClockTime::of_audio(400 * second));
        assert_eq!(left, Duration::from_secs(100));
    }

    #[test]
    #[ignore = "needs models/stt/nb-whisper-small-q5_0.bin and the speech detector"]
    fn a_replay_ends_with_the_final_text_or_the_reason_why_not() -> Result<()> {
        let engine = roest_whisper::Engine::load(
            &crate::test_model(),
            &roest_whisper::EngineOptions::default(),
        )?;
        let previews = Some(roest::live::PreviewPolicy::default());
        let decoders = Decoders::new(Arc::new(engine), crate::cli::live_options(), previews)?;
        let decoders = Arc::new(decoders);
        let silero = Silero::load(&crate::test_detector())?;
        let recording = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../brokkr.d/speech/npsc-short.wav");
        let mut samples = roest::wav::read(&recording)?;
        let slowdown = Slowdown::parse("1").map_err(anyhow::Error::msg)?;

        let whole = replay(slowdown, false, &decoders, &silero, &samples)?;
        assert!(!whole.text.is_empty() && whole.pieces == 1 && whole.jobs > 0);
        assert!(whole.done > whole.length);
        // There need not be any, if the machine is too slow for a preview.
        assert!(whole.changes.is_sorted_by(|a, b| a.at <= b.at));

        // The driver is given up on the speaking thread, and this one still returns.
        let bad = roest::vad::FRAME_SAMPLES + 7;
        samples[bad] = f32::NAN;
        let Err(error) = replay(slowdown, false, &decoders, &silero, &samples) else {
            panic!("a bad sample was replayed");
        };
        assert!(
            error.to_string().contains(&format!("sample {bad} ")),
            "{error}"
        );
        Ok(())
    }
}
