use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use roest::live::{
    Decoders, Diagnostic, Dictation, JobOutcome, Settings, Snapshot, Source, Update,
};
use roest::vad::{Silero, Threshold};

use super::screen::observe;
use super::{RATE, Replay};

/// Room for the diagnostics of a replay. One that finds none fails the replay.
const DIAGNOSTICS: usize = 1 << 16;

/// Deadlines are absolute, so late wakeups do not stretch the recording.
pub(super) fn replay(
    slowdown: f64,
    show_text: bool,
    decoders: &Arc<Decoders>,
    silero: &Silero,
    samples: &[f32],
) -> Result<Replay> {
    let (diagnostics, jobs) = mpsc::sync_channel(DIAGNOSTICS);
    let (mut dictation, updates) = Dictation::start(
        Source::Whole {
            vad: silero.stream(),
            threshold: Threshold::default(),
        },
        Arc::clone(decoders),
        Settings {
            diagnostics: Some(diagnostics),
            ..Settings::default()
        },
    );
    let mut replay = Replay {
        length: samples.len() as f64 / RATE,
        changes: Vec::new(),
        done: 0.0,
        busy: 0.0,
        slowdown,
        jobs: 0,
        work: roest_whisper::transcript::Work::default(),
        cancelled: 0,
        pieces: 0,
        text: String::new(),
    };
    let start = Instant::now();
    let clock = || start.elapsed().as_secs_f64() * slowdown;
    let mut pushed = 0;
    let mut before = Snapshot::default();
    let mut finished = false;
    while !finished {
        while pushed < samples.len() {
            let next = (pushed + roest::vad::FRAME_SAMPLES).min(samples.len());
            if next as f64 / RATE > clock() {
                break;
            }
            dictation.feed(&samples[pushed..next]);
            pushed = next;
            if pushed == samples.len() {
                dictation.end_of_input();
            }
        }
        let wait = if pushed < samples.len() {
            let next = (pushed + roest::vad::FRAME_SAMPLES).min(samples.len());
            (next as f64 / RATE - clock()).max(0.0) / slowdown
        } else {
            f64::from(u32::MAX)
        };
        let update = match updates.recv_timeout(Duration::from_secs_f64(wait)) {
            Ok(update) => update,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => anyhow::bail!("the driver stopped early"),
        };
        match update {
            Update::Text { view, .. } => {
                observe(&mut replay.changes, &before, &view, clock(), show_text);
                before = view;
            }
            Update::Done { text, .. } => {
                replay.done = clock();
                replay.pieces = text.pieces.len();
                ensure!(
                    !text
                        .pieces
                        .iter()
                        .any(|p| matches!(p, roest::transcribe::PieceText::Failed)),
                    "a piece failed to transcribe"
                );
                replay.text = text.render("");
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
    for Diagnostic::Job {
        range,
        preview,
        took,
        outcome,
    } in jobs.try_iter()
    {
        replay.jobs += 1;
        replay.busy += took.as_secs_f64();
        match outcome {
            JobOutcome::Done(work) => replay.work += work,
            JobOutcome::Cancelled => replay.cancelled += 1,
            JobOutcome::Failed => anyhow::bail!("a job failed: {range:?}, preview {preview}"),
        }
    }
    Ok(replay)
}
