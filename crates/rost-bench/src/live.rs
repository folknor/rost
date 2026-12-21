//! Replays recordings through `roest::live::Dictation`, the driver røst and every other consumer
//! runs, as if they were spoken now, on a clock of audio time.
//!
//! The whole recording is one dictation, with no wake word. Frames are delivered on time by this
//! thread while the driver's own worker transcribes, so the driver can interrupt work made stale by
//! a cut or the end, exactly as it does for røst. `--slowdown` makes the audio arrive that many
//! times faster than real time, so that every job takes that many times longer on the clock, to
//! estimate a slower machine. The text measured is the text røst would show and type.
//!
//! With `--json` it replays one recording `--passes` times and prints one JSON object of
//! measurements, with a digest of the final text in place of the text, for `brokkr bench live`.

use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use roest::live::{
    Decoders, Diagnostic, Dictation, JobOutcome, Settings, Snapshot, Source, Update,
};
use roest::vad::{Silero, Threshold};
use roest_whisper::{Engine, EngineOptions};
use serde_json::json;

use crate::digest::digest;
use crate::settings;
use crate::wav;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    model: PathBuf,
    /// The Silero VAD model
    #[arg(long)]
    silero: PathBuf,
    /// 16 kHz mono PCM-16 WAV files
    #[arg(long, required = true)]
    recording: Vec<PathBuf>,
    /// Threads for the engine
    #[arg(long)]
    threads: NonZeroUsize,
    /// How many times faster than real time the audio arrives
    #[arg(long)]
    slowdown: f64,
    /// Print each update's text
    #[arg(long)]
    show_text: bool,
    /// Print measurements as JSON, without any text, for one recording
    #[arg(long)]
    json: bool,
    /// How many times to replay each recording
    #[arg(long)]
    passes: NonZeroU32,
}

const RATE: f64 = roest::vad::SAMPLE_RATE as f64;
const _: () = assert!(roest::vad::SAMPLE_RATE == roest_whisper::SAMPLE_RATE);

/// Room for the diagnostics of a replay. One that finds none fails the replay.
const DIAGNOSTICS: usize = 1 << 16;

/// What one change left on screen, at a time on the clock.
struct Change {
    at: f64,
    /// The end of the audio its text is from, in seconds.
    shown_to: Option<f64>,
    /// Byte count decreased, including punctuation.
    withdrawn: bool,
    /// Old whitespace-delimited words absent from the new text in order.
    erased: usize,
}

/// One replay of a recording.
struct Replay {
    length: f64,
    changes: Vec<Change>,
    /// When the final text was there, on the clock.
    done: f64,
    /// Seconds spent in jobs, on this machine.
    busy: f64,
    slowdown: f64,
    work: roest_whisper::transcript::Work,
    jobs: usize,
    cancelled: usize,
    pieces: usize,
    text: String,
}

impl Replay {
    /// The changes while audio still arrives.
    fn live(&self) -> Vec<&Change> {
        self.changes
            .iter()
            .filter(|u| u.at <= self.length)
            .collect()
    }

    fn gaps(&self) -> Vec<f64> {
        self.live().windows(2).map(|w| w[1].at - w[0].at).collect()
    }

    fn ages(&self) -> Vec<f64> {
        self.live()
            .iter()
            .filter_map(|u| u.shown_to.map(|shown| u.at - shown))
            .collect()
    }

    fn withdrawals(&self) -> usize {
        self.changes.iter().filter(|u| u.withdrawn).count()
    }
}

pub fn run(args: &Args) -> Result<()> {
    ensure!(
        args.slowdown.is_finite() && args.slowdown >= 1.0,
        "invalid slowdown {}",
        args.slowdown
    );
    let engine = Engine::load(
        &args.model,
        &EngineOptions {
            threads: Some(args.threads),
            ..EngineOptions::default()
        },
    )
    .with_context(|| format!("cannot load {}", args.model.display()))?;
    let silero = match Silero::load(&args.silero) {
        Err(error @ roest::vad::Error::Io { .. }) => return Err(error.into()),
        result => result.with_context(|| format!("cannot load {}", args.silero.display()))?,
    };
    let compute = engine.compute().to_string();
    let isa = engine.compute().isa();
    let threads = engine.compute().threads();
    let decoders = Arc::new(Decoders::new(
        Arc::new(engine),
        settings::live_options(),
        true,
    )?);
    if args.json {
        return json_report(args, &decoders, &silero, isa, threads);
    }
    println!(
        "model {}, slowdown {}, compute {compute}",
        args.model.display(),
        args.slowdown,
    );
    for path in &args.recording {
        let samples = wav::read(path)?;
        for _ in 0..args.passes.get() {
            let replay = replay(args, &decoders, &silero, &samples)?;
            report(path, &replay);
            if args.show_text {
                println!("  final: {:?}", replay.text);
            }
        }
    }
    Ok(())
}

fn json_report(
    args: &Args,
    decoders: &Arc<Decoders>,
    silero: &Silero,
    isa: roest_whisper::kernels::Isa,
    threads: usize,
) -> Result<()> {
    let [path] = args.recording.as_slice() else {
        anyhow::bail!("--json takes one recording");
    };
    let samples = wav::read(path)?;
    // The clock can land between microseconds. Round these observations,
    // while crate::micros counts whole ticks of a Duration.
    let micros = |seconds: f64| (seconds * 1e6).round();
    let mut passes = Vec::new();
    let mut text: Option<String> = None;
    for _ in 0..args.passes.get() {
        let replay = replay(args, decoders, silero, &samples)?;
        // The pieces are cut by the detector alone, so the final text does not depend on timing.
        if let Some(text) = &text {
            ensure!(
                *text == replay.text,
                "the replays gave different final texts"
            );
        }
        let (mut gaps, mut ages) = (replay.gaps(), replay.ages());
        passes.push(json!({
            "jobs": replay.jobs,
            "work": crate::work(replay.work),
            "cancelled": replay.cancelled,
            "busy_us": micros(replay.busy),
            "updates": replay.live().len(),
            "first_update_us": replay.live().first().map(|u| micros(u.at)),
            "gap_median_us": median(&mut gaps).map(micros),
            "gap_max_us": max(&gaps).map(micros),
            "age_median_us": median(&mut ages).map(micros),
            "age_max_us": max(&ages).map(micros),
            "final_after_end_us": micros(replay.done - replay.length),
            "pieces": replay.pieces,
            "withdrawals": replay.withdrawals(),
            "words_erased": replay.live().iter().map(|u| u.erased).sum::<usize>(),
            "max_erased": replay.live().iter().map(|u| u.erased).max().unwrap_or(0),
            "revisions": replay.live().iter().filter(|u| u.erased > 0).count(),
        }));
        text.get_or_insert(replay.text);
    }
    let text = text.unwrap_or_default();
    let report = json!({
        "report_schema": crate::REPORT_SCHEMA,
        "build": crate::build(isa),
        "threads": threads,
        "slowdown": args.slowdown,
        "samples": samples.len(),
        "passes": passes,
        "text": if text.is_empty() { "no text".to_owned() } else { digest(text.bytes()) },
    });
    println!("{report}");
    Ok(())
}

/// Deadlines are absolute, so late wakeups do not stretch the recording.
fn replay(
    args: &Args,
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
        slowdown: args.slowdown,
        jobs: 0,
        work: roest_whisper::transcript::Work::default(),
        cancelled: 0,
        pieces: 0,
        text: String::new(),
    };
    let start = Instant::now();
    let clock = || start.elapsed().as_secs_f64() * args.slowdown;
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
            (next as f64 / RATE - clock()).max(0.0) / args.slowdown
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
                observe(&mut replay.changes, &before, &view, clock(), args.show_text);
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

fn observe(changes: &mut Vec<Change>, before: &Snapshot, after: &Snapshot, at: f64, show: bool) {
    if after.committed == before.committed && after.tentative == before.tentative {
        return;
    }
    // A withdrawal to a blank screen still counts as a change, but
    // no audio is visible then. A cut alone has published no words.
    let shown_to = after
        .tentative_range
        .as_ref()
        .filter(|_| !after.tentative.is_empty())
        .map(|range| range.end)
        .or(after.committed_range.as_ref().map(|range| range.end))
        .map(|end| end as f64 / RATE);
    changes.push(Change {
        at,
        shown_to,
        erased: erased(before, after),
        withdrawn: after.committed.len() + after.tentative.len()
            < before.committed.len() + before.tentative.len(),
    });
    if show {
        println!(
            "  {at:6.2} s, audio to {:6.2} s: [{}] {}",
            shown_to.unwrap_or(f64::NAN),
            after.committed,
            after.tentative
        );
    }
}

// Count deletions and substitutions even when the text grew. Match the
// longest common subsequence so that an edit near the start need not cost
// the entire suffix. Include punctuation and case as the reader sees them.
fn erased(before: &Snapshot, after: &Snapshot) -> usize {
    fn words(snapshot: &Snapshot) -> impl Iterator<Item = &str> {
        snapshot
            .committed
            .split_whitespace()
            .chain(snapshot.tentative.split_whitespace())
    }
    let skip = words(before)
        .zip(words(after))
        .take_while(|(a, b)| a == b)
        .count();
    let new: Vec<_> = words(after).skip(skip).collect();
    let mut matched = vec![0; new.len() + 1];
    let mut old = 0;
    for word in words(before).skip(skip) {
        old += 1;
        let mut previous = 0;
        for (i, &other) in new.iter().enumerate() {
            let len = if word == other {
                previous + 1
            } else {
                matched[i].max(matched[i + 1])
            };
            previous = std::mem::replace(&mut matched[i + 1], len);
        }
    }
    old - matched[new.len()]
}

fn report(path: &Path, replay: &Replay) {
    let (mut gaps, mut ages) = (replay.gaps(), replay.ages());
    let live = replay.live();
    let first = live.first().map_or(f64::NAN, |u| u.at);
    println!(
        "{}: {:.1} s, {} jobs ({} cancelled), {} updates while speaking, first at {first:.2} s\n\
         gap median {:.2} max {:.2} s, age of newest shown audio median {:.2} max {:.2} s\n\
         final {:.2} s after the end, busy {:.0}%, {} pieces, {} withdrawals",
        path.display(),
        replay.length,
        replay.jobs,
        replay.cancelled,
        live.len(),
        median(&mut gaps).unwrap_or(f64::NAN),
        max(&gaps).unwrap_or(f64::NAN),
        median(&mut ages).unwrap_or(f64::NAN),
        max(&ages).unwrap_or(f64::NAN),
        replay.done - replay.length,
        100.0 * replay.busy * replay.slowdown / replay.done.max(replay.length),
        replay.pieces,
        replay.withdrawals(),
    );
}

fn median(values: &mut [f64]) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied()
}

fn max(values: &[f64]) -> Option<f64> {
    values.iter().copied().reduce(f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn revisions_count_words_even_when_text_grows_or_changes_status() {
        let screen = |committed: &str, tentative: &str| Snapshot {
            committed: committed.into(),
            tentative: tentative.into(),
            ..Snapshot::default()
        };
        let first = screen("", "Så går jeg jeg hjem");
        assert_eq!(erased(&first, &screen("Så går", "jeg jeg hjem")), 0);
        assert_eq!(erased(&first, &screen("Så", "gikk jeg hjem igjen nå")), 2);
        assert_eq!(erased(&first, &screen("", "")), 5);
    }

    #[test]
    fn observes_preview_and_withdrawal_without_aging_a_blank_screen() {
        let blank = Snapshot::default();
        let preview = Snapshot {
            tentative: "hei".into(),
            tentative_range: Some(0..roest::vad::SAMPLE_RATE),
            ..Snapshot::default()
        };
        let mut changes = Vec::new();
        observe(&mut changes, &blank, &preview, 1.25, false);
        observe(&mut changes, &preview, &preview, 1.5, false);
        observe(&mut changes, &preview, &blank, 1.75, false);
        assert_eq!(changes.len(), 2);
        assert_eq!(changes[0].shown_to, Some(1.0));
        assert_eq!(changes[1].shown_to, None);
        assert!(changes[1].withdrawn);
    }

    #[test]
    fn ages_committed_words_from_their_piece() {
        let piece = 0..30 * roest::vad::SAMPLE_RATE;
        let screen = Snapshot {
            committed: "hei".into(),
            committed_range: Some(piece.clone()),
            ..Snapshot::default()
        };
        let mut changes = Vec::new();
        observe(&mut changes, &Snapshot::default(), &screen, 30.0, false);
        assert_eq!(changes[0].shown_to, Some(piece.end as f64 / RATE));
    }
}
