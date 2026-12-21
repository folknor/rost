//! Replays recordings through `roest::live` as if they were spoken now, on a clock of audio time.
//!
//! Each job is timed for real on this machine and takes `--slowdown` times as long on the clock,
//! so that a faster machine can estimate a slower one. One job runs at a time, and before each all
//! audio that has arrived by then is pushed, as a caller with one worker thread would. The clock
//! does not wait by default. With `--clocked`, a separate thread delivers frames on time,
//! even during a job, so Live can interrupt work made stale by a cut or the end.
//!
//! With `--json` it replays one recording `--passes` times and prints one JSON object of
//! measurements, with a digest of the final text in place of the text, for `brokkr bench live`.

use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use roest::live::{Job, Live, Snapshot};
use roest::vad::{Silero, Threshold};
use roest_whisper::{
    Cancel, Engine, EngineOptions, PreparedOptions, PreparedPreview, TranscriptionReport,
};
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
    /// How many times longer each job takes on the clock than here
    #[arg(long)]
    slowdown: f64,
    /// Deliver audio on its own clock while a worker transcribes
    #[arg(long)]
    clocked: bool,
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

/// What one job left on screen, at a time on the clock.
struct Update {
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
    updates: Vec<Update>,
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

fn worker_panic(panic: &(dyn std::any::Any + Send)) -> anyhow::Error {
    let message = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown panic payload");
    anyhow::anyhow!("live benchmark worker panicked: {message}")
}

impl Replay {
    /// The updates while audio still arrives that changed what is on screen.
    fn live(&self) -> Vec<&Update> {
        self.updates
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
        self.updates.iter().filter(|u| u.withdrawn).count()
    }
}

struct DecodeOptions {
    final_decode: PreparedOptions,
    preview: PreparedPreview,
}

impl DecodeOptions {
    fn run(&self, job: &Job, engine: &Engine) -> roest_whisper::Result<TranscriptionReport> {
        job.run(
            (engine, &self.final_decode),
            (engine, &self.preview),
            Cancel::never(),
        )
    }
}

fn report_decode(args: &Args, job: &Job, report: &TranscriptionReport) {
    if args.show_text && !args.json {
        eprintln!(
            "decode {:?}, preview {}, mel cache bypassed {}, windows {:?}",
            job.range(),
            job.is_preview(),
            report.mel_cache_bypassed,
            report.windows
        );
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
    let raw = settings::live_options();
    let options = DecodeOptions {
        preview: Job::prepare_preview(&engine, &raw)?,
        final_decode: engine.prepare_options(raw)?,
    };
    if args.json {
        return json_report(args, &engine, &silero, &options);
    }
    println!(
        "model {}, slowdown {}, compute {}",
        args.model.display(),
        args.slowdown,
        engine.compute()
    );
    for path in &args.recording {
        let samples = wav::read(path)?;
        for _ in 0..args.passes.get() {
            let replay = replay(args, &engine, &silero, &options, &samples)?;
            let started = Instant::now();
            let whole = engine
                .transcribe(&samples, &options.final_decode, Cancel::never())?
                .transcript
                .text();
            let whole_took = started.elapsed().as_secs_f64() * args.slowdown;
            report(path, &replay, replay.text == whole, whole_took);
            if replay.text != whole {
                println!("  live:  {:?}\n  whole: {whole:?}", replay.text);
            }
        }
    }
    Ok(())
}

fn json_report(
    args: &Args,
    engine: &Engine,
    silero: &Silero,
    options: &DecodeOptions,
) -> Result<()> {
    let [path] = args.recording.as_slice() else {
        anyhow::bail!("--json takes one recording");
    };
    let samples = wav::read(path)?;
    // The simulated clock can land between microseconds. Round these
    // observations, while crate::micros counts whole ticks of a Duration.
    let micros = |seconds: f64| (seconds * 1e6).round();
    let mut passes = Vec::new();
    let mut text: Option<String> = None;
    for _ in 0..args.passes.get() {
        let replay = replay(args, engine, silero, options, &samples)?;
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
        "build": crate::build(engine.compute().isa()),
        "threads": engine.compute().threads(),
        "slowdown": args.slowdown,
        "samples": samples.len(),
        "passes": passes,
        "text": if text.is_empty() { "no text".to_owned() } else { digest(text.bytes()) },
    });
    println!("{report}");
    Ok(())
}

fn observed_live(args: &Args, silero: &Silero) -> Live {
    let live = Live::new(Some(silero.stream()), Threshold::default());
    if args.show_text && !args.json {
        live.with_observer(|event| eprintln!("{event:?}"))
    } else {
        live
    }
}

fn replay(
    args: &Args,
    engine: &Engine,
    silero: &Silero,
    options: &DecodeOptions,
    samples: &[f32],
) -> Result<Replay> {
    if args.clocked {
        return clocked(args, engine, silero, options, samples);
    }
    let length = samples.len() as f64 / RATE;
    let mut live = observed_live(args, silero);
    let mut clock = 0.0f64;
    let mut pushed = 0;
    let mut updates: Vec<Update> = Vec::new();
    let mut before = live.snapshot();
    let mut busy = 0.0f64;
    let mut jobs = 0;
    let mut work = roest_whisper::transcript::Work::default();
    loop {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the clock is positive and far below the limit"
        )]
        let arrived = ((clock * RATE) as usize).min(samples.len());
        live.push(&samples[pushed..arrived]);
        pushed = arrived;
        if pushed == samples.len() {
            live.end();
        }
        let after = live.snapshot();
        observe(&mut updates, &before, &after, clock, args.show_text);
        before = after;
        let Some(job) = live.job() else {
            if before.done {
                break;
            }
            // Wait for the next frame of audio.
            clock = clock.max(pushed as f64 / RATE) + roest::vad::FRAME_SAMPLES as f64 / RATE;
            continue;
        };
        let started = Instant::now();
        let report = options.run(&job, engine)?;
        let took = started.elapsed().as_secs_f64();
        report_decode(args, &job, &report);
        let transcript = report.transcript;
        work += transcript.work;
        busy += took;
        jobs += 1;
        clock += took * args.slowdown;
        live.apply(&job, &transcript);
        let after = live.snapshot();
        observe(&mut updates, &before, &after, clock, args.show_text);
        before = after;
    }
    Ok(Replay {
        length,
        updates,
        done: clock,
        busy,
        slowdown: args.slowdown,
        jobs,
        work,
        cancelled: 0,
        pieces: live.pieces().count(),
        text: live.text().unwrap_or_default(),
    })
}

struct Completion {
    job: Job,
    result: roest_whisper::Result<TranscriptionReport>,
    took: Duration,
}

// The audio thread owns Live. Deadlines are absolute, so late wakeups do not
// stretch the recording. At most one job is in flight, even across a cut.
fn clocked(
    args: &Args,
    engine: &Engine,
    silero: &Silero,
    options: &DecodeOptions,
    samples: &[f32],
) -> Result<Replay> {
    let mut live = observed_live(args, silero);
    let mut replay = Replay {
        length: samples.len() as f64 / RATE,
        updates: Vec::new(),
        done: 0.0,
        busy: 0.0,
        slowdown: args.slowdown,
        jobs: 0,
        work: Default::default(),
        cancelled: 0,
        pieces: 0,
        text: String::new(),
    };
    std::thread::scope(|scope| -> Result<()> {
        let (send, work) = mpsc::channel::<Job>();
        let (reply, receive) = mpsc::channel();
        let worker = scope.spawn(move || {
            for job in work {
                let start = Instant::now();
                let result = options.run(&job, engine);
                if reply
                    .send(Completion {
                        job,
                        result,
                        took: start.elapsed(),
                    })
                    .is_err()
                {
                    break;
                }
            }
        });
        let result = (|| -> Result<()> {
            let start = Instant::now();
            let clock = || start.elapsed().as_secs_f64() * args.slowdown;
            let mut pushed = 0;
            let mut running = false;
            let mut before = live.snapshot();
            let mut completed: Option<Completion> = None;
            loop {
                while pushed < samples.len() {
                    let next = (pushed + roest::vad::FRAME_SAMPLES).min(samples.len());
                    if next as f64 / RATE > clock() {
                        break;
                    }
                    live.push(&samples[pushed..next]);
                    pushed = next;
                }
                if pushed == samples.len() {
                    live.end();
                }
                if let Some(reply) = completed.take() {
                    replay.complete(args, &mut live, reply)?;
                    running = false;
                }
                let after = live.snapshot();
                observe(
                    &mut replay.updates,
                    &before,
                    &after,
                    clock(),
                    args.show_text,
                );
                before = after;
                if before.done {
                    replay.done = clock();
                    // A candidate may already have supplied the final while
                    // a preview is stopping. Count its work, not its latency.
                    if running {
                        replay.complete(args, &mut live, receive.recv()?)?;
                    }
                    break;
                }
                if !running && let Some(job) = live.job() {
                    send.send(job)?;
                    replay.jobs += 1;
                    running = true;
                }
                if pushed == samples.len() {
                    ensure!(running, "missing final job");
                    completed = Some(receive.recv()?);
                } else {
                    let next = (pushed + roest::vad::FRAME_SAMPLES).min(samples.len());
                    let wait = (next as f64 / RATE - clock()).max(0.0) / args.slowdown;
                    match receive.recv_timeout(Duration::from_secs_f64(wait)) {
                        Ok(reply) => completed = Some(reply),
                        Err(mpsc::RecvTimeoutError::Timeout) => (),
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            Ok(())
        })();
        drop(send);
        worker
            .join()
            .map_err(|panic| worker_panic(panic.as_ref()))?;
        result
    })?;
    replay.pieces = live.pieces().count();
    replay.text = live.text().context("unfinished replay")?;
    Ok(replay)
}

impl Replay {
    fn complete(&mut self, args: &Args, live: &mut Live, completion: Completion) -> Result<()> {
        let Completion { job, result, took } = completion;
        self.busy += took.as_secs_f64();
        match result {
            Ok(report) => {
                report_decode(args, &job, &report);
                self.work += report.transcript.work;
                live.apply(&job, &report.transcript);
            }
            Err(roest_whisper::Error::Cancelled) if job.cancelled() => {
                self.cancelled += 1;
                live.abandon(&job);
            }
            Err(error) => return Err(error.into()),
        }
        Ok(())
    }
}

fn observe(updates: &mut Vec<Update>, before: &Snapshot, after: &Snapshot, at: f64, show: bool) {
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
    updates.push(Update {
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

fn report(path: &Path, replay: &Replay, same: bool, whole: f64) {
    let (mut gaps, mut ages) = (replay.gaps(), replay.ages());
    let live = replay.live();
    let first = live.first().map_or(f64::NAN, |u| u.at);
    println!(
        "{}: {:.1} s, {} jobs ({} cancelled), {} updates while speaking, first at {first:.2} s\n\
         gap median {:.2} max {:.2} s, age of newest shown audio median {:.2} max {:.2} s\n\
         final {:.2} s after the end, busy {:.0}%, {} pieces, {} withdrawals, \
         final {} the whole transcription ({whole:.2} s)",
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
        if same { "equals" } else { "differs from" },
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
        let mut updates = Vec::new();
        observe(&mut updates, &blank, &preview, 1.25, false);
        observe(&mut updates, &preview, &preview, 1.5, false);
        observe(&mut updates, &preview, &blank, 1.75, false);
        assert_eq!(updates.len(), 2);
        assert_eq!(updates[0].shown_to, Some(1.0));
        assert_eq!(updates[1].shown_to, None);
        assert!(updates[1].withdrawn);
    }

    #[test]
    fn ages_committed_words_from_their_piece_with_a_newer_pending_or_empty_cut() {
        let mut live = Live::new(None, Threshold::default());
        let piece_samples = roest::live::PIECE_FRAMES * roest::vad::FRAME_SAMPLES;
        live.push(&vec![0.25; piece_samples + roest::vad::FRAME_SAMPLES]);
        live.end();
        let first = live.job().expect("first final");
        let last = live.job().expect("last final");
        let committed_range = first.range();
        assert!(last.range().end > committed_range.end);
        let transcript = roest_whisper::Transcript {
            segments: vec![roest_whisper::Segment {
                start: Duration::ZERO,
                end: Duration::ZERO,
                text: "hei".into(),
                no_speech_prob: 0.0,
                avg_logprob: 0.0,
            }],
            ..Default::default()
        };
        live.apply(&first, &transcript);
        let pending = live.snapshot();
        assert!(!pending.done);
        live.apply(&last, &roest_whisper::Transcript::default());
        let finished = live.snapshot();
        assert!(finished.done);

        for screen in [pending, finished] {
            assert_eq!(screen.committed, "hei");
            assert_eq!(screen.committed_range, Some(committed_range.clone()));
            let mut updates = Vec::new();
            observe(&mut updates, &Snapshot::default(), &screen, 30.0, false);
            assert_eq!(updates[0].shown_to, Some(committed_range.end as f64 / RATE));
        }
    }
}
