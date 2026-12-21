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

use anyhow::{Context, Result, ensure};
use roest::live::Decoders;
use roest::vad::Silero;
use roest_whisper::{Engine, EngineOptions};
use serde_json::json;

mod clock;
mod screen;

use self::{clock::replay, screen::Change};
use crate::cli;
use crate::report as reports;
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
    let decoders = Arc::new(Decoders::new(Arc::new(engine), cli::live_options(), true)?);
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
            let replay = replay(args.slowdown, args.show_text, &decoders, &silero, &samples)?;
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
    // while crate::report::micros counts whole ticks of a Duration.
    let micros = |seconds: f64| (seconds * 1e6).round();
    let mut passes = Vec::new();
    let mut text: Option<String> = None;
    for _ in 0..args.passes.get() {
        let replay = replay(args.slowdown, args.show_text, decoders, silero, &samples)?;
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
            "work": crate::report::work(replay.work),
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
        "report_schema": crate::report::SCHEMA,
        "build": crate::report::build(isa),
        "threads": threads,
        "slowdown": args.slowdown,
        "samples": samples.len(),
        "passes": passes,
        "text": reports::verdict(&text),
    });
    println!("{report}");
    Ok(())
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
