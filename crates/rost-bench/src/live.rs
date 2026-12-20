//! Replays recordings through `rost_live` as if they were spoken now, on a clock of audio time.
//!
//! Each job is timed for real on this machine and takes `--slowdown` times as long on the clock,
//! so that a faster machine can estimate a slower one. One job runs at a time, and before each all
//! audio that has arrived by then is pushed, as a caller with one worker thread would.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use rost_live::Live;
use rost_vad::{Silero, Threshold};
use rost_whisper::{Cancel, Engine, EngineOptions};

use crate::score::options;
use crate::wav;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    model: PathBuf,
    /// The Silero VAD model
    #[arg(long, default_value = "models/vad/silero_vad.onnx")]
    silero: PathBuf,
    /// 16 kHz mono PCM-16 WAV files
    #[arg(long, required = true)]
    recording: Vec<PathBuf>,
    /// Threads for the engine. By default one per physical core
    #[arg(long)]
    threads: Option<NonZeroUsize>,
    /// How many times longer each job takes on the clock than here
    #[arg(long, default_value_t = 1.0)]
    slowdown: f64,
    /// Print each update's text
    #[arg(long)]
    show_text: bool,
}

const RATE: f64 = 16_000.0;

/// What one job left on screen, at a time on the clock.
struct Update {
    at: f64,
    /// The end of the audio its text is from, in seconds.
    shown_to: f64,
    /// Words that were on screen before and are gone now, with none for them yet.
    withdrawn: bool,
}

pub fn run(args: &Args) -> Result<()> {
    let engine = Engine::load(
        &args.model,
        &EngineOptions {
            threads: args.threads,
            ..EngineOptions::default()
        },
    )
    .with_context(|| format!("cannot load {}", args.model.display()))?;
    let silero = Silero::load(&args.silero)
        .with_context(|| format!("cannot load {}", args.silero.display()))?;
    let options = options(String::new());
    println!(
        "model {}, slowdown {}, threads {}",
        args.model.display(),
        args.slowdown,
        engine.compute().threads()
    );
    for path in &args.recording {
        let samples = wav::read(path)?;
        let length = samples.len() as f64 / RATE;
        let mut live = Live::new(Some(silero.stream()), Threshold::default());
        let mut clock = 0.0f64;
        let mut pushed = 0;
        let mut updates: Vec<Update> = Vec::new();
        let mut shown = 0.0f64;
        let mut busy = 0.0f64;
        let mut jobs = 0;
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
            let Some(job) = live.job() else {
                if live.snapshot().done {
                    break;
                }
                // Wait for the next frame of audio.
                clock = clock.max(pushed as f64 / RATE) + 0.032;
                continue;
            };
            let started = Instant::now();
            let transcript = job.run(&engine, &options, Cancel::never())?;
            let took = started.elapsed().as_secs_f64() * args.slowdown;
            busy += took;
            jobs += 1;
            clock += took;
            let before = live.snapshot();
            live.apply(&job.range, &transcript);
            let after = live.snapshot();
            let had = before.committed.len() + before.tentative.len();
            let has = after.committed.len() + after.tentative.len();
            if let Some(range) = &after.tentative_range {
                shown = range.end as f64 / RATE;
            } else if after.committed != before.committed {
                shown = live.pieces().map(|p| p.end).max().unwrap_or(0) as f64 / RATE;
            }
            updates.push(Update {
                at: clock,
                shown_to: shown,
                withdrawn: has < had,
            });
            if args.show_text {
                println!(
                    "  {clock:6.2} s, audio to {shown:6.2} s: [{}] {}",
                    after.committed, after.tentative
                );
            }
        }
        let text = live.text().unwrap_or_default();
        let started = Instant::now();
        let whole = engine
            .transcribe(&samples, &options, Cancel::never())?
            .text();
        let whole_took = started.elapsed().as_secs_f64() * args.slowdown;
        report(
            path,
            length,
            &updates,
            clock,
            busy,
            jobs,
            live.pieces().count(),
            text == whole,
            whole_took,
        );
        if text != whole {
            println!("  live:  {text:?}\n  whole: {whole:?}");
        }
    }
    Ok(())
}

#[expect(clippy::too_many_arguments, reason = "one line of numbers")]
fn report(
    path: &std::path::Path,
    length: f64,
    updates: &[Update],
    done: f64,
    busy: f64,
    jobs: usize,
    pieces: usize,
    same: bool,
    whole: f64,
) {
    // While audio still arrives.
    let live: Vec<&Update> = updates.iter().filter(|u| u.at <= length).collect();
    let mut gaps: Vec<f64> = live.windows(2).map(|w| w[1].at - w[0].at).collect();
    let mut ages: Vec<f64> = live.iter().map(|u| u.at - u.shown_to).collect();
    let first = live.first().map_or(f64::NAN, |u| u.at);
    let withdrawn = updates.iter().filter(|u| u.withdrawn).count();
    println!(
        "{}: {length:.1} s, {jobs} jobs, {} updates while speaking, first at {first:.2} s, \
         gap median {:.2} max {:.2} s, age of newest shown audio median {:.2} max {:.2} s, \
         final {:.2} s after the end, busy {:.0}%, {pieces} pieces, {withdrawn} withdrawals, \
         final {} the whole transcription ({whole:.2} s)",
        path.display(),
        live.len(),
        median(&mut gaps),
        max(&gaps),
        median(&mut ages),
        max(&ages),
        done - length,
        100.0 * busy / done.max(length),
        if same { "equals" } else { "differs from" },
    );
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
}

fn max(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NAN, f64::max)
}
