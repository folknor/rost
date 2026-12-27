//! One real-time dictation per pass. Keep diagnostics off both the speaking
//! thread and the update reader until the worker has stopped.

mod measure;
mod plan;

use std::num::{NonZeroU8, NonZeroU16, NonZeroUsize};
use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use roest::audio::SAMPLE_RATE;
use roest::live::{Decoders, Dictation, PreviewPolicy, PushError, Settings, Source};
use roest::vad::{FRAME_SAMPLES, Silero, Threshold};
use roest_whisper::{Engine, EngineOptions};

use crate::cli::{self, Switch};
use crate::report::{self, Driver, DriverPass, micros};
use plan::Plan;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    silero: PathBuf,
    #[arg(long)]
    threads: NonZeroU16,
    /// The clips in order, including those after the pause
    #[arg(long, required = true)]
    recording: Vec<PathBuf>,
    /// Repeat the sequence before the quiet this many times
    #[arg(long)]
    repeats: NonZeroU8,
    /// Insert zeros, up to the silence endpoint for an ending
    #[arg(long)]
    quiet_frames: u16,
    /// How many clips at the end follow the inserted pause
    #[arg(long)]
    resume_clips: u8,
    /// Predict finals at possible ends
    #[arg(long)]
    ends: Switch,
    #[arg(long)]
    passes: NonZeroU8,
}

pub fn run(args: &Args) -> Result<()> {
    let silero = Silero::load(&args.silero)?;
    let plan = Plan::load(args, &silero)?;
    let engine = Engine::load(
        &args.model,
        &EngineOptions {
            threads: Some(NonZeroUsize::from(args.threads)),
            ..EngineOptions::default()
        },
    )?;
    let decoders = Arc::new(Decoders::new(
        Arc::new(engine),
        cli::live_options(),
        Some(PreviewPolicy::default()),
    )?);
    let ends = args.ends == Switch::On;
    let mut passes = Vec::new();
    for _ in 0..args.passes.get() {
        passes.push(replay(&plan, &decoders, &silero, ends)?);
    }
    report::print(
        "driver",
        &Driver {
            report_schema: report::DRIVER_SCHEMA,
            build: report::build(decoders.engine()),
            threads_requested: usize::from(args.threads.get()),
            threads_used: decoders.engine().threads(),
            samples: plan.samples.len(),
            ends,
            repeats: usize::from(args.repeats.get()),
            quiet_frames: usize::from(args.quiet_frames),
            resume_clips: usize::from(args.resume_clips),
            passes,
        },
    )
}

fn audio(samples: usize) -> Duration {
    Duration::from_secs_f64(samples as f64 / SAMPLE_RATE as f64)
}

fn speak(mut driver: Dictation, samples: &[f32]) -> Result<(Instant, DriverPass)> {
    let mut pass = DriverPass::default();
    let mut accepted = 0;
    let start = Instant::now();
    for frame in samples.chunks(FRAME_SAMPLES) {
        let due = audio(accepted + frame.len());
        std::thread::sleep(due.saturating_sub(start.elapsed()));
        match driver.push(frame) {
            Ok(()) => accepted += frame.len(),
            Err(PushError::Overflow) => {
                pass.refused_sample = Some(accepted);
                break;
            }
            Err(error) => return Err(error.into()),
        }
    }
    driver.end_of_input();
    pass.mailbox_peak = driver.mailbox_peak();
    ensure!(driver.join() == 0, "lost driver diagnostics");
    pass.drain_us = micros(start.elapsed().saturating_sub(audio(accepted)));
    Ok((start, pass))
}

fn replay(
    plan: &Plan,
    decoders: &Arc<Decoders>,
    silero: &Silero,
    ends: bool,
) -> Result<DriverPass> {
    let (diagnostics, jobs) = mpsc::sync_channel(1 << 16);

    let mut settings = Settings::default();
    settings.diagnostics = Some(diagnostics);
    let (observations, lost) = settings.bench.observe(1 << 16);
    settings.bench.disable_ends = !ends;
    let (driver, updates) = Dictation::start(
        Source::Whole {
            vad: silero.stream(),
            threshold: Threshold::default(),
        },
        Arc::clone(decoders),
        settings,
    )?;
    let (spoken, sent) = std::thread::scope(|scope| {
        let speaker = std::thread::Builder::new()
            .spawn_scoped(scope, move || speak(driver, &plan.samples))?;
        let sent: Vec<_> = std::iter::from_fn(|| updates.recv_sent(None).ok()).collect();
        anyhow::Ok((speaker.join(), sent))
    })?;
    let (start, mut pass) = spoken.unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
    ensure!(
        !lost.load(std::sync::atomic::Ordering::Relaxed),
        "lost owner observations"
    );
    measure::finish(
        &mut pass,
        plan,
        start,
        sent,
        observations.try_iter(),
        jobs.try_iter(),
    )?;
    Ok(pass)
}
