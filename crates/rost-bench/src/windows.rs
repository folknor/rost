//! Shows how parts of a recording become text, window by window, for finding out where a text went
//! wrong. Each part is transcribed whole in one call of the engine, with its windows and segments, and
//! whole through `Cleaner`, as a program types it, both with each `--tail`. With `--pieces` it also goes
//! through the driver `roest::live::Dictation`, which cleans its pieces too. Compare cleaned texts for
//! what a program gets. It requires --show-text since every comparison displays transcripts.
//!
//! The times are of one run each, always in that order, with all the audio there from the start. They
//! do not say how long someone who speaks waits.

use std::num::{NonZeroU16, NonZeroUsize};
use std::ops::{ControlFlow, Range};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use roest::live::{Decoders, Dictation, Settings, Source, Update};
use roest::transcribe::{Cleaner, Note, PieceText};
use roest::vad::{FRAME_SAMPLES, Score, Silero, Threshold, Verdict};
use roest::wav;
use roest_whisper::{Cancel, Engine, EngineOptions, SAMPLE_RATE, bench};

use crate::cli::{self, Tail};
use crate::out::say;
use crate::report;

/// Audio kept on either side of the speech in a part, in detector frames: 256 ms.
const ROLL: usize = 8;

#[derive(clap::Args)]
pub struct Args {
    /// Allow this diagnostic to print transcripts
    #[arg(long)]
    show_text: bool,
    #[arg(long)]
    model: PathBuf,
    /// The Silero VAD model
    #[arg(long)]
    silero: PathBuf,
    /// A 16 kHz mono PCM-16 WAV file
    #[arg(long)]
    recording: PathBuf,
    #[arg(long)]
    threads: NonZeroU16,
    /// Where each part starts, in seconds
    #[arg(long, required = true)]
    start: Vec<f64>,
    /// How long each part is, in seconds. Silence at either end is left out
    #[arg(long)]
    length: f64,
    /// When the whole call ends a full window early, so as not to leave a short remainder
    #[arg(long, required = true)]
    tail: Vec<Tail>,
    /// Also transcribe in pieces once with tail off, through the driver
    #[arg(long)]
    pieces: bool,
}

pub fn run(args: &Args) -> Result<()> {
    ensure!(args.show_text, "windows requires --show-text");
    let mut engine = Engine::load(
        &args.model,
        &EngineOptions {
            threads: Some(NonZeroUsize::from(args.threads)),
            ..EngineOptions::default()
        },
    )?;
    let silero = Silero::load(&args.silero)?;
    let samples = wav::read(&args.recording)?;
    let cleaner = Cleaner::new(&engine, cli::live_options())?;
    say!(
        "model {}, default dictation options, {}",
        args.model.display(),
        report::compute(&engine)
    )?;
    let mut parts = Vec::new();
    let length = cli::sample_count(args.length)?;
    for &start in &args.start {
        let from = cli::sample_count(start)?;
        ensure!(from < samples.len(), "{start} s is past the recording");
        let to = from + length.min(samples.len() - from);
        let Speech { kept, heard } = speech(&silero, &samples[from..to])?;
        let seconds = |samples: usize| samples as f64 / SAMPLE_RATE as f64;
        say!(
            "{start} s: kept {:.3}-{:.3} s, {} samples, {:.3} s of them before the first \
             speech and {:.3} s after the last",
            seconds(from + kept.start),
            seconds(from + kept.end),
            kept.len(),
            seconds(heard.start - kept.start),
            seconds(kept.end - heard.end),
        )?;
        parts.push((start, &samples[from..to][kept]));
    }
    bench::observe_windows(
        &mut engine,
        Some(|start, span, advance| {
            say!(
                "  window at {:.2} s, {:.2} s of sound, moved on {:.2} s",
                start.duration().as_secs_f64(),
                span.duration().as_secs_f64(),
                advance.duration().as_secs_f64()
            )
            // The next line that is not in an observer returns the same error.
            .ok();
        }),
    );
    for tail in &args.tail {
        tail.set(&mut engine);
        let name = tail.to_possible_value().context("a name")?;
        for (start, part) in &parts {
            say!("\n=== {start} s, tail {}", name.get_name())?;
            whole(&engine, &cleaner, part)?;
            cleaned(&engine, &cleaner, part)?;
        }
    }
    if args.pieces {
        bench::observe_windows(&mut engine, None);
        Tail::Off.set(&mut engine);
        let decoders = Arc::new(Decoders::new(Arc::new(engine), cli::live_options(), None)?);
        for (start, part) in &parts {
            say!("\n=== {start} s, pieces (tail off, independent of --tail)")?;
            pieces(&decoders, &silero, part)?;
        }
    }
    Ok(())
}

/// Samples of a part, counted from its start.
struct Speech {
    /// From just before the first speech to just after the last.
    kept: Range<usize>,
    /// From the first frame of speech to the end of the last.
    heard: Range<usize>,
}

fn speech(silero: &Silero, samples: &[f32]) -> Result<Speech> {
    let mut vad = silero.stream();
    let threshold = Threshold::default();
    let mut heard = None;
    for (i, frame) in samples.as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
        if threshold.verdict(Score::Heard(vad.push(frame)?)) == Verdict::Speech {
            let (first, _) = heard.unwrap_or((i, i));
            heard = Some((first, i));
        }
    }
    let (first, last) = heard.context("no speech in this part")?;
    let end = (last + 1 + ROLL) * FRAME_SAMPLES;
    Ok(Speech {
        kept: first.saturating_sub(ROLL) * FRAME_SAMPLES..end.min(samples.len()),
        heard: first * FRAME_SAMPLES..(last + 1) * FRAME_SAMPLES,
    })
}

fn whole(engine: &Engine, cleaner: &Cleaner, samples: &[f32]) -> Result<()> {
    let started = Instant::now();
    let report = engine.transcribe(samples, cleaner.options(), Cancel::never())?;
    say!(
        "whole, not cleaned: {:.2} s. Windows, then segments:",
        started.elapsed().as_secs_f64()
    )?;
    for window in &report.windows {
        say!("  {window:?}")?;
    }
    for segment in &report.transcript.segments {
        say!(
            "  {:6.2}-{:6.2} logprob {:.2} no speech {:.2} {:?}",
            segment.start.as_secs_f64(),
            segment.end.as_secs_f64(),
            segment.avg_logprob,
            segment.no_speech_prob,
            segment.text
        )?;
    }
    Ok(())
}

fn cleaned(engine: &Engine, cleaner: &Cleaner, samples: &[f32]) -> Result<()> {
    let started = Instant::now();
    let mut retried = false;
    let cleaned = cleaner.transcribe(engine, samples, Cancel::never(), &mut |note| {
        retried |= matches!(note, Note::TooLong);
        cli::report_retry(note);
    })?;
    say!(
        "whole, cleaned: {:.2} s, second try at the full context {retried}\n  {:?}",
        started.elapsed().as_secs_f64(),
        cleaned.text
    )?;
    Ok(())
}

fn pieces(decoders: &Arc<Decoders>, silero: &Silero, samples: &[f32]) -> Result<()> {
    let started = Instant::now();
    let source = Source::Whole {
        vad: silero.stream(),
        threshold: Threshold::default(),
    };
    let settings = Settings {
        notes: cli::report_job_retry,
        ..Settings::default()
    };
    let mut done = false;
    let mut result = Ok(());
    Dictation::run(source, Arc::clone(decoders), settings, samples, |update| {
        done |= matches!(update, Update::Done { .. });
        match show(&update, started) {
            Ok(()) => ControlFlow::Continue(()),
            Err(error) => {
                result = Err(error);
                ControlFlow::Break(())
            }
        }
    })?;
    result?;
    ensure!(done, "the driver gave no final text");
    Ok(())
}

fn show(update: &Update, started: Instant) -> Result<()> {
    let seconds = |samples: usize| samples as f64 / SAMPLE_RATE as f64;
    match update {
        Update::Cut { range, forced, .. } => say!(
            "  cut {:.2}-{:.2}, forced {forced}",
            seconds(range.start),
            seconds(range.end)
        ),
        Update::Done { text, .. } => {
            say!("pieces, cleaned: {:.2} s", started.elapsed().as_secs_f64())?;
            if let Some((i, error)) = text.failures().next() {
                bail!("piece {i} failed to transcribe: {error}");
            }
            for piece in &text.pieces {
                if let PieceText::Text(text) = piece {
                    say!("  {text:?}")?;
                }
            }
            say!("  joined: {:?}", text.render(""))
        }
        Update::Abandoned { reason, .. } => bail!("the dictation was abandoned: {reason}"),
        Update::Started { .. } | Update::Text { .. } | Update::Ended { .. } => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    /// Everything after the refusal prints transcripts, so nothing may come before it.
    #[test]
    fn nothing_is_read_or_printed_without_the_flag() {
        let run = |extra: &[&str]| {
            let required = [
                "windows",
                "--model",
                "missing.bin",
                "--silero",
                "missing.onnx",
                "--recording",
                "missing.wav",
                "--threads",
                "1",
                "--start",
                "0",
                "--length",
                "1",
                "--tail",
                "off",
            ];
            let cli = Cli::try_parse_from(required.iter().chain(extra)).expect("arguments");
            super::run(&cli.args).expect_err("no model").to_string()
        };
        assert_eq!(run(&[]), "windows requires --show-text");
        // With the flag it gets as far as the model.
        assert_ne!(run(&["--show-text"]), "windows requires --show-text");
    }
}
