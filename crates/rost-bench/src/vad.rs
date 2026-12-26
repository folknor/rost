//! What røst computes for every frame while it records: the speech detector, over a whole recording
//! again and again, on one thread.
//!
//! It is timed as callers with a clip use it, so the check of the samples, the framing and the list
//! of probabilities are in the time. Every pass starts on new audio, so every pass computes the same.

use std::num::NonZeroU32;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use roest::vad::{FRAME_SAMPLES, Silero};
use roest::wav;

use crate::digest::Digest;
use crate::report::{self, micros};

#[derive(clap::Args)]
pub struct Args {
    /// The Silero VAD model
    #[arg(long)]
    silero: PathBuf,
    /// A 16 kHz mono PCM-16 WAV file
    #[arg(long)]
    recording: PathBuf,
    #[arg(long)]
    passes: NonZeroU32,
}

pub fn run(args: &Args) -> Result<()> {
    let samples = wav::read(&args.recording)?;
    let start = Instant::now();
    let silero = Silero::load(&args.silero)?;
    let load = start.elapsed();

    let mut first: Option<Vec<u32>> = None;
    let (mut total, mut best) = (Duration::ZERO, Duration::MAX);
    for _ in 0..args.passes.get() {
        let start = Instant::now();
        let probabilities = silero.probabilities(&samples)?;
        let time = start.elapsed();
        total += time;
        best = best.min(time);
        let bits: Vec<u32> = probabilities.iter().map(|p| p.to_bits()).collect();
        let first = first.get_or_insert_with(|| bits.clone());
        ensure!(*first == bits, "two passes differ");
    }
    let bits = first.unwrap_or_default();
    ensure!(!bits.is_empty(), "the recording is empty");
    ensure!(
        bits.len() == samples.len().div_ceil(FRAME_SAMPLES),
        "a frame has no probability"
    );
    let report = report::Vad {
        report_schema: report::VAD_SCHEMA,
        samples: samples.len(),
        frames: bits.len(),
        count: args.passes.get(),
        load_us: micros(load),
        vad_us: micros(total),
        best_pass_us: micros(best),
        output: Digest::of(bits.iter().flat_map(|bits| bits.to_le_bytes())),
    };
    report::print("speech-detector", &report)
}
