//! What røst computes for every second it waits: the wake word's front end and one classifier, over a
//! whole recording again and again. The audio arrives in the speech detector's frames, as in the
//! listener. The speech detector itself, the queues and the microphone are not here.
//!
//! The front end and the classifier are timed apart. Both forget everything before each pass, so
//! every pass computes the same.

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use roest::vad::FRAME_SAMPLES;
use roest::wake::{Detector, FrontEnd, ThresholdSource, Word};
use roest::wav;

use crate::digest::Digest;
use crate::report::{self, micros};

/// More than any openWakeWord file has.
const MODEL_LIMIT: usize = 16 << 20;

#[derive(clap::Args)]
pub struct Args {
    /// openWakeWord's melspectrogram.onnx
    #[arg(long)]
    mel: PathBuf,
    /// openWakeWord's embedding_model.onnx
    #[arg(long)]
    embedding: PathBuf,
    /// The classifier of one word
    #[arg(long)]
    word: PathBuf,
    /// A 16 kHz mono PCM-16 WAV file
    #[arg(long)]
    recording: PathBuf,
    #[arg(long)]
    passes: NonZeroU32,
}

struct Pass {
    front_end: Duration,
    word: Duration,
    embeddings: usize,
    /// For each embedding the sample it ends at, its bits and those of its score.
    output: Vec<u32>,
}

pub fn run(args: &Args) -> Result<()> {
    let samples = wav::read(&args.recording)?;
    let start = Instant::now();
    let mut front_end = FrontEnd::from_bytes(&read(&args.mel)?, &read(&args.embedding)?)?;
    let threshold = ThresholdSource::Default.value();
    let mut detector = Detector::new(Word::from_bytes("word", &read(&args.word)?, threshold)?);
    let load = start.elapsed();

    let first = pass(&mut front_end, &mut detector, &samples)?;
    ensure!(first.embeddings > 0, "the recording is too short");
    let mut passes = vec![(first.front_end, first.word)];
    for _ in 1..args.passes.get() {
        let next = pass(&mut front_end, &mut detector, &samples)?;
        ensure!(next.output == first.output, "two passes differ");
        passes.push((next.front_end, next.word));
    }
    let report = report::Wake {
        report_schema: report::WAKE_SCHEMA,
        samples: samples.len(),
        embeddings: first.embeddings,
        load_us: micros(load),
        front_end_us: passes.iter().map(|&(time, _)| micros(time)).collect(),
        word_us: passes.iter().map(|&(_, time)| micros(time)).collect(),
        output: Digest::of(first.output.iter().flat_map(|bits| bits.to_le_bytes())),
    };
    report::print("one-wake-word", &report)
}

fn read(path: &Path) -> Result<Vec<u8>> {
    roest::input::read(path, MODEL_LIMIT).with_context(|| format!("Cannot read {path:?}"))
}

fn pass(front_end: &mut FrontEnd, detector: &mut Detector, samples: &[f32]) -> Result<Pass> {
    front_end.reset();
    detector.reset();
    let mut pass = Pass {
        front_end: Duration::ZERO,
        word: Duration::ZERO,
        embeddings: 0,
        output: Vec::new(),
    };
    for (index, frame) in samples.chunks(FRAME_SAMPLES).enumerate() {
        let start = Instant::now();
        let embeddings = front_end.process(frame)?;
        pass.front_end += start.elapsed();
        for (end, embedding) in &embeddings {
            let end = u32::try_from(index * FRAME_SAMPLES + end)?;
            pass.output.push(end);
            let start = Instant::now();
            let score = detector.push(embedding)?;
            pass.word += start.elapsed();
            pass.embeddings += 1;
            pass.output.extend(embedding.iter().map(|x| x.to_bits()));
            pass.output
                .extend(score.map(|score| score.confidence.get().to_bits()));
        }
    }
    Ok(pass)
}
