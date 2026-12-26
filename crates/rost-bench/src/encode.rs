//! The engine up to the first token of the first window, repeated: the spectrogram of the whole
//! recording, the encoder over the first window, and the decoder made ready with the audio's keys
//! and values in every layer. Each pass starts from the spectrogram, as `Engine::transcribe` does, and
//! like it computes in the buffers of the pass before: the first pass also pays for making them. It is
//! the engine's own code, through [`FirstWindow`].
//!
//! What "ready" takes may move between the encoder and the decoder, or into the load: the work stays
//! the same as long as the next step could be the first token of a fresh transcription. Nothing is
//! decoded, so there is no text to compare; the transcribe bench does that.

use std::num::{NonZeroU16, NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use roest_whisper::bench::FirstWindow;
use roest_whisper::{BeamWidth, Engine, EngineOptions, Positions, WeightFormat};

use crate::cli::{Cache, Weights, Window};
use crate::report::micros;
use crate::wav;

pub fn weight_name(format: WeightFormat) -> &'static str {
    match format {
        WeightFormat::AsStored => "as-stored",
        WeightFormat::F32 => "f32",
    }
}

#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    model: PathBuf,
    /// A 16 kHz mono PCM-16 WAV file
    #[arg(long)]
    recording: PathBuf,
    /// Beams the decoder is made ready for
    #[arg(long)]
    beam: BeamWidth,
    #[arg(long)]
    threads: NonZeroU16,
    #[arg(long)]
    passes: NonZeroU32,
    /// Fit the recording plus the margin or use the full model window
    #[arg(long)]
    context: Window,
    /// Positions of silence after the audio with `--context fit`
    #[arg(long)]
    margin: Positions,
    /// Only encoder matrices. The audio projection uses decoder weights
    #[arg(long)]
    encoder_weights: Weights,
    /// The storage of the audio's keys and values
    #[arg(long)]
    audio_cache: Cache,
}

pub fn run(args: &Args) -> Result<()> {
    let samples = wav::read(&args.recording)?;
    let start = Instant::now();
    let options = EngineOptions {
        threads: Some(NonZeroUsize::from(args.threads)),
        encoder_weights: args.encoder_weights.into(),
        audio_cache: args.audio_cache.into(),
        ..EngineOptions::default()
    };
    let engine = Engine::load(&args.model, &options)?;
    let load = start.elapsed();
    let length = args.context.fixed(args.margin, samples.len());
    let mut first = FirstWindow::new(&engine, length, args.beam);
    let mut mel_times: Vec<Duration> = Vec::new();
    let mut passes: Vec<Duration> = Vec::new();
    for _ in 0..args.passes.get() {
        let start = Instant::now();
        first.run(&samples, || mel_times.push(start.elapsed()))?;
        passes.push(start.elapsed());
    }
    let pass_us: Vec<u64> = passes.into_iter().map(micros).collect();
    let mel_us: Vec<u64> = mel_times.into_iter().map(micros).collect();
    let report = crate::report::Encode {
        report_schema: crate::report::SPEECH_SCHEMA,
        build: crate::report::build(&engine),
        encoder_weights: weight_name(options.encoder_weights),
        decoder_weights: weight_name(options.decoder_weights),
        audio_cache: match args.audio_cache {
            Cache::F32 => "f32",
            Cache::Bf16 => "bf16",
        },
        context: match args.context {
            Window::Fit => "fit",
            Window::Full => "full",
        },
        margin: args.margin.get(),
        beam: args.beam.get(),
        threads_requested: usize::from(args.threads.get()),
        threads_used: engine.threads(),
        positions: length.positions().get(),
        frames: length.frames().get(),
        samples: samples.len(),
        load_us: micros(load),
        best_pass_us: pass_us.iter().copied().min().context("no passes")?,
        pass_us,
        mel_us,
    };
    crate::report::print("fixed-context-beam-rows", &report)
}
