//! The engine up to the first token of the first window, repeated: the spectrogram of the whole
//! recording, the encoder over the first window, and the decoder made ready with the audio's keys
//! and values in every layer. Each pass starts from the spectrogram, as `Engine::transcribe` does, and
//! like it computes in the buffers of the pass before: the first pass also pays for making them.
//!
//! What "ready" takes may move between the encoder and the decoder, or into the load: the work stays
//! the same as long as the next step could be the first token of a fresh transcription. Nothing is
//! decoded, so there is no text to compare; the transcribe bench does that.

use std::num::{NonZeroU8, NonZeroU16, NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use roest_whisper::decoder::{Decoder, Storage};
use roest_whisper::encoder::{EncoderState, encode};
use roest_whisper::mel::log_mel;
use roest_whisper::{Cancel, EngineOptions, FRAMES_PER_POSITION};

use crate::cli::{self, Cache, Weights, Window};
use crate::report::micros;
use crate::wav;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    model: PathBuf,
    /// A 16 kHz mono PCM-16 WAV file
    #[arg(long)]
    recording: PathBuf,
    /// Beams the decoder is made ready for
    #[arg(long, value_parser = cli::beam)]
    beam: NonZeroU8,
    #[arg(long)]
    threads: NonZeroU16,
    #[arg(long)]
    passes: NonZeroU32,
    /// Fit the recording plus the margin or use the full model window
    #[arg(long)]
    context: Window,
    /// Positions of silence after the audio with `--context fit`
    #[arg(long)]
    margin: u16,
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
        ..EngineOptions::default()
    };
    let engine = roest_whisper::Engine::load(&args.model, &options)?;
    let load = start.elapsed();
    let (model, compute) = (engine.model(), engine.compute());
    let full = model.dims.audio_context;
    let positions = cli::positions(args.context.context(args.margin), samples.len(), full)?;
    let format = args.audio_cache.into();
    let cancel = Cancel::never();
    let mut mel_times: Vec<Duration> = Vec::new();
    let mut passes: Vec<Duration> = Vec::new();
    let (mut audio, mut storage) = (EncoderState::default(), Storage::default());
    for _ in 0..args.passes.get() {
        let start = Instant::now();
        let mel = log_mel(&model.mel_filters, compute, &samples, cancel)?;
        mel_times.push(start.elapsed());
        encode(
            &model.encoder,
            compute,
            &mel,
            0,
            positions,
            &mut audio,
            cancel,
        )?;
        ensure!(audio.positions == positions, "the window was not encoded");
        let decoder = Decoder::new(
            &model.decoder,
            compute,
            &mut storage,
            &audio,
            args.beam.get().into(),
            format,
            cancel,
        )?;
        // The handle and the spectrogram end with the pass, as in a transcription; the buffers they
        // computed in stay for the next.
        drop((decoder, mel));
        passes.push(start.elapsed());
    }
    let pass_us: Vec<u64> = passes.into_iter().map(micros).collect();
    let mel_us: Vec<u64> = mel_times.into_iter().map(micros).collect();
    let report = crate::report::Encode {
        report_schema: crate::report::SPEECH_SCHEMA,
        build: crate::report::build(compute.isa()),
        threads_requested: usize::from(args.threads.get()),
        threads_used: compute.threads(),
        positions,
        frames: positions * FRAMES_PER_POSITION,
        samples: samples.len(),
        load_us: micros(load),
        best_pass_us: pass_us.iter().copied().min().context("no passes")?,
        pass_us,
        mel_us,
    };
    crate::report::print(&report)
}
