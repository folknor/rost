//! The engine up to the first token of the first window, repeated: the spectrogram of the whole
//! recording, the encoder over the first window, and the decoder made ready with the audio's keys
//! and values in every layer. Each pass starts from the spectrogram, as `Engine::transcribe` does, and
//! like it computes in the buffers of the pass before: the first pass also pays for making them. It is
//! the engine's own code, through [`FirstWindow`].
//!
//! The decoder gets exactly the requested beam width. Transcription reserves the larger of that
//! width and the temperature retry batch. Compare encode runs at equal widths. No tokens are decoded.

use std::num::{NonZeroU16, NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use roest::wav;
use roest_whisper::bench::FirstWindow;
use roest_whisper::{BeamWidth, EngineOptions, Positions, WeightFormat};

use crate::cli::{self, Cache, Weights, Window};
use crate::report::micros;

pub fn weight_name(format: WeightFormat) -> &'static str {
    match format {
        WeightFormat::AsStored => "as-stored",
        WeightFormat::F32 => "f32",
    }
}

#[derive(clap::Args)]
pub struct Args {
    /// Override CPU detection, including score reductions
    #[arg(long, value_parser = crate::kernel::level())]
    isa: Option<roest_whisper::KernelLevel>,
    /// Record band partitions and projection times
    #[arg(long, default_value = "off", value_parser = cli::measurements(),
        conflicts_with_all = ["prefill", "spectrogram"])]
    diagnostics: cli::Diagnostics,
    #[arg(long)]
    model: PathBuf,
    /// A 16 kHz mono PCM-16 WAV file
    #[arg(long, required_unless_present = "prefill")]
    recording: Option<PathBuf>,
    /// Synthetic decoder prompts over projected noise, without an encoder run
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1,
        default_missing_value = "true", default_value = "false", conflicts_with = "recording")]
    prefill: bool,
    /// Measure growing and repeated spectrograms and convolution input copies
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1,
        default_missing_value = "true", default_value = "false", conflicts_with = "prefill")]
    spectrogram: bool,
    /// Decoder rows to prepare. Transcription may reserve more for temperature retries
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
    #[arg(long, value_parser = cli::margin)]
    margin: Positions,
    /// Only encoder matrices. The audio projection uses decoder weights
    #[arg(long)]
    encoder_weights: Weights,
    /// The storage of the audio's keys and values
    #[arg(long)]
    audio_cache: Cache,
}

pub fn run(args: &Args) -> Result<()> {
    let start = Instant::now();
    let options = EngineOptions {
        level: args.isa,
        threads: Some(NonZeroUsize::from(args.threads)),
        encoder_weights: args.encoder_weights.into(),
        audio_cache: args.audio_cache.into(),
        ..EngineOptions::default()
    };
    let engine = roest_whisper::Engine::load(&args.model, &options)?;
    let load = start.elapsed();
    if args.prefill {
        return prefill(args, &engine);
    }
    let samples = wav::read(args.recording.as_deref().context("missing recording")?)?;
    let length = args.context.fixed(args.margin, samples.len());
    if args.spectrogram {
        return spectrogram(args, &engine, &samples, length);
    }
    let mut first = FirstWindow::new(&engine, length, args.beam);
    let mut mel_times: Vec<Duration> = Vec::new();
    let mut passes: Vec<Duration> = Vec::new();
    let mut traces = Vec::new();
    for _ in 0..args.passes.get() {
        let start = Instant::now();
        if args.diagnostics == cli::Diagnostics::Off {
            first.run(&samples, || mel_times.push(start.elapsed()))?;
        } else {
            let (result, trace) = roest_whisper::bench::observe(false, |_| {
                first.run(&samples, || mel_times.push(start.elapsed()))
            });
            result?;
            traces.push(trace);
        }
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
    cli::print(
        "fixed-context-beam-rows",
        &report,
        args.diagnostics,
        &traces,
    )
}

fn prefill(args: &Args, engine: &roest_whisper::Engine) -> Result<()> {
    let timings = roest_whisper::bench::prefill(engine, args.passes)?
        .context("model too small for prompt grid")?;
    let cases: Vec<_> = timings
        .iter()
        .map(|case| {
            let bytes = case.logits.iter().flat_map(|x| x.to_bits().to_le_bytes());
            crate::report::PromptCase {
                positions: case.positions,
                rows: case.rows,
                pass_us: case.times.iter().copied().map(micros).collect(),
                output: crate::digest::Digest::of(bytes),
            }
        })
        .collect();
    crate::report::print(
        "prompt-prefill",
        &serde_json::json!({
            "report_schema":crate::report::STUDY_SCHEMA,
            "build":crate::report::build(engine),
            "threads_used":engine.threads(),
            "audio_cache":match args.audio_cache {Cache::F32=>"f32",Cache::Bf16=>"bf16"},
            "cases":cases
        }),
    )
}

fn spectrogram(
    args: &Args,
    engine: &roest_whisper::Engine,
    samples: &[f32],
    length: roest_whisper::ContextLength,
) -> Result<()> {
    let mut cases = Vec::new();
    for pass in 0..args.passes.get() {
        for m in roest_whisper::bench::spectrogram(engine, samples, length)? {
            let row = m.bins * size_of::<f32>();
            cases.push(crate::report::MelCase {
                pass: pass + 1,
                samples: m.samples,
                repeated: m.repeated,
                request_ns: m.request.as_nanos(),
                copy_ns: m.copy.as_nanos(),
                reused_frames: m.reused,
                computed_frames: m.computed,
                cached_read_bytes: m.reused * row,
                fresh_bytes: m.computed * row,
                scaled_bytes: (m.computed + m.reused) * row,
                copy_read_bytes: m.copy_read,
                copy_written_bytes: m.copy_written,
            });
        }
    }
    crate::report::print(
        "spectrogram-requests",
        &serde_json::json!({
            "report_schema":crate::report::STUDY_SCHEMA,"build":crate::report::build(engine),
            "threads_used":engine.threads(),"frames":length.frames().get(),"samples":samples.len(),
            "cases":cases
        }),
    )
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    #[test]
    fn study_arguments_match_the_scripts() {
        let parse = |extra: &[&str]| {
            let words = [
                "rost-bench",
                "encode",
                "--model",
                "model.bin",
                "--threads",
                "6",
                "--passes",
                "5",
                "--beam",
                "1",
                "--context",
                "full",
                "--margin",
                "0",
                "--audio-cache",
                "f32",
                "--encoder-weights",
                "as-stored",
            ];
            crate::Cli::try_parse_from(words.into_iter().chain(extra.iter().copied()))
        };
        assert!(parse(&[]).is_err());
        assert!(parse(&["--recording", "clip.wav", "--diagnostics", "measure"]).is_ok());
        assert!(parse(&["--recording", "clip.wav", "--diagnostics", "trace"]).is_err());
        assert!(parse(&["--prefill", "true", "--diagnostics", "measure"]).is_err());
        assert!(parse(&["--spectrogram", "true"]).is_err());
        assert!(parse(&["--recording", "clip.wav", "--prefill", "true"]).is_err());
        assert!(parse(&["--recording", "clip.wav", "--spectrogram", "true"]).is_ok());
        let cli = parse(&["--prefill", "true", "--isa", "avx"]).expect("prefill");
        let crate::Command::Encode(args) = cli.command else {
            panic!("another command");
        };
        assert!(args.prefill && args.recording.is_none());
        assert_eq!(args.isa, Some(roest_whisper::KernelLevel::Avx));
    }
}
