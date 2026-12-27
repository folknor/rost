//! The engine's kernels one at a time, on synthetic inputs.
//!
//! Each name fixes the shape, input, seeds and timing in roest_whisper::bench.
//! Stored runs are compared by name, so a case that changes needs a new one.

use std::num::{NonZeroU16, NonZeroU32};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::builder::{PossibleValue, PossibleValuesParser, TypedValueParser};
use roest_whisper::KernelLevel;
#[cfg(test)]
use roest_whisper::bench::Compute;
use roest_whisper::bench::Kernel;

use crate::digest::Digest;
use crate::report::{self, micros};

#[derive(clap::Args)]
pub struct Args {
    #[arg(long, default_value = "default")]
    experiment: roest_whisper::bench::Experiment,
    #[arg(long, value_parser = kernel())]
    kernel: Kernel,
    /// The instructions to compute with. This fails on a CPU without them
    #[arg(long, value_parser = level())]
    isa: KernelLevel,
    #[arg(long)]
    threads: NonZeroU16,
    /// How many times to run the kernel per thread, or in all for one that uses one thread
    #[arg(long)]
    count: NonZeroU32,
}

const CASES: &[(&str, Kernel, &str)] = &[
    (
        "expand-q5_0",
        Kernel::ExpandQ5_0,
        "First product over a full window through the decoder's driver",
    ),
    ("expand-f32", Kernel::ExpandF32, ""),
    (
        "feed-forward-encoder-q5_0",
        Kernel::FeedForwardEncoderQ5_0,
        "Full encoder window, including the input copy, norm and both q5_0 products",
    ),
    (
        "feed-forward-encoder-f32",
        Kernel::FeedForwardEncoderF32,
        "The same block with both products in f32",
    ),
    (
        "logits-q5_0",
        Kernel::LogitsQ5_0,
        "Scores for every token, for all beams",
    ),
    ("logits-f32", Kernel::LogitsF32, ""),
    (
        "logits-one-q5_0",
        Kernel::LogitsOneQ5_0,
        "The same for one text, as in a greedy search. Reading the weights takes most of the time",
    ),
    (
        "attention-encoder",
        Kernel::AttentionEncoder,
        "Historical full-window case using decoder attention",
    ),
    (
        "attention-encoder-v2",
        Kernel::AttentionEncoderV2,
        "Encoder self-attention over a full window, with f32 output",
    ),
    (
        "attention-text",
        Kernel::AttentionText,
        "One step of every beam, each looking at its own short text",
    ),
    (
        "attention-text-long",
        Kernel::AttentionTextLong,
        "The same with a long text behind every beam",
    ),
    (
        "attention-prefill",
        Kernel::AttentionPrefill,
        "A prompt read in one call: every token sees those before it",
    ),
    (
        "attention-audio",
        Kernel::AttentionAudio,
        "One step of every beam, all looking at a full window of audio",
    ),
    (
        "attention-audio-small-beam1-f32",
        Kernel::AttentionAudioSmallBeam1F32,
        "",
    ),
    (
        "attention-audio-small-beam1-bf16",
        Kernel::AttentionAudioSmallBeam1Bf16,
        "",
    ),
    (
        "attention-audio-small-beam5-f32",
        Kernel::AttentionAudioSmallBeam5F32,
        "",
    ),
    (
        "attention-audio-small-beam5-bf16",
        Kernel::AttentionAudioSmallBeam5Bf16,
        "",
    ),
    (
        "attention-audio-medium-beam1-f32",
        Kernel::AttentionAudioMediumBeam1F32,
        "",
    ),
    (
        "attention-audio-medium-beam1-bf16",
        Kernel::AttentionAudioMediumBeam1Bf16,
        "",
    ),
    (
        "attention-audio-medium-beam5-f32",
        Kernel::AttentionAudioMediumBeam5F32,
        "",
    ),
    (
        "attention-audio-medium-beam5-bf16",
        Kernel::AttentionAudioMediumBeam5Bf16,
        "",
    ),
    ("layer-small-one-q5_0", Kernel::LayerSmallOne, ""),
    ("layer-small-five-q5_0", Kernel::LayerSmallFive, ""),
    ("layer-medium-one-q5_0", Kernel::LayerMediumOne, ""),
    ("layer-medium-five-q5_0", Kernel::LayerMediumFive, ""),
    ("logits-medium-one-q5_0", Kernel::LogitsMediumOne, ""),
    ("logits-medium-five-q5_0", Kernel::LogitsMediumFive, ""),
    ("layer-norm", Kernel::LayerNorm, ""),
    (
        "gelu",
        Kernel::Gelu,
        "One thread for GELU, softmax and log-sum-exp, including any input copies",
    ),
    ("softmax", Kernel::Softmax, ""),
    ("log-sum-exp", Kernel::LogSumExp, ""),
];

fn kernel() -> impl TypedValueParser<Value = Kernel> {
    let values = CASES.iter().map(|&(name, _, help)| {
        let value = PossibleValue::new(name);
        if help.is_empty() {
            value
        } else {
            value.help(help)
        }
    });
    PossibleValuesParser::new(values).map(|name| {
        CASES
            .iter()
            .find(|case| case.0 == name)
            .expect("known kernel")
            .1
    })
}

/// Reads the name of a level. The engine has the names, and no dependency on clap.
pub(crate) fn level() -> impl TypedValueParser<Value = KernelLevel> {
    PossibleValuesParser::new(KernelLevel::ALL.map(KernelLevel::name)).map(|name| {
        KernelLevel::ALL
            .into_iter()
            .find(|level| level.name() == name)
            .expect("one of the possible values")
    })
}

pub fn run(args: &Args) -> Result<()> {
    crate::cli::validate(args.isa, args.experiment)?;
    let start = Instant::now();
    let compute = args.experiment.compute(args.isa, args.threads.into())?;
    let team = args.kernel.team(&compute);
    // A kernel that shares its work runs once more per thread, so that every thread count takes
    // about as long and stays long enough to measure.
    let count = u32::try_from(team)
        .ok()
        .and_then(|team| args.count.get().checked_mul(team))
        .and_then(NonZeroU32::new)
        .context("too many repeats for this many threads")?;
    let timed = compute.measure(args.kernel, count)?;
    let report = report::Kernel {
        report_schema: report::KERNEL_SCHEMA,
        isa: compute.level().name(),
        threads_requested: usize::from(args.threads.get()),
        threads_used: team,
        count: count.get(),
        setup_us: micros(start.elapsed().saturating_sub(timed.time)),
        kernel_us: micros(timed.time),
        output: Digest::of(timed.out.iter().flat_map(|x| x.to_bits().to_le_bytes())),
    };
    let mut traces = Vec::new();
    if args.experiment != roest_whisper::bench::Experiment::default()
        && matches!(
            args.kernel,
            Kernel::FeedForwardEncoderQ5_0 | Kernel::FeedForwardEncoderF32
        )
    {
        traces.push(roest_whisper::bench::Trace {
            bands: vec![compute.bands(1500)],
            ..Default::default()
        });
    }
    crate::cli::print("isolated-kernel", &report, args.experiment, &traces)
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    fn parse(kernel: &str, isa: &str, count: &str) -> Args {
        let words = [
            "rost-bench",
            "kernel",
            "--kernel",
            kernel,
            "--isa",
            isa,
            "--threads",
            "1",
            "--count",
            count,
        ];
        match crate::Cli::try_parse_from(words).map(|cli| cli.command) {
            Ok(crate::Command::Kernel(args)) => args,
            Ok(_) => panic!("another command"),
            Err(why) => panic!("{why}"),
        }
    }

    fn compute(threads: NonZeroU16) -> Compute {
        Compute::with_level(KernelLevel::detect(), threads.into()).expect("threads start")
    }

    #[test]
    fn a_level_is_read_by_its_name() {
        for level in KernelLevel::ALL {
            assert_eq!(parse("gelu", level.name(), "1").isa, level);
        }
    }

    #[test]
    fn every_count_in_bench_toml_is_one_a_kernel_takes() {
        let config: toml::Table =
            toml::from_str(include_str!("../../../brokkr.d/bench.toml")).expect("bench config");
        for table in ["kernels", "kernel_briefs"] {
            for (kernel, entry) in config["data"][table].as_table().expect("kernels") {
                let count = entry["count"].to_string();
                assert_eq!(parse(kernel, "scalar", &count).count.to_string(), count);
            }
        }
    }

    #[test]
    fn only_kernels_with_a_pool_get_the_threads() {
        let threads = NonZeroU16::new(3).expect("not zero");
        let compute = compute(threads);
        assert_eq!(Kernel::LayerNorm.team(&compute), 3);
        assert_eq!(Kernel::Gelu.team(&compute), 1);
    }

    #[test]
    fn small_cases_give_the_same_output_on_more_threads() {
        // The engine's own test runs every case on small shapes. This runs some at the size that is
        // measured, through the public interface. The large ones take too long here.
        let kernels = [
            Kernel::AttentionText,
            Kernel::AttentionAudio,
            Kernel::LayerNorm,
            Kernel::Gelu,
            Kernel::Softmax,
            Kernel::LogSumExp,
        ];
        for kernel in kernels {
            let [one, three] = [1, 3].map(|threads| {
                let threads = NonZeroU16::new(threads).expect("not zero");
                let compute = compute(threads);
                let timed = compute
                    .measure(kernel, NonZeroU32::new(2).expect("two"))
                    .expect("it runs");
                timed.out.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            });
            assert!(one == three && one.iter().any(|&bits| bits != 0));
        }
    }
}
