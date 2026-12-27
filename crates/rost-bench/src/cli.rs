//! Shared engine settings for the speech benchmarks. Timed commands receive
//! their parameters from bench.toml. Experiments are optional so older harnesses can still run.

use clap::ValueEnum;
use roest::transcribe::policy;
use roest_whisper::{
    AudioContext, CacheFormat, ContextLength, Engine, Frames, Positions, TemperatureLadder,
    TranscribeOptions, WeightFormat, bench,
};

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Switch {
    On,
    Off,
}

impl From<Switch> for TemperatureLadder {
    fn from(value: Switch) -> Self {
        match value {
            Switch::On => Self::default(),
            Switch::Off => Self::OFF,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Cache {
    F32,
    Bf16,
}

impl From<Cache> for CacheFormat {
    fn from(cache: Cache) -> Self {
        match cache {
            Cache::F32 => Self::F32,
            Cache::Bf16 => Self::Bf16,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Weights {
    AsStored,
    F32,
}

impl From<Weights> for WeightFormat {
    fn from(weights: Weights) -> Self {
        match weights {
            Weights::AsStored => Self::AsStored,
            Weights::F32 => Self::F32,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Window {
    Fit,
    Full,
}

impl Window {
    /// whisper.cpp takes one size for all windows. Use that same size in
    /// transcribe and encode, counting only complete mel frames in the clip.
    pub fn fixed(self, margin: Positions, samples: usize) -> ContextLength {
        let context = match self {
            Self::Fit => policy::fit(margin),
            Self::Full => AudioContext::Full,
        };
        context.length(Frames::whole_in(samples))
    }
}

/// How much sound a full window may leave without being ended earlier. The names with `force`
/// also cut where there is no pause.
#[derive(Clone, Copy, ValueEnum)]
pub enum Tail {
    /// Any, as in 0.1.0.
    Off,
    #[value(name = "0.5s")]
    Half,
    #[value(name = "0.5s-force")]
    HalfForce,
    #[value(name = "1s")]
    One,
    #[value(name = "1s-force")]
    OneForce,
    #[value(name = "3s")]
    Three,
    #[value(name = "3s-force")]
    ThreeForce,
}

impl Tail {
    pub fn set(self, engine: &mut Engine) {
        let (below, force) = match self {
            Self::Off => (0, false),
            Self::Half => (50, false),
            Self::HalfForce => (50, true),
            Self::One => (100, false),
            Self::OneForce => (100, true),
            Self::Three => (300, false),
            Self::ThreeForce => (300, true),
        };
        let known = bench::set_tail_policy(engine, Frames::new(below), force);
        assert!(known, "the engine does not take a tail of {below} frames");
    }
}

pub fn live_options() -> TranscribeOptions {
    policy::Policy::default().options()
}

/// Match Brokkr and live replay. The engine caps the effective silence
/// at the window even when the requested margin is larger.
pub fn margin(text: &str) -> Result<Positions, std::num::ParseIntError> {
    Ok(Positions::new(usize::from(text.parse::<u16>()?)))
}

/// Round a CLI time to the nearest sample, with ties rounded up.
pub fn sample_count(seconds: f64) -> anyhow::Result<usize> {
    let time = std::time::Duration::try_from_secs_f64(seconds)?;
    let samples = time.as_nanos() * roest_whisper::SAMPLE_RATE as u128;
    Ok(usize::try_from((samples + 500_000_000) / 1_000_000_000)?)
}

#[allow(clippy::needless_pass_by_value)] // The observer's signature takes the note by value.
pub fn report_retry(note: roest::transcribe::Note<'_>) {
    if let roest::transcribe::Note::RetryFailed(error) = note {
        crate::out::warn(format_args!("Full-context retry failed: {error}"));
    }
}

/// The same for the driver, which cuts a recording into pieces.
#[allow(clippy::needless_pass_by_value)] // As above.
pub fn report_job_retry(job: roest::live::JobInfo, note: roest::transcribe::Note<'_>) {
    if let roest::transcribe::Note::RetryFailed(error) = note {
        crate::out::warn(format_args!(
            "Full-context retry of piece {} ({}) failed: {error}",
            job.piece,
            job.phase.name()
        ));
    }
}

#[derive(Clone, Copy, clap::Args, Default, PartialEq, Eq)]
pub struct Kernels {
    /// Override CPU detection, including score reductions
    #[arg(long, value_parser = crate::kernel::level())]
    pub isa: Option<roest_whisper::KernelLevel>,
    /// Comma-separated AVX experiments. Choose four or bytes, scratch16,
    /// scratch8, scratch4x16, scratch8x8 or permanent, band1, band2 or band3.
    /// Also accepts adjacent (bf16), blocks (prompts), measure and trace (transcription gaps).
    #[arg(long, default_value = "default")]
    pub experiment: bench::Experiment,
}

pub fn validate(
    level: roest_whisper::KernelLevel,
    experiment: bench::Experiment,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        experiment == bench::Experiment::default() || level == roest_whisper::KernelLevel::Avx,
        "use --isa avx for Sandy Bridge experiments"
    );
    Ok(())
}

impl Kernels {
    pub fn load(
        self,
        path: &std::path::Path,
        options: &roest_whisper::EngineOptions,
    ) -> anyhow::Result<Engine> {
        validate(
            self.isa.unwrap_or_else(roest_whisper::KernelLevel::detect),
            self.experiment,
        )?;
        anyhow::ensure!(
            !self.experiment.adjacent || options.audio_cache == CacheFormat::Bf16,
            "adjacent needs --audio-cache bf16"
        );
        anyhow::ensure!(
            self.experiment.encoder == bench::EncoderPanel::Standard
                || options.encoder_weights == WeightFormat::AsStored,
            "choose --encoder-weights as-stored for encoder experiments"
        );
        Ok(self.experiment.load(
            path,
            &roest_whisper::EngineOptions {
                level: self.isa,
                ..*options
            },
        )?)
    }
}

/// Keep the established reports unchanged for ordinary runs.
pub fn print(
    mode: &str,
    report: &impl serde::Serialize,
    experiment: bench::Experiment,
    traces: &[bench::Trace],
) -> anyhow::Result<()> {
    if experiment == bench::Experiment::default() {
        return crate::report::print(mode, report);
    }
    let mut report = serde_json::to_value(report)?;
    let calls: Vec<_> = traces
        .iter()
        .map(|trace| {
            let projections: Vec<_> = trace
                .projections
                .iter()
                .map(|&(cold, time)| {
                    let us = crate::report::micros(time);
                    serde_json::json!({"cold": cold, "us": us})
                })
                .collect();
            serde_json::json!({
                "bands":trace.bands,
                "projections":projections,
                "checks":trace.checks,
                "max_gap_us":crate::report::micros(trace.longest),
                "stage":trace.stage,
            })
        })
        .collect();
    report["sandy"] = serde_json::json!({"settings":experiment.to_string(),"calls":calls});
    crate::report::print(mode, &report)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use clap::CommandFactory;
    use roest_whisper::SAMPLE_RATE;

    use super::*;

    #[test]
    fn times_round_to_samples_without_intermediate_overflow() {
        assert_eq!(sample_count(1.0 / SAMPLE_RATE as f64).expect("a sample"), 1);
        assert_eq!(sample_count(300.0).expect("five minutes"), 4_800_000);
        for invalid in [-1.0, f64::NAN, 1e18, f64::MAX] {
            assert!(sample_count(invalid).is_err());
        }
    }

    #[test]
    fn fixed_context_counts_only_complete_frames() {
        let samples = Frames::new(308).samples();
        let fitted = |samples| Window::Fit.fixed(Positions::new(50), samples);
        assert_eq!(fitted(samples + 112).positions(), Positions::new(204));
        let next = samples + Frames::new(1).samples();
        assert_eq!(fitted(next).positions(), Positions::new(205));
        assert_eq!(fitted(60 * SAMPLE_RATE), ContextLength::FULL);
        let full = Window::Full.fixed(Positions::default(), samples);
        assert_eq!(full, ContextLength::FULL);
    }

    fn bench_config() -> toml::Table {
        toml::from_str(include_str!("../../../brokkr.d/bench.toml")).expect("bench config")
    }

    /// The parameters of a bench with a fixed list of values.
    fn offered(config: &toml::Table, bench: &toml::Value) -> BTreeMap<String, Vec<String>> {
        let sets = bench.get("uses").and_then(toml::Value::as_array);
        let sets = sets.into_iter().flatten().map(|set| {
            let name = set.as_str().expect("the name of a set");
            &config["bench_params"][name]
        });
        // A bench's own parameter replaces the one of a set.
        let params: BTreeMap<_, _> = sets
            .chain(bench.get("params"))
            .flat_map(|params| params.as_table().expect("parameters"))
            .collect();
        let mut offered = BTreeMap::new();
        for (name, param) in params {
            let mut values: Vec<String> = if let Some(choices) = param.get("choices") {
                let choices = choices.as_array().expect("a list").iter();
                choices
                    .map(|choice| choice.as_str().expect("a choice").to_owned())
                    .collect()
            } else if let Some(table @ ("kernels" | "kernel_briefs")) = param
                .get("from")
                .and_then(toml::Value::as_str)
                .and_then(|from| from.strip_prefix("data."))
            {
                // The key itself is passed on. Of other tables it is what the key stands for.
                let kernels = config["data"][table].as_table().expect("kernels");
                kernels.keys().cloned().collect()
            } else {
                continue;
            };
            values.sort_unstable();
            // bench.toml builds this bench with the feature.
            #[cfg(not(feature = "comparison"))]
            if name == "engine" {
                values.retain(|value| value != "whisper.cpp");
            }
            offered.insert(name.clone(), values);
        }
        offered
    }

    /// Brokkr checks values and prints help before it builds anything, and one comparison can run
    /// the programs of several commits. So bench.toml has lists of its own, which must be ours.
    #[test]
    fn bench_toml_offers_exactly_the_values_the_commands_take() {
        let config = bench_config();
        let cli = crate::Cli::command();
        for (name, bench) in config["bench"].as_table().expect("benches") {
            // Some benches run the command of another, with less work or without whisper.cpp.
            let (command, ours_only) = match name.as_str() {
                "transcribe-rost" => ("transcribe", true),
                "kernel-brief" => ("kernel", false),
                "prefill" | "spectrogram" => ("encode", false),
                name => (name, false),
            };
            let command = cli.find_subcommand(command).expect("a command");
            let mut taken: BTreeMap<String, Vec<String>> = command
                .get_arguments()
                .filter(|arg| arg.get_action().takes_values())
                .filter_map(|arg| {
                    let values = arg.get_possible_values();
                    let mut values: Vec<_> =
                        values.iter().map(|v| v.get_name().to_owned()).collect();
                    values.sort_unstable();
                    let flag = arg.get_long()?.to_owned();
                    (!values.is_empty()).then_some((flag, values))
                })
                .collect();
            // Only the kernel benches offer --isa. The speech scripts set it for experiments.
            if matches!(command.get_name(), "encode" | "transcribe") {
                taken.remove("isa");
            }
            if command.get_name() == "encode" {
                // The script selects the study. Neither switch is a bench parameter.
                taken.remove("prefill");
                taken.remove("spectrogram");
            }
            // These studies fix all three choices in their scripts.
            if matches!(name.as_str(), "prefill" | "spectrogram") {
                for flag in ["context", "encoder-weights", "audio-cache"] {
                    taken.remove(flag);
                }
            }
            if ours_only {
                let engines = taken.get_mut("engine").expect("engines");
                engines.retain(|engine| engine != "whisper.cpp");
            }
            assert_eq!(offered(&config, bench), taken, "{name}");
        }
    }

    #[test]
    fn replay_defaults_match_the_driver() {
        let config = bench_config();
        let replay = &config["bench_params"]["replay"];
        let default = roest::live::PreviewPolicy::default();
        assert_eq!(default.margin, policy::PREVIEW_MARGIN);
        assert_eq!(default.agreement.get(), 8);
        assert_eq!(
            roest::vad::Threshold::default(),
            roest::vad::Threshold::new(0.5).expect("threshold")
        );
        for (name, value) in [
            ("preview-margin", default.margin.get()),
            ("preview-wait", default.agreement.get()),
        ] {
            assert_eq!(
                replay[name]["default"].as_str().expect(name),
                value.to_string()
            );
        }
    }

    #[test]
    fn stored_prompts_match_the_programs_word_list_format() {
        let config = bench_config();
        let prompts = &config["data"]["prompts"];
        let default = &config["bench"]["transcribe"]["params"]["prompt"]["default"];
        let text = prompts[default.as_str().expect("default")]["text"]
            .as_str()
            .expect("text");
        assert_eq!(roest_whisper::Prompt::new(text), live_options().prompt);
        let words = prompts["words"]["text"].as_str().expect("words");
        let entries: Vec<_> = words
            .strip_suffix('.')
            .expect("terminator")
            .split(',')
            .collect();
        assert_eq!(
            roest::transcribe::vocabulary(&entries).expect("word list"),
            roest_whisper::Prompt::new(words)
        );
    }

    #[test]
    #[ignore = "needs models/stt/nb-whisper-small-q5_0.bin"]
    fn the_stored_word_list_fits_the_model_after_tokenization() {
        let model = crate::test_model();
        let engine = Engine::load(&model, &roest_whisper::EngineOptions::default()).expect("model");
        let config = bench_config();
        let words = config["data"]["prompts"]["words"]["text"]
            .as_str()
            .expect("words");
        let mut options = live_options();
        options.prompt = roest::transcribe::raw_prompt(words).expect("byte limit");
        engine.prepare_options(options).expect("token limit");
    }

    #[test]
    fn benchmark_storage_and_units_match_dictation() {
        let config = bench_config();
        let params = &config["bench_params"];
        let window = &params["window"];
        let engine = roest_whisper::EngineOptions::default();
        let cache = window["audio-cache"]["default"].as_str().expect("cache");
        let weights = window["encoder-weights"]["default"]
            .as_str()
            .expect("weights");
        assert_eq!(
            CacheFormat::from(Cache::from_str(cache, false).expect("format")),
            engine.audio_cache
        );
        assert_eq!(
            WeightFormat::from(Weights::from_str(weights, false).expect("format")),
            engine.encoder_weights
        );
        for field in [&window["margin"], &params["replay"]["preview-margin"]] {
            assert_eq!(field["integer"].as_str(), Some("u16"));
        }
        assert_eq!(margin("65535").expect("largest"), Positions::new(65535));
        assert!(margin("65536").is_err());
    }

    #[test]
    fn benchmark_defaults_follow_the_transcription_policy() {
        let config = bench_config();
        let window = &config["bench_params"]["window"];
        let beam = &window["beam"];
        // Brokkr validates its static parameters before running the binary.
        // Check both bounds here against the parser used by all three commands.
        let max = i64::from(roest_whisper::BeamWidth::MAX.get());
        assert_eq!(beam["min"].as_integer(), Some(1));
        assert_eq!(beam["max"].as_integer(), Some(max));
        let margin = margin(window["margin"]["default"].as_str().expect("margin")).expect("number");
        let fallback = &config["bench"]["transcribe"]["params"]["fallback"]["default"];
        let policy = policy::Policy {
            beam: beam["default"]
                .as_str()
                .expect("beam")
                .parse()
                .expect("valid width"),
            audio_context: policy::fit(margin),
            fallback: Switch::from_str(fallback.as_str().expect("fallback"), false)
                .expect("switch")
                .into(),
            ..Default::default()
        };
        assert_eq!(policy, policy::Policy::default());
    }

    /// The engine's own default is greedy, so its readme shows a width, which should be the one
    /// that dictation uses.
    #[test]
    fn the_engine_readme_shows_the_dictation_beam() {
        let readme = include_str!("../../roest-whisper/README.md");
        assert!(readme.contains("TranscribeOptions::new(Language::NORWEGIAN)"));
        assert!(readme.contains(&format!(
            "margin: Positions::new({})",
            policy::CONTEXT_MARGIN
        )));
        let width = readme
            .split_once("BeamWidth::try_from(")
            .and_then(|(_, rest)| rest.split_once(')'))
            .expect("the beam in the example")
            .0;
        assert_eq!(width, policy::DEFAULT_BEAM.to_string());
    }
}
