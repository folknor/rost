//! What the harness tells the scripts in brokkr.d. The structs here are the contract, and
//! [`schema`] writes their fields down for Lua.

use std::time::Duration;

use roest_whisper::{Engine, KernelLevel};

use crate::digest::Digest;
use crate::out::say;

/// The version of [`Encode`], [`Transcribe`] and [`Live`].
pub const SPEECH_SCHEMA: u32 = 3;
pub const STUDY_SCHEMA: u32 = 1;
pub const DRIVER_SCHEMA: u32 = 1;
/// The version of [`Kernel`]. It has its own, so that a change to the speech reports leaves the
/// kernels of older commits measurable. `brokkr.d/kernel.lua` also reads version 1.
pub const KERNEL_SCHEMA: u32 = 2;
/// The version of [`Vad`].
pub const VAD_SCHEMA: u32 = 1;
/// The version of [`Wake`].
pub const WAKE_SCHEMA: u32 = 1;

#[derive(Default, serde::Serialize)]
pub struct PromptCase {
    pub positions: usize,
    pub rows: usize,
    pub pass_us: Vec<u64>,
    pub output: Digest,
}

#[derive(Default, serde::Serialize)]
pub struct MelCase {
    pub pass: u32,
    pub samples: usize,
    pub repeated: bool,
    pub request_ns: u128,
    pub copy_ns: u128,
    pub reused_frames: usize,
    pub computed_frames: usize,
    pub cached_read_bytes: usize,
    pub fresh_bytes: usize,
    pub scaled_bytes: usize,
    pub copy_read_bytes: usize,
    pub copy_written_bytes: usize,
}

pub fn micros(time: Duration) -> u64 {
    u64::try_from(time.as_micros()).unwrap_or(u64::MAX)
}

pub fn build(engine: &Engine) -> String {
    build_name(engine.level())
}

fn build_name(level: KernelLevel) -> String {
    // Historical records capitalize the first letter of the ASCII level name.
    let mut build = String::from("rost-whisper, ");
    let start = build.len();
    build.push_str(level.name());
    build[start..=start].make_ascii_uppercase();
    build
}

/// What an engine computes with, for people.
pub fn compute(engine: &Engine) -> String {
    format!("{}, {} threads", engine.level().name(), engine.threads())
}

#[derive(Default, serde::Serialize)]
pub struct Kernel {
    pub report_schema: u32,
    pub isa: &'static str,
    pub threads_requested: usize,
    /// The threads the kernel had to itself, which is 1 for one that cannot share its work.
    pub threads_used: usize,
    /// How often it ran, on all threads together.
    pub count: u32,
    pub setup_us: u64,
    pub kernel_us: u64,
    /// A digest of what the last repeat computed, which is the verdict.
    pub output: Digest,
}

#[derive(Default, serde::Serialize)]
pub struct Vad {
    pub report_schema: u32,
    pub samples: usize,
    /// How many the recording gives. The last is filled up with silence.
    pub frames: usize,
    /// How often the recording was gone through.
    pub count: u32,
    pub load_us: u64,
    /// All passes together.
    pub vad_us: u64,
    pub best_pass_us: u64,
    /// A digest of the probabilities of a pass, which is the verdict.
    pub output: Digest,
}

#[derive(Default, serde::Serialize)]
pub struct Wake {
    pub report_schema: u32,
    pub samples: usize,
    /// How many the recording gives. The first takes longer than those after it.
    pub embeddings: usize,
    pub load_us: u64,
    /// The spectrogram and the embeddings, for each pass.
    pub front_end_us: Vec<u64>,
    /// The classifier.
    pub word_us: Vec<u64>,
    /// A digest of every embedding and score of a pass and where they end, which is the verdict.
    pub output: Digest,
}

#[derive(Default, serde::Serialize)]
pub struct Work {
    pub windows: usize,
    pub overlap_frames: usize,
    pub fallbacks: usize,
    pub recovery_halves: usize,
    pub recovery_failures: usize,
    pub reused_frames: usize,
    pub computed_frames: usize,
}

#[derive(Default, serde::Serialize)]
pub struct Encode {
    pub encoder_weights: &'static str,
    pub decoder_weights: &'static str,
    pub audio_cache: &'static str,
    pub context: &'static str,
    pub margin: usize,
    pub beam: u8,
    pub report_schema: u32,
    pub build: String,
    pub threads_requested: usize,
    pub threads_used: usize,
    pub positions: usize,
    pub frames: usize,
    pub samples: usize,
    pub load_us: u64,
    pub best_pass_us: u64,
    pub pass_us: Vec<u64>,
    pub mel_us: Vec<u64>,
}

#[derive(Default, serde::Serialize)]
pub struct Transcribe {
    pub report_schema: u32,
    pub engine: String,
    pub context: &'static str,
    pub margin: usize,
    pub encoder_weights: Option<&'static str>,
    pub build: String,
    pub audio_cache: Option<String>,
    pub threads_requested: usize,
    pub threads_used: Option<usize>,
    pub beam: u8,
    pub fallback: bool,
    pub audio_context: usize,
    pub samples: usize,
    pub load_us: u64,
    pub best_pass_us: u64,
    pub pass_us: Vec<u64>,
    pub work: Option<Work>,
    pub text: Verdict,
}

#[derive(Default, serde::Serialize)]
pub struct Live {
    pub report_schema: u32,
    pub build: String,
    pub threads_requested: usize,
    pub threads_used: usize,
    pub slowdown: f64,
    pub previews: Option<bool>,
    pub preview_margin: u16,
    pub preview_wait: u16,
    pub samples: usize,
    pub passes: Vec<LivePass>,
    pub text: Verdict,
}

#[derive(Default, serde::Serialize)]
pub struct Driver {
    pub report_schema: u32,
    pub build: String,
    pub threads_requested: usize,
    pub threads_used: usize,
    pub samples: usize,
    pub ends: bool,
    pub repeats: usize,
    pub quiet_frames: usize,
    pub resume_clips: usize,
    pub passes: Vec<DriverPass>,
}

#[derive(Default, serde::Serialize)]
pub struct DriverPass {
    pub text: Verdict,
    pub refused_sample: Option<usize>,
    pub mailbox_peak: usize,
    pub sealed_peak: usize,
    pub seals: Vec<Seal>,
    pub drain_us: u64,
    pub started: Group,
    pub completed: Group,
    pub cancelled: Group,
    pub committed: Group,
    pub discarded: Group,
    pub shown_discarded: Group,
    pub unused: Group,
    pub final_start_us: Option<u64>,
    pub final_duration_us: Option<u64>,
    pub final_predicted: Option<bool>,
    pub confirmed_us: u64,
    pub done_us: u64,
    pub quiet_start_us: Option<u64>,
    pub paused_us: Option<u64>,
    pub endpoint_us: Option<u64>,
    pub resume_us: Option<u64>,
    pub unpaused_us: Option<u64>,
    pub speech_us: Option<u64>,
    pub preview_start_us: Option<u64>,
    pub preview_finish_us: Option<u64>,
    pub preview_cancelled: Option<bool>,
    pub preview_from: Option<usize>,
    pub preview_to: Option<usize>,
    pub visible_us: Option<u64>,
    pub visible_from: Option<usize>,
    pub visible_to: Option<usize>,
}

#[derive(Default, serde::Serialize)]
pub struct Seal {
    pub through: usize,
    pub waiting: usize,
    pub last: bool,
}

#[derive(Default, serde::Serialize)]
pub struct Group {
    pub count: usize,
    pub worker_us: u64,
}

/// The medians are observed times: of an even number, the longer of the two in the middle.
#[derive(Default, serde::Serialize)]
pub struct LivePass {
    pub jobs: usize,
    pub work: Work,
    pub cancelled: usize,
    pub busy_us: f64,
    pub updates: usize,
    pub first_update_us: Option<f64>,
    pub gap_median_us: Option<f64>,
    pub gap_max_us: Option<f64>,
    pub age_median_us: Option<f64>,
    pub age_max_us: Option<f64>,
    pub final_after_end_us: f64,
    pub pieces: usize,
    pub withdrawals: usize,
    pub words_erased: usize,
    pub max_erased: usize,
    pub revisions: usize,
}

impl From<roest_whisper::Work> for Work {
    fn from(counts: roest_whisper::Work) -> Self {
        let roest_whisper::Work {
            windows,
            overlap_frames,
            fallbacks,
            recovery_halves,
            recovery_failures,
            reused_frames,
            computed_frames,
        } = counts;
        Self {
            windows,
            overlap_frames,
            fallbacks,
            recovery_halves,
            recovery_failures,
            reused_frames,
            computed_frames,
        }
    }
}

#[derive(Default)]
pub enum Verdict {
    #[default]
    Empty,
    Digest(Digest),
}

impl Verdict {
    pub fn of(text: &str) -> Self {
        if text.is_empty() {
            Self::Empty
        } else {
            Self::Digest(Digest::of(text.bytes()))
        }
    }
}

impl serde::Serialize for Verdict {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Empty => serializer.serialize_str("no text"),
            Self::Digest(digest) => digest.serialize(serializer),
        }
    }
}

pub fn print(mode: &str, report: &impl serde::Serialize) -> anyhow::Result<()> {
    let mut value = serde_json::to_value(report)?;
    value["mode"] = mode.into();
    let flags = include_str!(concat!(env!("OUT_DIR"), "/rustflags"));
    value["rustflags"] = flags.replace('\x1f', " ").into();
    say!("{}", serde_json::to_string(&value)?)
}

pub fn schema() -> anyhow::Result<String> {
    use serde_json::{Value, to_value};
    use std::fmt::Write;

    let mut lua = format!(
        "-- Generated by rost-bench schema.\nreturn {{\n    versions = {{\n        driver = {DRIVER_SCHEMA},\n        kernel = {KERNEL_SCHEMA},\n        speech = {SPEECH_SCHEMA},\n        study = {STUDY_SCHEMA},\n        vad = {VAD_SCHEMA},\n        wake = {WAKE_SCHEMA},\n    }},\n"
    );
    for (name, report) in [
        ("driver", to_value(Driver::default())?),
        ("driver_pass", to_value(DriverPass::default())?),
        ("seal", to_value(Seal::default())?),
        ("group", to_value(Group::default())?),
        ("encode", to_value(Encode::default())?),
        ("kernel", to_value(Kernel::default())?),
        ("live", to_value(Live::default())?),
        ("live_pass", to_value(LivePass::default())?),
        ("prompt_case", to_value(PromptCase::default())?),
        ("mel_case", to_value(MelCase::default())?),
        ("transcribe", to_value(Transcribe::default())?),
        ("vad", to_value(Vad::default())?),
        ("wake", to_value(Wake::default())?),
        ("work", to_value(Work::default())?),
    ] {
        let Value::Object(fields) = report else {
            anyhow::bail!("expected a report object");
        };
        writeln!(lua, "    {name} = {{")?;
        for (field, value) in fields {
            // A null default marks an optional field.
            writeln!(lua, "        {field} = {},", !value.is_null())?;
        }
        lua.push_str("    },\n");
    }
    lua.push_str("}\n");
    Ok(lua)
}

#[cfg(test)]
mod tests {
    use super::Verdict;

    #[test]
    fn historical_build_names_stay_comparable() {
        let names = super::KernelLevel::ALL.map(super::build_name);
        assert!(names.starts_with(&[
            "rost-whisper, Scalar".to_owned(),
            "rost-whisper, Avx".to_owned(),
            "rost-whisper, Avx2".to_owned(),
        ]));
    }

    #[test]
    fn a_verdict_tells_no_text_from_a_digest() {
        let json = |text| serde_json::to_string(&Verdict::of(text)).expect("a verdict");
        assert_eq!(json(""), r#""no text""#);
        assert_eq!(json("foobar"), r#""85944171f73967e8""#);
    }

    #[test]
    fn the_record_counts_every_field_of_both_calls() {
        let call = roest_whisper::Work {
            windows: 1,
            overlap_frames: 2,
            fallbacks: 3,
            recovery_halves: 4,
            recovery_failures: 5,
            reused_frames: 6,
            computed_frames: 7,
        };
        let mut total = call;
        total += call;
        let work = super::Work::from(total);
        assert_eq!(work.windows, 2);
        assert_eq!(work.overlap_frames, 4);
        assert_eq!(work.fallbacks, 6);
        assert_eq!(work.recovery_halves, 8);
        assert_eq!(work.recovery_failures, 10);
        assert_eq!(work.reused_frames, 12);
        assert_eq!(work.computed_frames, 14);
    }

    #[test]
    fn lua_manifest_matches_serialized_reports() {
        assert_eq!(
            include_str!("../../../brokkr.d/bench_lib/report_schema.lua"),
            super::schema().expect("report schema"),
            "regenerate brokkr.d/bench_lib/report_schema.lua with rost-bench schema"
        );
    }
}
