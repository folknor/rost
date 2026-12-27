use std::borrow::Cow;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use roest::live::{Decoders, Dictation, Settings, Source, Update};
use roest::transcribe::{Cleaner, policy};
use roest::vad::{Frames, Silero, Threshold};
use roest_whisper::{
    BeamWidth, Cancel, Engine, EngineOptions, Language, Positions, Prompt, SAMPLE_RATE,
    TranscribeOptions,
};

use super::align::{Counts, Reference};
use super::quiet::Quiet;
use crate::cli::{self, Cache, Switch, Tail};
use crate::corpus::{self, Clip};
use crate::live::complete_text;
use crate::out::say;
use crate::report;

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    kernels: cli::Kernels,
    /// Print prompts, answers and transcripts alongside the counts
    #[arg(long)]
    show_text: bool,
    /// Folder containing fasit.json and the 16 kHz mono PCM-16 WAV clips
    #[arg(long)]
    folder: PathBuf,
    /// Model file supported by roest-whisper. Repeat to compare models
    #[arg(long, required = true)]
    model: Vec<PathBuf>,
    /// Text the model reads before the speech. Repeat to compare prompts on one loaded model; an
    /// empty one is the run without. Omit both --prompt and --word for no prompt
    #[arg(long)]
    prompt: Vec<String>,
    /// One vocabulary entry as in the `[stt]` configuration. Repeat for more entries in the same prompt
    #[arg(long, conflicts_with = "prompt")]
    word: Vec<String>,
    /// Speech threshold for --live, above zero and at most one
    #[arg(long, requires = "live", value_parser = speech_threshold)]
    speech_threshold: Option<Threshold>,
    /// A Silero VAD model. With it each clip is one dictation through `roest::live::Dictation`,
    /// the driver røst runs: in its pieces, without the parts it leaves out, cleaned as røst types
    /// it. Needs --clean, since røst types nothing else
    #[arg(long, requires = "clean", conflicts_with = "tail")]
    live: Option<PathBuf>,
    /// Score the text røst types: without known hallucinations and repetition loops, and
    /// decoded again with full context where there is more text than fits in the audio
    #[arg(long)]
    clean: bool,
    /// Beams to search with. 1 is greedy decoding
    #[arg(long, default_value_t = policy::DEFAULT_BEAM)]
    beam: BeamWidth,
    /// Extra 20 ms positions after the remaining audio, capped by the 30 s window
    #[arg(long, default_value_t = policy::CONTEXT_MARGIN, value_parser = cli::margin)]
    margin: Positions,
    /// Whether to decode a bad window again at higher temperatures, as røst does
    #[arg(long, default_value = "on")]
    fallback: Switch,
    /// The storage of the audio's keys and values
    #[arg(long, default_value = "f32")]
    audio_cache: Cache,
    /// Score clips joined to exactly this many seconds, in place of the clips by themselves. Repeat
    /// for more lengths. One joined clip starts at each clip that has an answer, and digital silence
    /// between the clips, a second at most, makes up the length
    #[arg(long)]
    join: Vec<f64>,
    /// When a full window ends early, so as not to leave a short remainder. Repeat to compare on one
    /// loaded model. None given means the engine's default
    #[arg(long)]
    tail: Vec<Tail>,
    /// End every clip this many detector frames of 32 ms after its last frame that is not clearly
    /// quiet, with room sound from the folder's clips where it is shorter. After 62 the listener has
    /// ended a dictation too, since it also counts unsure frames as silence. Repeat to compare on one
    /// loaded model
    #[arg(long, requires = "live", conflicts_with = "join")]
    quiet: Vec<usize>,
}

fn speech_threshold(text: &str) -> Result<Threshold> {
    // As in the program, check the range before rounding to detector precision.
    let value: f64 = text.parse()?;
    ensure!(value <= 1.0, "speech threshold must be at most one");
    #[allow(clippy::cast_possible_truncation)]
    Ok(Threshold::new(value as f32)?)
}

fn prompts(args: &Args) -> Result<Vec<Option<Prompt>>> {
    if args.prompt.is_empty() {
        return Ok(vec![roest::transcribe::vocabulary(&args.word)?]);
    }
    args.prompt
        .iter()
        .map(|text| Ok(roest::transcribe::raw_prompt(text)?))
        .collect()
}

/// Something to transcribe, and what is right for it.
struct Item {
    name: String,
    answer: String,
    samples: Vec<f32>,
    reference: Reference,
}

/// Clips in the order of the key, starting at each in turn and going round, as many as fit in
/// `length` samples. A start whose clips would need longer silences is left out.
fn joined(clips: &[(&Clip, Vec<f32>)], length: usize) -> Result<Vec<Item>> {
    let mut items = Vec::new();
    for first in 0..clips.len() {
        let mut left = length;
        let chosen: Vec<_> = clips
            .iter()
            .cycle()
            .skip(first)
            .take(clips.len())
            .map_while(|clip| {
                left = left.checked_sub(clip.1.len())?;
                Some(clip)
            })
            .collect();
        let gaps = chosen.len().saturating_sub(1);
        if gaps == 0 || left > gaps.saturating_mul(SAMPLE_RATE) {
            continue;
        }
        let mut samples = Vec::with_capacity(length);
        for (i, (_, clip)) in chosen.iter().enumerate() {
            if i > 0 {
                // The first gaps take what does not divide evenly.
                let gap = left / gaps + usize::from(i <= left % gaps);
                samples.resize(samples.len() + gap, 0.0);
            }
            samples.extend_from_slice(clip);
        }
        let texts: Vec<_> = chosen.iter().map(|(clip, _)| clip.text.as_str()).collect();
        items.push(Item {
            name: format!(
                "{} and {gaps} more, {} samples",
                chosen[0].0.file,
                samples.len()
            ),
            answer: texts.join(" "),
            samples,
            reference: Reference::joined(chosen.iter().map(|(clip, _)| *clip))?,
        });
    }
    Ok(items)
}

/// Every clip by itself, or joined with `--join`.
fn items(args: &Args, clips: &[Clip]) -> Result<Vec<Item>> {
    ensure!(!clips.is_empty(), "fasit.json contains no clips");
    let clips = clips
        .iter()
        .map(|clip| {
            let samples = corpus::load_clip(&args.folder, clip)?;
            let reference = Reference::new(clip)
                .with_context(|| format!("invalid answer for {}", clip.file))?;
            Ok((clip, samples, reference))
        })
        .collect::<Result<Vec<_>>>()?;
    if args.join.is_empty() {
        return Ok(clips
            .into_iter()
            .map(|(clip, samples, reference)| Item {
                name: clip.file.to_string(),
                answer: clip.text.clone(),
                samples,
                reference,
            })
            .collect());
    }
    let spoken: Vec<_> = clips
        .into_iter()
        .filter(|(clip, ..)| !clip.text.is_empty())
        .map(|(clip, samples, _)| (clip, samples))
        .collect();
    let mut items = Vec::new();
    for &seconds in &args.join {
        let length = cli::sample_count(seconds)?;
        let matching = joined(&spoken, length)?;
        say!(
            "Join {seconds} s ({length} samples): {} of {} starts fit",
            matching.len(),
            spoken.len()
        )?;
        ensure!(!matching.is_empty(), "no joins fit {seconds} s");
        items.extend(matching);
    }
    Ok(items)
}

fn name(value: &impl ValueEnum) -> String {
    value
        .to_possible_value()
        .map_or_else(String::new, |v| v.get_name().to_owned())
}

/// The options of one prompt's run, from the command line.
fn run_options(args: &Args, prompt: Option<Prompt>, language: Language) -> TranscribeOptions {
    policy::Policy {
        language,
        beam: args.beam,
        prompt,
        fallback: args.fallback.into(),
        audio_context: policy::fit(args.margin),
    }
    .options()
}

impl Counts {
    fn print(self, label: &str) -> Result<()> {
        say!(
            "{label}: {} wrong, {} missing, {} invented",
            self.wrong,
            self.missing,
            self.invented
        )
    }
}

fn print_comparison(show: bool, prompt: &str, answer: &str, transcript: &str) -> Result<()> {
    if show {
        say!("  Prompt: {prompt:?}\n  Answer: {answer:?}\n  Transcript: {transcript:?}")?;
    }
    Ok(())
}

pub fn run(args: &Args) -> Result<()> {
    // Check the byte budget before reading the corpus or loading a model.
    let prompts = prompts(args)?;
    let key = corpus::load(&args.folder)?;
    say!("Language: {}", key.language)?;
    say!(
        "Beam {}, fallback {}, audio cache {}, margin {}",
        args.beam,
        name(&args.fallback),
        name(&args.audio_cache),
        args.margin
    )?;
    // Verify once and reuse the decoded corpus across every model and prompt.
    let clips = items(args, &key.clips)?;
    let tails: Vec<_> = if args.tail.is_empty() {
        vec![None]
    } else {
        args.tail.iter().copied().map(Some).collect()
    };

    let silero = args.live.as_deref().map(Silero::load).transpose()?;
    let ends = match &silero {
        Some(silero) if !args.quiet.is_empty() => ends(args, silero, &clips)?,
        _ => vec![End {
            quiet: None,
            clips: clips.iter().map(|clip| Cow::from(&clip.samples)).collect(),
        }],
    };
    for model in &args.model {
        say!("\nModel: {}", model.display())?;
        let options = EngineOptions {
            audio_cache: args.audio_cache.into(),
            ..EngineOptions::default()
        };
        let mut engine = Arc::new(args.kernels.load(model, &options)?);
        say!("Whisper compute {}", report::compute(&engine))?;
        if args.kernels.experiment != roest_whisper::bench::Experiment::default() {
            say!("Experiment {}", args.kernels.experiment)?;
        }
        for (((index, prompt), tail), end) in prompts
            .iter()
            .enumerate()
            .flat_map(|entry| tails.iter().map(move |tail| (entry, tail)))
            .flat_map(|run| ends.iter().map(move |end| (run, end)))
        {
            say!("\nPrompt {}", index + 1)?;
            if let Some(quiet) = end.quiet {
                say!("Quiet at the end: {} frames", quiet.get())?;
            }
            if let Some(tail) = tail {
                // The decoders of the run before are gone, and with them the other owners.
                tail.set(Arc::get_mut(&mut engine).context("the engine is still in use")?);
                say!("Tail: {}", name(tail))?;
            }
            let mut total = Counts::default();
            let engine = &engine;
            let raw = run_options(args, prompt.clone(), key.language);
            let how = match &silero {
                Some(silero) => How::Live(
                    silero,
                    args.speech_threshold.unwrap_or_default(),
                    Arc::new(Decoders::new(Arc::clone(engine), raw, None)?),
                ),
                None if args.clean => How::Clean(Cleaner::new(engine, raw)?),
                None => How::Raw(engine.prepare_options(raw)?),
            };
            for (item, samples) in clips.iter().zip(&end.clips) {
                let transcript = transcribe(engine, &how, samples)
                    .with_context(|| format!("cannot transcribe {}", item.name))?;
                let counts = item.reference.score(&transcript);
                counts.print(&item.name)?;
                print_comparison(
                    args.show_text,
                    prompt.as_ref().map_or("", Prompt::as_str),
                    &item.answer,
                    &transcript,
                )?;
                total += counts;
            }
            total.print(&format!("Total ({} clips)", clips.len()))?;
        }
    }
    Ok(())
}

/// The clips with one length of quiet at the end, or as they are.
struct End<'a> {
    quiet: Option<Frames>,
    clips: Vec<Cow<'a, [f32]>>,
}

/// The clips with each length of `--quiet`.
fn ends<'a>(args: &Args, silero: &Silero, clips: &[Item]) -> Result<Vec<End<'a>>> {
    let threshold = args.speech_threshold.unwrap_or_default();
    let mut found = Vec::new();
    for clip in clips {
        let quiet =
            Quiet::find(silero, threshold, &clip.samples).with_context(|| clip.name.clone())?;
        say!(
            "{}: {} frames of quiet at the end, {}",
            clip.name,
            quiet.own.get(),
            if quiet.borrows() {
                "more from another clip"
            } else {
                "more from itself"
            }
        )?;
        found.push((clip, quiet));
    }
    // The clips of a folder are from the same rooms.
    let rooms = found.iter().map(|(_, quiet)| &quiet.room);
    let room = rooms.max_by_key(|room| room.len()).context("no clips")?;
    ensure!(
        !room.is_empty(),
        "no clip has room sound to end the others with"
    );
    Ok(args
        .quiet
        .iter()
        .map(|&length| {
            let length = Frames::new(length);
            let end = |(clip, quiet): &(&Item, Quiet)| quiet.end(&clip.samples, length, room);
            End {
                quiet: Some(length),
                clips: found.iter().map(|clip| Cow::from(end(clip))).collect(),
            }
        })
        .collect())
}

/// How a clip becomes text.
enum How<'a> {
    /// One whole decode, as the model wrote it.
    Raw(roest_whisper::PreparedOptions),
    /// One whole decode, cleaned as røst cleans a piece.
    Clean(Cleaner),
    /// One dictation through the driver røst runs: its pieces, cleaned.
    Live(&'a Silero, Threshold, Arc<Decoders>),
}

/// One clip, whole or as røst types a dictation of it.
fn transcribe(engine: &Engine, how: &How<'_>, samples: &[f32]) -> Result<String> {
    let never = Cancel::never();
    Ok(match how {
        How::Raw(options) => engine
            .transcribe(samples, options, never)?
            .transcript
            .text(),
        How::Clean(cleaner) => {
            cleaner
                .transcribe(engine, samples, never, &mut cli::report_retry)?
                .text
        }
        How::Live(silero, threshold, decoders) => {
            let source = Source::Whole {
                vad: silero.stream(),
                threshold: *threshold,
            };
            let mut settings = Settings::default();
            settings.notes = cli::report_job_retry;
            let mut text = None;
            let mut abandoned = None;
            Dictation::run(source, Arc::clone(decoders), settings, samples, |update| {
                match update {
                    Update::Done { text: done, .. } => text = Some(done),
                    Update::Abandoned { reason, .. } => abandoned = Some(reason),
                    _ => {}
                }
                ControlFlow::Continue(())
            })?;
            if let Some(reason) = abandoned {
                anyhow::bail!("abandoned: {reason}");
            }
            let text = text.context("the dictation never ended")?;
            complete_text(&text)?
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    #[allow(clippy::disallowed_methods)] // The child marker is local to this test binary.
    fn speech_requires_an_explicit_choice() {
        use std::process::Command;

        // Run the output branch with capture disabled so the parent sees both streams.
        if std::env::var_os("ROST_SCORE_MARKER_CHILD").is_none() {
            let output = Command::new(std::env::current_exe().expect("test executable"))
                .args(["speech_requires_an_explicit_choice", "--nocapture"])
                .env("ROST_SCORE_MARKER_CHILD", "1")
                .output()
                .expect("capture the comparison");
            assert!(output.status.success());
            for stream in [output.stdout, output.stderr] {
                assert!(!String::from_utf8_lossy(&stream).contains("SPEECH_MARKER"));
            }
            return;
        }
        let marker = "SPEECH_MARKER";
        print_comparison(false, marker, marker, marker).expect("nothing printed");
    }

    #[test]
    fn refuses_empty_comparisons() {
        let base = ["rost-bench", "score", "--folder", ".", "--model", "model"];
        let parse = |extra: &[&str]| crate::Cli::try_parse_from(base.iter().chain(extra));
        assert!(parse(&["--clean", "--live", "vad", "--tail", "off"]).is_err());
        assert!(parse(&["--quiet", "10"]).is_err());
        assert!(parse(&["--clean", "--live", "vad", "--quiet", "10", "--join", "9"]).is_err());
        let cli = parse(&[]).expect("valid arguments");
        let crate::Command::Score(args) = cli.command else {
            panic!("expected score");
        };
        assert!(items(&args, &[]).is_err());
    }

    #[test]
    fn score_accepts_a_list_or_separate_raw_prompts() {
        let base = ["rost-bench", "score", "--folder", ".", "--model", "model"];
        let parse = |extra: &[&str]| crate::Cli::try_parse_from(base.iter().chain(extra));
        let read = |extra: &[&str]| {
            let crate::Command::Score(args) = parse(extra).expect("arguments").command else {
                panic!("expected score");
            };
            prompts(&args).expect("prompts")
        };
        assert_eq!(read(&[]), [None]);
        assert_eq!(
            read(&["--word", "Horpestad", "--word", " Undheim. "]),
            read(&["--prompt", "Horpestad, Undheim."])
        );
        assert_eq!(
            read(&["--prompt", "", "--prompt", "A"]),
            [None, Prompt::new("A")]
        );
        assert!(parse(&["--prompt", "", "--word", "A"]).is_err());
        assert!(parse(&["--speech-threshold", "0.3"]).is_err());
        assert!(parse(&["--clean", "--live", "vad", "--speech-threshold", "0.3"]).is_ok());
        assert!(parse(&["--clean", "--live", "vad", "--speech-threshold", "0"]).is_err());
        assert!(
            parse(&[
                "--clean",
                "--live",
                "vad",
                "--speech-threshold",
                "1.00000001"
            ])
            .is_err()
        );
        assert!(parse(&["--margin", "65535"]).is_ok());
        assert!(parse(&["--margin", "65536"]).is_err());
    }

    #[test]
    fn score_fits_each_window_with_the_requested_margin() {
        let parse = |extra: &[&str]| {
            let args = ["rost-bench", "score", "--folder", ".", "--model", "model"];
            let cli = crate::Cli::parse_from(args.iter().chain(extra));
            let crate::Command::Score(args) = cli.command else {
                panic!("expected score");
            };
            assert_eq!(
                roest_whisper::CacheFormat::from(args.audio_cache),
                EngineOptions::default().audio_cache
            );
            run_options(&args, None, policy::LANGUAGE)
        };
        let defaults = parse(&[]);
        assert_eq!(defaults, crate::cli::live_options());
        let shorter = parse(&["--margin", "50", "--beam", "1", "--fallback", "off"]);
        assert!(shorter.fallback.as_slice().is_empty());
        assert_eq!(shorter.beam, BeamWidth::GREEDY);
        assert_eq!(shorter.audio_context, policy::fit(Positions::new(50)));
    }
}
