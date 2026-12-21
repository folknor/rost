use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::ValueEnum;
use roest::live::{Decoders, Dictation, Settings, Source, Update};
use roest::transcribe::{Cleaner, policy};
use roest_whisper::{
    BeamWidth, Cancel, Engine, EngineOptions, Language, Positions, TranscribeOptions,
};

use super::align::{Counts, compare, reference};
use crate::cli::{Cache, Switch};
use crate::corpus;

#[derive(clap::Args)]
pub struct Args {
    /// Folder containing fasit.json and the 16 kHz mono PCM-16 WAV clips
    #[arg(long)]
    folder: PathBuf,
    /// Model file supported by roest-whisper. Repeat to compare models
    #[arg(long, required = true)]
    model: Vec<PathBuf>,
    /// Text the model reads before the speech. Repeat to compare prompts on one loaded model; an
    /// empty one is the run without. None given means only the run without
    #[arg(long)]
    prompt: Vec<String>,
    /// A Silero VAD model. With it each clip is one dictation through `roest::live::Dictation`,
    /// the driver røst runs: in its pieces, without the parts it leaves out, cleaned as røst types
    /// it. Needs --clean, since røst types nothing else
    #[arg(long, requires = "clean")]
    live: Option<PathBuf>,
    /// Score the text røst types: without known hallucinations and repetition loops, and
    /// decoded again with full context where there is more text than fits in the audio
    #[arg(long)]
    clean: bool,
    /// Beams to search with. 1 is greedy decoding
    #[arg(long, default_value_t = policy::DEFAULT_BEAM)]
    beam: BeamWidth,
    /// Extra 20 ms positions after the remaining audio, capped by the 30 s window
    #[arg(long, default_value_t = policy::CONTEXT_MARGIN)]
    margin: Positions,
    /// Whether to decode a bad window again at higher temperatures, as røst does
    #[arg(long, default_value = "on")]
    fallback: Switch,
    /// The storage of the audio's keys and values
    #[arg(long, default_value = "f32")]
    audio_cache: Cache,
}

fn name(value: &impl ValueEnum) -> String {
    value
        .to_possible_value()
        .map_or_else(String::new, |v| v.get_name().to_owned())
}

/// The options of one prompt's run, from the command line.
fn run_options(args: &Args, prompt: String, language: Language) -> TranscribeOptions {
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
    fn print(self, label: &str) {
        println!(
            "{label}: {} wrong, {} missing, {} invented",
            self.wrong, self.missing, self.invented
        );
    }
}

pub fn run(args: &Args) -> Result<()> {
    let (key, language) = corpus::load(&args.folder)?;
    println!("Language: {}", key.language);
    println!(
        "Beam {}, fallback {}, audio cache {}, margin {}",
        args.beam,
        name(&args.fallback),
        name(&args.audio_cache),
        args.margin
    );
    // Verify once and reuse the decoded corpus across every model and prompt.
    let clips = key
        .clips
        .iter()
        .map(|clip| {
            let samples = corpus::load_clip(&args.folder, clip)?;
            let reference = reference(clip)
                .with_context(|| format!("invalid answer for {}", clip.file.display()))?;
            Ok((clip, samples, reference))
        })
        .collect::<Result<Vec<_>>>()?;

    let silero = match &args.live {
        Some(path) => Some(match roest::vad::Silero::load(path) {
            Err(error @ roest::vad::Error::Io { .. }) => return Err(error.into()),
            result => result.with_context(|| format!("cannot load {}", path.display()))?,
        }),
        None => None,
    };
    let prompts = if args.prompt.is_empty() {
        vec![String::new()]
    } else {
        args.prompt.clone()
    };
    for model in &args.model {
        println!("\nModel: {}", model.display());
        let engine = if clips.is_empty() {
            None
        } else {
            let options = EngineOptions {
                audio_cache: args.audio_cache.into(),
                ..EngineOptions::default()
            };
            let loaded = Engine::load(model, &options)
                .with_context(|| format!("cannot load {}", model.display()))?;
            println!("Whisper compute {}", loaded.compute());
            Some(Arc::new(loaded))
        };
        for prompt in &prompts {
            println!("\nPrompt: {prompt:?}");
            let mut total = Counts::default();
            let Some(engine) = &engine else {
                total.print("Total (0 clips)");
                continue;
            };
            let raw = run_options(args, prompt.clone(), language);
            let how = match &silero {
                Some(silero) => How::Live(
                    silero,
                    Arc::new(Decoders::new(Arc::clone(engine), raw, false)?),
                ),
                None if args.clean => How::Clean(Cleaner::new(engine, raw)?),
                None => How::Raw(engine.prepare_options(raw)?),
            };
            for (clip, samples, reference) in &clips {
                let transcript = transcribe(engine, &how, samples)
                    .with_context(|| format!("cannot transcribe {}", clip.file.display()))?;
                let counts = compare(reference, &transcript, &clip.ignore);
                counts.print(&clip.file.display().to_string());
                println!(
                    "  Answer:     {:?}\n  Transcript: {transcript:?}",
                    clip.text
                );
                total = total.add(counts);
            }
            total.print(&format!("Total ({} clips)", clips.len()));
        }
    }
    Ok(())
}

/// How a clip becomes text.
enum How<'a> {
    /// One whole decode, as the model wrote it.
    Raw(roest_whisper::PreparedOptions),
    /// One whole decode, cleaned as røst cleans a piece.
    Clean(Cleaner),
    /// One dictation through the driver røst runs: its pieces, cleaned.
    Live(&'a roest::vad::Silero, Arc<Decoders>),
}

/// One clip, whole or as røst types a dictation of it.
fn transcribe(engine: &Engine, how: &How<'_>, samples: &[f32]) -> Result<String> {
    let never = Cancel::never();
    Ok(match how {
        How::Raw(options) => engine
            .transcribe(samples, options, never)?
            .transcript
            .text(),
        How::Clean(cleaner) => cleaner.transcribe(engine, samples, never, &mut |_| {})?,
        How::Live(silero, decoders) => {
            let source = Source::Whole {
                vad: silero.stream(),
                threshold: roest::vad::Threshold::default(),
            };
            let (mut dictation, updates) =
                Dictation::start(source, Arc::clone(decoders), Settings::default());
            // Read the updates while the clip goes in, so that they never pile up.
            let mut text = None;
            let mut abandoned = None;
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    dictation.feed(samples);
                    dictation.end_of_input();
                });
                for update in &updates {
                    match update {
                        Update::Done { text: done, .. } => text = Some(done.render("[...]")),
                        Update::Abandoned { reason, .. } => abandoned = Some(reason),
                        _ => {}
                    }
                }
            });
            dictation.join();
            if let Some(reason) = abandoned {
                anyhow::bail!("abandoned: {reason}");
            }
            text.context("the dictation never ended")?
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn score_fits_each_window_with_the_requested_margin() {
        let parse = |extra: &[&str]| {
            let args = ["rost-bench", "score", "--folder", ".", "--model", "model"];
            let cli = crate::Cli::parse_from(args.iter().chain(extra));
            let crate::Command::Score(args) = cli.command else {
                panic!("expected score");
            };
            run_options(&args, String::new(), policy::LANGUAGE)
        };
        let defaults = parse(&[]);
        assert_eq!(defaults, crate::cli::live_options());
        let shorter = parse(&["--margin", "50", "--beam", "1", "--fallback", "off"]);
        assert!(shorter.fallback.as_slice().is_empty());
        assert_eq!(shorter.beam, BeamWidth::GREEDY);
        assert_eq!(shorter.audio_context, policy::fit(Positions::new(50)));
    }
}
