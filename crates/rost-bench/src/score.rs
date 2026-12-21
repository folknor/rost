use std::num::NonZeroU8;
use std::path::{Component, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use roest::live::{Decoders, Dictation, Settings, Source, Update, policy};
use roest_whisper::{Cancel, Engine, EngineOptions, Language, TranscribeOptions};
use serde::Deserialize;

use crate::settings::{self, Cache, Switch};
use crate::wav;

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
    #[arg(long, default_value_t = policy::BEAM, value_parser = settings::beam)]
    beam: NonZeroU8,
    /// Extra 20 ms positions after the remaining audio, capped by the 30 s window
    #[arg(long, default_value_t = policy::CONTEXT_MARGIN)]
    margin: u16,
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
    settings::options(
        language,
        args.beam,
        prompt,
        args.fallback,
        policy::fit(args.margin),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Key {
    language: String,
    clips: Vec<Clip>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Clip {
    file: PathBuf,
    digest: String,
    text: String,
    accept: Vec<Accept>,
    ignore: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Accept {
    span: String,
    forms: Vec<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    wrong: usize,
    missing: usize,
    invented: usize,
}

impl Counts {
    fn rank(self) -> (usize, usize) {
        let gaps = self.missing + self.invented;
        (self.wrong + gaps, gaps)
    }

    fn add(self, other: Self) -> Self {
        Self {
            wrong: self.wrong + other.wrong,
            missing: self.missing + other.missing,
            invented: self.invented + other.invented,
        }
    }

    fn print(self, label: &str) {
        println!(
            "{label}: {} wrong, {} missing, {} invented",
            self.wrong, self.missing, self.invented
        );
    }
}

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
}

// A sequence of groups, each with one or more interchangeable word sequences.
// Locate spans in the original text before punctuation can change their boundaries.
type Reference = Vec<Vec<Vec<String>>>;

fn reference(clip: &Clip) -> Result<Reference> {
    let mut spans = Vec::new();
    for accept in &clip.accept {
        ensure!(!accept.span.is_empty(), "empty accept span");
        let mut matches = clip
            .text
            .match_indices(&accept.span)
            .filter(|&(start, span)| {
                let end = start + span.len();
                !clip.text[..start].ends_with(char::is_alphanumeric)
                    && !clip.text[end..].starts_with(char::is_alphanumeric)
            });
        let (start, span) = matches.next().context("accept span is absent")?;
        ensure!(
            matches.next().is_none(),
            "accept span occurs more than once"
        );
        spans.push((start, start + span.len(), accept));
    }
    spans.sort_unstable_by_key(|&(start, _, _)| start);
    let mut groups = Vec::new();
    let mut previous = 0;
    for (start, end, accept) in spans {
        ensure!(start >= previous, "accept spans overlap");
        groups.push(vec![words(&clip.text[previous..start])]);
        groups.push(
            std::iter::once(accept.span.as_str())
                .chain(accept.forms.iter().map(String::as_str))
                .map(words)
                .collect(),
        );
        previous = end;
    }
    groups.push(vec![words(&clip.text[previous..])]);
    Ok(groups)
}

fn compare(reference: &Reference, transcript: &str, ignore: &[String]) -> Counts {
    let ignored: Vec<_> = ignore.iter().flat_map(|word| words(word)).collect();
    let mut heard = words(transcript);
    heard.retain(|word| !ignored.contains(word));
    let mut row: Vec<_> = (0..=heard.len())
        .map(|invented| Counts {
            invented,
            ..Counts::default()
        })
        .collect();

    // Run word-level edit distance along each branch from the same prefix row.
    // The cheapest alignment for each transcript prefix can continue at the join.
    for group in reference {
        let mut branches = group.iter().map(|form| align(row.clone(), form, &heard));
        if let Some(mut best) = branches.next() {
            for branch in branches {
                for (best, candidate) in best.iter_mut().zip(branch) {
                    if candidate.rank() < best.rank() {
                        *best = candidate;
                    }
                }
            }
            row = best;
        }
    }
    row[heard.len()]
}

fn align(mut row: Vec<Counts>, form: &[String], heard: &[String]) -> Vec<Counts> {
    for word in form {
        let mut diagonal = row[0];
        row[0].missing += 1;
        for (index, heard) in heard.iter().enumerate() {
            let left = row[index];
            let above = &mut row[index + 1];
            let replace = Counts {
                wrong: diagonal.wrong + usize::from(word != heard),
                ..diagonal
            };
            let delete = Counts {
                missing: above.missing + 1,
                ..*above
            };
            let insert = Counts {
                invented: left.invented + 1,
                ..left
            };
            diagonal = *above;
            *above = [replace, delete, insert]
                .into_iter()
                .min_by_key(|counts| counts.rank())
                .expect("three edit options");
        }
    }
    row
}

fn load_clip<'a>(
    folder: &std::path::Path,
    clip: &'a Clip,
) -> Result<(&'a Clip, Vec<f32>, Reference)> {
    let name = clip.file.display();
    ensure!(
        matches!(
            clip.file.components().collect::<Vec<_>>().as_slice(),
            [Component::Normal(_)]
        ),
        "expected a WAV file name, got {name}"
    );
    let path = folder.join(&clip.file);
    let bytes = std::fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
    let actual = crate::digest::digest(bytes.iter().copied());
    ensure!(
        actual == clip.digest,
        "digest mismatch for {name}: expected {}, got {actual}",
        clip.digest
    );
    let reference = reference(clip).with_context(|| format!("invalid answer for {name}"))?;
    let samples = wav::parse(&bytes).with_context(|| format!("cannot use {}", path.display()))?;
    Ok((clip, samples, reference))
}

pub fn run(args: &Args) -> Result<()> {
    let key_path = args.folder.join("fasit.json");
    let bytes =
        std::fs::read(&key_path).with_context(|| format!("cannot read {}", key_path.display()))?;
    let key: Key = serde_json::from_slice(&bytes)
        .with_context(|| format!("cannot parse {}", key_path.display()))?;

    let language = key
        .language
        .parse::<Language>()
        .with_context(|| format!("invalid language in {}", key_path.display()))?;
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
        .map(|clip| load_clip(&args.folder, clip))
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
                None if args.clean => How::Clean(
                    roest::live::filter::Cleaner::new(engine, &raw)?,
                    engine.prepare_options(raw)?,
                ),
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
    Clean(roest::live::filter::Cleaner, roest_whisper::PreparedOptions),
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
        How::Clean(cleaner, options) => {
            cleaner.transcribe(engine, samples, options, never, &mut |_| {})?
        }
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
        assert_eq!(defaults, settings::live_options());
        let shorter = parse(&["--margin", "50", "--beam", "1", "--fallback", "off"]);
        assert!(shorter.fallback_temperatures.is_empty());
        assert_eq!(shorter.search, roest_whisper::Search::Greedy);
        assert_eq!(shorter.audio_context, policy::fit(50));
    }

    fn score(json: &str, transcript: &str) -> Counts {
        let clip: Clip = serde_json::from_str(json).expect("valid synthetic clip");
        compare(
            &reference(&clip).expect("valid spans"),
            transcript,
            &clip.ignore,
        )
    }

    #[test]
    fn accepted_spans_combine_and_keep_the_original() {
        let clip = r#"{
            "file":"synthetic.wav","digest":"unused",
            "text": "Brygga åpner klokka ni. Prisen er tre komma sju.",
            "accept": [
                {"span": "tre komma sju", "forms": ["3,7"]},
                {"span": "klokka ni", "forms": ["9.00", "ni"]}
            ],
            "ignore": ["eh"]
        }"#;
        for transcript in [
            "Eh, brygga åpner 9.00\nprisen er 3,7",
            "BRYGGA ÅPNER\u{a0}ni prisen er tre komma sju.",
            "brygga åpner klokka ni prisen er 3,7",
        ] {
            assert_eq!(score(clip, transcript), Counts::default());
        }
    }

    #[test]
    fn separates_the_three_edits() {
        let clip = r#"{"file":"synthetic.wav","digest":"unused","text":"a b c d e f","accept":[],"ignore":[]}"#;
        assert_eq!(
            score(clip, "a x c e f z"),
            Counts {
                wrong: 1,
                missing: 1,
                invented: 1
            }
        );
    }

    #[test]
    fn silence_counts_all_words_after_ignores_as_inventions() {
        let clip =
            r#"{"file":"synthetic.wav","digest":"unused","text":"","accept":[],"ignore":["eh"]}"#;
        assert_eq!(
            score(clip, "EH! noe nytt"),
            Counts {
                invented: 2,
                ..Counts::default()
            }
        );
    }
}
