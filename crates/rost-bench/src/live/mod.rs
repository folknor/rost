//! Replays recordings through `roest::live::Dictation`, the driver røst and every other consumer
//! runs, as if they were spoken now, on a clock of audio time.
//!
//! The whole recording is one dictation, with no wake word. One thread delivers the frames on time
//! while the driver's own worker transcribes, so the driver can interrupt work made stale by
//! a cut or the end, exactly as it does for røst. `--slowdown` makes the audio arrive that many
//! times faster than real time, so that every job takes that many times longer on the clock, to
//! estimate a slower machine. The preview margin and wait can vary independently. Another thread
//! does nothing but take the updates, which are timed by when the driver sent them.
//! The final text is what røst would type.
//!
//! With `--json` it replays one recording `--passes` times and prints one JSON object of
//! measurements, with a digest of the final text in place of the text, for `brokkr bench live`.

use std::num::{NonZeroU16, NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use roest::live::{Decoders, PreviewPolicy};
use roest::transcribe::FinalText;
use roest::vad::{Frames, Silero};
use roest::wav;
use roest_whisper::{Engine, EngineOptions, Positions};

mod clock;
mod screen;

use self::{
    clock::{ClockTime, Slowdown, replay},
    screen::Change,
};
use crate::cli;
use crate::out::say;
use crate::report as reports;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    model: PathBuf,
    /// The Silero VAD model
    #[arg(long)]
    silero: PathBuf,
    /// 16 kHz mono PCM-16 WAV files
    #[arg(long, required = true)]
    recording: Vec<PathBuf>,
    /// Threads for the engine
    #[arg(long)]
    threads: NonZeroU16,
    /// How many times faster than real time the audio arrives, 1 to 100
    #[arg(long, value_parser = Slowdown::parse)]
    slowdown: Slowdown,
    /// Generate tentative text during replay
    #[arg(long, default_value = "on")]
    previews: cli::Switch,
    /// Silence after preview audio in 20 ms encoder positions
    #[arg(long)]
    preview_margin: u16,
    /// Wait for agreement in 32 ms detector frames, 0 to show every guess
    #[arg(long)]
    preview_wait: u16,
    /// Print each update's text
    #[arg(long, conflicts_with = "json")]
    show_text: bool,
    /// Print JSON measurements for one recording. Stored digests link equal final transcripts
    /// across runs and let readers check guesses.
    #[arg(long)]
    json: bool,
    /// How many times to replay each recording
    #[arg(long)]
    passes: NonZeroU32,
}

/// One replay of a recording.
struct Replay {
    length: ClockTime,
    // Keep every change for gap and age statistics after replay. We choose the
    // recordings and pass counts ourselves, so the memory cost is small on our runs.
    changes: Vec<Change>,
    /// When the final text was there.
    done: ClockTime,
    /// Time spent in jobs, on this machine.
    busy: Duration,
    /// The same on the clock, where jobs take longer by the slowdown.
    busy_on_clock: ClockTime,
    last_job: ClockTime,
    work: roest_whisper::Work,
    jobs: usize,
    cancelled: usize,
    pieces: usize,
    text: String,
}

impl Replay {
    /// The changes while audio still arrives.
    fn live(&self) -> Vec<&Change> {
        self.changes
            .iter()
            .filter(|u| u.at <= self.length)
            .collect()
    }

    fn gaps(&self) -> Vec<ClockTime> {
        self.live().windows(2).map(|w| w[1].at - w[0].at).collect()
    }

    fn ages(&self) -> Vec<ClockTime> {
        self.live()
            .iter()
            .filter_map(|u| u.shown_to.map(|shown| u.at - shown))
            .collect()
    }

    fn withdrawals(&self) -> usize {
        self.live().iter().filter(|u| u.withdrawn).count()
    }
}

pub fn run(args: &Args) -> Result<()> {
    let engine = Engine::load(
        &args.model,
        &EngineOptions {
            threads: Some(NonZeroUsize::from(args.threads)),
            ..EngineOptions::default()
        },
    )?;
    let silero = Silero::load(&args.silero)?;
    let previews = (args.previews == cli::Switch::On).then_some(PreviewPolicy {
        margin: Positions::new(usize::from(args.preview_margin)),
        agreement: Frames::new(usize::from(args.preview_wait)),
    });
    let decoders = Decoders::new(Arc::new(engine), cli::live_options(), previews)?;
    let decoders = Arc::new(decoders);
    if args.json {
        return json_report(args, &decoders, &silero);
    }
    say!(
        "model {}, slowdown {}, whole recording, previews {}, margin {} positions, wait {} frames, compute {}",
        args.model.display(),
        args.slowdown.get(),
        if args.previews == cli::Switch::On {
            "on"
        } else {
            "off"
        },
        args.preview_margin,
        args.preview_wait,
        reports::compute(decoders.engine()),
    )?;
    for path in &args.recording {
        let samples = wav::read(path)?;
        for pass in 1..=args.passes.get() {
            let replay = replay(args.slowdown, args.show_text, &decoders, &silero, &samples)
                .with_context(|| format!("pass {pass} of {}", path.display()))?;
            report(path, &replay)?;
            if args.show_text {
                say!("  final: {:?}", replay.text)?;
            }
        }
    }
    Ok(())
}

fn json_report(args: &Args, decoders: &Arc<Decoders>, silero: &Silero) -> Result<()> {
    let [path] = args.recording.as_slice() else {
        anyhow::bail!("--json takes one recording");
    };
    let samples = wav::read(path)?;
    // The clock can land between microseconds. Round these observations,
    // while crate::report::micros counts whole ticks of a Duration.
    let micros = |seconds: f64| (seconds * 1e6).round();
    let on_clock = |time: ClockTime| micros(time.seconds());
    let mut passes = Vec::new();
    let mut text: Option<String> = None;
    for pass in 1..=args.passes.get() {
        let replay = replay(args.slowdown, false, decoders, silero, &samples)
            .with_context(|| format!("pass {pass}"))?;
        // The pieces are cut by the detector alone, so the final text does not depend on timing.
        if let Some(text) = &text {
            ensure!(
                *text == replay.text,
                "pass {pass} gave a different final text than pass 1"
            );
        }
        let (mut gaps, mut ages) = (replay.gaps(), replay.ages());
        passes.push(reports::LivePass {
            jobs: replay.jobs,
            work: replay.work.into(),
            cancelled: replay.cancelled,
            busy_us: micros(replay.busy.as_secs_f64()),
            updates: replay.live().len(),
            first_update_us: replay.live().first().map(|u| on_clock(u.at)),
            gap_median_us: median(&mut gaps).map(on_clock),
            gap_max_us: max(&gaps).map(on_clock),
            age_median_us: median(&mut ages).map(on_clock),
            age_max_us: max(&ages).map(on_clock),
            final_after_end_us: on_clock(replay.done - replay.length),
            pieces: replay.pieces,
            withdrawals: replay.withdrawals(),
            words_erased: replay.live().iter().map(|u| u.erased).sum::<usize>(),
            max_erased: replay.live().iter().map(|u| u.erased).max().unwrap_or(0),
            revisions: replay.live().iter().filter(|u| u.erased > 0).count(),
        });
        text.get_or_insert(replay.text);
    }
    let text = text.unwrap_or_default();
    let report = reports::Live {
        report_schema: reports::SPEECH_SCHEMA,
        build: reports::build(decoders.engine()),
        threads_requested: usize::from(args.threads.get()),
        threads_used: decoders.engine().threads(),
        slowdown: args.slowdown.get(),
        previews: Some(args.previews == cli::Switch::On),
        preview_margin: args.preview_margin,
        preview_wait: args.preview_wait,
        samples: samples.len(),
        passes,
        text: reports::Verdict::of(&text),
    };
    let mode = match args.previews {
        cli::Switch::On => "whole-previews",
        cli::Switch::Off => "whole-finals",
    };
    reports::print(mode, &report)
}

fn report(path: &Path, replay: &Replay) -> Result<()> {
    let (mut gaps, mut ages) = (replay.gaps(), replay.ages());
    let live = replay.live();
    let seconds = |time: Option<ClockTime>| time.map_or(f64::NAN, ClockTime::seconds);
    let first = seconds(live.first().map(|u| u.at));
    say!(
        "{}: {:.1} s, {} jobs ({} cancelled), {} updates while speaking, first at {first:.2} s\n\
         gap median {:.2} max {:.2} s, age of newest shown audio median {:.2} max {:.2} s\n\
         final {:.2} s after the end, busy {:.0}%, {} pieces, {} withdrawals",
        path.display(),
        replay.length.seconds(),
        replay.jobs,
        replay.cancelled,
        live.len(),
        seconds(median(&mut gaps)),
        seconds(max(&gaps)),
        seconds(median(&mut ages)),
        seconds(max(&ages)),
        (replay.done - replay.length).seconds(),
        100.0 * replay.busy_on_clock.seconds()
            / replay
                .done
                .max(replay.length)
                .max(replay.last_job)
                .seconds(),
        replay.pieces,
        replay.withdrawals(),
    )
}

/// The text of a dictation without gaps. A failed piece leaves no words, so measuring one that has
/// it would count the failure as silence.
pub fn complete_text(text: &FinalText) -> Result<String> {
    if let Some((i, error)) = text.failures().next() {
        anyhow::bail!("piece {i} failed to transcribe: {error}");
    }
    Ok(text.render(""))
}

/// The time in the middle. Of an even number, the longer of the two there, so that it is always
/// one that was observed.
fn median(times: &mut [ClockTime]) -> Option<ClockTime> {
    times.sort_by(|a, b| a.seconds().total_cmp(&b.seconds()));
    times.get(times.len() / 2).copied()
}

fn max(times: &[ClockTime]) -> Option<ClockTime> {
    times.iter().copied().reduce(ClockTime::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brokkr refuses a value before it builds anything, and the script checks what is reported.
    #[test]
    fn the_bench_takes_the_same_slowdowns() {
        let config = include_str!("../../../../brokkr.d/bench.toml");
        let config: toml::Table = toml::from_str(config).expect("bench config");
        let slowdown = &config["bench_params"]["replay"]["slowdown"];
        let limit = |name: &str| slowdown[name].as_integer().expect(name);
        for (text, taken) in [
            (format!("{}.9", limit("min") - 1), false),
            (limit("min").to_string(), true),
            (limit("max").to_string(), true),
            (format!("{}.1", limit("max")), false),
        ] {
            assert_eq!(Slowdown::parse(&text).is_ok(), taken, "{text}");
        }
        let script = include_str!("../../../../brokkr.d/bench_lib/report.lua");
        let bound = format!("value >= {} and value <= {}", limit("min"), limit("max"));
        assert!(script.contains(&bound), "{bound}");
    }

    #[test]
    fn the_median_is_an_observed_time() {
        let median_of = |samples: &[usize]| {
            let mut times: Vec<_> = samples.iter().copied().map(ClockTime::of_audio).collect();
            median(&mut times)
        };
        let time = |samples| Some(ClockTime::of_audio(samples));
        assert_eq!(median_of(&[]), None);
        assert_eq!(median_of(&[5]), time(5));
        assert_eq!(median_of(&[7, 3]), time(7));
        assert_eq!(median_of(&[9, 1, 4, 2]), time(4));
    }

    #[test]
    fn a_failed_piece_is_not_silence() {
        use roest::transcribe::PieceText;
        let failed = || {
            PieceText::Failed(Arc::new(roest_whisper::Error::Scores {
                window_start: roest_whisper::Frames::ZERO,
                step: 0,
                row: 0,
            }))
        };
        let said = |text: &str| PieceText::Text(text.into());
        let complete = |pieces| complete_text(&FinalText { pieces }).ok();
        assert_eq!(complete(vec![]).as_deref(), Some(""));
        assert_eq!(complete(vec![said("")]).as_deref(), Some(""));
        assert_eq!(
            complete(vec![said("Hei"), said("du")]).as_deref(),
            Some("Hei du")
        );
        assert_eq!(complete(vec![said("Hei"), failed(), said("du")]), None);
        assert_eq!(complete(vec![failed()]), None);
    }
}
