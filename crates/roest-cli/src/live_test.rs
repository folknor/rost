//! `rost live-test`: listen on the microphone like røst does, and show what it
//! hears instead of typing it. The wake word turns the light on, the text fills
//! in while you speak, and the end of the dictation rings and "submits".
//!
//! The listener decides when a dictation starts and ends, exactly as in the
//! main loop. The text shown while speaking comes from `roest::live`, read from
//! the listener's own recording, with its jobs run on a worker thread.

use std::collections::VecDeque;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, TryRecvError};
use roest::live::filter::{self, Cleaner};
use roest::live::{Job, ListenerEvent, LiveListener, Snapshot};
use roest_whisper::{Cancel, Engine, EngineOptions, PreparedOptions, PreparedPreview, Transcript};

use crate::config::Config;

const GREEN: &str = "\x1b[1;32m";
const DIM: &str = "\x1b[2m";
const YELLOW: &str = "\x1b[1;33m";
const RED: &str = "\x1b[1;31m";
const RESET: &str = "\x1b[0m";
const BELL: &str = "\x07";
const ON: &str = "\u{25cf}";
const OFF: &str = "\u{25cb}";
const STOP: &str = "\u{25a0}";
const CROSS: &str = "\u{2715}";
const ENTER: &str = "\u{23ce}";
/// Where a piece failed to transcribe, as røst types it.
const GAP_MARK: &str = "[...]";

#[allow(clippy::print_stdout)]
fn say(message: std::fmt::Arguments<'_>) {
    // Stdout flushes at each newline.
    println!("{message}");
}

struct Decoders {
    engine: Engine,
    final_decode: PreparedOptions,
    preview: PreparedPreview,
    cleaner: Cleaner,
}

/// A job's text, cleaned as røst types it.
enum Outcome {
    /// The transcript still supplies the tokens of the next preview.
    Preview(Transcript, String),
    Final(String),
}

type Done = (Job, roest_whisper::Result<Outcome>);

fn worker(decoders: &Decoders, jobs: &Receiver<Job>, done: &Sender<Done>) {
    for job in jobs {
        let result = if job.is_preview() {
            job.run(
                (&decoders.engine, &decoders.final_decode),
                (&decoders.engine, &decoders.preview),
                Cancel::never(),
            )
            .map(|report| {
                let text = filter::preview_text(&report.transcript, &mut |_| {});
                Outcome::Preview(report.transcript, text)
            })
        } else {
            decoders
                .cleaner
                .final_text(
                    &job,
                    &decoders.engine,
                    &decoders.final_decode,
                    Cancel::never(),
                    &mut crate::stt::log,
                )
                .map(Outcome::Final)
        };
        if done.send((job, result)).is_err() {
            return;
        }
    }
}

/// The live text of every dictation, and the one job out at a time.
struct Text {
    live: LiveListener,
    busy: bool,
    jobs: Sender<Job>,
    done: Receiver<Done>,
    /// When each dictation still finishing ended, by id.
    ended: VecDeque<(u64, Instant)>,
}

/// The transcription thread is gone, so no more text can come.
const WORKER_GONE: &str = "the transcription thread stopped";

impl Text {
    fn collect(&mut self, block: bool) -> Result<()> {
        loop {
            let (job, result) = if block && self.busy {
                self.done.recv().context(WORKER_GONE)?
            } else {
                match self.done.try_recv() {
                    Ok(done) => done,
                    Err(TryRecvError::Empty) => return Ok(()),
                    Err(TryRecvError::Disconnected) => anyhow::bail!(WORKER_GONE),
                }
            };
            self.busy = false;
            match result {
                Ok(Outcome::Preview(transcript, text)) => {
                    self.live.apply_preview(&job, &transcript, text);
                }
                Ok(Outcome::Final(text)) => self.live.apply_final(&job, text),
                Err(_) if job.is_preview() => self.live.retry(&job),
                Err(_) => self.live.fail_final(&job),
            }
            if block {
                return Ok(());
            }
        }
    }

    fn schedule(&mut self) -> Result<()> {
        if self.busy {
            return Ok(());
        }
        if let Some(job) = self.live.job() {
            self.jobs.send(job).ok().context(WORKER_GONE)?;
            self.busy = true;
        }
        Ok(())
    }

    /// Print the final text of every dictation whose text is all there, in
    /// the order they ended. A live line on screen is left above it and drawn
    /// again below.
    fn print_finished(&mut self, display: &mut Option<Display>) {
        while let Some(finished) = self.live.pop_finished() {
            let typed = finished.live.snapshot().committed_with(GAP_MARK);
            let wait = self
                .ended
                .iter()
                .position(|&(id, _)| id == finished.dictation_id)
                .and_then(|at| self.ended.remove(at))
                .map_or(0.0, |(_, when)| when.elapsed().as_secs_f32());
            if let Some(d) = display {
                d.release();
                d.redraw();
            }
            say(format_args!(
                "{YELLOW}{BELL}ding{RESET} {DIM}(final in {wait:.2}s){RESET} dictation {}\n{ENTER}  {typed}\n",
                finished.dictation_id
            ));
        }
    }

    /// Run jobs until every dictation that is over has its final text printed.
    /// For when no more audio comes.
    fn drain(&mut self, display: &mut Option<Display>) -> Result<()> {
        loop {
            self.schedule()?;
            self.print_finished(display);
            if self.live.finished().next().is_none() {
                return Ok(());
            }
            anyhow::ensure!(self.busy, "the final text has nothing left to run");
            self.collect(true)?;
        }
    }
}

/// What is on screen of the dictation going on.
struct Display {
    shown: Snapshot,
    started: Instant,
    /// Terminal rows the live text takes up, 0 when it is not being drawn.
    rows: usize,
}

/// Columns of the terminal on stdout, 80 if it is not a terminal.
fn terminal_width() -> usize {
    let mut size = libc::winsize {
        ws_row: 0,
        ws_col: 0,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: TIOCGWINSZ writes one winsize into the struct it is given.
    let ok = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &raw mut size) } == 0;
    if ok && size.ws_col > 0 {
        usize::from(size.ws_col)
    } else {
        80
    }
}

impl Display {
    fn new() -> Self {
        Self {
            shown: Snapshot::default(),
            started: Instant::now(),
            rows: 0,
        }
    }

    /// Redraw the text so far in place of the last drawing, which may have
    /// wrapped over several terminal rows.
    #[allow(clippy::print_stdout)]
    fn show(&mut self, now: Snapshot) {
        if now.committed == self.shown.committed && now.tentative == self.shown.tentative {
            return;
        }
        let at = self.started.elapsed().as_secs_f32();
        let gap = if now.committed.is_empty() || now.tentative.is_empty() {
            ""
        } else {
            " "
        };
        let head = format!("{ON} {at:5.1}s  ");
        let length = head.chars().count()
            + now.committed.chars().count()
            + gap.len()
            + now.tentative.chars().count();
        let mut out = std::io::stdout().lock();
        self.erase(&mut out);
        // Ignore a closed terminal, like println! would not.
        write!(
            out,
            "{GREEN}{head}{RESET}{}{DIM}{gap}{}{RESET}",
            now.committed, now.tentative
        )
        .and_then(|()| out.flush())
        .ok();
        self.rows = length.div_ceil(terminal_width()).max(1);
        self.shown = now;
    }

    /// Move to the first row of the live text and clear it and everything below.
    fn erase(&mut self, out: &mut impl Write) {
        if self.rows == 0 {
            return;
        }
        let up = self.rows - 1;
        let moved = if up > 0 {
            write!(out, "\r\x1b[{up}A\x1b[J")
        } else {
            write!(out, "\r\x1b[J")
        };
        moved.ok();
        self.rows = 0;
    }

    /// Draw the text again at the next show, even if it has not changed.
    fn redraw(&mut self) {
        self.shown = Snapshot::default();
    }

    /// Leave the live text on screen and move below it, before other output.
    fn release(&mut self) {
        if self.rows > 0 {
            say(format_args!(""));
            self.rows = 0;
        }
    }
}

pub fn run(config: &Config) -> Result<()> {
    let mut audio_stream =
        crate::audio::AudioStream::start(&config.audio).context("Failed to start audio capture")?;
    let listener = crate::listener::new(
        &config.vad,
        &config.wake_word,
        config.submit_word.as_ref(),
        config.cancel_word.as_ref(),
    )?;

    let options = crate::stt::options(&config.stt)?;
    let engine = Engine::load(Path::new(&config.stt.model_path), &EngineOptions::default())
        .context("Failed to load whisper model")?;
    let decoders = Arc::new(Decoders {
        preview: Job::prepare_preview(&engine, &options)?,
        cleaner: Cleaner::new(&engine, &options)?,
        final_decode: engine.prepare_options(options)?,
        engine,
    });

    let (job_tx, job_rx) = crossbeam_channel::bounded::<Job>(1);
    let (done_tx, done_rx) = crossbeam_channel::bounded::<Done>(1);
    let worker_decoders = Arc::clone(&decoders);
    let worker = std::thread::Builder::new()
        .name("live-test-stt".into())
        .spawn(move || worker(&worker_decoders, &job_rx, &done_tx))?;

    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&shutdown);
    ctrlc::set_handler(move || {
        if flag.swap(true, Ordering::SeqCst) {
            #[allow(clippy::disallowed_methods)]
            std::process::exit(130);
        }
    })
    .context("Failed to set Ctrl+C handler")?;

    say(format_args!(
        "{DIM}{OFF} waiting for the wake word ({}). Ctrl+C to quit.{RESET}",
        config.wake_word.model
    ));
    let mut text = Text {
        live: LiveListener::new(listener),
        busy: false,
        jobs: job_tx,
        done: done_rx,
        ended: VecDeque::new(),
    };
    if let Err(e) = listen(&mut audio_stream, &shutdown, &mut text) {
        say(format_args!("{RED}{e:#}{RESET}"));
    }
    let Text { jobs, done, .. } = text;
    drop(jobs);
    drop(done);
    if worker.join().is_err() {
        say(format_args!(
            "{RED}the transcription thread panicked{RESET}"
        ));
    }
    audio_stream.stop();
    Ok(())
}

/// Show what the microphone hears until Ctrl+C. An error means the text
/// cannot go on.
fn listen(
    audio_stream: &mut crate::audio::AudioStream,
    shutdown: &AtomicBool,
    text: &mut Text,
) -> Result<()> {
    let mut display: Option<Display> = None;
    let mut events = Vec::new();
    while !shutdown.load(Ordering::SeqCst) {
        let chunk = match audio_stream.recv() {
            Ok(chunk) => chunk,
            Err(e) => {
                say(format_args!("{RED}audio error: {e:#}{RESET}"));
                // End the dictation with what was said, as any other end.
                if let Some(event) = text.live.audio_lost("the audio stopped") {
                    handle(&event, &mut display, text);
                }
                // No more audio comes, so wait for the finals still out.
                return text.drain(&mut display);
            }
        };
        text.live.process(chunk.as_slice(), |event| {
            events.push(event);
            true
        });
        for event in events.drain(..) {
            handle(&event, &mut display, text);
        }
        // Finals of earlier dictations come in while listening goes on.
        text.collect(false)?;
        text.schedule()?;
        text.print_finished(&mut display);
        if let Some(d) = &mut display
            && let Some(now) = text.live.snapshot()
        {
            d.show(now);
        }
    }
    Ok(())
}

fn handle(event: &ListenerEvent, display: &mut Option<Display>, text: &mut Text) {
    match *event {
        ListenerEvent::Started { dictation_id } => {
            say(format_args!(
                "{GREEN}{ON} REC{RESET}  dictation {dictation_id}, speak now"
            ));
            *display = Some(Display::new());
        }
        ListenerEvent::Piece { forced, .. } => {
            let how = if forced {
                "without a pause"
            } else {
                "in a pause"
            };
            if let Some(d) = display {
                d.release();
            }
            say(format_args!("{DIM}  (listener cut {how}){RESET}"));
        }
        ListenerEvent::Finished {
            dictation_id,
            reason,
        } => {
            if let Some(d) = display.take() {
                text.ended.push_back((dictation_id, Instant::now()));
                end(d, Ok((dictation_id, reason)));
            }
        }
        ListenerEvent::Abandoned { reason } => {
            if let Some(d) = display.take() {
                end(d, Err(reason));
            }
        }
    }
}

/// Ring, or say why nothing is typed. The final text and its "enter" come
/// later, when the text is all there, and listening goes on meanwhile.
fn end(mut d: Display, ended: Result<(u64, &'static str), &'static str>) {
    d.release();
    match ended {
        Ok((dictation_id, reason)) => {
            let took = d.started.elapsed().as_secs_f32();
            say(format_args!(
                "{YELLOW}{STOP} dictation {dictation_id} stopped after {took:.1}s: {reason} {BELL}ding{RESET}"
            ));
        }
        Err(reason) => {
            // A job of it still out comes back to no text and is dropped.
            say(format_args!("{RED}{CROSS} abandoned: {reason}{RESET}"));
        }
    }
    say(format_args!("{DIM}{OFF} waiting for the wake word{RESET}"));
}
