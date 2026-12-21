//! `rost live-test`: listen on the microphone like røst does, and show what it
//! hears instead of typing it. The wake word turns the light on, the text fills
//! in while you speak, and the end of the dictation rings and "submits".
//!
//! The listener decides when a dictation starts and ends, exactly as in the
//! main loop. The text shown while speaking comes from `roest::live`, fed the same
//! frames, with its jobs run on a worker thread.

use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender};
use roest::live::{Job, Live, Snapshot};
use roest::vad::{FRAME_SAMPLES, FrameBuffer};
use roest_whisper::{Cancel, Engine, EngineOptions, PreparedOptions, PreparedPreview, Transcript};

use crate::config::Config;
use crate::listener::{Event, Listener};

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

#[allow(clippy::print_stdout)]
fn say(message: std::fmt::Arguments<'_>) {
    // Stdout flushes at each newline.
    println!("{message}");
}

struct Decoders {
    engine: Engine,
    final_decode: PreparedOptions,
    preview: PreparedPreview,
}

type Done = (Job, roest_whisper::Result<Transcript>);

fn worker(decoders: &Decoders, jobs: &Receiver<Job>, done: &Sender<Done>) {
    for job in jobs {
        let result = job
            .run(
                (&decoders.engine, &decoders.final_decode),
                (&decoders.engine, &decoders.preview),
                Cancel::never(),
            )
            .map(|report| report.transcript);
        if done.send((job, result)).is_err() {
            return;
        }
    }
}

/// One dictation's live text, and the one job it may have out at a time.
struct Dictation {
    live: Live,
    busy: bool,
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

impl Dictation {
    fn new(silero: &roest::vad::Silero, config: &Config) -> Self {
        let mut live = Live::new(Some(silero.stream()), config.vad.speech_threshold);
        if config.submit_word.is_some() {
            live = live.with_submit_word();
        }
        Self {
            live,
            busy: false,
            shown: Snapshot::default(),
            started: Instant::now(),
            rows: 0,
        }
    }

    fn collect(&mut self, done: &Receiver<Done>, block: bool) {
        loop {
            let received = if block && self.busy {
                done.recv().ok()
            } else {
                done.try_recv().ok()
            };
            let Some((job, result)) = received else {
                return;
            };
            self.busy = false;
            match result {
                Ok(transcript) => self.live.apply(&job, &transcript),
                Err(_) => self.live.abandon(&job),
            }
            if block {
                return;
            }
        }
    }

    fn schedule(&mut self, jobs: &Sender<Job>) {
        if self.busy {
            return;
        }
        if let Some(job) = self.live.job()
            && jobs.send(job).is_ok()
        {
            self.busy = true;
        }
    }

    /// Redraw the text so far in place of the last drawing, which may have
    /// wrapped over several terminal rows.
    #[allow(clippy::print_stdout)]
    fn show(&mut self) {
        let now = self.live.snapshot();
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

    /// Leave the live text on screen and move below it, before other output.
    fn release(&mut self) {
        if self.rows > 0 {
            say(format_args!(""));
            self.rows = 0;
        }
    }

    /// Wait for the final text of everything said.
    fn finish(mut self, done: &Receiver<Done>, jobs: &Sender<Job>) -> String {
        loop {
            self.schedule(jobs);
            if let Some(text) = self.live.text() {
                // A cancelled preview may still be out. Take it back so the
                // next dictation starts with an idle worker.
                self.collect(done, true);
                self.release();
                return text;
            }
            if !self.busy {
                // Nothing to run and not done should not happen, but never hang.
                return self.live.snapshot().committed;
            }
            self.collect(done, true);
            self.show();
        }
    }
}

pub fn run(config: &Config) -> Result<()> {
    let mut audio_stream =
        crate::audio::AudioStream::start(&config.audio).context("Failed to start audio capture")?;
    let mut listener = Listener::new(
        &config.vad,
        &config.wake_word,
        config.submit_word.as_ref(),
        config.cancel_word.as_ref(),
    )?;
    let silero = crate::vad::load(&config.vad)?;

    let options = crate::stt::options(&config.stt)?;
    let engine = Engine::load(Path::new(&config.stt.model_path), &EngineOptions::default())
        .context("Failed to load whisper model")?;
    let decoders = Arc::new(Decoders {
        preview: Job::prepare_preview(&engine, &options)?,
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
    let mut partial = FrameBuffer::default();
    let mut dictation: Option<Dictation> = None;
    while !shutdown.load(Ordering::SeqCst) {
        let chunk = match audio_stream.recv() {
            Ok(chunk) => chunk,
            Err(e) => {
                say(format_args!("{RED}audio error: {e:#}{RESET}"));
                break;
            }
        };
        let mut audio = chunk.as_slice();
        while let Some(frame) = partial.next(&mut audio) {
            let frame: &[f32; FRAME_SAMPLES] = frame;
            if let Some(d) = &mut dictation {
                d.live.push(frame);
            }
            let mut ended = None;
            listener.process(frame, |event| {
                match event {
                    Event::Started { dictation_id } => {
                        say(format_args!(
                            "{GREEN}{ON} REC{RESET}  dictation {dictation_id}, speak now"
                        ));
                        dictation = Some(Dictation::new(&silero, config));
                    }
                    Event::Piece(piece) => {
                        let how = if piece.forced {
                            "without a pause"
                        } else {
                            "in a pause"
                        };
                        if let Some(d) = &mut dictation {
                            d.release();
                        }
                        say(format_args!("{DIM}  (listener cut {how}){RESET}"));
                    }
                    Event::Finished { reason, .. } => ended = Some(Ok(reason)),
                    Event::Abandoned { reason } => ended = Some(Err(reason)),
                }
                true
            });
            if let Some(ended) = ended
                && let Some(d) = dictation.take()
            {
                end(d, ended, &done_rx, &job_tx);
            }
        }
        if let Some(d) = &mut dictation {
            d.collect(&done_rx, false);
            d.schedule(&job_tx);
            d.show();
        }
    }
    drop(job_tx);
    drop(done_rx);
    if worker.join().is_err() {
        say(format_args!(
            "{RED}the transcription thread panicked{RESET}"
        ));
    }
    audio_stream.stop();
    Ok(())
}

/// Ring, wait for the final text and "press enter", or say why nothing is typed.
fn end(
    mut d: Dictation,
    ended: Result<&'static str, &'static str>,
    done: &Receiver<Done>,
    jobs: &Sender<Job>,
) {
    d.release();
    match ended {
        Ok(reason) => {
            let took = d.started.elapsed().as_secs_f32();
            say(format_args!(
                "{YELLOW}{STOP} stopped after {took:.1}s: {reason} {BELL}ding{RESET}"
            ));
            if reason == "submit word" {
                d.live.end_before_submit();
            } else {
                d.live.end();
            }
            let final_wait = Instant::now();
            let text = d.finish(done, jobs);
            let wait = final_wait.elapsed().as_secs_f32();
            say(format_args!(
                "{YELLOW}{BELL}ding{RESET} {DIM}(final in {wait:.2}s){RESET}\n{ENTER}  {text}\n"
            ));
        }
        Err(reason) => {
            // Let an outstanding job come back before the next dictation.
            d.collect(done, true);
            say(format_args!("{RED}{CROSS} abandoned: {reason}{RESET}"));
        }
    }
    say(format_args!("{DIM}{OFF} waiting for the wake word{RESET}"));
}
