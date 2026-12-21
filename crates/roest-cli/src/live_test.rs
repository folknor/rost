//! `rost live-test`: listen on the microphone like røst does, and show what it
//! hears instead of typing it. The wake word turns the light on, the text fills
//! in while you speak, and the end of the dictation rings and "submits".
//!
//! It runs the same driver as røst, `roest::live::Dictation`, with previews:
//! the listener decides when a dictation starts and ends, and the final text
//! shown is the text røst types.

use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use roest::live::{Dictation, Snapshot, Source, Update, Updates};

use crate::config::Config;
use crate::stt::GAP_MARK;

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

/// What is on screen of the dictation going on.
struct Display {
    shown: Snapshot,
    /// The newest text given, drawn or not.
    latest: Snapshot,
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
            latest: Snapshot::default(),
            started: Instant::now(),
            rows: 0,
        }
    }

    /// Redraw the text so far in place of the last drawing, which may have
    /// wrapped over several terminal rows.
    #[allow(clippy::print_stdout)]
    fn show(&mut self, now: Snapshot) {
        self.latest.clone_from(&now);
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

    /// Draw the newest text again, below whatever was printed since.
    fn redraw(&mut self) {
        self.shown = Snapshot::default();
        self.show(self.latest.clone());
    }

    /// Leave the live text on screen and move below it, before other output.
    fn release(&mut self) {
        if self.rows > 0 {
            say(format_args!(""));
            self.rows = 0;
        }
    }
}

/// The screen: the dictation going on, and when each one still finishing ended.
#[derive(Default)]
struct Screen {
    display: Option<Display>,
    ended: HashMap<u64, Instant>,
}

impl Screen {
    fn handle(&mut self, update: Update) {
        match update {
            Update::Started { id } => {
                say(format_args!(
                    "{GREEN}{ON} REC{RESET}  dictation {id}, speak now"
                ));
                self.display = Some(Display::new());
            }
            Update::Text { view, .. } => {
                if let Some(d) = &mut self.display {
                    d.show(view);
                }
            }
            Update::Cut { forced, .. } => {
                let how = if forced {
                    "without a pause"
                } else {
                    "in a pause"
                };
                if let Some(d) = &mut self.display {
                    d.release();
                }
                say(format_args!("{DIM}  (listener cut {how}){RESET}"));
            }
            Update::Ended { id, reason } => {
                self.ended.insert(id, Instant::now());
                if let Some(d) = self.display.take() {
                    end(d, Ok((id, reason)));
                }
            }
            Update::Abandoned { id, reason } => {
                self.ended.remove(&id);
                match self.display.take() {
                    Some(d) => end(d, Err(reason)),
                    None => say(format_args!(
                        "{RED}{CROSS} dictation {id} abandoned: {reason}{RESET}"
                    )),
                }
            }
            Update::Done { id, text, shown } => {
                let typed = text.render(GAP_MARK);
                let wait = self
                    .ended
                    .remove(&id)
                    .map_or(0.0, |when| when.elapsed().as_secs_f32());
                if let Some(d) = &mut self.display {
                    d.release();
                }
                say(format_args!(
                    "{YELLOW}{BELL}ding{RESET} {DIM}(final in {wait:.2}s){RESET} dictation {id}\n{ENTER}  {typed}"
                ));
                // The live text the final replaced, where they differ.
                if let Some(shown) = shown {
                    let live = join(&shown.committed_with(GAP_MARK), &shown.tentative);
                    if live != typed {
                        say(format_args!("{DIM}   live: {live}{RESET}"));
                    }
                }
                say(format_args!(""));
                // The dictation going on, if any, below the final of the earlier one.
                if let Some(d) = &mut self.display {
                    d.redraw();
                }
            }
        }
    }
}

fn join(committed: &str, tentative: &str) -> String {
    match (committed.is_empty(), tentative.is_empty()) {
        (true, _) => tentative.to_owned(),
        (_, true) => committed.to_owned(),
        _ => format!("{committed} {tentative}"),
    }
}

pub fn run(config: &Config) -> Result<()> {
    let mut audio_stream = crate::audio::AudioStream::start(config.audio.input_device.clone())
        .context("Failed to start audio capture")?;
    let listener = crate::listener::new(
        &config.vad,
        &config.wake_word,
        config.submit_word.as_ref(),
        config.cancel_word.as_ref(),
    )?;
    let decoders = crate::stt::decoders(&config.stt, true)?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let (mut dictation, updates) = Dictation::start(
        Source::Listener(listener),
        decoders,
        crate::stt::settings(Arc::clone(&shutdown)),
    );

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
    let mut screen = Screen::default();
    listen(
        &mut audio_stream,
        &shutdown,
        &mut dictation,
        &updates,
        &mut screen,
    );
    audio_stream.stop();
    if shutdown.load(Ordering::SeqCst) {
        drop(dictation);
    } else {
        // No more audio comes, so wait for the finals still out.
        dictation.end_of_input();
        for update in &updates {
            screen.handle(update);
        }
        dictation.join();
    }
    Ok(())
}

/// Show what the microphone hears until Ctrl+C or the audio stops.
fn listen(
    audio_stream: &mut crate::audio::AudioStream,
    shutdown: &AtomicBool,
    dictation: &mut Dictation,
    updates: &Updates,
    screen: &mut Screen,
) {
    while !shutdown.load(Ordering::SeqCst) {
        match audio_stream.recv() {
            Ok(chunk) => {
                if dictation.push(chunk.as_slice()).is_err() {
                    say(format_args!(
                        "{RED}audio comes faster than it is handled{RESET}"
                    ));
                }
            }
            Err(e) => {
                say(format_args!("{RED}audio error: {e:#}{RESET}"));
                // End the dictation with what was said, as any other end.
                dictation.lost("the audio stopped");
                return;
            }
        }
        while let Ok(update) = updates.try_recv() {
            screen.handle(update);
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
            say(format_args!("{RED}{CROSS} abandoned: {reason}{RESET}"));
        }
    }
    say(format_args!("{DIM}{OFF} waiting for the wake word{RESET}"));
}
