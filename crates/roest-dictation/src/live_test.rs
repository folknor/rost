//! `rost live-test`: listen on the microphone like røst does, and show what it
//! hears instead of typing it. The wake word turns the light on, the text fills
//! in while you speak, and the end of the dictation rings and "submits".
//!
//! It runs the same driver as røst, `roest::live::Dictation`, with previews:
//! the listener decides when a dictation starts and ends, and the final text
//! shown is the text røst types.

use std::collections::HashMap;
use std::io::Write;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::{Context, Result};
use roest::live::{Dictation, DictationId, Dropped, Kept, Snapshot, Source, Update};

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
    /// The newest text given: what will not change, and what still may.
    latest: (String, String),
    started: Instant,
    /// Terminal rows the live text takes up, 0 when it is not being drawn.
    rows: usize,
}

/// Columns and rows of the terminal on stdout, 80 and 24 if it is not a terminal.
fn terminal_size() -> (usize, usize) {
    let mut size = libc::winsize {
        ws_row: 0,
        ws_col: 0,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: TIOCGWINSZ writes one winsize into the struct it is given.
    let ok = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &raw mut size) } == 0;
    if ok && size.ws_col > 0 && size.ws_row > 0 {
        (usize::from(size.ws_col), usize::from(size.ws_row))
    } else {
        (80, 24)
    }
}

fn printable(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// Columns to set aside for a character. Latin letters, "æ", "ø" and "å" among
/// them, take one. Everything further on gets the two that the widest take:
/// too many only ends a row early, while too few would make it wrap.
fn cells(c: char) -> usize {
    if c < '\u{300}' { 1 } else { 2 }
}

/// Break `line` into rows of at most `width` columns, at a space if the row has
/// one. The space goes.
fn wrap(line: &str, width: usize) -> Vec<Range<usize>> {
    let count = |text: &str| text.chars().map(cells).sum::<usize>();
    let mut rows = Vec::new();
    let mut start = 0;
    let mut used = 0;
    let mut space = None;
    for (at, c) in line.char_indices() {
        if c == ' ' {
            space = Some(at);
        }
        while used + cells(c) > width && at > start {
            let (end, next) = space.take().map_or((at, at), |space| (space, space + 1));
            rows.push(start..end);
            start = next;
            used = line.get(start..at).map_or(0, count);
        }
        // Not if the row broke at this very space.
        if at >= start {
            used += cells(c);
        }
    }
    rows.push(start..line.len());
    rows
}

/// The live text, and how many rows it takes up. All of it, or the newest rows
/// that fit on the screen: the speaker reads it to find what to say again.
///
/// The rows end with line breaks of our own, short of the last column. The
/// terminal then never wraps one, and the count is right whatever it takes
/// each character to be.
fn layout(
    head: &str,
    committed: &str,
    tentative: &str,
    (width, height): (usize, usize),
) -> (String, usize) {
    let fixed = head.len() + committed.len();
    let line = format!("{head}{}", join(committed, tentative));
    let rows = wrap(&line, width.saturating_sub(1).max(2));
    let room = height.saturating_sub(1).max(1);
    let rows = &rows[rows.len().saturating_sub(room)..];
    let parts = [
        (GREEN, 0, head.len()),
        ("", head.len(), fixed),
        (DIM, fixed, line.len()),
    ];
    let mut text = String::new();
    for (i, row) in rows.iter().enumerate() {
        if i > 0 {
            text.push_str("\r\n");
        }
        for (style, start, end) in parts {
            let (start, end) = (start.max(row.start), end.min(row.end));
            if start < end {
                text.push_str(RESET);
                text.push_str(style);
                text.push_str(&line[start..end]);
            }
        }
    }
    text.push_str(RESET);
    (text, rows.len())
}

impl Display {
    fn new() -> Self {
        Self {
            latest: Default::default(),
            started: Instant::now(),
            rows: 0,
        }
    }

    /// Draw the text so far in place of the last drawing.
    fn show(&mut self, now: &Snapshot) {
        let text = (
            printable(&now.committed_with(GAP_MARK)),
            printable(&now.tentative),
        );
        if text != self.latest {
            self.latest = text;
            self.draw();
        }
    }

    /// Goes back over the rows of the last drawing and never further, so it
    /// cannot erase what was printed before. A terminal that has been made
    /// narrower since may have wrapped them again, and then the top of the old
    /// drawing stays above the new one.
    #[allow(clippy::print_stdout)]
    fn draw(&mut self) {
        let at = self.started.elapsed().as_secs_f32();
        let head = format!("{ON} {at:5.1}s  ");
        let (committed, tentative) = &self.latest;
        let (text, rows) = layout(&head, committed, tentative, terminal_size());
        let mut out = std::io::stdout().lock();
        // Ignore a closed terminal, like println! would not.
        let moved = match self.rows {
            0 | 1 => write!(out, "\r"),
            rows => write!(out, "\r\x1b[{}A", rows - 1),
        };
        moved
            .and_then(|()| write!(out, "\x1b[J{text}"))
            .and_then(|()| out.flush())
            .ok();
        self.rows = rows;
    }

    /// Draw the newest text again, below whatever was printed since.
    fn redraw(&mut self) {
        if !(self.latest.0.is_empty() && self.latest.1.is_empty()) {
            self.draw();
        }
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
    display: Option<(u64, Display)>,
    ended: HashMap<DictationId, Instant>,
}

impl Screen {
    fn active(&mut self, id: u64) -> Option<&mut Display> {
        self.display
            .as_mut()
            .filter(|(active, _)| *active == id)
            .map(|(_, d)| d)
    }

    fn take_active(&mut self, id: u64) -> Option<Display> {
        self.active(id)?;
        self.display.take().map(|(_, d)| d)
    }

    fn handle(&mut self, update: Update) {
        match update {
            Update::Started { id } => {
                say(format_args!(
                    "{GREEN}{ON} REC{RESET}  dictation {id}, speak now"
                ));
                self.display = Some((id.get(), Display::new()));
            }
            Update::Text { id, view } => {
                if let Some(d) = self.active(id.get()) {
                    d.show(&view);
                }
            }
            Update::Cut { id, forced, .. } => {
                let Some(d) = self.active(id.get()) else {
                    return;
                };
                let how = if forced {
                    "without a pause"
                } else {
                    "in a pause"
                };
                d.release();
                say(format_args!("{DIM}  (listener cut {how}){RESET}"));
            }
            Update::Ended { id, reason } => {
                self.ended.insert(id, Instant::now());
                if let Some(d) = self.take_active(id.get()) {
                    end(d, Ok((id, reason)));
                }
            }
            Update::Abandoned { id, reason } => {
                self.ended.remove(&id);
                if let Some(d) = self.take_active(id.get()) {
                    end(d, Err(reason));
                } else {
                    if let Some((_, d)) = &mut self.display {
                        d.release();
                    }
                    say(format_args!(
                        "{RED}{CROSS} dictation {id} abandoned: {reason}{RESET}"
                    ));
                    if let Some((_, d)) = &mut self.display {
                        d.redraw();
                    }
                }
            }
            Update::Done { id, text, shown } => {
                let typed = printable(&text.render(GAP_MARK));
                let wait = self
                    .ended
                    .remove(&id)
                    .map_or(0.0, |when| when.elapsed().as_secs_f32());
                if let Some((_, d)) = &mut self.display {
                    d.release();
                }
                crate::stt::log_failures(id.get(), &text);
                say(format_args!(
                    "{YELLOW}{BELL}ding{RESET} {DIM}(final in {wait:.2}s){RESET} dictation {id}\n{ENTER}  {typed}"
                ));
                // The live text the final replaced, where they differ.
                if let Some(shown) = shown {
                    let live = printable(&join(&shown.committed_with(GAP_MARK), &shown.tentative));
                    if live != typed {
                        say(format_args!("{DIM}   live: {live}{RESET}"));
                    }
                }
                say(format_args!(""));
                // The dictation going on, if any, below the final of the earlier one.
                if let Some((_, d)) = &mut self.display {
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
    let listen = config.listen()?;
    let word = &listen.words.wake.model;
    let stt = config.stt()?;
    let mut audio_stream = crate::audio::AudioStream::start(config.audio()?.input_device.clone())
        .context("Failed to start audio capture")?;
    let listener = crate::listener::new(&listen)?;
    let decoders = crate::stt::decoders(stt, true)?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let (mut dictation, updates) = Dictation::start(
        Source::Listener(listener),
        decoders,
        crate::stt::settings(Arc::clone(&shutdown)),
    );

    let stop = crate::Stop::new(Arc::clone(&shutdown));
    crate::set_ctrlc_handler(stop.clone())?;

    say(format_args!(
        "{DIM}{OFF} waiting for the wake word ({word}). Ctrl+C to quit.{RESET}"
    ));
    let display = std::thread::Builder::new()
        .name("live-display".into())
        .spawn(move || {
            let _stop_on_panic = stop;
            let mut screen = Screen::default();
            for update in &updates {
                screen.handle(update);
            }
            if let Some((_, mut d)) = screen.display {
                d.release();
            }
        })
        .context("Failed to start the display thread")?;
    crate::microphone::listen(&mut audio_stream, &mut dictation, &shutdown);
    audio_stream.stop();
    drop(dictation);
    display
        .join()
        .map_err(|_| anyhow::anyhow!("Display thread panicked"))?;
    Ok(())
}

/// Ring, or say why nothing is typed. The final text and its "enter" come
/// later, when the text is all there, and listening goes on meanwhile.
fn end(mut d: Display, ended: Result<(DictationId, Kept), Dropped>) {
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
            if matches!(
                reason,
                Dropped::Shutdown | Dropped::OwnerDied | Dropped::WorkerDied
            ) {
                return;
            }
        }
    }
    say(format_args!("{DIM}{OFF} waiting for the wake word{RESET}"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn older_abandonment_preserves_newer_preview() {
        let mut screen = Screen {
            display: Some((1, Display::new())),
            ..Screen::default()
        };
        assert!(screen.take_active(1).is_some());
        screen.display = Some((2, Display::new()));
        assert!(screen.take_active(1).is_none());
        assert!(screen.active(1).is_none());
        assert!(screen.active(2).is_some());
    }

    #[test]
    fn rows_break_at_spaces_and_never_reach_past_their_width() {
        fn rows(line: &str, width: usize) -> Vec<&str> {
            let rows = wrap(line, width);
            rows.into_iter().map(|row| &line[row]).collect()
        }
        assert_eq!(rows("", 5), [""]);
        // The space that is one too many goes, and so does an earlier one.
        assert_eq!(rows("alpha beta", 5), ["alpha", "beta"]);
        assert_eq!(rows("alpha beta", 9), ["alpha", "beta"]);
        assert_eq!(rows("alphabet", 5), ["alpha", "bet"]);
        assert_eq!(rows("blåbær", 6), ["blåbær"]);
        // Two columns each, and a combining mark is given room it does not need.
        assert_eq!(rows("\u{754c}\u{754c}b", 4), ["\u{754c}\u{754c}", "b"]);
        assert_eq!(rows("a\u{301}b", 3), ["a\u{301}", "b"]);
    }

    #[test]
    fn all_the_live_text_is_drawn_until_the_screen_is_full() {
        assert_eq!(
            layout("* ", "a", "b", (80, 24)),
            (format!("{RESET}{GREEN}* {RESET}a{RESET}{DIM} b{RESET}"), 1)
        );
        let draw = |height| layout("", "old", "new words here", (10, height));
        let newest = format!("{RESET}{DIM}words\r\n{RESET}{DIM}here{RESET}");
        assert_eq!(
            draw(4),
            (format!("{RESET}old{RESET}{DIM} new\r\n{newest}"), 3)
        );
        assert_eq!(draw(3), (newest, 2));
        assert_eq!(printable("a\n\r\x1b\u{9b}b"), "a    b");
    }
}
