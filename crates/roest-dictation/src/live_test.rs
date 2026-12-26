//! `rost live-test`: listen on the microphone like røst does, and show what it
//! hears instead of typing it. The wake word turns the light on, the text fills
//! in while you speak, and the end of the dictation rings and "submits".
//!
//! It runs the same driver as røst, `roest::live::Dictation`, with previews:
//! the listener decides when a dictation starts and ends, and the final text
//! shown is the text røst types.

use std::collections::HashMap;
use std::ops::Range;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use roest::live::{Dropped, Kept, Snapshot};

use crate::commands::Presentation;
use crate::config::Config;
use crate::report::line as say;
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

/// What is on screen of the dictation going on.
struct Display {
    /// The newest text given: what will not change, and what still may.
    latest: (String, String),
    /// When the driver sent the start.
    started: Instant,
    /// How long after that it sent the newest text. Shown again when an earlier
    /// dictation makes the text be drawn anew.
    at: Duration,
    /// Terminal rows the live text takes up, 0 when it is not being drawn.
    rows: usize,
}

/// Tests must not depend on the terminal they run in.
#[cfg(test)]
fn terminal_size() -> (usize, usize) {
    (80, 24)
}

/// Columns and rows of the terminal on stdout, 80 and 24 if it is not a terminal.
#[cfg(not(test))]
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
    // Even a single wide character would occupy the last column.
    if width < 3 {
        return (String::new(), 0);
    }
    let fixed = head.len() + committed.len();
    let line = format!("{head}{}", joined(committed, tentative));
    let rows = wrap(&line, width - 1);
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
    fn new(started: Instant) -> Self {
        Self {
            latest: Default::default(),
            started,
            at: Duration::ZERO,
            rows: 0,
        }
    }

    /// Draw the text so far, which was sent at `at`, in place of the last drawing.
    fn show(&mut self, now: &Snapshot, at: Instant) {
        let text = (
            printable(&now.committed_with(GAP_MARK)),
            printable(&now.tentative_with(GAP_MARK)),
        );
        if text != self.latest {
            self.latest = text;
            self.at = at.saturating_duration_since(self.started);
            self.draw();
        }
    }

    /// Go back only the rows we drew. After a resize the old rows may
    /// have reflowed, clipped or scrolled. The new dimensions cannot tell
    /// which. Guessing extra rows can erase earlier results on terminals
    /// that clipped. Accept a stale fragment on terminals that reflow.
    fn draw(&mut self) {
        let at = self.at.as_secs_f32();
        let head = format!("{ON} {at:5.1}s  ");
        let (committed, tentative) = &self.latest;
        let (text, rows) = layout(&head, committed, tentative, terminal_size());
        let up = self.rows.saturating_sub(1);
        if up == 0 {
            crate::report::write(format_args!("\r\x1b[J{text}"));
        } else {
            crate::report::write(format_args!("\r\x1b[{up}A\x1b[J{text}"));
        }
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
///
/// The terminal can hold up this thread for as long as it likes, so nothing is timed here. How far the live text has come and how long the final took go by when the driver sent the
/// updates. How long the recording was goes by its audio, and the two can differ when the
/// driver has had to catch up.
struct Screen {
    display: Option<(u64, Display)>,
    ended: HashMap<u64, Instant>,
    /// When the update being shown was sent. Before the first, when the screen was made.
    sent: Instant,
}

impl Screen {
    fn new(now: Instant) -> Self {
        Self {
            display: None,
            ended: HashMap::new(),
            sent: now,
        }
    }

    /// The one way to show something that was sent.
    fn show(&mut self, sent: Instant, present: impl FnOnce(&mut Self)) {
        self.sent = sent;
        present(self);
    }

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
}

impl Presentation for Screen {
    fn started(&mut self, id: u64) {
        say(format_args!(
            "{GREEN}{ON} REC{RESET}  dictation {id}, speak now"
        ));
        self.display = Some((id, Display::new(self.sent)));
    }

    fn text(&mut self, id: u64, view: &Snapshot) {
        let sent = self.sent;
        if let Some(d) = self.active(id) {
            d.show(view, sent);
        }
    }

    fn cut(&mut self, id: u64, _end: usize, forced: bool) {
        let Some(d) = self.active(id) else {
            return;
        };
        let how = crate::commands::cut(forced);
        d.release();
        say(format_args!("{DIM}  (listener cut {how}){RESET}"));
    }

    fn ended(&mut self, id: u64, reason: Kept, length: Duration) {
        self.ended.insert(id, self.sent);
        if let Some(d) = self.take_active(id) {
            end(d, Ok((id, reason, length)));
        }
    }

    fn abandoned(&mut self, id: u64, reason: Dropped) {
        self.ended.remove(&id);
        if let Some(d) = self.take_active(id) {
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

    fn done(&mut self, id: u64, text: &roest::transcribe::FinalText, shown: Option<&Snapshot>) {
        let typed = crate::commands::to_type(text)
            .map_or_else(|| "(nothing to type)".to_owned(), |line| printable(&line));
        let wait = self.ended.remove(&id).map_or_else(
            || "final".to_owned(),
            |ended| {
                let wait = self.sent.saturating_duration_since(ended);
                format!("final in {:.2}s", wait.as_secs_f32())
            },
        );
        if let Some((_, d)) = &mut self.display {
            d.release();
        }
        crate::stt::log_failures(id, text);
        say(format_args!(
            "{YELLOW}{BELL}ding{RESET} {DIM}({wait}){RESET} dictation {id}\n{ENTER}  {typed}"
        ));
        // The live text the final replaced, where they differ.
        if let Some(shown) = shown {
            let live = printable(&joined(
                &shown.committed_with(GAP_MARK),
                &shown.tentative_with(GAP_MARK),
            ));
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

/// The two parts of the live text, as the library joins the texts of pieces.
fn joined(committed: &str, tentative: &str) -> String {
    let mut text = committed.to_owned();
    roest::transcribe::join(&mut text, tentative);
    text
}

pub fn run(config: &Config, driver: roest::live::Settings, stop: &crate::Stop) -> Result<()> {
    let listen = config.listen()?;
    let word = listen.words.wake.model.clone();
    let stt = config.stt()?;
    let input = config.audio()?.input_device.clone();
    // Readiness is a state. The display can miss repeated announcements
    // while it is blocked, but the driver must never wait for stdout.
    let ready = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let announced = std::sync::Arc::clone(&ready);
    let listener = crate::listener::new(&listen, move || {
        announced.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    })?;
    crate::report::stop_on_failure(stop);
    let (dictation, updates) = crate::commands::start(listener, stt, true, driver)?;

    say(format_args!(
        "{DIM}{OFF} starting the microphone. Ctrl+C to quit.{RESET}"
    ));
    crate::report::check()?;
    let display_stop = stop.clone();
    let show = move || {
        // Also stops røst if this thread panics.
        let stop = display_stop;
        let mut screen = Screen::new(crate::clock::Clock::default().now());
        loop {
            use std::sync::mpsc::RecvTimeoutError;
            let update = updates.recv_sent(Some(Duration::from_millis(50)));
            // A blocked screen may still have to process the ending
            // that preceded this announcement. Leave it pending.
            if screen.display.is_none() {
                let count = ready.swap(0, std::sync::atomic::Ordering::Relaxed);
                if count > 1 {
                    tracing::warn!(skipped = count - 1, "Repeated wake readiness notices");
                }
                if count > 0 {
                    say(format_args!(
                        "{DIM}{OFF} waiting for the wake word ({word}){RESET}"
                    ));
                }
            }
            match update {
                Ok((sent, update)) => screen.show(sent, |screen| screen.handle(&update)),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        // If the driver ended by a panic, the main loop may be parked.
        stop.request();
        if let Some((_, mut d)) = screen.display {
            d.release();
        }
    };
    // As in røst, a panic of the driver goes on only when the display has read what
    // was finished before it. The driver is dropped in here, which ends the updates.
    std::thread::scope(|scope| {
        let display = std::thread::Builder::new()
            .name("live-display".into())
            .spawn_scoped(scope, show)
            .context("Failed to start the display thread")?;
        let result = crate::capture(input, dictation, stop, None);
        display
            .join()
            .map_err(|_| anyhow::anyhow!("Display thread panicked"))?;
        result
    })
}

/// Ring, or say why nothing is typed. The final text and its "enter" come
/// later, when the text is all there. Even a submit word can come from
/// the last partial frame of a lost microphone.
fn end(mut d: Display, ended: Result<(u64, Kept, Duration), Dropped>) {
    d.release();
    match ended {
        Ok((dictation_id, reason, length)) => {
            let length = length.as_secs_f32();
            say(format_args!(
                "{YELLOW}{STOP} dictation {dictation_id} stopped after {length:.1}s: {reason} {BELL}ding{RESET}"
            ));
        }
        Err(reason) => {
            say(format_args!("{RED}{CROSS} abandoned: {reason}{RESET}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earlier_results_redraw_the_newest_preview_in_order() {
        let mut screen = Screen::new(Instant::now());
        let output = crate::report::capture(|| crate::commands::overlap(&mut screen));
        let mut rest = output.as_str();
        for marker in [
            "dictation 1, speak now",
            "draft",
            "listener cut in a pause",
            "dictation 1 stopped",
            "dictation 2, speak now",
            "dictation 2 stopped",
            "dictation 3, speak now",
            "latest",
            "dictation 1\n",
            "first",
            "live: draft",
            "latest",
            "dictation 2 abandoned: cancelled",
            "latest",
            "dictation 3 stopped",
            "dictation 3\n",
            "latest",
        ] {
            rest = rest
                .split_once(marker)
                .unwrap_or_else(|| panic!("{marker}: {output:?}"))
                .1;
        }
        assert_eq!(output.matches(ENTER).count(), 2);
        assert_eq!(output.matches("live: ").count(), 1);
        assert!(screen.ended.is_empty());
        assert!(screen.display.is_none());
    }

    /// Shown all at once, as after a terminal that was blocked.
    #[test]
    fn times_are_those_of_the_driver_and_the_audio() {
        let start = Instant::now();
        let mut screen = Screen::new(start);
        let at = |seconds: f32| start + Duration::from_secs_f32(seconds);
        let text = |word: &str| Snapshot {
            tentative: word.into(),
            ..Snapshot::default()
        };
        let output = crate::report::capture(|| {
            screen.show(at(1.0), |s| s.started(1));
            screen.show(at(2.5), |s| s.text(1, &text("one")));
            // The driver caught up, so it took less time than the recording lasted.
            let length = Duration::from_secs(7);
            screen.show(at(3.0), |s| s.ended(1, Kept::Silence, length));
            screen.show(at(4.0), |s| s.started(2));
            screen.show(at(4.5), |s| s.text(2, &text("two")));
            // Draws the text of the second again, which got no newer by that.
            let last = roest::transcribe::FinalText::default();
            screen.show(at(5.25), |s| s.done(1, &last, None));
        });
        for (time, count) in [
            ("  1.5s", 1),
            ("stopped after 7.0s", 1),
            ("(final in 2.25s)", 1),
            ("  0.5s", 2),
        ] {
            assert_eq!(output.matches(time).count(), count, "{time}: {output:?}");
        }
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
        for width in [1, 2] {
            assert_eq!(layout("", "\u{754c}", "", (width, 4)), (String::new(), 0));
        }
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
