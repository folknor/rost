//! Audio to text for every consumer: the program that types, a terminal that
//! shows, a program that embeds this library, a benchmark.
//!
//! [`Dictation::start`] takes where the dictations come from and the decoders,
//! and returns the handle that takes audio and the [`Updates`] that give the
//! text. Every dictation that starts ends exactly once, with
//! [`Update::Done`] or [`Update::Abandoned`]. While it is spoken,
//! [`Update::Text`] gives the text so far each time it changes, and `Done`
//! gives both the final text and the text as it was last given before the
//! dictation ended, since the two can differ.
//!
//! One owner thread holds the state. Audio, losses, the end of the input and
//! finished jobs reach it through one mailbox, in the order they came, so a
//! final that is ready is handed over even while no audio comes. Cancels are
//! kept beside the mailbox, so that none is ever refused or waits behind
//! audio. One worker thread runs one transcription at a time, the finals of
//! dictations that are over first, in the order they ended, then the jobs of
//! the one going on.

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::ops::{ControlFlow, Range};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{
    self, Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError, TrySendError,
};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, JoinHandle, ThreadId};
use std::time::{Duration, Instant};

use roest_whisper::{
    Cancel, Engine, Error, Positions, PreparedOptions, PreparedPreview, Result, TranscribeOptions,
    Work,
};

use super::job::{JobInfo, Reply};
use crate::audio::SAMPLE_RATE;
use crate::listen::{DictationId, Dropped, Kept, Listener, Lost};
use crate::live::{Job, ListenerEvent, LiveListener, Snapshot};
use crate::transcribe::{Cleaned, Cleaner, FinalText, Note, policy, preview_text};
use crate::vad::{Frames, Stream, Threshold};

/// Audio waiting in the mailbox before [`Dictation::push`] refuses more: 30 s.
const AUDIO_BUDGET: usize = 30 * SAMPLE_RATE;

// Charge at least 20 ms per allocation, even for a single sample.
const MIN_CHARGE: usize = SAMPLE_RATE / 50;
// At most one gap between chunks and one before the first. Leave room for end
// of input, the single job's reply, the one announcement of waiting cancels
// and shutdown from both handle and worker.
const MAILBOX: usize = 2 * (AUDIO_BUDGET / MIN_CHARGE) + 1 + 5;

/// Bytes of text updates waiting for the consumer. A dictation whose text
/// would go past it is abandoned, since updates are never merged or dropped.
const UPDATE_BUDGET: usize = 8 << 20;

/// How much work to spend on tentative text and when to show corrections.
/// Neither setting changes piece boundaries or the search for final text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreviewPolicy {
    /// Silence after the preview audio in 20 ms encoder positions, capped
    /// by the model window. Defaults to 100 (2 s), independently of finals.
    pub margin: Positions,
    /// Wait for agreement until a result covers this much more audio than
    /// the visible guess, in 32 ms detector frames. Defaults to 8 (256 ms).
    /// Zero skips the wait. The first guess in a new window never waits
    /// for agreement. A cut can still delay display until its text is ready.
    pub agreement: Frames,
}

impl Default for PreviewPolicy {
    fn default() -> Self {
        Self {
            margin: policy::PREVIEW_MARGIN,
            agreement: Frames::new(8),
        }
    }
}

/// The engine and how it is asked, for finals and, optionally, previews.
pub struct Decoders {
    engine: Arc<Engine>,
    preview: Option<(PreviewPolicy, PreparedPreview)>,
    cleaner: Cleaner,
}

impl Decoders {
    /// Pass `Some(PreviewPolicy::default())` for tentative text or `None`
    /// for committed text alone. Both give the same final text.
    /// The engine can be shared, such as by decoders with other options.
    pub fn new(
        engine: Arc<Engine>,
        options: TranscribeOptions,
        previews: Option<PreviewPolicy>,
    ) -> Result<Self> {
        let preview = if let Some(previews) = previews {
            let settings = policy::preview_options(&options, previews.margin);
            Some((previews, engine.prepare_preview_options(settings)?))
        } else {
            None
        };
        let cleaner = Cleaner::new(&engine, options)?;
        Ok(Self {
            engine,
            preview,
            cleaner,
        })
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// The prepared options of the finals.
    pub fn final_options(&self) -> &PreparedOptions {
        self.cleaner.options()
    }

    pub fn previews(&self) -> Option<PreviewPolicy> {
        self.preview.as_ref().map(|(policy, _)| *policy)
    }

    /// The prepared options of the previews, if there are any.
    pub fn preview_options(&self) -> Option<&PreparedPreview> {
        self.preview.as_ref().map(|(_, options)| options)
    }
}

/// Where dictations come from.
// Given once, to start a driver, so the sizes of the kinds do not matter.
#[allow(clippy::large_enum_variant)]
pub enum Source {
    /// A listener: wake word, recording, end.
    Listener(Listener),
    /// One dictation from the first sample to [`Dictation::end_of_input`],
    /// cut into pieces as usual. For a file, use [`Dictation::run`], which
    /// reads the updates while it feeds.
    ///
    /// After the first sample, [`Dictation::lost`] or a [`PushError::Overflow`]
    /// ends the recording early with [`Update::Ended`]. The driver still accepts
    /// audio but ignores it. Call [`Dictation::end_of_input`] to let it stop.
    Whole { vad: Stream, threshold: Threshold },
}

/// What the consumer is told, in order.
#[derive(Clone, Debug)]
pub enum Update {
    /// A dictation began.
    Started { id: DictationId },
    /// The text of the dictation going on changed.
    Text { id: DictationId, view: Snapshot },
    /// A piece was cut off the dictation going on, which goes on.
    Cut {
        id: DictationId,
        range: Range<usize>,
        forced: bool,
    },
    /// Recording has stopped. Wait for either [`Self::Done`] or
    /// [`Self::Abandoned`] for this `id`. [`Dictation::cancel`] can still
    /// withdraw the dictation while its final text is pending.
    Ended { id: DictationId, reason: Kept },
    /// The final text, and the last text given for it before it ended. `shown`
    /// is `None` if no text was given while it was spoken.
    Done {
        id: DictationId,
        text: FinalText,
        shown: Option<Snapshot>,
    },
    /// The dictation is over and has no text.
    Abandoned { id: DictationId, reason: Dropped },
}

/// How a job went, for [`Diagnostic::Job`].
#[derive(Clone, Debug)]
pub enum JobOutcome {
    Done {
        work: Work,
        /// See [`Cleaned::retry_failure`]. A preview is never tried again.
        retry_failure: Option<Arc<Error>>,
    },
    Cancelled,
    Failed(Arc<Error>),
}

/// What a benchmark or a log wants to know beside the text.
#[derive(Clone, Debug)]
pub enum Diagnostic {
    /// A frame failed in [`Source::Whole`]. Its audio still goes to transcription.
    VadFailed {
        at: crate::audio::StreamPosition,
        error: crate::vad::FrameError,
    },
    /// A job came back.
    Job {
        job: JobInfo,
        /// In samples, from the start of the recording.
        range: Range<usize>,
        took: Duration,
        outcome: JobOutcome,
    },
}

/// What the driver is told beside the source and the decoders.
pub struct Settings {
    /// Set by whoever stops the program, such as at Ctrl+C. Jobs stop early.
    /// After setting the flag, drop the driver to wake an idle owner.
    /// The driver also sets this on drop or if either thread panics, even
    /// when there is no audio to push.
    pub shutdown: Arc<AtomicBool>,
    /// Gets diagnostics while there is room. Those that find none are
    /// counted by [`Dictation::diagnostics_dropped`].
    pub diagnostics: Option<SyncSender<Diagnostic>>,
    /// Gets what the cleaner did and in which job, on the worker thread. Like a listener
    /// observer, it may drop the driver but must never wait for the driver.
    pub notes: fn(JobInfo, Note<'_>),
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            shutdown: Arc::default(),
            diagnostics: None,
            notes: |_, _| {},
        }
    }
}

/// Why the driver refused audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushError {
    /// Too much audio is waiting. The current recording ends as interrupted.
    /// Keep sending new audio.
    Overflow,
    /// Input has ended, shutdown was requested or a driver thread panicked.
    /// Stop sending audio. Joining or dropping from outside the driver
    /// propagates any driver panic.
    Stopped,
}

impl std::fmt::Display for PushError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Overflow => std::fmt::Display::fmt(&Lost::Overflow, f),
            Self::Stopped => f.write_str("the dictation driver no longer accepts audio"),
        }
    }
}

impl std::error::Error for PushError {}

enum Message {
    Audio(Vec<f32>),
    /// Audio was refused here, or lost before it came.
    Lost(Lost),
    EndOfInput,
    /// Wakes the owner to look at [`Cancels`].
    Cancel,
    Completed(Completion),
    Shutdown,
}

/// The cancels that the owner has yet to apply.
#[derive(Default)]
struct Cancels {
    /// A set, so that asking again takes no more room.
    waiting: Mutex<BTreeSet<DictationId>>,
    /// A [`Message::Cancel`] is on its way, which there is never more than one of.
    announced: AtomicBool,
}

impl Cancels {
    /// Never held while audio is handled or a caller's code runs.
    fn waiting(&self) -> MutexGuard<'_, BTreeSet<DictationId>> {
        self.waiting.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn report(channel: &Option<SyncSender<Diagnostic>>, dropped: &AtomicUsize, event: Diagnostic) {
    if let Some(sender) = channel
        && sender.try_send(event).is_err()
    {
        dropped.fetch_add(1, Ordering::SeqCst);
    }
}

struct Completion {
    reply: Reply,
    took: Duration,
}

impl Completion {
    fn diagnostic(&self) -> Diagnostic {
        let (Reply::Preview(request, answer) | Reply::Final(request, answer)) = &self.reply;
        let outcome = match answer {
            Ok(cleaned) => JobOutcome::Done {
                work: cleaned.work,
                retry_failure: cleaned.retry_failure.clone(),
            },
            Err(error) if matches!(**error, Error::Cancelled) => JobOutcome::Cancelled,
            Err(error) => JobOutcome::Failed(Arc::clone(error)),
        };
        Diagnostic::Job {
            job: request.about,
            range: request.range.clone(),
            took: self.took,
            outcome,
        }
    }
}

/// The handle that takes audio.
pub struct Dictation {
    mailbox: SyncSender<Message>,
    queued: Arc<AtomicUsize>,
    // Only feed receives, through &mut self. Keep the handle Sync.
    room: Mutex<Receiver<()>>,
    cancels: Arc<Cancels>,
    /// A loss was sent and no audio got in since.
    gap_sent: bool,
    input_ended: bool,
    shutdown: Arc<AtomicBool>,
    dropped: Arc<AtomicUsize>,
    owner: Option<JoinHandle<()>>,
    worker: ThreadId,
}

/// The updates, in order. The stream ends when the driver stops.
pub struct Updates {
    updates: Receiver<Update>,
    queued: Arc<AtomicUsize>,
}

impl Updates {
    fn taken(&self, update: &Update) {
        if let Update::Text { view, .. } = update {
            self.queued.fetch_sub(cost(view), Ordering::SeqCst);
        }
    }

    /// The next update, `None` once the driver has stopped.
    pub fn recv(&self) -> Option<Update> {
        let update = self.updates.recv().ok()?;
        self.taken(&update);
        Some(update)
    }

    pub fn recv_timeout(&self, timeout: Duration) -> std::result::Result<Update, RecvTimeoutError> {
        let update = self.updates.recv_timeout(timeout)?;
        self.taken(&update);
        Ok(update)
    }

    pub fn try_recv(&self) -> std::result::Result<Update, TryRecvError> {
        let update = self.updates.try_recv()?;
        self.taken(&update);
        Ok(update)
    }
}

impl Iterator for &Updates {
    type Item = Update;

    fn next(&mut self) -> Option<Update> {
        self.recv()
    }
}

fn cost(view: &Snapshot) -> usize {
    view.committed.len()
        + view.tentative.len()
        + (view.gaps.len() + view.tentative_gaps.len()) * size_of::<usize>()
        + size_of::<Update>()
}

fn audio_charge(audio: &[f32]) -> usize {
    audio.len().max(MIN_CHARGE)
}

fn thread(name: &str) -> io::Result<Builder> {
    Ok(Builder::new().name(name.into()))
}

fn start_error(role: &str, error: &io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!("Cannot start the {role} thread: {error}"),
    )
}

impl Dictation {
    /// Returns once both threads have started, or an error naming the
    /// thread that could not start and the system's reason.
    pub fn start(
        source: Source,
        decoders: Arc<Decoders>,
        settings: Settings,
    ) -> io::Result<(Self, Updates)> {
        let dropped = Arc::new(AtomicUsize::new(0));
        let listener = match source {
            Source::Listener(listener) => listener,
            Source::Whole { vad, threshold } => {
                let diagnostics = settings.diagnostics.clone();
                let lost = Arc::clone(&dropped);
                Listener::open_ended(vad, threshold).with_observer(move |at, observation| {
                    if let crate::listen::Observation::Vad {
                        result: Err(error), ..
                    } = observation
                    {
                        report(&diagnostics, &lost, Diagnostic::VadFailed { at, error });
                    }
                })
            }
        };
        let live = LiveListener::new(listener, decoders.previews().map(|p| p.agreement));
        let notes = settings.notes;
        let shutdown = Arc::clone(&settings.shutdown);
        Self::start_with(live, settings, dropped, thread, move |job| {
            run(&decoders, job, &shutdown, notes)
        })
    }

    fn start_with(
        live: LiveListener,
        settings: Settings,
        dropped: Arc<AtomicUsize>,
        builder: fn(&str) -> io::Result<Builder>,
        decode: impl FnMut(Job) -> Reply + Send + 'static,
    ) -> io::Result<(Self, Updates)> {
        let (mailbox, messages) = mpsc::sync_channel(MAILBOX);
        let (ready, started) = mpsc::sync_channel(1);
        let (send_updates, updates) = mpsc::channel();
        let queued = Arc::new(AtomicUsize::new(0));
        let cancels = Arc::new(Cancels::default());
        let queued_updates = Arc::new(AtomicUsize::new(0));
        let (notify, room) = mpsc::sync_channel(1);
        let shutdown = Arc::clone(&settings.shutdown);
        let owner = Owner {
            live,
            mailbox: mailbox.clone(),
            updates: send_updates,
            queued_updates: Arc::clone(&queued_updates),
            queued_audio: Arc::clone(&queued),
            notify,
            cancels: Arc::clone(&cancels),
            dropped: Arc::clone(&dropped),
            settings,
            busy: false,
            open: BTreeMap::new(),
            input_ended: false,
        };
        let owner = builder("dictation")
            .and_then(|b| b.spawn(move || owner.run(decode, &messages, &ready, builder)))
            .map_err(|e| start_error("dictation", &e))?;
        let worker = match started.recv().unwrap_or_else(|e| Err(io::Error::other(e))) {
            Ok(id) => id,
            Err(error) => {
                if let Err(panic) = owner.join() {
                    std::panic::resume_unwind(panic);
                }
                return Err(error);
            }
        };
        Ok((
            Self {
                mailbox,
                queued,
                room: Mutex::new(room),
                cancels,
                worker,
                gap_sent: false,
                input_ended: false,
                shutdown,
                dropped,
                owner: Some(owner),
            },
            Updates {
                updates,
                queued: queued_updates,
            },
        ))
    }

    /// Run all of `samples` through a driver of its own and hand every update
    /// to `each`, which runs on the calling thread. For audio that is all
    /// there already, such as a file with [`Source::Whole`].
    ///
    /// It feeds on a thread of its own while it reads, so updates never pile
    /// up however long the audio is. `Break` stops at once and abandons what
    /// is not done, which sets [`Settings::shutdown`]. Fails only if a thread
    /// cannot start. A panic of any of the threads goes on here.
    pub fn run(
        source: Source,
        decoders: Arc<Decoders>,
        settings: Settings,
        samples: &[f32],
        each: impl FnMut(Update) -> ControlFlow<()>,
    ) -> io::Result<()> {
        let (driver, updates) = Self::start(source, decoders, settings)?;
        driver.run_with(
            &updates,
            thread,
            |driver| {
                driver.feed(samples);
            },
            each,
        )
    }

    fn run_with(
        self,
        updates: &Updates,
        builder: fn(&str) -> io::Result<Builder>,
        feed: impl FnOnce(&mut Self) + Send,
        mut each: impl FnMut(Update) -> ControlFlow<()>,
    ) -> io::Result<()> {
        let shutdown = Arc::clone(&self.shutdown);
        std::thread::scope(|scope| {
            // The feeder owns the driver. If it fails to start or panics, the
            // driver is dropped, and that ends the updates read below.
            let feeder = builder("dictation-feed")
                .and_then(|b| {
                    b.spawn_scoped(scope, move || {
                        let mut driver = self;
                        feed(&mut driver);
                        driver.end_of_input();
                        driver
                    })
                })
                .map_err(|e| start_error("feeding", &e))?;
            let mut stopped = false;
            for update in updates {
                if each(update).is_break() {
                    stopped = true;
                    shutdown.store(true, Ordering::SeqCst);
                    break;
                }
            }
            match feeder.join() {
                Ok(driver) if stopped => drop(driver),
                Ok(driver) => {
                    driver.join();
                }
                Err(panic) => std::panic::resume_unwind(panic),
            }
            Ok(())
        })
    }

    /// Audio as it arrives, 16 kHz mono. Never blocks. If too much audio is
    /// waiting, it is refused, and the dictation going on ends as if the
    /// audio had been interrupted there. With [`Source::Whole`], this ends
    /// the only dictation if it has started. The queue holds 30 seconds,
    /// counting each nonempty chunk as at least 20 ms.
    /// After [end of input](Self::end_of_input), on shutdown or after a
    /// driver panic, returns [`PushError::Stopped`] even for an empty slice.
    pub fn push(&mut self, audio: &[f32]) -> Result<(), PushError> {
        if self.stopped() {
            return Err(PushError::Stopped);
        }
        if audio.is_empty() {
            return Ok(());
        }
        if !self.fits(audio) {
            if !self.gap(Lost::Overflow) {
                return Err(PushError::Stopped);
            }
            return Err(PushError::Overflow);
        }
        self.audio(audio)
    }

    /// Wait for room and return the number of samples accepted into the
    /// mailbox, a shorter prefix if the driver stopped. Read the updates
    /// concurrently or use [`Self::run`], which does.
    pub fn feed(&mut self, audio: &[f32]) -> usize {
        let mut accepted = 0;
        for chunk in audio.chunks(SAMPLE_RATE) {
            while !self.fits(chunk) {
                // An external shutdown flag can change without a message.
                if self.stopped()
                    || self
                        .room
                        .get_mut()
                        .unwrap_or_else(PoisonError::into_inner)
                        .recv_timeout(Duration::from_millis(100))
                        == Err(RecvTimeoutError::Disconnected)
                {
                    return accepted;
                }
            }
            if self.stopped() || self.audio(chunk).is_err() {
                break;
            }
            accepted += chunk.len();
        }
        accepted
    }

    fn fits(&self, audio: &[f32]) -> bool {
        self.queued.load(Ordering::SeqCst) + audio_charge(audio) <= AUDIO_BUDGET
    }

    /// Count `audio` as waiting and send it.
    fn audio(&mut self, audio: &[f32]) -> Result<(), PushError> {
        let charge = audio_charge(audio);
        self.queued.fetch_add(charge, Ordering::SeqCst);
        if !self.send(Message::Audio(audio.to_vec())) {
            self.queued.fetch_sub(charge, Ordering::SeqCst);
            return Err(PushError::Stopped);
        }
        self.gap_sent = false;
        Ok(())
    }

    /// Whether the driver has stopped accepting audio.
    pub fn stopped(&self) -> bool {
        self.input_ended
            || self.shutdown.load(Ordering::SeqCst)
            || self.owner.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// The audio stopped, and what comes next does not follow it.
    /// With [`Source::Whole`], a gap before the first sample has no effect.
    /// Once the dictation starts, a gap ends it and the driver accepts but
    /// ignores later audio. You still need to call [`Self::end_of_input`].
    /// Until more audio arrives, the first loss (including overflow) counts.
    pub fn lost(&mut self) {
        if !self.input_ended {
            self.gap(Lost::Interrupted);
        }
    }

    fn gap(&mut self, reason: Lost) -> bool {
        if !self.gap_sent {
            self.gap_sent = self.send(Message::Lost(reason));
        }
        self.gap_sent
    }

    /// No more audio comes. The driver stops once every dictation has ended.
    pub fn end_of_input(&mut self) {
        if !self.input_ended {
            self.input_ended = true;
            self.send(Message::EndOfInput);
        }
    }

    /// Drop dictation `id` if its `Done` has not been sent yet. It then ends
    /// as [`Dropped::Cancelled`], even if its text is ready or audio is
    /// waiting. Never refused: afterwards either `Done` was already sent, or
    /// it never will be. Does nothing for a dictation of another driver, or
    /// one that is over.
    pub fn cancel(&self, id: DictationId) {
        self.cancels.waiting().insert(id);
        // The owner clears this before it looks, so whoever finds it set has
        // added its cancel in time to be seen.
        if !self.cancels.announced.swap(true, Ordering::SeqCst) {
            self.send(Message::Cancel);
        }
    }

    /// Diagnostics that found no room.
    pub fn diagnostics_dropped(&self) -> usize {
        self.dropped.load(Ordering::SeqCst)
    }

    /// Wait until the driver has stopped by itself, after the end of the
    /// input, and return how many diagnostics found no room. A panic of the
    /// driver's threads goes on here. From a driver callback this acts like
    /// dropping the handle and returns the count so far, without waiting.
    pub fn join(mut self) -> usize {
        if self.on_driver_thread() {
            return self.diagnostics_dropped();
        }
        if let Some(owner) = self.owner.take()
            && let Err(panic) = owner.join()
        {
            std::panic::resume_unwind(panic);
        }
        self.diagnostics_dropped()
    }

    fn on_driver_thread(&self) -> bool {
        let here = std::thread::current().id();
        here == self.worker || self.owner.as_ref().is_some_and(|o| here == o.thread().id())
    }

    /// Space for each kind of message is reserved in MAILBOX.
    fn send(&self, message: Message) -> bool {
        match self.mailbox.try_send(message) {
            Ok(()) => true,
            Err(TrySendError::Disconnected(_)) => false,
            Err(TrySendError::Full(_)) => unreachable!("reserved mailbox space"),
        }
    }
}

impl Drop for Dictation {
    /// Stops at once: every dictation not done is abandoned.
    fn drop(&mut self) {
        if self.owner.is_none() {
            return;
        }
        self.shutdown.store(true, Ordering::SeqCst);
        self.send(Message::Shutdown);
        // The owner joins the worker, so neither can wait for the owner.
        if self.on_driver_thread() {
            return;
        }
        if let Some(owner) = self.owner.take()
            && let Err(panic) = owner.join()
            && !std::thread::panicking()
        {
            std::panic::resume_unwind(panic);
        }
    }
}

struct Owner {
    live: LiveListener,
    mailbox: SyncSender<Message>,
    cancels: Arc<Cancels>,
    updates: Sender<Update>,
    queued_updates: Arc<AtomicUsize>,
    queued_audio: Arc<AtomicUsize>,
    notify: SyncSender<()>,
    dropped: Arc<AtomicUsize>,
    settings: Settings,
    /// A job is on the worker.
    busy: bool,
    /// Every Started still owed a Done or Abandoned, even if the listener
    /// panics halfway through a chunk. The value is its last published text.
    open: BTreeMap<DictationId, Option<Snapshot>>,
    input_ended: bool,
}

impl Drop for Owner {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.settings.shutdown.store(true, Ordering::SeqCst);
            self.abandon_all(Dropped::OwnerDied);
        }
    }
}

impl Owner {
    fn run(
        mut self,
        decode: impl FnMut(Job) -> Reply + Send,
        messages: &Receiver<Message>,
        ready: &SyncSender<io::Result<ThreadId>>,
        builder: fn(&str) -> io::Result<Builder>,
    ) {
        // The worker must also stop and be joined if the listener panics.
        std::thread::scope(move |scope| {
            let (jobs, work) = mpsc::sync_channel(1);
            let mailbox = self.mailbox.clone();
            let shutdown = Arc::clone(&self.settings.shutdown);
            let spawn = builder("dictation-stt").and_then(|b| {
                b.spawn_scoped(scope, move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        worker(decode, &work, &mailbox);
                    }));
                    if let Err(panic) = result {
                        // Stop input even if the owner has a backlog. If it
                        // is sleeping instead, wake it to join us.
                        shutdown.store(true, Ordering::SeqCst);
                        mailbox.send(Message::Shutdown).ok();
                        std::panic::resume_unwind(panic);
                    }
                })
            });
            let worker = match spawn {
                Ok(worker) => worker,
                Err(e) => {
                    ready.send(Err(start_error("transcription", &e))).ok();
                    return;
                }
            };
            if ready.send(Ok(worker.thread().id())).is_err() {
                return;
            }
            self.drive(messages, &jobs);
            drop(jobs);
            if let Err(panic) = worker.join() {
                self.abandon_all(Dropped::WorkerDied);
                std::panic::resume_unwind(panic);
            }
            self.abandon_all(Dropped::Shutdown);
        });
    }

    fn drive(&mut self, messages: &Receiver<Message>, jobs: &SyncSender<Job>) {
        let mut events = Vec::new();
        while let Ok(message) = messages.recv() {
            if self.settings.shutdown.load(Ordering::SeqCst) {
                break;
            }
            match message {
                Message::Audio(audio) => {
                    self.queued_audio
                        .fetch_sub(audio_charge(&audio), Ordering::SeqCst);
                    // One wake suffices: the sole producer rechecks capacity.
                    self.notify.try_send(()).ok();
                    if !self.input_ended {
                        self.live.process(&audio, |event| {
                            events.push(event);
                            true
                        });
                    }
                }
                Message::Lost(reason) => events.extend(self.live.audio_lost(reason)),
                Message::EndOfInput => {
                    if !self.input_ended {
                        self.input_ended = true;
                        events.extend(self.live.audio_lost(Lost::EndOfInput));
                    }
                }
                // Applied by finish, like those that come with any other message.
                Message::Cancel => self.cancels.announced.store(false, Ordering::SeqCst),
                Message::Completed(completion) => self.complete(completion),
                Message::Shutdown => break,
            }
            for event in events.drain(..) {
                self.event(event);
            }
            self.publish();
            self.finish();
            // The worker is gone. Its end says why, so go and join it.
            if !self.schedule(jobs) {
                break;
            }
            if self.input_ended && self.live.is_empty() && !self.busy {
                break;
            }
        }
    }

    fn abandon_all(&mut self, reason: Dropped) {
        for id in std::mem::take(&mut self.open).into_keys() {
            self.send(Update::Abandoned { id, reason });
        }
    }

    fn send(&self, update: Update) {
        // A consumer that hung up wants nothing more.
        self.updates.send(update).ok();
    }

    fn event(&mut self, event: ListenerEvent) {
        match event {
            ListenerEvent::Started { id } => {
                self.open.insert(id, None);
                self.send(Update::Started { id });
            }
            ListenerEvent::Piece { id, range, forced } => {
                self.send(Update::Cut { id, range, forced });
            }
            ListenerEvent::Finished { id, reason } => self.send(Update::Ended { id, reason }),
            ListenerEvent::Abandoned { id, reason } => self.abandon(id, reason),
        }
    }

    fn abandon(&mut self, id: DictationId, reason: Dropped) {
        self.open.remove(&id);
        self.send(Update::Abandoned { id, reason });
    }

    fn cancel(&mut self, id: DictationId) {
        if self.live.cancel(id) {
            self.abandon(id, Dropped::Cancelled);
        }
    }

    /// Give the text of the dictation going on if it changed.
    fn publish(&mut self) {
        let Some(id) = self.live.active() else {
            return;
        };
        let shown = self.open.get_mut(&id).expect("started dictation");
        let previous = shown.as_ref();
        let Some(view) = self.live.snapshot(previous) else {
            return;
        };
        if !view.changed_from(previous) {
            return;
        }
        let cost = cost(&view);
        if self.queued_updates.load(Ordering::SeqCst) + cost > UPDATE_BUDGET {
            self.live.cancel(id);
            self.abandon(id, Dropped::ConsumerLag);
            return;
        }
        self.queued_updates.fetch_add(cost, Ordering::SeqCst);
        *shown = Some(view.clone());
        self.send(Update::Text { id, view });
    }

    /// Apply the waiting cancels, and hand over the final text of dictations
    /// whose text is all there, in the order they ended.
    fn finish(&mut self) {
        let cancels = Arc::clone(&self.cancels);
        loop {
            // Held until the update is sent: a cancel comes either before it
            // and wins, or after it.
            let mut waiting = cancels.waiting();
            for id in std::mem::take(&mut *waiting) {
                self.cancel(id);
            }
            let Some(finished) = self.live.pop_finished() else {
                return;
            };
            let id = finished.dictation_id;
            let text = finished.into_final_text();
            let shown = self.open.remove(&id).expect("started dictation");
            self.send(Update::Done { id, text, shown });
        }
    }

    /// Give the worker its next job. False if there is no worker to take it.
    fn schedule(&mut self, jobs: &SyncSender<Job>) -> bool {
        if !self.busy
            && let Some(job) = self.live.job()
        {
            // A worker that panics after this wakes us with its shutdown message.
            self.busy = jobs.send(job).is_ok();
            return self.busy;
        }
        true
    }

    fn complete(&mut self, completion: Completion) {
        self.busy = false;
        if self.settings.diagnostics.is_some() {
            report(
                &self.settings.diagnostics,
                &self.dropped,
                completion.diagnostic(),
            );
        }
        self.live.complete(completion.reply);
    }
}

fn worker(
    mut decode: impl FnMut(Job) -> Reply,
    jobs: &Receiver<Job>,
    mailbox: &SyncSender<Message>,
) {
    for job in jobs {
        let started = Instant::now();
        let reply = decode(job);
        let message = Message::Completed(Completion {
            reply,
            took: started.elapsed(),
        });
        if mailbox.send(message).is_err() {
            return;
        }
    }
}

fn run(
    decoders: &Decoders,
    job: Job,
    shutdown: &AtomicBool,
    notes: fn(JobInfo, Note<'_>),
) -> Reply {
    match job {
        Job::Preview(request) => {
            // Dictation::start enables previews only with these same decoders.
            let (_, options) = decoders.preview.as_ref().expect("previews enabled");
            let stop = || request.cancelled() || shutdown.load(Ordering::SeqCst);
            let result = decoders
                .engine
                .preview(
                    &request.clip,
                    0..request.range.len(),
                    options,
                    Cancel::when(&stop),
                )
                .map(|report| Cleaned {
                    text: preview_text(&report.transcript, &mut |note| notes(request.about, note)),
                    work: report.work(),
                    retry_failure: None,
                })
                .map_err(Arc::new);
            Reply::Preview(request, result)
        }
        Job::Final(request) => {
            let stop = || request.cancelled() || shutdown.load(Ordering::SeqCst);
            let result = decoders
                .cleaner
                .transcribe_growing(
                    &decoders.engine,
                    &request.clip,
                    request.range.len(),
                    Cancel::when(&stop),
                    &mut |note| notes(request.about, note),
                )
                .map_err(Arc::new);
            Reply::Final(request, result)
        }
    }
}
