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
//! One owner thread holds the state. Audio, the end of the input, cancels and
//! finished jobs reach it through one mailbox, in that order, so a final that
//! is ready is handed over even while no audio comes. One worker thread runs
//! one transcription at a time, the finals of dictations that are over first,
//! in the order they ended, then the jobs of the one going on.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use roest_whisper::transcript::Work;
use roest_whisper::{
    Cancel, Engine, Error, PreparedOptions, PreparedPreview, Result, TranscribeOptions, Transcript,
};

use crate::listen::Listener;
use crate::live::filter::{self, Cleaner, Note};
use crate::live::{FinalText, Job, ListenerEvent, LiveListener, Snapshot};
use crate::vad::{SAMPLE_RATE, Stream, Threshold};

/// Audio waiting in the mailbox before [`Dictation::push`] refuses more: 30 s.
const AUDIO_BUDGET: usize = 30 * SAMPLE_RATE;

/// Bytes of text updates waiting for the consumer. A dictation whose text
/// would go past it is abandoned, since updates are never merged or dropped.
const UPDATE_BUDGET: usize = 8 << 20;

/// Why a dictation was abandoned because its updates were not read.
pub const CONSUMER_LAG: &str = "the updates were not read";

/// Why a dictation was abandoned because audio was refused.
pub const OVERFLOW: &str = "audio came faster than it was handled";

/// Why a dictation was abandoned at shutdown.
pub const SHUTDOWN: &str = "shutting down";

/// Why a dictation was abandoned when the transcription thread panicked.
pub const WORKER_DIED: &str = "the transcription thread panicked";

/// The engine and how it is asked, for finals and, optionally, previews.
pub struct Decoders {
    engine: Arc<Engine>,
    final_decode: PreparedOptions,
    preview: Option<PreparedPreview>,
    cleaner: Cleaner,
}

impl Decoders {
    /// Without `previews`, nothing is shown while someone speaks but what is
    /// final, and the final text is the same.
    /// The engine can be shared, such as by decoders with other options.
    pub fn new(engine: Arc<Engine>, options: TranscribeOptions, previews: bool) -> Result<Self> {
        let preview = previews
            .then(|| Job::prepare_preview(&engine, &options))
            .transpose()?;
        let cleaner = Cleaner::new(&engine, &options)?;
        let final_decode = engine.prepare_options(options)?;
        Ok(Self {
            engine,
            final_decode,
            preview,
            cleaner,
        })
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// The prepared options of the finals.
    pub fn final_options(&self) -> &PreparedOptions {
        &self.final_decode
    }

    pub fn previews(&self) -> bool {
        self.preview.is_some()
    }
}

/// Where dictations come from.
// Given once, to start a driver, so the sizes of the kinds do not matter.
#[allow(clippy::large_enum_variant)]
pub enum Source {
    /// A listener: wake word, recording, end.
    Listener(Listener),
    /// The whole input is one dictation, cut into pieces as a dictation is,
    /// and ended by [`Dictation::end_of_input`]. For a file.
    Whole { vad: Stream, threshold: Threshold },
}

/// What the consumer is told, in order.
#[derive(Clone, Debug)]
pub enum Update {
    /// A dictation began.
    Started { id: u64 },
    /// The text of the dictation going on changed.
    Text { id: u64, view: Snapshot },
    /// A piece was cut off the dictation going on, which goes on.
    Cut {
        id: u64,
        range: Range<usize>,
        forced: bool,
    },
    /// No more audio for this dictation. Its final text follows.
    Ended { id: u64, reason: &'static str },
    /// The final text, and the last text given for it before it ended. `shown`
    /// is `None` if no text was given while it was spoken.
    Done {
        id: u64,
        text: FinalText,
        shown: Option<Snapshot>,
    },
    /// The dictation is over and has no text.
    Abandoned { id: u64, reason: &'static str },
}

/// How a job went, for [`Diagnostic::Job`].
#[derive(Clone, Copy, Debug)]
pub enum JobOutcome {
    Done(Work),
    Cancelled,
    Failed,
}

/// What a benchmark or a log wants to know beside the text.
#[derive(Clone, Debug)]
pub enum Diagnostic {
    /// A job came back.
    Job {
        range: Range<usize>,
        preview: bool,
        took: Duration,
        outcome: JobOutcome,
    },
}

/// What the driver is told beside the source and the decoders.
pub struct Settings {
    /// Set by whoever stops the program, such as at Ctrl+C. Jobs stop early.
    pub shutdown: Arc<AtomicBool>,
    /// Gets diagnostics while there is room. Those that find none are
    /// counted by [`Dictation::diagnostics_dropped`].
    pub diagnostics: Option<SyncSender<Diagnostic>>,
    /// Gets what the cleaner did, on the worker thread.
    pub notes: fn(Note<'_>),
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            shutdown: Arc::default(),
            diagnostics: None,
            notes: |_| {},
        }
    }
}

/// Audio was refused: the dictation going on will end as interrupted.
#[derive(Debug)]
pub struct Overflow;

enum Message {
    Audio(Vec<f32>),
    /// Audio was refused here, or lost before it came.
    Lost(&'static str),
    EndOfInput,
    Cancel(u64),
    Completed(Completion),
    /// The worker panicked, with what it panicked with.
    WorkerDied(Box<dyn std::any::Any + Send>),
    Shutdown,
}

enum Outcome {
    /// The transcript supplies the tokens of the next preview.
    Preview(Transcript, String),
    Final(String, Work),
}

struct Completion {
    job: Job,
    result: Result<Outcome>,
    took: Duration,
}

/// The handle that takes audio.
pub struct Dictation {
    mailbox: Sender<Message>,
    queued: Arc<AtomicUsize>,
    /// A loss was sent for refused audio, and no audio got in since.
    gap_sent: bool,
    shutdown: Arc<AtomicBool>,
    dropped: Arc<AtomicUsize>,
    owner: Option<JoinHandle<()>>,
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
        + view.gaps.len() * size_of::<usize>()
        + size_of::<Update>()
}

impl Dictation {
    pub fn start(source: Source, decoders: Arc<Decoders>, settings: Settings) -> (Self, Updates) {
        let listener = match source {
            Source::Listener(listener) => listener,
            Source::Whole { vad, threshold } => Listener::open_ended(vad, threshold),
        };
        let mut live = LiveListener::new(listener);
        if !decoders.previews() {
            live = live.without_previews();
        }
        let (mailbox, messages) = mpsc::channel();
        let (send_updates, updates) = mpsc::channel();
        let queued = Arc::new(AtomicUsize::new(0));
        let queued_updates = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        let shutdown = Arc::clone(&settings.shutdown);
        let owner = Owner {
            live,
            mailbox: mailbox.clone(),
            updates: send_updates,
            queued_updates: Arc::clone(&queued_updates),
            queued_audio: Arc::clone(&queued),
            dropped: Arc::clone(&dropped),
            settings,
            busy: false,
            current: None,
            published: None,
            shown: HashMap::new(),
            input_ended: false,
        };
        let owner = std::thread::Builder::new()
            .name("dictation".into())
            .spawn(move || owner.run(&decoders, &messages))
            .expect("spawn the dictation thread");
        (
            Self {
                mailbox,
                queued,
                gap_sent: false,
                shutdown,
                dropped,
                owner: Some(owner),
            },
            Updates {
                updates,
                queued: queued_updates,
            },
        )
    }

    /// Audio as it arrives, 16 kHz mono. Never blocks. If too much audio is
    /// waiting, it is refused, and the dictation going on ends as if the
    /// audio had been interrupted there.
    pub fn push(&mut self, audio: &[f32]) -> std::result::Result<(), Overflow> {
        if audio.is_empty() {
            return Ok(());
        }
        if self.queued.load(Ordering::SeqCst) + audio.len() > AUDIO_BUDGET {
            if !self.gap_sent {
                self.gap_sent = true;
                self.send(Message::Lost(OVERFLOW));
            }
            return Err(Overflow);
        }
        self.gap_sent = false;
        self.audio(audio);
        Ok(())
    }

    /// Audio from a file: waits for room rather than refusing it. Returns at
    /// once if the driver has stopped.
    pub fn feed(&mut self, mut audio: &[f32]) {
        const CHUNK: usize = SAMPLE_RATE;
        while !audio.is_empty() {
            let (now, rest) = audio.split_at(audio.len().min(CHUNK));
            while self.queued.load(Ordering::SeqCst) + now.len() > AUDIO_BUDGET {
                if self.stopped() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            self.gap_sent = false;
            self.audio(now);
            audio = rest;
        }
    }

    /// Count `audio` as waiting and send it.
    fn audio(&self, audio: &[f32]) {
        self.queued.fetch_add(audio.len(), Ordering::SeqCst);
        if !self.send(Message::Audio(audio.to_vec())) {
            self.queued.fetch_sub(audio.len(), Ordering::SeqCst);
        }
    }

    /// The owner has stopped or is stopping, and takes no more audio.
    fn stopped(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
            || self.owner.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// The audio stopped, and what comes next does not follow it.
    pub fn lost(&mut self, reason: &'static str) {
        self.gap_sent = false;
        self.send(Message::Lost(reason));
    }

    /// No more audio comes. The driver stops once every dictation has ended.
    pub fn end_of_input(&mut self) {
        self.send(Message::EndOfInput);
    }

    /// Drop dictation `id` if it has not had its `Done` yet.
    pub fn cancel(&self, id: u64) {
        self.send(Message::Cancel(id));
    }

    /// Diagnostics that found no room.
    pub fn diagnostics_dropped(&self) -> usize {
        self.dropped.load(Ordering::SeqCst)
    }

    /// Wait until the driver has stopped by itself, after the end of the
    /// input, and return how many diagnostics found no room. A panic of the
    /// driver's threads goes on here.
    pub fn join(mut self) -> usize {
        if let Some(owner) = self.owner.take()
            && let Err(panic) = owner.join()
        {
            std::panic::resume_unwind(panic);
        }
        self.diagnostics_dropped()
    }

    /// Whether the owner got it. It is gone only once it has stopped.
    fn send(&self, message: Message) -> bool {
        self.mailbox.send(message).is_ok()
    }
}

impl Drop for Dictation {
    /// Stops at once: every dictation not done is abandoned.
    fn drop(&mut self) {
        let Some(owner) = self.owner.take() else {
            return;
        };
        self.shutdown.store(true, Ordering::SeqCst);
        self.send(Message::Shutdown);
        if owner.join().is_err() && !std::thread::panicking() {
            panic!("the dictation thread panicked");
        }
    }
}

struct Owner {
    live: LiveListener,
    mailbox: Sender<Message>,
    updates: Sender<Update>,
    queued_updates: Arc<AtomicUsize>,
    queued_audio: Arc<AtomicUsize>,
    dropped: Arc<AtomicUsize>,
    settings: Settings,
    /// A job is on the worker.
    busy: bool,
    /// The dictation going on.
    current: Option<u64>,
    /// The text last given for the dictation going on.
    published: Option<Snapshot>,
    /// The text last given for each dictation that ended without `Done` yet.
    shown: HashMap<u64, Option<Snapshot>>,
    input_ended: bool,
}

impl Owner {
    fn run(mut self, decoders: &Arc<Decoders>, messages: &Receiver<Message>) {
        let (jobs, work) = mpsc::channel::<Job>();
        let worker = {
            let decoders = Arc::clone(decoders);
            let mailbox = self.mailbox.clone();
            let shutdown = Arc::clone(&self.settings.shutdown);
            let notes = self.settings.notes;
            std::thread::Builder::new()
                .name("dictation-stt".into())
                .spawn(move || worker(&decoders, &work, &mailbox, &shutdown, notes))
                .expect("spawn the transcription thread")
        };
        let mut events = Vec::new();
        let mut died = None;
        while let Ok(message) = messages.recv() {
            if self.settings.shutdown.load(Ordering::SeqCst) {
                break;
            }
            match message {
                Message::Audio(audio) => {
                    self.queued_audio.fetch_sub(audio.len(), Ordering::SeqCst);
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
                        events.extend(self.live.end_of_input());
                    }
                }
                Message::Cancel(id) => self.cancel(id),
                Message::Completed(completion) => self.complete(completion),
                Message::WorkerDied(panic) => {
                    died = Some(panic);
                    break;
                }
                Message::Shutdown => break,
            }
            for event in events.drain(..) {
                self.event(event);
            }
            self.publish();
            self.finish();
            self.schedule(&jobs);
            if self.input_ended
                && self.current.is_none()
                && self.live.finished().next().is_none()
                && !self.busy
            {
                break;
            }
        }
        // Every dictation that started ends once.
        let open: Vec<u64> = self
            .current
            .take()
            .into_iter()
            .chain(self.live.finished().map(|f| f.dictation_id))
            .collect();
        let reason = if died.is_some() {
            WORKER_DIED
        } else {
            SHUTDOWN
        };
        for id in open {
            self.send(Update::Abandoned { id, reason });
        }
        drop(jobs);
        if worker.join().is_err() {
            panic!("the transcription thread panicked");
        }
        // The updates end before the panic goes on to whoever joins.
        drop(self);
        if let Some(panic) = died {
            std::panic::resume_unwind(panic);
        }
    }

    fn send(&self, update: Update) {
        // A consumer that hung up wants nothing more.
        self.updates.send(update).ok();
    }

    fn event(&mut self, event: ListenerEvent) {
        match event {
            ListenerEvent::Started { dictation_id } => {
                self.current = Some(dictation_id);
                self.published = None;
                self.send(Update::Started { id: dictation_id });
            }
            ListenerEvent::Piece { range, forced } => {
                if let Some(id) = self.current {
                    self.send(Update::Cut { id, range, forced });
                }
            }
            ListenerEvent::Finished {
                dictation_id,
                reason,
            } => {
                self.current = None;
                self.shown.insert(dictation_id, self.published.take());
                self.send(Update::Ended {
                    id: dictation_id,
                    reason,
                });
            }
            ListenerEvent::Abandoned { reason } => {
                if let Some(id) = self.current.take() {
                    self.published = None;
                    self.send(Update::Abandoned { id, reason });
                }
            }
        }
    }

    fn cancel(&mut self, id: u64) {
        if self.live.cancel(id) {
            if self.current == Some(id) {
                self.current = None;
                self.published = None;
            }
            self.shown.remove(&id);
            self.send(Update::Abandoned {
                id,
                reason: "cancelled",
            });
        }
    }

    /// Give the text of the dictation going on if it changed.
    fn publish(&mut self) {
        let (Some(id), Some(view)) = (self.current, self.live.snapshot()) else {
            return;
        };
        let changed = self.published.as_ref().is_none_or(|shown| {
            shown.committed != view.committed
                || shown.tentative != view.tentative
                || shown.gaps != view.gaps
        });
        if !changed
            || (self.published.is_none() && view.committed.is_empty() && view.tentative.is_empty())
        {
            return;
        }
        let cost = cost(&view);
        if self.queued_updates.load(Ordering::SeqCst) + cost > UPDATE_BUDGET {
            self.live.cancel(id);
            self.current = None;
            self.published = None;
            self.send(Update::Abandoned {
                id,
                reason: CONSUMER_LAG,
            });
            return;
        }
        self.queued_updates.fetch_add(cost, Ordering::SeqCst);
        self.published = Some(view.clone());
        self.send(Update::Text { id, view });
    }

    /// Hand over the final text of dictations whose text is all there, in
    /// the order they ended.
    fn finish(&mut self) {
        while let Some(finished) = self.live.pop_finished() {
            let id = finished.dictation_id;
            let shown = self.shown.remove(&id).flatten();
            self.send(Update::Done {
                id,
                text: finished.final_text(),
                shown,
            });
        }
    }

    fn schedule(&mut self, jobs: &Sender<Job>) {
        if self.busy {
            return;
        }
        if let Some(job) = self.live.job() {
            // The worker lives as long as this thread.
            jobs.send(job).ok();
            self.busy = true;
        }
    }

    /// As `rost live-test` always has: a preview that failed is asked for
    /// again, a final that failed leaves a gap.
    fn complete(&mut self, Completion { job, result, took }: Completion) {
        self.busy = false;
        let outcome = match &result {
            Ok(Outcome::Preview(transcript, _)) => JobOutcome::Done(transcript.work),
            Ok(Outcome::Final(_, work)) => JobOutcome::Done(*work),
            Err(Error::Cancelled) => JobOutcome::Cancelled,
            Err(_) => JobOutcome::Failed,
        };
        if let Some(diagnostics) = &self.settings.diagnostics {
            let diagnostic = Diagnostic::Job {
                range: job.range(),
                preview: job.is_preview(),
                took,
                outcome,
            };
            if diagnostics.try_send(diagnostic).is_err() {
                self.dropped.fetch_add(1, Ordering::SeqCst);
            }
        }
        match result {
            Ok(Outcome::Preview(transcript, text)) => {
                self.live.apply_preview(&job, &transcript, text);
            }
            Ok(Outcome::Final(text, _)) => self.live.apply_final(&job, text),
            Err(_) if job.is_preview() => self.live.retry(&job),
            Err(_) => self.live.fail_final(&job),
        }
    }
}

fn worker(
    decoders: &Decoders,
    jobs: &Receiver<Job>,
    mailbox: &Sender<Message>,
    shutdown: &AtomicBool,
    mut notes: fn(Note<'_>),
) {
    for job in jobs {
        let started = Instant::now();
        // A panic, in the engine or in `notes`, is handed to the owner, which
        // ends every dictation before passing it on, so that nothing waits
        // for a job that never comes back.
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(decoders, &job, shutdown, &mut notes)
        }));
        let message = match run {
            Ok(result) => Message::Completed(Completion {
                job,
                result,
                took: started.elapsed(),
            }),
            Err(panic) => {
                mailbox.send(Message::WorkerDied(panic)).ok();
                return;
            }
        };
        if mailbox.send(message).is_err() {
            return;
        }
    }
}

fn run(
    decoders: &Decoders,
    job: &Job,
    shutdown: &AtomicBool,
    notes: &mut fn(Note<'_>),
) -> Result<Outcome> {
    let stop = || shutdown.load(Ordering::SeqCst);
    let cancel = Cancel::when(&stop);
    {
        match &decoders.preview {
            Some(preview) if job.is_preview() => job
                .run(
                    (&decoders.engine, &decoders.final_decode),
                    (&decoders.engine, preview),
                    cancel,
                )
                .map(|report| {
                    let text = filter::preview_text(&report.transcript, notes);
                    Outcome::Preview(report.transcript, text)
                }),
            // Previews are never handed out without their options.
            _ if job.is_preview() => Err(Error::Cancelled),
            _ => decoders
                .cleaner
                .final_text(job, &decoders.engine, &decoders.final_decode, cancel, notes)
                .map(|(text, work)| Outcome::Final(text, work)),
        }
    }
}
