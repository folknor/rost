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

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use roest_whisper::{
    Cancel, Engine, Error, Positions, PreparedOptions, PreparedPreview, Result, TranscribeOptions,
    Work,
};

use super::job::Reply;
use crate::audio::SAMPLE_RATE;
use crate::listen::{DictationId, Dropped, Kept, Listener, Lost};
use crate::live::{Job, ListenerEvent, LiveListener, Snapshot};
use crate::transcribe::{Cleaner, FinalText, Note, policy, preview_text};
use crate::vad::{Frames, Stream, Threshold};

/// Audio waiting in the mailbox before [`Dictation::push`] refuses more: 30 s.
const AUDIO_BUDGET: usize = 30 * SAMPLE_RATE;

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
            margin: policy::CONTEXT_MARGIN,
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
    /// cut into pieces as usual. For a file, use [`Dictation::feed`], which
    /// waits for room.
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
    /// After setting the flag, drop the driver to wake an idle owner.
    /// The driver also sets this on drop or if either thread panics, even
    /// when there is no audio to push.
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

/// Why the driver refused audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushError {
    /// Too much audio is waiting. The current recording ends as interrupted.
    /// Keep sending new audio.
    Overflow,
    /// Input has ended, shutdown was requested or a driver thread panicked.
    /// Stop sending audio. Joining or dropping the driver propagates any driver panic.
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
    Cancel(DictationId),
    Completed(Completion),
    Shutdown,
}

struct Completion {
    reply: Reply,
    took: Duration,
}

impl Completion {
    fn diagnostic(&self) -> Diagnostic {
        let (request, preview, result) = match &self.reply {
            Reply::Preview(request, result) => (request, true, result),
            Reply::Final(request, result) => (request, false, result),
        };
        let outcome = match result {
            Ok((_, work)) => JobOutcome::Done(*work),
            Err(Error::Cancelled) => JobOutcome::Cancelled,
            Err(_) => JobOutcome::Failed,
        };
        Diagnostic::Job {
            range: request.range.clone(),
            preview,
            took: self.took,
            outcome,
        }
    }
}

/// The handle that takes audio.
pub struct Dictation {
    mailbox: Sender<Message>,
    queued: Arc<AtomicUsize>,
    /// A loss was sent for refused audio, and no audio got in since.
    gap_sent: bool,
    input_ended: bool,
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
        let live = LiveListener::new(listener, decoders.previews().map(|p| p.agreement));
        let mut notes = settings.notes;
        let shutdown = Arc::clone(&settings.shutdown);
        Self::start_with(live, settings, move |job| {
            run(&decoders, job, &shutdown, &mut notes)
        })
    }

    fn start_with(
        live: LiveListener,
        settings: Settings,
        decode: impl FnMut(Job) -> Reply + Send + 'static,
    ) -> (Self, Updates) {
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
            open: BTreeMap::new(),
            input_ended: false,
        };
        let owner = std::thread::Builder::new()
            .name("dictation".into())
            .spawn(move || owner.run(decode, &messages))
            .expect("spawn the dictation thread");
        (
            Self {
                mailbox,
                queued,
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
        )
    }

    /// Audio as it arrives, 16 kHz mono. Never blocks. If too much audio is
    /// waiting, it is refused, and the dictation going on ends as if the
    /// audio had been interrupted there. With [`Source::Whole`], this ends
    /// the only dictation if it has started.
    /// After [end of input](Self::end_of_input), on shutdown or after a
    /// driver panic, returns [`PushError::Stopped`] even for an empty slice.
    pub fn push(&mut self, audio: &[f32]) -> Result<(), PushError> {
        if self.stopped() {
            return Err(PushError::Stopped);
        }
        if audio.is_empty() {
            return Ok(());
        }
        if self.queued.load(Ordering::SeqCst) + audio.len() > AUDIO_BUDGET {
            if !self.gap_sent {
                self.gap_sent = true;
                if !self.send(Message::Lost(Lost::Overflow)) {
                    return Err(PushError::Stopped);
                }
            }
            return Err(PushError::Overflow);
        }
        self.gap_sent = false;
        self.audio(audio)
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
            if self.stopped() || self.audio(now).is_err() {
                return;
            }
            audio = rest;
        }
    }

    /// Count `audio` as waiting and send it.
    fn audio(&self, audio: &[f32]) -> Result<(), PushError> {
        self.queued.fetch_add(audio.len(), Ordering::SeqCst);
        if !self.send(Message::Audio(audio.to_vec())) {
            self.queued.fetch_sub(audio.len(), Ordering::SeqCst);
            return Err(PushError::Stopped);
        }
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
    pub fn lost(&mut self) {
        self.gap_sent = false;
        self.send(Message::Lost(Lost::Interrupted));
    }

    /// No more audio comes. The driver stops once every dictation has ended.
    pub fn end_of_input(&mut self) {
        self.input_ended = true;
        self.send(Message::EndOfInput);
    }

    /// Drop dictation `id` if it has not had its `Done` yet.
    pub fn cancel(&self, id: DictationId) {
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
        if let Err(panic) = owner.join()
            && !std::thread::panicking()
        {
            std::panic::resume_unwind(panic);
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
    fn run(mut self, decode: impl FnMut(Job) -> Reply + Send, messages: &Receiver<Message>) {
        // The worker must also stop and be joined if the listener panics.
        std::thread::scope(move |scope| {
            let (jobs, work) = mpsc::channel();
            let mailbox = self.mailbox.clone();
            let shutdown = Arc::clone(&self.settings.shutdown);
            let worker = std::thread::Builder::new()
                .name("dictation-stt".into())
                .spawn_scoped(scope, move || {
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
                .expect("spawn the transcription thread");
            self.drive(messages, &jobs);
            drop(jobs);
            if let Err(panic) = worker.join() {
                self.abandon_all(Dropped::WorkerDied);
                std::panic::resume_unwind(panic);
            }
            self.abandon_all(Dropped::Shutdown);
        });
    }

    fn drive(&mut self, messages: &Receiver<Message>, jobs: &Sender<Job>) {
        let mut events = Vec::new();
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
                        events.extend(self.live.audio_lost(Lost::EndOfInput));
                    }
                }
                Message::Cancel(id) => self.cancel(id),
                Message::Completed(completion) => self.complete(completion),
                Message::Shutdown => break,
            }
            for event in events.drain(..) {
                self.event(event);
            }
            self.publish();
            self.finish();
            self.schedule(jobs);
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
        let changed = previous.is_none_or(|shown| {
            shown.committed != view.committed
                || shown.tentative != view.tentative
                || shown.gaps != view.gaps
        });
        if !changed
            || (previous.is_none() && view.committed.is_empty() && view.tentative.is_empty())
        {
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

    /// Hand over the final text of dictations whose text is all there, in
    /// the order they ended.
    fn finish(&mut self) {
        while let Some(finished) = self.live.pop_finished() {
            let id = finished.dictation_id;
            let text = finished.into_final_text();
            let shown = self.open.remove(&id).expect("started dictation");
            self.send(Update::Done { id, text, shown });
        }
    }

    fn schedule(&mut self, jobs: &Sender<Job>) {
        if self.busy {
            return;
        }
        if let Some(job) = self.live.job() {
            // If the worker panicked, its shutdown message will wake us.
            jobs.send(job).ok();
            self.busy = true;
        }
    }

    fn complete(&mut self, completion: Completion) {
        self.busy = false;
        if let Some(diagnostics) = &self.settings.diagnostics
            && diagnostics.try_send(completion.diagnostic()).is_err()
        {
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
        self.live.complete(completion.reply);
    }
}

fn worker(mut decode: impl FnMut(Job) -> Reply, jobs: &Receiver<Job>, mailbox: &Sender<Message>) {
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

fn run(decoders: &Decoders, job: Job, shutdown: &AtomicBool, notes: &mut fn(Note<'_>)) -> Reply {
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
                .map(|report| (preview_text(&report.transcript, notes), report.work()));
            Reply::Preview(request, result)
        }
        Job::Final(request) => {
            let stop = || request.cancelled() || shutdown.load(Ordering::SeqCst);
            let result = decoders.cleaner.transcribe_growing(
                &decoders.engine,
                &request.clip,
                request.range.len(),
                Cancel::when(&stop),
                notes,
            );
            Reply::Final(request, result)
        }
    }
}
