//! Audio to text for every consumer: the program that types, a terminal that
//! shows, a program that embeds this library, a benchmark.
//!
//! [`Dictation::start`] takes where the dictations come from and the decoders,
//! and returns the handle that takes audio and the [`Updates`] that give the
//! text. Every dictation that starts ends exactly once, with
//! [`Update::Done`] or [`Update::Abandoned`]. While it is spoken,
//! [`Update::Text`] gives the text so far when it changes, and `Done`
//! gives both the final text and the text as it was last given before the
//! dictation ended, since the two can differ.
//!
//! One owner thread holds the state. Audio, losses and the end of the input
//! reach it through one mailbox, in the order they came. Finished jobs, cancels
//! and the request to stop are kept beside the mailbox, so that none waits
//! behind audio. A message wakes the owner for them while no audio comes, and
//! with audio it looks after every detector frame. So a final that is ready is
//! handed over, and the next one started, however much audio is waiting. The
//! owner also looks at a stop each time it sends an update, and at both a stop
//! and the cancels each time a dictation ends, so neither can lose to a
//! text that is ready. One worker thread
//! runs one transcription at a time, the finals of dictations that are over
//! first, in the order they ended, then the jobs of the one going on.
//!
//! The driver never waits for an update to be read, and a slow consumer costs no
//! dictation.

mod control;
mod outbox;
#[cfg(test)]
mod tests;
mod worker;

use std::collections::BTreeSet;
use std::io;
use std::ops::{ControlFlow, Range};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{Builder, JoinHandle, ThreadId};
use std::time::Duration;

use roest_whisper::{
    Engine, Error, Positions, PreparedOptions, PreparedPreview, Result, TranscribeOptions, Work,
};

use self::control::{Control, Decisions};
use self::outbox::{Outbox, outbox};
use self::worker::Completion;
use super::job::{JobInfo, Reply};
use crate::audio::{self, NotAudio, SAMPLE_RATE, Sample};
use crate::listen::{DictationId, Dropped, Kept, Listener, Lost};
use crate::live::{Job, ListenerEvent, LiveListener, Snapshot};
use crate::transcribe::{Cleaner, FinalText, Note, policy};
use crate::vad::{FRAME_SAMPLES, Frames, Stream, Threshold};

pub use self::control::StopHandle;
pub use self::outbox::Updates;

/// Admission limit for the mailbox and separately for sealed audio waiting for text.
const AUDIO_BUDGET: usize = 30 * SAMPLE_RATE;

// Charge at least 20 ms per allocation, even for a single sample.
const MIN_CHARGE: usize = SAMPLE_RATE / 50;
// At most one gap between chunks and one before the first. Leave room for end
// of input and the one request to look beside the mailbox.
const MAILBOX: usize = 2 * (AUDIO_BUDGET / MIN_CHARGE) + 1 + 2;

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
    /// A consumer that only wants finals passes `None` and ignores
    /// [`Update::Text`]. There is no switch to turn that off too: committed text
    /// is only put together when a piece is done, which costs next to nothing
    /// beside its transcription.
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
    /// After the first sample, [`Dictation::lost`], a [`PushError::Overflow`] or
    /// a sample that is not audio
    /// ends the recording early with [`Update::Ended`]. The driver still accepts
    /// audio but ignores it. Call [`Dictation::end_of_input`] to let it stop.
    Whole { vad: Stream, threshold: Threshold },
}

/// What the consumer is told, in order.
#[derive(Clone, Debug)]
pub enum Update {
    /// A dictation began.
    Started { id: DictationId },
    /// The text of the dictation going on changed. `view` is all of it, not what
    /// was added. If the one before of the same dictation has not been read
    /// yet, this one replaces it, so a slow consumer does not see every step.
    /// The last one before [`Self::Ended`] always comes.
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
    ///
    /// `length` is how long the recording was, in time of the audio: from the wake word, or
    /// the first sample of [`Source::Whole`], to where the listener ended it. It counts the
    /// submit word and the silence at the end, whatever of them is transcribed.
    Ended {
        id: DictationId,
        reason: Kept,
        length: Duration,
    },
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
        /// See [`Cleaned::retry_failure`](crate::transcribe::Cleaned::retry_failure). A preview is never tried again.
        retry_failure: Option<Arc<Error>>,
    },
    Cancelled,
    Failed(Arc<Error>),
}

/// What a benchmark or a log wants to know beside the text.
#[derive(Clone, Debug)]
pub enum Diagnostic {
    /// A frame failed in [`Source::Whole`]. Its audio still goes to transcription.
    /// It is never because of the audio, which was checked when it came in.
    VadFailed {
        at: crate::audio::StreamPosition,
        error: crate::vad::FrameError,
    },
    /// A job came back.
    Job {
        job: JobInfo,
        /// In samples, from the start of the recording.
        range: Range<usize>,
        /// Identifies this request even when its range is requested again.
        serial: usize,
        /// When the worker started its stopwatch.
        started: std::time::Instant,
        took: Duration,
        outcome: JobOutcome,
    },
}

/// What the driver is told beside the source and the decoders. Each is for one
/// driver: start from the default and set the fields.
pub struct Settings {
    #[doc(hidden)]
    pub bench: super::bench::Bench,
    control: Arc<Control>,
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
            bench: Default::default(),
            control: Arc::default(),
            diagnostics: None,
            notes: |_, _| {},
        }
    }
}

impl Settings {
    /// Stops the driver that gets these settings, such as at Ctrl+C. If it is
    /// used before the start, the driver starts, stops at once and takes no audio.
    pub fn stop_handle(&self) -> StopHandle {
        StopHandle::new(&self.control)
    }
}

/// Why the driver refused audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushError {
    /// Too much audio is waiting. The current recording ends as interrupted.
    /// Keep sending new audio.
    Overflow,
    /// A sample is not audio, see [`check`](audio::check). The samples before it
    /// were taken, and [`NotAudio::at`] says how many. The current recording ends
    /// there as interrupted, and what comes next counts as new audio. The rest of
    /// this audio was refused, and can be sent again without the bad sample.
    NotAudio(NotAudio),
    /// Input has ended, the driver was told to stop or one of its threads panicked.
    /// Stop sending audio. Joining or dropping from outside the driver
    /// propagates any driver panic.
    Stopped,
}

impl std::fmt::Display for PushError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Overflow => std::fmt::Display::fmt(&Lost::Overflow, f),
            Self::NotAudio(bad) => std::fmt::Display::fmt(bad, f),
            Self::Stopped => f.write_str("the dictation driver no longer accepts audio"),
        }
    }
}

impl std::error::Error for PushError {}

enum Message {
    /// Never empty. Everything behind the mailbox gets samples that were checked on their way in.
    Audio(Vec<Sample>),
    /// Audio was refused here, or lost before it came.
    Lost(Lost),
    EndOfInput,
    /// Wakes the owner to look for a stop, cancels and a finished job in [`Control`].
    Look,
}

/// Space for each kind of message is reserved in [`MAILBOX`]. False if the
/// owner is gone.
fn send(mailbox: &SyncSender<Message>, message: Message) -> bool {
    match mailbox.try_send(message) {
        Ok(()) => true,
        Err(TrySendError::Disconnected(_)) => false,
        Err(TrySendError::Full(_)) => unreachable!("reserved mailbox space"),
    }
}

fn report(channel: &Option<SyncSender<Diagnostic>>, dropped: &AtomicUsize, event: Diagnostic) {
    if let Some(sender) = channel
        && sender.try_send(event).is_err()
    {
        dropped.fetch_add(1, Ordering::SeqCst);
    }
}

/// The handle that takes audio.
pub struct Dictation {
    mailbox_peak: usize,
    mailbox: SyncSender<Message>,
    queued: Arc<AtomicUsize>,
    // Only feed receives, through &mut self. Keep the handle Sync.
    room: Mutex<Receiver<()>>,
    control: Arc<Control>,
    /// A loss was sent and no audio got in since.
    gap_sent: bool,
    input_ended: bool,
    dropped: Arc<AtomicUsize>,
    owner: Option<JoinHandle<()>>,
    worker: ThreadId,
}

fn audio_charge(samples: usize) -> usize {
    samples.max(MIN_CHARGE)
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
        let control = Arc::clone(&settings.control);
        Self::start_with(live, settings, dropped, thread, move |job| {
            worker::run(&decoders, job, &control, notes)
        })
    }

    fn start_with(
        live: LiveListener,
        settings: Settings,
        dropped: Arc<AtomicUsize>,
        builder: fn(&str) -> io::Result<Builder>,
        decode: impl FnMut(Job) -> Reply + Send + 'static,
    ) -> io::Result<(Self, Updates)> {
        let live = live.with_bench(settings.bench);
        let (mailbox, messages) = mpsc::sync_channel(MAILBOX);
        let (ready, started) = mpsc::sync_channel(1);
        let (outbox, updates) = outbox(Arc::clone(&settings.control));
        let queued = Arc::new(AtomicUsize::new(0));
        let (notify, room) = mpsc::sync_channel(1);
        let control = Arc::clone(&settings.control);
        control.attach(mailbox.clone(), notify.clone());
        let owner = Owner {
            live,
            updates: outbox,
            queued_audio: Arc::clone(&queued),
            notify,
            control: Arc::clone(&control),
            dropped: Arc::clone(&dropped),
            diagnostics: settings.diagnostics,
            busy: false,
            open: BTreeSet::new(),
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
                mailbox_peak: 0,
                mailbox,
                queued,
                room: Mutex::new(room),
                control,
                worker,
                gap_sent: false,
                input_ended: false,
                dropped,
                owner: Some(owner),
            },
            updates,
        ))
    }

    /// Run all of `samples` through a driver of its own and hand the updates
    /// to `each`, which runs on the calling thread. For audio that is all
    /// there already, such as a file with [`Source::Whole`].
    ///
    /// It feeds on a thread of its own while it reads, so the updates of a long
    /// file need not wait for all of it to be fed. `Break` stops at once and abandons what
    /// is not done, and so does a [`StopHandle`] from another thread. Fails
    /// if a thread cannot start, and before anything starts, with
    /// [`InvalidInput`](io::ErrorKind::InvalidInput) and a [`NotAudio`], if a
    /// sample is not audio. If it was stopped before the call, nobody looks at the
    /// samples. A panic of any of the threads goes on here.
    pub fn run(
        source: Source,
        decoders: Arc<Decoders>,
        settings: Settings,
        samples: &[f32],
        each: impl FnMut(Update) -> ControlFlow<()>,
    ) -> io::Result<()> {
        let control = Arc::clone(&settings.control);
        let start = || Self::start(source, decoders, settings);
        Self::run_from(&control, start, samples, each)
    }

    /// Like [`Self::run`] for a recording read in blocks on the feeder thread.
    /// Fill as much of the supplied buffer as available and return the number
    /// of samples, zero at EOF. After a stop this call waits for an outstanding
    /// read to return. A bad sample's index counts from the start of its block.
    ///
    /// A read error or bad audio stops the driver and returns an error. Updates
    /// already sent for earlier audio still count. Use [`Self::run`] to check
    /// a whole clip before sending any of it.
    pub fn run_blocks(
        source: Source,
        decoders: Arc<Decoders>,
        settings: Settings,
        read: impl FnMut(&mut [f32]) -> io::Result<usize> + Send,
        each: impl FnMut(Update) -> ControlFlow<()>,
    ) -> io::Result<()> {
        let (driver, updates) = Self::start(source, decoders, settings)?;
        let mut result = Ok(());
        driver.run_with(
            &updates,
            thread,
            |driver| {
                result = driver.feed_blocks(read);
                if result.is_err() {
                    driver.control.stop();
                }
            },
            each,
        )?;
        result
    }

    fn feed_blocks(
        &mut self,
        mut read: impl FnMut(&mut [f32]) -> io::Result<usize>,
    ) -> io::Result<()> {
        let mut block = [0.0; SAMPLE_RATE];
        while !self.stopped() {
            let count = read(&mut block)?;
            let audio = block.get(..count).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "more samples than the buffer holds",
                )
            })?;
            if audio.is_empty() {
                break;
            }
            let samples = audio::checked(audio)
                .map_err(|bad| io::Error::new(io::ErrorKind::InvalidInput, bad))?;
            if !self.feed_chunk(samples.collect()) {
                break;
            }
        }
        Ok(())
    }

    fn run_from(
        control: &Control,
        start: impl FnOnce() -> io::Result<(Self, Updates)>,
        samples: &[f32],
        each: impl FnMut(Update) -> ControlFlow<()>,
    ) -> io::Result<()> {
        if !control.stopped() {
            audio::check(samples)
                .map_err(|bad| io::Error::new(io::ErrorKind::InvalidInput, bad))?;
        }
        let (driver, updates) = start()?;
        driver.run_with(
            &updates,
            thread,
            |driver| {
                // All of it was just checked.
                driver.feed(samples).ok();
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
        let control = Arc::clone(&self.control);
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
            // The scope waits for the feeder, also if `each` panics.
            let reader = StopOnPanic(control);
            for update in updates {
                if each(update).is_break() {
                    reader.0.stop();
                    break;
                }
            }
            match feeder.join() {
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
    /// counting each nonempty chunk as at least 20 ms. The same limit
    /// separately stops admission when sealed pieces await transcription,
    /// counting at least 20 ms per finished dictation. Already accepted
    /// audio still goes through, so the pieces can exceed that limit.
    ///
    /// The audio ends in the same way at a sample that is not audio, see
    /// [`PushError::NotAudio`]. What comes before it is taken if there is room
    /// for that much, however long the rest is.
    ///
    /// After [end of input](Self::end_of_input), a stop or a driver panic,
    /// returns [`PushError::Stopped`] even for an empty slice.
    pub fn push(&mut self, audio: &[f32]) -> Result<(), PushError> {
        if self.stopped() {
            return Err(PushError::Stopped);
        }
        if audio.is_empty() {
            return Ok(());
        }
        // More than the budget is refused whatever comes after it, so nobody looks there.
        let seen = audio.len().min(AUDIO_BUDGET + 1);
        let (samples, bad) = audio::admit(&audio[..seen]);
        let (reason, error) = if !self.fits(samples.len()) {
            (Lost::Overflow, PushError::Overflow)
        } else {
            self.audio(samples)?;
            let Some(bad) = bad else { return Ok(()) };
            (Lost::Interrupted, PushError::NotAudio(bad))
        };
        // Right behind what was taken, so that the words and speech in it count as they would
        // had the caller sent it alone.
        if self.gap(reason) {
            Err(error)
        } else {
            Err(PushError::Stopped)
        }
    }

    /// Wait for room in both queues and return the number of samples accepted into the
    /// mailbox, a shorter prefix if the driver stopped. The updates wait
    /// meanwhile. [`Self::run`] reads them while it feeds.
    ///
    /// The audio ends at a sample that is not audio, as in [`Self::push`]. The
    /// samples before it were accepted.
    pub fn feed(&mut self, audio: &[f32]) -> Result<usize, NotAudio> {
        let mut accepted = 0;
        for chunk in audio.chunks(SAMPLE_RATE) {
            if self.stopped() {
                break;
            }
            let (samples, bad) = audio::admit(chunk);
            let count = samples.len();
            if !self.feed_chunk(samples) {
                break;
            }
            // Taken, also if the driver goes away before the gap.
            accepted += count;
            if bad.is_some() {
                if self.gap(Lost::Interrupted) {
                    return Err(NotAudio { at: accepted });
                }
                break;
            }
        }
        Ok(accepted)
    }

    fn feed_chunk(&mut self, samples: Vec<Sample>) -> bool {
        while !self.fits(samples.len()) {
            // Both room and a stop wake it.
            if self.stopped()
                || self
                    .room
                    .get_mut()
                    .unwrap_or_else(PoisonError::into_inner)
                    .recv()
                    .is_err()
            {
                return false;
            }
        }

        !self.stopped() && self.audio(samples).is_ok()
    }

    /// Nothing always fits.
    fn fits(&self, samples: usize) -> bool {
        samples == 0
            || (!self.control.backed_up.load(Ordering::SeqCst)
                && self.queued.load(Ordering::SeqCst) + audio_charge(samples) <= AUDIO_BUDGET)
    }

    /// Count `samples` as waiting and send them. An empty message would divide two gaps that are
    /// one, so none is sent.
    fn audio(&mut self, samples: Vec<Sample>) -> Result<(), PushError> {
        if samples.is_empty() {
            return Ok(());
        }
        let charge = audio_charge(samples.len());
        let before = self.queued.fetch_add(charge, Ordering::SeqCst);
        self.mailbox_peak = self.mailbox_peak.max(before + charge);
        if !send(&self.mailbox, Message::Audio(samples)) {
            self.queued.fetch_sub(charge, Ordering::SeqCst);
            return Err(PushError::Stopped);
        }
        self.gap_sent = false;
        Ok(())
    }

    /// Whether the driver has stopped accepting audio, also because its input
    /// has ended. [`StopHandle::stopped`] tells only of a stop.
    pub fn stopped(&self) -> bool {
        self.input_ended || self.control.stopped()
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
            self.gap_sent = send(&self.mailbox, Message::Lost(reason));
        }
        self.gap_sent
    }

    /// No more audio comes. The driver stops once every dictation has ended.
    pub fn end_of_input(&mut self) {
        if !self.input_ended {
            self.input_ended = true;
            send(&self.mailbox, Message::EndOfInput);
        }
    }

    /// Drop dictation `id` if it has not ended yet. It then ends as
    /// [`Dropped::Cancelled`], even if its text is ready, audio is waiting or
    /// the driver is stopping. Never refused: afterwards either `Done` was
    /// already sent, or it never will be. Does nothing for a dictation of
    /// another driver, or one that is over.
    pub fn cancel(&self, id: DictationId) {
        self.control.cancel(id);
    }

    #[doc(hidden)]
    pub fn mailbox_peak(&self) -> usize {
        self.mailbox_peak
    }

    /// Diagnostics that found no room.
    pub fn diagnostics_dropped(&self) -> usize {
        self.dropped.load(Ordering::SeqCst)
    }

    /// End the input, wait until every dictation has ended, and return how
    /// many diagnostics found no room. After a stop it waits only for that. A
    /// panic of the driver's threads goes on here. From a driver callback this
    /// acts like dropping the handle and returns the count so far, without
    /// waiting.
    pub fn join(mut self) -> usize {
        if self.on_driver_thread() {
            // Dropping self stops the driver.
            return self.diagnostics_dropped();
        }
        self.end_of_input();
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
}

impl Drop for Dictation {
    /// Stops at once: every dictation not done is abandoned.
    fn drop(&mut self) {
        if self.owner.is_none() {
            return;
        }
        self.control.stop();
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

/// Stops the driver if this thread panics while it holds one.
struct StopOnPanic(Arc<Control>);

impl Drop for StopOnPanic {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.stop();
        }
    }
}

struct Owner {
    live: LiveListener,
    control: Arc<Control>,
    updates: Outbox,
    queued_audio: Arc<AtomicUsize>,
    notify: SyncSender<()>,
    dropped: Arc<AtomicUsize>,
    diagnostics: Option<SyncSender<Diagnostic>>,
    /// The worker has a job whose reply has not been taken yet, also if nobody
    /// wants the reply any more.
    busy: bool,
    /// Exactly the dictations whose Started was sent and that are still owed a
    /// Done or Abandoned, whatever the listener has of them.
    /// Only [`Self::begin`] adds and [`Self::end`] removes.
    open: BTreeSet<DictationId>,
    input_ended: bool,
}

/// How a dictation ends, unless a cancel came first.
enum Ending {
    Done {
        text: FinalText,
        shown: Option<Snapshot>,
    },
    Abandoned(Dropped),
}

impl Drop for Owner {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.control.stop();
            self.abandon_all(Dropped::OwnerDied);
        }
        self.control.detach();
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
            let control = Arc::clone(&self.control);
            let spawn = builder("dictation-stt").and_then(|b| {
                b.spawn_scoped(scope, move || {
                    // Stops input even if the owner has a backlog. If it is
                    // sleeping instead, this wakes it to join us.
                    let stop = StopOnPanic(control);
                    worker::work(decode, &work, &stop.0);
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

    /// Returns once nothing more can come, or as soon as it sees a stop. It
    /// never waits for a message after seeing one, since the wake for it may
    /// already be taken.
    fn drive(&mut self, messages: &Receiver<Message>, jobs: &SyncSender<Job>) {
        while let Ok(message) = messages.recv() {
            if self.control.stopped() || self.handle(message, jobs).is_break() {
                return;
            }
        }
    }

    fn handle(&mut self, message: Message, jobs: &SyncSender<Job>) -> ControlFlow<()> {
        match message {
            Message::Audio(audio) => {
                self.queued_audio
                    .fetch_sub(audio_charge(audio.len()), Ordering::SeqCst);
                // One wake suffices: the sole producer rechecks capacity.
                self.notify.try_send(()).ok();
                if !self.input_ended {
                    self.audio(&audio, jobs)?;
                }
            }
            Message::Lost(reason) => self.lost(reason),
            Message::EndOfInput => {
                if !self.input_ended {
                    self.input_ended = true;
                    self.lost(Lost::EndOfInput);
                }
            }
            // Before looking, or what comes in between would wake nobody.
            Message::Look => self.control.look_received(),
        }
        self.settle(jobs, LiveListener::job)?;
        // The open piece can always reach its cut. Once enough sealed audio
        // waits, refuse new input but finish everything already accepted.
        // Cancels and worker replies wake us even when the feeder is asleep.
        let full = self.live.waiting(MIN_CHARGE) >= AUDIO_BUDGET;
        if self.control.backed_up.swap(full, Ordering::SeqCst) && !full {
            self.notify.try_send(()).ok();
        }
        ControlFlow::Continue(())
    }

    /// At most one whole frame at a time, so that neither a stop, a cancel nor
    /// a finished job waits for the rest of a long chunk. Only guesses do: the
    /// rest is here already, and can prove them wrong.
    fn audio(&mut self, audio: &[Sample], jobs: &SyncSender<Job>) -> ControlFlow<()> {
        let mut events = Vec::new();
        for part in audio.chunks(FRAME_SAMPLES) {
            self.live.process(part, |event| events.push(event));
            for event in events.drain(..) {
                self.event(event);
            }
            self.settle(jobs, LiveListener::certain_job)?;
        }
        ControlFlow::Continue(())
    }

    /// Everything that can follow from what just happened, and from what has
    /// come beside the mailbox. Breaks at a stop and once nothing more can come.
    fn settle(
        &mut self,
        jobs: &SyncSender<Job>,
        next: fn(&mut LiveListener) -> Option<Job>,
    ) -> ControlFlow<()> {
        // A dictation whose Started was refused by a stop is only in the
        // listener, so nothing below may see it.
        if self.control.stopped() {
            return ControlFlow::Break(());
        }
        self.apply_cancels();
        if let Some(completion) = self.control.take_reply() {
            self.complete(completion);
        }
        self.publish();
        self.finish();
        if self.control.stopped() {
            return ControlFlow::Break(());
        }
        if !self.busy
            && let Some(job) = next(&mut self.live)
        {
            // It fails only if the worker panicked, which has stopped us.
            self.busy = jobs.send(job).is_ok();
        }
        if self.input_ended && self.live.is_empty() && !self.busy {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }

    fn lost(&mut self, reason: Lost) {
        if let Some(event) = self.live.audio_lost(reason) {
            self.event(event);
        }
    }

    fn event(&mut self, event: ListenerEvent) {
        match event {
            ListenerEvent::Started { id } => self.begin(id),
            ListenerEvent::Piece { id, range, forced } => {
                self.tell(Update::Cut { id, range, forced });
            }
            ListenerEvent::Finished { id, reason, length } => {
                self.tell(Update::Ended { id, reason, length });
            }
            ListenerEvent::Abandoned { id, reason } => {
                self.end_unless_stopped(id, Ending::Abandoned(reason));
            }
        }
    }

    /// Announce a dictation, which is then owed an ending. Not after a stop.
    fn begin(&mut self, id: DictationId) {
        let control = Arc::clone(&self.control);
        let _decisions = control.decide();
        if !control.stopped() {
            self.open.insert(id);
            self.updates.send(Update::Started { id });
        }
    }

    /// Send an update that neither starts nor ends a dictation, unless stopped.
    fn tell(&self, update: Update) {
        let _decisions = self.control.decide();
        if !self.control.stopped() {
            self.updates.send(update);
        }
    }

    /// The only place that ends a dictation. A cancel that came first decides
    /// how. Does nothing for one that is not owed an ending. Nothing in here
    /// may panic once the debt is gone.
    fn end(&mut self, decisions: &mut Decisions, id: DictationId, ending: Ending) {
        if !self.open.remove(&id) {
            return;
        }
        let cancelled = decisions.cancels.remove(&id);
        self.updates.send(match ending {
            _ if cancelled => Update::Abandoned {
                id,
                reason: Dropped::Cancelled,
            },
            Ending::Done { text, shown } => Update::Done { id, text, shown },
            Ending::Abandoned(reason) => Update::Abandoned { id, reason },
        });
    }

    /// After a stop the dictation is left for [`Self::abandon_all`], which
    /// knows why the driver stopped.
    fn end_unless_stopped(&mut self, id: DictationId, ending: Ending) {
        let control = Arc::clone(&self.control);
        let mut decisions = control.decide();
        if !control.stopped() {
            self.end(&mut decisions, id, ending);
        }
    }

    fn abandon_all(&mut self, reason: Dropped) {
        let control = Arc::clone(&self.control);
        let mut decisions = control.decide();
        while let Some(&id) = self.open.first() {
            self.end(&mut decisions, id, Ending::Abandoned(reason));
        }
    }

    /// Give the text of the dictation going on if it changed.
    fn publish(&mut self) {
        if let Some((id, view)) = self.live.changed_text() {
            self.tell(Update::Text { id, view });
        }
    }

    /// Hand over the final text of dictations whose text is all there, in the
    /// order they ended.
    fn finish(&mut self) {
        while !self.control.stopped()
            && let Some(finished) = self.live.pop_finished()
        {
            let id = finished.dictation_id;
            // A cancel or a stop can still come while the text is put together.
            let (text, shown) = finished.into_text();
            self.end_unless_stopped(id, Ending::Done { text, shown });
        }
    }

    /// Cancels of dictations that are over, or of other drivers, are forgotten.
    fn apply_cancels(&mut self) {
        let control = Arc::clone(&self.control);
        let mut decisions = control.decide();
        if control.stopped() {
            return;
        }
        let mut ended = Vec::new();
        while let Some(&id) = decisions.cancels.first() {
            ended.push(id);
            self.end(&mut decisions, id, Ending::Abandoned(Dropped::Cancelled));
            decisions.cancels.remove(&id);
        }
        drop(decisions);
        for id in ended {
            self.live.cancel(id);
        }
    }

    fn complete(&mut self, completion: Completion) {
        self.busy = false;
        if self.diagnostics.is_some() {
            report(&self.diagnostics, &self.dropped, completion.diagnostic());
        }
        self.live.complete(completion.reply);
    }
}
