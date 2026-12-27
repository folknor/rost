use std::sync::mpsc::{RecvTimeoutError, TryRecvError};
use std::time::Instant;

use super::*;
use crate::listen::Heard;
use crate::vad::{EndpointOptions, FRAME_SAMPLES, Score};

fn driver(
    listener: Listener,
    decode: impl FnMut(Job) -> Reply + Send + 'static,
) -> (Dictation, Updates) {
    start(listener, Settings::default(), decode)
}

fn start(
    listener: Listener,
    settings: Settings,
    decode: impl FnMut(Job) -> Reply + Send + 'static,
) -> (Dictation, Updates) {
    Dictation::start_with(
        LiveListener::new(listener, None),
        settings,
        Arc::default(),
        thread,
        decode,
    )
    .expect("start")
}

fn speech() -> Listener {
    Listener::scripted(
        || {
            (
                Heard {
                    wake: true,
                    ..Heard::default()
                },
                Score::heard(0.9),
            )
        },
        EndpointOptions::default(),
    )
}

/// An owner, its handle and its mailbox without any threads, to put an event between any two
/// of its steps.
struct ByHand {
    owner: Owner,
    handle: Dictation,
    messages: Receiver<Message>,
    updates: Updates,
}

impl ByHand {
    fn new(listener: Listener) -> Self {
        Self::with(Arc::default(), listener)
    }

    fn with(control: Arc<Control>, listener: Listener) -> Self {
        let (mailbox, messages) = mpsc::sync_channel(MAILBOX);
        let (outbox, updates) = outbox(Arc::clone(&control));
        let (notify, room) = mpsc::sync_channel(1);
        control.attach(mailbox.clone(), notify.clone());
        let queued = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        Self {
            owner: Owner {
                live: LiveListener::new(listener, Some(Frames::ZERO)),
                control: Arc::clone(&control),
                updates: outbox,
                queued_audio: Arc::clone(&queued),
                notify,
                dropped: Arc::clone(&dropped),
                diagnostics: None,
                busy: false,
                open: BTreeSet::new(),
                input_ended: false,
            },
            handle: Dictation {
                mailbox_peak: 0,
                mailbox,
                queued,
                room: Mutex::new(room),
                control,
                gap_sent: false,
                input_ended: false,
                dropped,
                owner: None,
                worker: std::thread::current().id(),
            },
            messages,
            updates,
        }
    }

    /// Push `frames` as one chunk, and let the owner handle all that waits.
    fn push(&mut self, frames: usize, jobs: &SyncSender<Job>) {
        self.handle
            .push(&vec![0.0; frames * FRAME_SAMPLES])
            .expect("audio");
        self.handle_all(jobs);
    }

    fn handle_all(&mut self, jobs: &SyncSender<Job>) {
        for message in self.messages.try_iter() {
            assert!(self.owner.handle(message, jobs).is_continue());
        }
    }

    fn sent(&self) -> Vec<Update> {
        std::iter::from_fn(|| self.updates.try_recv().ok()).collect()
    }
}

fn eventually(ready: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !ready() {
        assert!(Instant::now() < deadline, "it never happened");
        std::thread::yield_now();
    }
}

fn drain(updates: &Updates) -> Vec<Update> {
    let mut all = Vec::new();
    loop {
        match updates.recv_timeout(Duration::from_secs(5)) {
            Ok(update) => all.push(update),
            Err(RecvTimeoutError::Disconnected) => return all,
            Err(RecvTimeoutError::Timeout) => panic!("the driver never stopped"),
        }
    }
}

#[test]
fn failed_final_keeps_the_error() {
    let (mut driver, updates) = driver(speech(), |job| job.failed());
    driver.push(&[0.0; 20 * FRAME_SAMPLES]).expect("audio");
    driver.lost();
    driver.end_of_input();
    let all = drain(&updates);
    driver.join();
    let Some(Update::Done { text, .. }) = all.last() else {
        panic!("{all:?}")
    };
    assert!(!text.has_text());
    assert_eq!(text.render("[...]"), "[...]");
    assert!(matches!(
        text.failures().next(),
        Some((
            0,
            Error::Scores {
                step: 0,
                row: 0,
                ..
            }
        ))
    ));
}

#[test]
fn a_failed_job_reports_its_cause_and_what_it_was_for() {
    let (send, events) = mpsc::sync_channel(8);
    let settings = Settings {
        diagnostics: Some(send),
        ..Settings::default()
    };
    let (mut driver, updates) = Dictation::start_with(
        LiveListener::new(speech(), None),
        settings,
        Arc::default(),
        thread,
        |job| job.failed(),
    )
    .expect("start");
    driver.push(&[0.0; 20 * FRAME_SAMPLES]).expect("audio");
    driver.lost();
    driver.end_of_input();
    let all = drain(&updates);
    driver.join();
    let Some(Update::Started { id }) = all.first() else {
        panic!("{all:?}")
    };
    let event = events.try_recv().expect("a job");
    let Diagnostic::Job {
        job,
        outcome: JobOutcome::Failed(error),
        ..
    } = &event
    else {
        panic!("{event:?}")
    };
    let expected = JobInfo {
        dictation: *id,
        piece: 0,
        phase: crate::live::Phase::Final,
    };
    assert_eq!(*job, expected);
    assert!(matches!(**error, Error::Scores { .. }));
}

fn assert_stopped(mut driver: Dictation, message: &str, stop: impl FnOnce(Dictation)) {
    assert!(driver.stopped());
    // A stopped driver does not even look at the audio.
    assert_eq!(driver.feed(&[f32::NAN]), Ok(0));
    assert!(driver.control.stopped());
    assert_eq!(driver.push(&[f32::NAN]), Err(PushError::Stopped));
    assert_eq!(driver.push(&[]), Err(PushError::Stopped));
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| stop(driver)))
        .expect_err("original panic");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&message));
}

#[test]
fn owner_panic_stops_input() {
    let mut first = true;
    let listener = Listener::scripted(
        move || {
            assert!(std::mem::take(&mut first), "listener failed");
            (
                Heard {
                    wake: true,
                    ..Heard::default()
                },
                Score::Failed,
            )
        },
        EndpointOptions::default(),
    );
    let (mut driver, updates) = driver(listener, |job| job.failed());
    driver.push(&[0.0; FRAME_SAMPLES]).expect("wake");
    let Update::Started { id } = updates.recv_timeout(Duration::from_secs(5)).expect("start")
    else {
        panic!("expected a start")
    };
    driver.push(&[0.0; FRAME_SAMPLES]).expect("audio");
    assert!(
        matches!(drain(&updates).as_slice(), [Update::Abandoned { id: abandoned, reason: Dropped::OwnerDied }] if *abandoned == id)
    );
    assert_stopped(driver, "listener failed", drop);
}

#[test]
fn worker_panic_stops_input() {
    let (mut driver, updates) = driver(speech(), |_| panic!("decoder failed"));
    driver.push(&[0.0; 20 * FRAME_SAMPLES]).expect("audio");
    driver.lost();
    let all = drain(&updates);
    assert!(
        matches!(all.as_slice(), [Update::Started { id }, Update::Ended { .. }, Update::Abandoned { id: abandoned, reason: Dropped::WorkerDied }] if id == abandoned),
        "{all:?}"
    );
    assert_stopped(driver, "decoder failed", |driver| {
        driver.join();
    });
}

#[test]
fn overflow_allows_more_audio_but_end_of_input_does_not() {
    let (mut driver, updates) = driver(speech(), |job| job.failed());
    let oversized = vec![0.0; AUDIO_BUDGET + 1];
    assert_eq!(driver.push(&oversized), Err(PushError::Overflow));
    assert_eq!(driver.push(&oversized), Err(PushError::Overflow));
    driver.push(&[0.0; FRAME_SAMPLES]).expect("wake");
    driver.end_of_input();
    assert_eq!(driver.push(&oversized), Err(PushError::Stopped));
    assert!(matches!(
        drain(&updates).first(),
        Some(Update::Started { .. })
    ));
    driver.join();
}

#[test]
fn two_cuts_while_the_worker_is_blocked_keep_the_last_text_through_done() {
    let (release, blocked) = mpsc::channel();
    let mut first_final = true;
    let mut settings = Settings::default();
    let (events, lost) = settings.bench.observe(32);
    let (mut driver, updates) = Dictation::start_with(
        LiveListener::new(speech(), Some(Frames::ZERO)),
        settings,
        Arc::default(),
        thread,
        move |job| {
            if !job.is_preview() && std::mem::take(&mut first_final) {
                blocked
                    .recv_timeout(Duration::from_secs(5))
                    .expect("release");
            }
            job.answer(job.range().end.to_string())
        },
    )
    .expect("start");
    // One wake frame followed by speech. Wait for all the preview windows.
    driver.push(&vec![0.0; 801 * FRAME_SAMPLES]).expect("audio");
    let published = loop {
        match updates
            .recv_timeout(Duration::from_secs(5))
            .expect("preview")
        {
            Update::Text { view, .. } if view.tentative_range == Some(0..800 * FRAME_SAMPLES) => {
                break view;
            }
            Update::Started { .. } | Update::Text { .. } => {}
            other => panic!("{other:?}"),
        }
    };
    for frames in [75, 325] {
        driver
            .push(&vec![0.0; frames * FRAME_SAMPLES])
            .expect("cut audio");
        let update = updates.recv_timeout(Duration::from_secs(5)).expect("cut");
        assert!(matches!(update, Update::Cut { .. }), "{update:?}");
    }
    driver.end_of_input();
    let end = updates.recv_timeout(Duration::from_secs(5)).expect("end");
    assert!(matches!(end, Update::Ended { .. }), "{end:?}");
    assert_eq!(driver.mailbox_peak(), 801 * FRAME_SAMPLES);
    let waiting: Vec<_> = events
        .try_iter()
        .filter_map(|event| match event {
            crate::live::bench::Event::Seal {
                through,
                waiting,
                last,
            } => {
                assert_eq!(waiting, through);
                Some((waiting, last))
            }
            _ => None,
        })
        .collect();
    assert!(!lost.load(Ordering::Relaxed));
    assert_eq!(waiting.len(), 3);
    assert!(waiting[0].0 < waiting[1].0);
    assert_eq!(waiting[2], (1200 * FRAME_SAMPLES, true));
    release.send(()).expect("worker");
    let rest = drain(&updates);
    driver.join();
    assert!(matches!(
        rest.as_slice(),
        [Update::Done { shown: Some(view), .. }] if *view == published
    ));
}

fn deny(_: &str) -> io::Result<Builder> {
    Err(io::Error::other("no threads left"))
}

#[test]
fn a_run_gives_every_update_until_it_is_told_to_stop() {
    for stop in [false, true] {
        let (driver, updates) = driver(speech(), |job| job.answer("Hei".into()));
        let control = Arc::clone(&driver.control);
        let mut all = Vec::new();
        driver
            .run_with(
                &updates,
                thread,
                |driver| {
                    driver.feed(&[0.0; 20 * FRAME_SAMPLES]).expect("audio");
                },
                |update| {
                    all.push(update);
                    if stop {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                },
            )
            .expect("run");
        assert_eq!(control.stopped(), stop);
        if stop {
            assert!(
                matches!(all.as_slice(), [Update::Started { .. }]),
                "{all:?}"
            );
        } else {
            let Some(Update::Done { text, .. }) = all.last() else {
                panic!("{all:?}")
            };
            assert_eq!(text.render("[...]"), "Hei");
        }
    }
}

#[test]
fn block_reads_keep_short_blocks_and_refuse_invalid_input() {
    let (mut driver, updates) = driver(speech(), |job| job.answer("Hei".into()));
    let mut lengths = [FRAME_SAMPLES, 19 * FRAME_SAMPLES, 0].into_iter();
    driver
        .feed_blocks(|_| Ok(lengths.next().expect("read after EOF")))
        .expect("audio");
    driver.end_of_input();
    assert!(matches!((&updates).last(), Some(Update::Done { .. })));
    driver.join();

    for kind in [
        io::ErrorKind::InvalidInput,
        io::ErrorKind::InvalidData,
        io::ErrorKind::UnexpectedEof,
    ] {
        let (mut handle, _updates) = self::driver(speech(), |job| job.failed());
        let error = handle
            .feed_blocks(|out| match kind {
                io::ErrorKind::InvalidInput => {
                    out[0] = f32::NAN;
                    Ok(1)
                }
                io::ErrorKind::InvalidData => Ok(out.len() + 1),
                _ => Err(kind.into()),
            })
            .expect_err("bad block");
        assert_eq!(error.kind(), kind);
    }
}

#[test]
fn a_feeder_that_fails_never_leaves_the_reader_waiting() {
    {
        let (driver, updates) = driver(speech(), |job| job.failed());
        let error = driver
            .run_with(
                &updates,
                deny,
                |_| panic!("the feeder never started"),
                |_| ControlFlow::Continue(()),
            )
            .expect_err("no thread");
        assert!(error.to_string().contains("feeding"), "{error}");
        assert!(error.to_string().contains("no threads left"), "{error}");
        assert!(matches!(
            updates.recv_timeout(Duration::from_secs(5)),
            Err(RecvTimeoutError::Disconnected)
        ));
    }
    // Speech is under way, so the reader has a dictation to wait for.
    let (driver, updates) = driver(speech(), |job| job.failed());
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        driver.run_with(
            &updates,
            thread,
            |driver| {
                driver.feed(&[0.0; 20 * FRAME_SAMPLES]).expect("audio");
                panic!("feeder failed");
            },
            |_| ControlFlow::Continue(()),
        )
    }))
    .expect_err("original panic");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"feeder failed"));
}

/// A listener that says when a recording has ended, and waits there until released. The
/// script gets the number of the frame, from 1.
fn paused_at_the_end(
    script: impl Fn(usize) -> (Heard, Score) + Send + 'static,
) -> (Listener, Receiver<DictationId>, SyncSender<()>) {
    use crate::listen::Observation;

    let mut frame = 0;
    let (ended, end) = mpsc::sync_channel(1);
    let (release, blocked) = mpsc::sync_channel(1);
    let listener = Listener::scripted(
        move || {
            frame += 1;
            script(frame)
        },
        EndpointOptions::default(),
    )
    .with_observer(move |_, event| {
        if let Observation::RecordingEnded { id, .. } = event {
            ended.send(id).expect("end");
            blocked
                .recv_timeout(Duration::from_secs(5))
                .expect("release");
        }
    });
    (listener, end, release)
}

/// The wake word and then the submit or the cancel word. Nothing is speech, so the text is
/// all there once the submit word is heard.
fn wake_then(submit: bool) -> impl Fn(usize) -> (Heard, Score) {
    move |frame| {
        let heard = Heard {
            wake: frame == 1,
            submit: frame == 2 && submit,
            cancel: frame == 2 && !submit,
        };
        (heard, Score::heard(0.1))
    }
}

fn assert_only_abandoned(all: &[Update], id: DictationId, expected: Dropped) {
    assert!(
        matches!(all, [Update::Started { id: started }, Update::Abandoned { id: gone, reason }]
            if *started == id && *gone == id && *reason == expected),
        "{all:?}"
    );
}

#[test]
fn a_cancel_before_the_ending_is_sent_always_wins() {
    for submit in [true, false] {
        let (listener, end, release) = paused_at_the_end(wake_then(submit));
        let (mut driver, updates) = driver(listener, |job| job.failed());
        driver.push(&[0.0; 2 * FRAME_SAMPLES]).expect("audio");
        let id = end.recv_timeout(Duration::from_secs(5)).expect("id");
        driver.cancel(id);
        release.send(()).expect("owner");
        driver.end_of_input();
        let mut all = drain(&updates);
        if submit {
            assert!(matches!(all.remove(1), Update::Ended { .. }));
        }
        assert_only_abandoned(&all, id, Dropped::Cancelled);
        driver.join();
    }
}

#[test]
fn startup_reports_either_thread_and_releases_the_decoder() {
    fn deny_worker(name: &str) -> io::Result<Builder> {
        if name == "dictation-stt" {
            deny(name)
        } else {
            thread(name)
        }
    }

    let builders: [fn(&str) -> io::Result<Builder>; 2] = [deny, deny_worker];
    for (build, role) in builders.into_iter().zip(["dictation", "transcription"]) {
        let (held, released) = mpsc::sync_channel::<()>(1);
        let result = Dictation::start_with(
            LiveListener::new(speech(), None),
            Settings::default(),
            Arc::default(),
            build,
            move |job| {
                let _held = &held;
                job.failed()
            },
        );
        let Err(error) = result else {
            panic!("driver started without a {role} thread");
        };
        assert!(error.to_string().contains(role));
        assert!(error.to_string().contains("no threads left"));
        assert_eq!(released.try_recv(), Err(TryRecvError::Disconnected));
    }
}

#[test]
fn observer_can_drop_or_join_the_driver() {
    for join in [false, true] {
        let (send, handle) = mpsc::sync_channel::<Dictation>(1);
        let mut first = true;
        let listener = speech().with_observer(move |_, _| {
            if std::mem::take(&mut first) {
                let driver = handle.recv_timeout(Duration::from_secs(5)).expect("handle");
                if join {
                    driver.join();
                } else {
                    drop(driver);
                }
            }
        });
        let (mut driver, updates) = driver(listener, |job| job.failed());
        let control = Arc::clone(&driver.control);
        driver.push(&[0.0; FRAME_SAMPLES]).expect("wake");
        send.send(driver).expect("observer");
        // Its start was refused, so it is owed no ending.
        assert!(drain(&updates).is_empty());
        assert!(control.stopped());
    }
}

#[test]
fn worker_can_drop_or_join_the_driver() {
    for join in [false, true] {
        let (send, handle) = mpsc::sync_channel::<Dictation>(1);
        let (mut driver, updates) = driver(speech(), move |job| {
            let driver = handle.recv_timeout(Duration::from_secs(5)).expect("handle");
            if join {
                driver.join();
            } else {
                drop(driver);
            }
            job.failed()
        });
        let control = Arc::clone(&driver.control);
        driver.push(&[0.0; 20 * FRAME_SAMPLES]).expect("speech");
        driver.lost();
        send.send(driver).expect("worker");
        drain(&updates);
        assert!(control.stopped());
    }
}

#[test]
fn stalled_owner_has_room_for_every_gap_and_the_end() {
    use crate::listen::{Observation, WordObservation};

    let (started, wake) = mpsc::sync_channel(1);
    let (release, blocked) = mpsc::sync_channel(1);
    let resets = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&resets);
    let listener = speech().with_observer(move |_, event| match event {
        Observation::RecordingStarted { id } => {
            started.send(id).expect("wake");
            blocked
                .recv_timeout(Duration::from_secs(5))
                .expect("release");
        }
        Observation::Words(WordObservation::Reset) => {
            count.fetch_add(1, Ordering::SeqCst);
        }
        _ => {}
    });
    let (mut driver, updates) = driver(listener, |job| job.failed());
    driver.push(&[0.0; FRAME_SAMPLES]).expect("wake");
    let id = wake.recv_timeout(Duration::from_secs(5)).expect("id");
    for _ in 0..MAILBOX {
        driver.cancel(id);
    }
    let chunks = AUDIO_BUDGET / MIN_CHARGE;
    driver.lost();
    for _ in 0..chunks {
        driver.push(&[0.0]).expect("one sample");
        driver.lost();
        driver.lost();
    }
    for _ in 0..MAILBOX {
        assert_eq!(driver.push(&[0.0]), Err(PushError::Overflow));
        driver.lost();
    }
    for _ in 0..MAILBOX {
        driver.end_of_input();
    }
    release.send(()).expect("owner");
    let all = drain(&updates);
    // The cancel does not wait behind the queued audio and losses.
    assert!(
        matches!(all.get(1), Some(Update::Abandoned { id: gone, reason: Dropped::Cancelled }) if *gone == id),
        "{all:?}"
    );
    driver.join();
    // One leading loss, one per accepted chunk and the end of input.
    assert_eq!(resets.load(Ordering::SeqCst), chunks + 2);
}

#[test]
fn sealed_audio_limits_input_until_the_worker_catches_up() {
    let mut run = ByHand::new(speech());
    run.owner.live = LiveListener::new(speech(), None);
    let (jobs, work) = mpsc::sync_channel(1);
    // Each loss leaves a finished dictation. Nobody takes the first job yet.
    for _ in 0..2 {
        run.push(501, &jobs);
        run.handle.lost();
        run.handle_all(&jobs);
    }
    assert_eq!(run.handle.queued.load(Ordering::SeqCst), 0);
    assert_eq!(run.owner.live.waiting(MIN_CHARGE), 1000 * FRAME_SAMPLES);
    assert_eq!(run.handle.push(&[0.0]), Err(PushError::Overflow));
    // Forget any earlier wake. A reply alone must wake a blocked feeder.
    assert_eq!(run.handle.room.get_mut().expect("room").try_recv(), Ok(()));
    run.handle
        .control
        .complete(reply(work.try_recv().expect("waiting final").failed()));
    run.handle_all(&jobs);
    assert_eq!(run.handle.room.get_mut().expect("room").try_recv(), Ok(()));
    assert_eq!(run.owner.live.waiting(MIN_CHARGE), 500 * FRAME_SAMPLES);
    assert_eq!(run.handle.feed(&[0.0]), Ok(1));
}

#[test]
fn dropping_the_only_reader_stops_a_running_driver() {
    let (mut driver, updates) = driver(speech(), |job| job.failed());
    driver.push(&[0.0; FRAME_SAMPLES]).expect("wake");
    assert!(matches!(updates.recv(), Some(Update::Started { .. })));
    drop(updates);
    assert_eq!(driver.push(&[0.0]), Err(PushError::Stopped));
    driver.join();
}

#[test]
fn file_feed_counts_the_short_last_chunk() {
    let (mut driver, updates) = driver(speech(), |job| job.failed());
    let samples = vec![0.0; AUDIO_BUDGET + 1];
    assert_eq!(driver.feed(&samples), Ok(samples.len()));
    driver.end_of_input();
    assert_eq!(driver.feed(&samples), Ok(0));
    drain(&updates);
    driver.join();
}

/// The number of samples in each chunk that waits, or the gap between two.
fn waiting(by_hand: &ByHand) -> Vec<Result<usize, Lost>> {
    let messages = by_hand.messages.try_iter();
    messages
        .map(|message| match message {
            Message::Audio(audio) => Ok(audio.len()),
            Message::Lost(reason) => Err(reason),
            Message::EndOfInput => Err(Lost::EndOfInput),
            Message::Look => panic!("nothing was cancelled"),
        })
        .collect()
}

#[test]
fn the_audio_ends_at_a_bad_sample_wherever_it_is() {
    let gap = Err(Lost::Interrupted);
    for bad in audio::values::NOT_AUDIO {
        let mut by_hand = ByHand::new(speech());
        let driver = &mut by_hand.handle;
        driver.push(&audio::values::AUDIO).expect("audio");
        // Three bad samples with nothing between them are one gap.
        let refused = |at| Err(PushError::NotAudio(NotAudio { at }));
        assert_eq!(driver.push(&[0.0, 0.0, bad]), refused(2));
        assert_eq!(driver.push(&[bad, 0.0]), refused(0));
        driver.push(&[]).expect("nothing");
        assert_eq!(driver.push(&[bad]), refused(0));
        // In the second chunk that a feeder makes of it.
        let mut long = vec![0.0; SAMPLE_RATE + 9];
        long[SAMPLE_RATE + 7] = bad;
        let at = SAMPLE_RATE + 7;
        assert_eq!(driver.feed(&long), Err(NotAudio { at }));
        // The first reason stands until more audio is taken.
        let mut oversized = vec![0.0; AUDIO_BUDGET + 2];
        oversized[AUDIO_BUDGET + 1] = bad;
        assert_eq!(driver.push(&oversized), Err(PushError::Overflow));
        let charged = SAMPLE_RATE + 3 * MIN_CHARGE;
        assert_eq!(driver.queued.load(Ordering::SeqCst), charged);
        driver.end_of_input();
        assert_eq!(driver.push(&[bad]), Err(PushError::Stopped));
        assert_eq!(driver.feed(&[bad]), Ok(0));
        let expected = [
            Ok(audio::values::AUDIO.len()),
            Ok(2),
            gap,
            Ok(SAMPLE_RATE),
            Ok(7),
            gap,
            Err(Lost::EndOfInput),
        ];
        assert_eq!(waiting(&by_hand), expected);
    }

    let mut by_hand = ByHand::new(speech());
    let mut oversized = vec![0.0; AUDIO_BUDGET + 1];
    assert_eq!(by_hand.handle.push(&oversized), Err(PushError::Overflow));
    assert!(by_hand.handle.push(&[f32::NAN]).is_err());
    assert_eq!(waiting(&by_hand), [Err(Lost::Overflow)]);

    // Room is needed only for what comes before it, also in a queue that is full.
    let mut by_hand = ByHand::new(speech());
    let driver = &mut by_hand.handle;
    driver
        .push(&oversized[..AUDIO_BUDGET - FRAME_SAMPLES])
        .expect("audio");
    oversized[FRAME_SAMPLES] = f32::NAN;
    let at = FRAME_SAMPLES;
    let refused = |at| Err(PushError::NotAudio(NotAudio { at }));
    assert_eq!(driver.push(&oversized), refused(at));
    assert_eq!(driver.push(&oversized), Err(PushError::Overflow));
    assert_eq!(driver.push(&oversized[at..]), refused(0));
    assert_eq!(driver.feed(&oversized[at..]), Err(NotAudio { at: 0 }));
    let expected = [Ok(AUDIO_BUDGET - at), Ok(at), gap];
    assert_eq!(waiting(&by_hand), expected);
}

/// Loud samples included, which stay as they are.
#[test]
fn speech_before_a_bad_sample_is_kept_whole_however_the_audio_is_divided() {
    const TAIL: usize = 7;
    let mut audio = vec![0.25; 20 * FRAME_SAMPLES + TAIL];
    audio[2 * FRAME_SAMPLES..][..4].copy_from_slice(&[1.5, -2.0, 100.0, -100.0]);
    // The first frame has the wake word.
    let said = audio[FRAME_SAMPLES..].to_vec();
    audio.extend([101.0, 0.5]);
    for size in [160, FRAME_SAMPLES, 1000, audio.len()] {
        let mut by_hand = ByHand::new(speech());
        by_hand.owner.live = LiveListener::new(speech(), None);
        let (jobs, work) = mpsc::sync_channel::<Job>(1);
        for chunk in audio.chunks(size) {
            let refused = by_hand.handle.push(chunk).is_err();
            by_hand.handle_all(&jobs);
            if refused {
                break;
            }
        }
        let all = by_hand.sent();
        assert!(
            matches!(
                all.as_slice(),
                [
                    Update::Started { .. },
                    Update::Ended {
                        reason: Kept::AudioLost(Lost::Interrupted),
                        ..
                    }
                ]
            ),
            "{size}: {all:?}"
        );
        assert_eq!(work.try_recv().expect("the final").samples(), said);
    }
}

/// What was said decides, not where the caller divides the audio.
#[test]
fn words_right_before_a_bad_sample_count_however_the_audio_is_divided() {
    for submit in [true, false] {
        for size in [1, FRAME_SAMPLES, 2 * FRAME_SAMPLES, 2 * FRAME_SAMPLES + 1] {
            let mut by_hand = ByHand::new(Listener::scripted(
                {
                    let mut frame = 0;
                    let script = wake_then(submit);
                    move || {
                        frame += 1;
                        script(frame)
                    }
                },
                EndpointOptions::default(),
            ));
            let (jobs, _work) = mpsc::sync_channel(1);
            let mut audio = vec![0.0; 2 * FRAME_SAMPLES];
            audio.push(f32::NAN);
            for chunk in audio.chunks(size) {
                let refused = by_hand.handle.push(chunk).is_err();
                assert_eq!(refused, chunk.iter().any(|x| x.is_nan()));
                by_hand.handle_all(&jobs);
            }
            let all = by_hand.sent();
            let kept = matches!(
                all.as_slice(),
                [
                    Update::Started { .. },
                    Update::Ended {
                        reason: Kept::SubmitWord { .. },
                        ..
                    },
                    Update::Done { .. }
                ]
            );
            let cancelled = matches!(
                all.as_slice(),
                [
                    Update::Started { .. },
                    Update::Abandoned {
                        reason: Dropped::CancelWord,
                        ..
                    }
                ]
            );
            assert_eq!((kept, cancelled), (submit, !submit), "{size}: {all:?}");
        }
    }
}

#[test]
fn a_run_refuses_bad_audio_before_it_starts_unless_it_was_stopped() {
    let run = |settings: Settings, samples: &[f32]| {
        let started = std::cell::Cell::new(false);
        let control = Arc::clone(&settings.control);
        let begin = || {
            started.set(true);
            Ok(start(speech(), settings, |job| job.failed()))
        };
        let result = Dictation::run_from(&control, begin, samples, |_| ControlFlow::Continue(()));
        (started.get(), result)
    };
    for bad in audio::values::NOT_AUDIO {
        let (started, result) = run(Settings::default(), &[0.0, bad]);
        assert!(!started);
        let error = result.expect_err("not audio");
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        let cause = error.get_ref().and_then(|e| e.downcast_ref::<NotAudio>());
        assert_eq!(cause, Some(&NotAudio { at: 1 }));
    }
    let (started, result) = run(Settings::default(), &audio::values::AUDIO);
    assert!(started && result.is_ok());

    let settings = Settings::default();
    settings.stop_handle().stop();
    let (started, result) = run(settings, &[f32::NAN]);
    assert!(started && result.is_ok());
}

#[test]
fn detector_failures_share_the_diagnostic_limit() {
    let (sender, events) = mpsc::sync_channel(1);
    let channel = Some(sender);
    let dropped = AtomicUsize::new(0);
    let event = Diagnostic::VadFailed {
        at: crate::audio::StreamPosition::START + FRAME_SAMPLES,
        error: crate::vad::FrameError::Diverged,
    };
    report(&channel, &dropped, event.clone());
    report(&channel, &dropped, event);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
    assert!(matches!(
        events.try_recv(),
        Ok(Diagnostic::VadFailed { .. })
    ));
}

#[test]
fn debug_hides_previews_and_finals_even_when_a_piece_failed_or_we_cancel() {
    use crate::transcribe::PieceText;
    use roest_whisper::{Error, Frames};

    let id = DictationId::first();
    let marker = "private-dictation-marker";
    let view = Snapshot {
        committed: marker.into(),
        tentative: marker.into(),
        ..Snapshot::default()
    };
    let piece = PieceText::Text(marker.into());
    let failure = PieceText::Failed(Arc::new(Error::Scores {
        window_start: Frames::ZERO,
        step: 7,
        row: 2,
    }));
    // The cause of a failure is no speech, and a log needs it.
    assert!(format!("{failure:?}").contains("step: 7"));
    for pieces in [vec![piece.clone()], vec![piece, failure]] {
        let updates = [
            Update::Text {
                id,
                view: view.clone(),
            },
            Update::Done {
                id,
                text: FinalText { pieces },
                shown: Some(view.clone()),
            },
        ];
        assert!(!format!("{updates:?}{updates:#?}").contains(marker));
    }
    let cancelled = [
        Update::Text { id, view },
        Update::Abandoned {
            id,
            reason: Dropped::Cancelled,
        },
    ];
    assert!(!format!("{cancelled:?}{cancelled:#?}").contains(marker));
}

#[test]
fn a_drop_while_the_owner_is_busy_wins_over_a_text_that_is_ready() {
    let (listener, end, release) = paused_at_the_end(wake_then(true));
    let (mut driver, updates) = driver(listener, |job| job.failed());
    driver.push(&[0.0; 2 * FRAME_SAMPLES]).expect("audio");
    let id = end.recv_timeout(Duration::from_secs(5)).expect("id");
    let control = Arc::clone(&driver.control);
    let dropping = std::thread::spawn(move || drop(driver));
    eventually(|| control.stopped());
    release.send(()).expect("owner");
    assert_only_abandoned(&drain(&updates), id, Dropped::Shutdown);
    dropping.join().expect("dropped");
}

#[test]
fn a_cancel_wins_over_a_stop_that_came_first() {
    let (listener, end, release) = paused_at_the_end(wake_then(true));
    let (mut driver, updates) = driver(listener, |job| job.failed());
    driver.push(&[0.0; 2 * FRAME_SAMPLES]).expect("audio");
    let id = end.recv_timeout(Duration::from_secs(5)).expect("id");
    driver.control.stop();
    driver.cancel(id);
    release.send(()).expect("owner");
    assert_only_abandoned(&drain(&updates), id, Dropped::Cancelled);
    driver.join();
}

#[test]
fn a_worker_panic_wins_over_a_text_that_is_ready() {
    // The first dictation is speech, and its preview keeps the worker busy. It is cancelled,
    // so that the second, without speech, is ready as soon as it ends.
    let heard = |frame| {
        let heard = Heard {
            wake: frame == 1 || frame == 21,
            submit: frame == 22,
            ..Heard::default()
        };
        (heard, Score::heard(if frame <= 20 { 0.9 } else { 0.1 }))
    };
    let (listener, end, release) = paused_at_the_end(heard);
    let (working, at_work) = mpsc::sync_channel(1);
    let (fail, failing) = mpsc::sync_channel::<()>(1);
    let (mut driver, updates) = Dictation::start_with(
        LiveListener::new(listener, Some(Frames::ZERO)),
        Settings::default(),
        Arc::default(),
        thread,
        move |_| {
            working.send(()).expect("test");
            failing
                .recv_timeout(Duration::from_secs(5))
                .expect("told to fail");
            panic!("decoder failed");
        },
    )
    .expect("start");
    driver.push(&[0.0; 20 * FRAME_SAMPLES]).expect("speech");
    at_work.recv_timeout(Duration::from_secs(5)).expect("job");
    let first = updates.recv_timeout(Duration::from_secs(5)).expect("start");
    let Update::Started { id: first } = first else {
        panic!("{first:?}")
    };
    driver.cancel(first);
    let gone = updates.recv_timeout(Duration::from_secs(5)).expect("end");
    assert!(
        matches!(gone, Update::Abandoned { id, reason: Dropped::Cancelled } if id == first),
        "{gone:?}"
    );
    driver.push(&[0.0; 2 * FRAME_SAMPLES]).expect("audio");
    let id = end.recv_timeout(Duration::from_secs(5)).expect("id");
    fail.send(()).expect("worker");
    eventually(|| driver.stopped());
    release.send(()).expect("owner");
    assert_only_abandoned(&drain(&updates), id, Dropped::WorkerDied);
    assert_stopped(driver, "decoder failed", drop);
}

#[test]
fn a_stop_leaves_the_rest_of_a_long_chunk_unheard() {
    use crate::listen::Observation;

    let settings = Settings::default();
    let stop = settings.stop_handle();
    let heard = Arc::new(AtomicUsize::new(0));
    let frames = Arc::clone(&heard);
    let mut starts = 0;
    // Every other frame starts a dictation, and the one after ends it.
    let listener = Listener::scripted(
        move || {
            let frame = frames.fetch_add(1, Ordering::SeqCst) + 1;
            let heard = Heard {
                wake: frame % 2 == 1,
                submit: frame % 2 == 0,
                ..Heard::default()
            };
            (heard, Score::heard(0.1))
        },
        EndpointOptions::default(),
    )
    .with_observer(move |_, event| {
        if let Observation::RecordingStarted { .. } = event {
            starts += 1;
            if starts == 2 {
                stop.stop();
            }
        }
    });
    let (mut driver, updates) = start(listener, settings, |job| job.failed());
    driver.push(&[0.0; 100 * FRAME_SAMPLES]).expect("audio");
    // The second start was refused, so it is owed no ending. The first had its text before that.
    let all = drain(&updates);
    assert!(
        matches!(all.as_slice(), [Update::Started { id }, Update::Ended { .. }, Update::Done { id: done, .. }] if id == done),
        "{all:?}"
    );
    assert_eq!(heard.load(Ordering::SeqCst), 3);
    driver.join();
}

#[test]
fn a_stop_wakes_a_driver_that_waits_for_audio_and_one_that_starts_after_it() {
    for early in [true, false] {
        let settings = Settings::default();
        let stop = settings.stop_handle();
        if early {
            stop.stop();
        }
        let (mut driver, updates) = start(speech(), settings, |job| job.failed());
        assert_eq!(stop.stopped(), early);
        if !early {
            stop.stop();
        }
        assert!(drain(&updates).is_empty());
        // Asking again changes nothing.
        stop.stop();
        assert!(stop.stopped());
        assert_eq!(driver.push(&[0.0]), Err(PushError::Stopped));
        driver.join();
    }
}

#[test]
fn a_join_ends_the_input_and_keeps_what_was_said() {
    let settings = Settings::default();
    let stop = settings.stop_handle();
    let (mut idle, updates) = start(speech(), settings, |job| job.failed());
    idle.push(&[]).expect("running");
    idle.join();
    assert!(drain(&updates).is_empty());
    drop(updates);
    assert!(!stop.stopped());

    let (mut driver, updates) = driver(speech(), |job| job.answer("Hei".into()));
    driver.push(&[0.0; 20 * FRAME_SAMPLES]).expect("speech");
    driver.join();
    let all = drain(&updates);
    let Some(Update::Done { text, .. }) = all.last() else {
        panic!("{all:?}")
    };
    assert_eq!(text.render("[...]"), "Hei");
}

#[test]
fn a_stop_wakes_a_feeder_that_waits_for_room() {
    let (listener, end, release) = paused_at_the_end(wake_then(true));
    let (mut driver, updates) = driver(listener, |job| job.failed());
    let control = Arc::clone(&driver.control);
    let queued = Arc::clone(&driver.queued);
    let samples = vec![0.0; 2 * AUDIO_BUDGET];
    let feeding = std::thread::spawn(move || {
        let accepted = driver.feed(&samples).expect("audio");
        (driver, accepted)
    });
    let id = end.recv_timeout(Duration::from_secs(5)).expect("id");
    // The owner is stuck in its first chunk, so the rest of the budget fills up.
    eventually(|| queued.load(Ordering::SeqCst) == AUDIO_BUDGET);
    control.stop();
    let (driver, accepted) = feeding.join().expect("feeder");
    assert!(accepted < 2 * AUDIO_BUDGET);
    release.send(()).expect("owner");
    assert_only_abandoned(&drain(&updates), id, Dropped::Shutdown);
    driver.join();
}

#[test]
fn a_reader_that_panics_stops_the_feeder() {
    let (driver, updates) = driver(speech(), |job| job.failed());
    let control = Arc::clone(&driver.control);
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        driver.run_with(
            &updates,
            thread,
            |driver| {
                // Only a stop ends this.
                while driver.feed(&[0.0; SAMPLE_RATE]).expect("audio") > 0 {}
            },
            |_| panic!("reader failed"),
        )
    }))
    .expect_err("original panic");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"reader failed"));
    assert!(control.stopped());
}

#[test]
fn a_run_is_stopped_from_another_thread_between_updates() {
    let settings = Settings::default();
    let stop = settings.stop_handle();
    let (driver, updates) = start(speech(), settings, move |job| {
        stop.stop();
        job.answer("Hei".into())
    });
    let mut all = Vec::new();
    driver
        .run_with(
            &updates,
            thread,
            |driver| {
                driver.feed(&[0.0; 20 * FRAME_SAMPLES]).expect("audio");
            },
            |update| {
                all.push(update);
                ControlFlow::Continue(())
            },
        )
        .expect("run");
    assert!(
        matches!(all.as_slice(), [Update::Started { id }, Update::Ended { .. }, Update::Abandoned { id: gone, reason: Dropped::Shutdown }] if id == gone),
        "{all:?}"
    );
}

/// The text has left the listener and is put together when the cancel or the stop comes.
#[test]
fn the_last_decision_on_a_text_is_when_it_is_sent() {
    for (cancel, stop) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut by_hand = ByHand::new(speech());
        let id = DictationId::first();
        by_hand.owner.begin(id);
        if cancel {
            by_hand.handle.cancel(id);
        }
        if stop {
            by_hand.handle.control.stop();
        }
        by_hand.owner.tell(Update::Cut {
            id,
            range: 0..1,
            forced: false,
        });
        let text = FinalText { pieces: Vec::new() };
        by_hand
            .owner
            .end_unless_stopped(id, Ending::Done { text, shown: None });
        // Ends only what a stop has left.
        by_hand.owner.abandon_all(Dropped::WorkerDied);
        let all = by_hand.sent();
        // The cut is not sent after a stop, and there is one ending in any case.
        assert_eq!(all.len(), if stop { 2 } else { 3 }, "{all:?}");
        let ending = all.last().expect("ending");
        match (cancel, stop) {
            (false, false) => assert!(matches!(ending, Update::Done { .. }), "{all:?}"),
            (true, _) => assert!(
                matches!(
                    ending,
                    Update::Abandoned {
                        reason: Dropped::Cancelled,
                        ..
                    }
                ),
                "{all:?}"
            ),
            (false, true) => assert!(
                matches!(
                    ending,
                    Update::Abandoned {
                        reason: Dropped::WorkerDied,
                        ..
                    }
                ),
                "{all:?}"
            ),
        }
    }
}

fn reply(reply: Reply) -> Completion {
    Completion {
        reply,
        started: Instant::now(),
        took: Duration::ZERO,
    }
}

/// The third dictation of one chunk goes on after it.
#[test]
fn finished_work_and_the_next_job_never_wait_for_the_rest_of_a_chunk() {
    // No pause, so the submit word stays and there is a final to make.
    const SAID: usize = 100;
    const ROUND: usize = SAID + 3;

    let control = Arc::new(Control::default());
    let worker = Arc::clone(&control);
    let (jobs, work) = mpsc::sync_channel::<Job>(1);
    let mut frame = 0;
    let listener = Listener::scripted(
        move || {
            let (round, at) = (frame / ROUND, frame % ROUND);
            frame += 1;
            if round < 2 && at == ROUND - 1 {
                // Started at the end of its recording, in the frame before this one.
                let job = work.try_recv().expect("the final");
                assert_eq!(job.request().about.phase, crate::live::Phase::Final);
                worker.complete(reply(job.answer(round.to_string())));
            } else if round < 2 {
                assert!(work.try_recv().is_err(), "a guess in the middle of a chunk");
            }
            let heard = Heard {
                wake: at == 0,
                submit: round < 2 && at == SAID + 1,
                ..Heard::default()
            };
            (heard, Score::heard(0.9))
        },
        EndpointOptions::default(),
    );
    let mut by_hand = ByHand::with(control, listener);
    let audio = vec![0.0; (2 * ROUND + 20) * FRAME_SAMPLES];
    by_hand.handle.push(&audio).expect("audio");
    let chunk = by_hand.messages.try_recv().expect("chunk");
    assert!(by_hand.owner.handle(chunk, &jobs).is_continue());
    let all = by_hand.sent();
    let [
        Update::Started { .. },
        Update::Ended { .. },
        Update::Done { text: first, .. },
        Update::Started { .. },
        Update::Ended { .. },
        Update::Done { text: second, .. },
        Update::Started { id },
    ] = all.as_slice()
    else {
        panic!("{all:?}")
    };
    assert_eq!(
        (first.render(""), second.render("")),
        ("0".into(), "1".into())
    );
    assert_eq!(by_hand.owner.live.active(), Some(*id));
    // The guess at the end of the chunk.
    assert!(by_hand.owner.busy);
    // Both were announced by one message, since the owner took them before it.
    let waiting: Vec<_> = by_hand.messages.try_iter().collect();
    assert!(matches!(waiting.as_slice(), [Message::Look]));
    for look in waiting {
        assert!(by_hand.owner.handle(look, &jobs).is_continue());
    }
    // An old announcement says nothing of the job going on.
    assert!(by_hand.owner.busy);
}

#[test]
fn a_cancel_in_the_middle_of_a_chunk_lets_the_next_word_wake() {
    use crate::listen::Observation;

    let control = Arc::new(Control::default());
    let cancel = Arc::clone(&control);
    let mut first = true;
    // Every frame has the wake word.
    let listener = speech().with_observer(move |_, event| {
        if let Observation::RecordingStarted { id } = event
            && std::mem::take(&mut first)
        {
            cancel.cancel(id);
        }
    });
    let mut by_hand = ByHand::with(control, listener);
    let (jobs, _work) = mpsc::sync_channel(1);
    by_hand.push(2, &jobs);
    let all = by_hand.sent();
    assert!(
        matches!(all.as_slice(), [
            Update::Started { id },
            Update::Abandoned { id: gone, reason: Dropped::Cancelled },
            Update::Started { id: next },
        ] if id == gone && id != next),
        "{all:?}"
    );
}

#[test]
fn a_reader_that_falls_behind_loses_no_dictation_and_gets_the_newest_text() {
    let mut by_hand = ByHand::new(speech());
    let (jobs, work) = mpsc::sync_channel::<Job>(1);
    by_hand.push(5, &jobs);
    let finish = |by_hand: &mut ByHand, text: String| {
        let job = work.try_recv().expect("job");
        by_hand.handle.control.complete(reply(job.answer(text)));
        by_hand.handle_all(&jobs);
    };
    // Far more text than anyone would let wait, if none replaced another.
    let long = "a".repeat(1 << 20);
    for _ in 0..20 {
        finish(&mut by_hand, long.clone());
        by_hand.push(1, &jobs);
        finish(&mut by_hand, "newest".into());
        by_hand.push(1, &jobs);
    }
    by_hand.handle.lost();
    by_hand.handle_all(&jobs);
    // The preview going on, which nobody wants any more.
    finish(&mut by_hand, "late".into());
    finish(&mut by_hand, "Hei".into());
    let all = by_hand.sent();
    let [
        Update::Started { .. },
        Update::Text { view, .. },
        Update::Ended { .. },
        Update::Done { text, shown, .. },
    ] = all.as_slice()
    else {
        panic!("{all:?}")
    };
    assert_eq!(view.tentative, "newest");
    assert_eq!(shown.as_ref(), Some(view));
    assert_eq!(text.render(""), "Hei");
}

/// Without previews each view still has all the committed text.
#[test]
fn committed_text_that_nobody_reads_costs_no_dictation() {
    let mut by_hand = ByHand::new(speech());
    by_hand.owner.live = LiveListener::new(speech(), None);
    let (jobs, work) = mpsc::sync_channel::<Job>(1);
    let work_off = |by_hand: &mut ByHand| {
        while let Ok(job) = work.try_recv() {
            let text = "a".repeat(1 << 19);
            by_hand.handle.control.complete(reply(job.answer(text)));
            by_hand.handle_all(&jobs);
        }
    };
    for _ in 0..10 {
        by_hand.push(800, &jobs);
        work_off(&mut by_hand);
    }
    by_hand.handle.lost();
    by_hand.handle_all(&jobs);
    work_off(&mut by_hand);
    let all = by_hand.sent();
    let mut texts = all.iter().filter_map(|update| match update {
        Update::Text { view, .. } => Some(view),
        _ => None,
    });
    let view = texts.next().expect("the newest text");
    assert!(texts.next().is_none());
    // One view that is this large was once too much by itself.
    assert!(view.committed.len() > 8 << 20);
    let Some(Update::Done { text, shown, .. }) = all.last() else {
        panic!("{all:?}")
    };
    assert_eq!(shown.as_ref(), Some(view));
    assert!(text.render("").len() > view.committed.len());
}

/// Or its diagnostic would be missing.
#[test]
fn the_driver_waits_for_a_job_that_nobody_wants_any_more() {
    let (send, events) = mpsc::sync_channel(1);
    let mut by_hand = ByHand::new(speech());
    by_hand.owner.diagnostics = Some(send);
    let (jobs, work) = mpsc::sync_channel::<Job>(1);
    by_hand.push(20, &jobs);
    let job = work.try_recv().expect("preview");
    by_hand
        .handle
        .cancel(by_hand.owner.live.active().expect("recording"));
    by_hand.handle.end_of_input();
    by_hand.handle_all(&jobs);
    assert!(job.cancelled());
    assert!(by_hand.owner.live.is_empty());
    by_hand.handle.control.complete(reply(job.failed()));
    let look = by_hand.messages.try_recv().expect("announced");
    assert!(by_hand.owner.handle(look, &jobs).is_break());
    assert!(matches!(events.try_recv(), Ok(Diagnostic::Job { .. })));
}

#[test]
fn a_text_is_not_sent_after_a_stop() {
    for stop in [false, true] {
        let mut by_hand = ByHand::new(speech());
        let (jobs, work) = mpsc::sync_channel::<Job>(1);
        by_hand.push(20, &jobs);
        let job = work.try_recv().expect("preview");
        by_hand.owner.live.complete(job.answer("Hei".into()));
        if stop {
            by_hand.handle.control.stop();
        }
        by_hand.owner.publish();
        let all = by_hand.sent();
        match all.as_slice() {
            [Update::Started { .. }] => assert!(stop),
            [Update::Started { .. }, Update::Text { .. }] => assert!(!stop),
            _ => panic!("{all:?}"),
        }
    }
}

#[test]
fn an_owner_that_panics_ends_every_dictation_once() {
    let ByHand {
        mut owner,
        handle,
        messages: _messages,
        updates,
    } = ByHand::new(speech());
    let mut ids = [(); 3].map(|()| DictationId::first());
    ids.sort_unstable();
    for id in ids {
        owner.begin(id);
    }
    handle.cancel(ids[1]);
    // Of another driver.
    handle.cancel(DictationId::first());
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _owner = owner;
        panic!("owner failed");
    }))
    .expect_err("panic");
    let endings: Vec<_> = drain(&updates)
        .into_iter()
        .filter_map(|update| match update {
            Update::Abandoned { id, reason } => Some((id, reason)),
            _ => None,
        })
        .collect();
    let expected = [Dropped::OwnerDied, Dropped::Cancelled, Dropped::OwnerDied];
    assert_eq!(endings, ids.into_iter().zip(expected).collect::<Vec<_>>());
    // Nothing is kept for a driver that is over.
    handle.cancel(ids[0]);
    assert!(handle.control.decide().cancels.is_empty());
}

/// Nobody reads the mailbox here, and it still has room for all that can come.
#[test]
fn the_mailbox_has_exactly_the_room_that_is_reserved() {
    let ByHand {
        mut owner,
        mut handle,
        messages,
        updates: _updates,
    } = ByHand::new(speech());
    let audio = audio::samples(&[0.0; 20 * FRAME_SAMPLES]);
    owner.live.process(&audio, |_| {});
    let id = owner.live.active().expect("recording");
    let job = owner.live.job().expect("preview");
    handle.lost();
    for _ in 0..AUDIO_BUDGET / MIN_CHARGE {
        handle.push(&[0.0]).expect("one sample");
        handle.lost();
    }
    assert_eq!(handle.push(&[0.0]), Err(PushError::Overflow));
    handle.cancel(id);
    let (jobs, work) = mpsc::sync_channel(1);
    jobs.send(job).expect("job");
    drop(jobs);
    worker::work(|job| job.failed(), &work, &handle.control);
    handle.end_of_input();
    // The feeder gets its wake even if the owner never takes a message.
    let room = handle.room.get_mut().expect("room");
    assert_eq!(room.try_recv(), Err(TryRecvError::Empty));
    handle.control.stop();
    handle.control.stop();
    assert_eq!(room.try_recv(), Ok(()));
    assert!(matches!(
        handle.mailbox.try_send(Message::Look),
        Err(TrySendError::Full(_))
    ));
    assert_eq!(messages.try_iter().count(), MAILBOX);
    // What comes once that request to look has been received is announced again.
    handle.cancel(id);
    assert_eq!(messages.try_iter().count(), 0);
    handle.control.look_received();
    handle.cancel(id);
    assert!(handle.control.take_reply().is_some());
    assert!(matches!(messages.try_recv(), Ok(Message::Look)));
}

#[test]
fn every_stop_waits_for_an_update_that_is_being_sent() {
    let by_hand = ByHand::new(speech());
    let control = &by_hand.handle.control;
    let (stopping, asked) = mpsc::sync_channel(2);
    let (stopped, returned) = mpsc::sync_channel(2);
    std::thread::scope(|scope| {
        let sending = control.decide();
        for _ in 0..2 {
            let (stopping, stopped) = (stopping.clone(), stopped.clone());
            scope.spawn(move || {
                stopping.send(()).expect("test");
                control.stop();
                stopped.send(()).expect("test");
            });
            asked.recv_timeout(Duration::from_secs(5)).expect("asked");
            // Whoever only looks sees it before the update is out.
            eventually(|| control.stopped());
        }
        assert_eq!(
            returned.recv_timeout(Duration::from_millis(50)),
            Err(RecvTimeoutError::Timeout)
        );
        drop(sending);
        for _ in 0..2 {
            returned
                .recv_timeout(Duration::from_secs(5))
                .expect("returned");
        }
    });
}
