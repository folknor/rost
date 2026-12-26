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
        let (mailbox, messages) = mpsc::sync_channel(MAILBOX);
        let (send_updates, updates) = mpsc::channel();
        let (notify, room) = mpsc::sync_channel(1);
        let control = Arc::new(Control::default());
        control.attach(mailbox.clone(), notify.clone());
        let queued_updates = Arc::new(AtomicUsize::new(0));
        let queued = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        Self {
            owner: Owner {
                live: LiveListener::new(listener, Some(Frames::ZERO)),
                mailbox: mailbox.clone(),
                control: Arc::clone(&control),
                updates: send_updates,
                queued_updates: Arc::clone(&queued_updates),
                queued_audio: Arc::clone(&queued),
                notify,
                dropped: Arc::clone(&dropped),
                diagnostics: None,
                busy: false,
                open: BTreeMap::new(),
                input_ended: false,
            },
            handle: Dictation {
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
            updates: Updates {
                updates,
                queued: queued_updates,
            },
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
    assert_eq!(driver.feed(&[0.0]), 0);
    assert!(driver.control.stopped());
    assert_eq!(driver.push(&[0.0]), Err(PushError::Stopped));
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
    let (mut driver, updates) = Dictation::start_with(
        LiveListener::new(speech(), Some(Frames::ZERO)),
        Settings::default(),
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
                    driver.feed(&[0.0; 20 * FRAME_SAMPLES]);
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
                driver.feed(&[0.0; 20 * FRAME_SAMPLES]);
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
fn file_feed_counts_the_short_last_chunk() {
    let (mut driver, updates) = driver(speech(), |job| job.failed());
    let samples = vec![0.0; AUDIO_BUDGET + 1];
    assert_eq!(driver.feed(&samples), samples.len());
    driver.end_of_input();
    assert_eq!(driver.feed(&samples), 0);
    drain(&updates);
    driver.join();
}

#[test]
fn detector_failures_share_the_diagnostic_limit() {
    let (sender, events) = mpsc::sync_channel(1);
    let channel = Some(sender);
    let dropped = AtomicUsize::new(0);
    let event = Diagnostic::VadFailed {
        at: crate::audio::StreamPosition::START + FRAME_SAMPLES,
        error: crate::vad::FrameError::Audio,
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
    // The second start was refused, so it is owed no ending. The first had ended, but texts
    // are only handed over after the chunk.
    let all = drain(&updates);
    assert!(
        matches!(all.as_slice(), [Update::Started { id }, Update::Ended { .. }, Update::Abandoned { id: gone, reason: Dropped::Shutdown }] if id == gone),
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
        let accepted = driver.feed(&samples);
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
                while driver.feed(&[0.0; SAMPLE_RATE]) > 0 {}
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
                driver.feed(&[0.0; 20 * FRAME_SAMPLES]);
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
        by_hand.owner.end_unless_stopped(id, Ending::Done(text));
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

#[test]
fn a_text_that_nobody_reads_is_not_sent_after_a_stop_and_loses_to_a_cancel() {
    for (cancel, stop, expected) in [
        (false, false, Some(Dropped::ConsumerLag)),
        (true, false, Some(Dropped::Cancelled)),
        (false, true, None),
        (true, true, None),
    ] {
        let mut by_hand = ByHand::new(speech());
        by_hand.owner.audio(&[0.0; 20 * FRAME_SAMPLES]);
        let id = by_hand.owner.live.active().expect("recording");
        let job = by_hand.owner.live.job().expect("preview");
        by_hand.owner.live.complete(job.answer("Hei".into()));
        by_hand
            .owner
            .queued_updates
            .store(UPDATE_BUDGET, Ordering::SeqCst);
        if cancel {
            by_hand.handle.cancel(id);
        }
        if stop {
            by_hand.handle.control.stop();
        }
        by_hand.owner.publish();
        // Or the next text would be of a dictation that has ended.
        assert!(by_hand.owner.live.active().is_none());
        let all = by_hand.sent();
        let ending = match all.as_slice() {
            [Update::Started { .. }] => None,
            [Update::Started { .. }, Update::Abandoned { reason, .. }] => Some(*reason),
            _ => panic!("{all:?}"),
        };
        assert_eq!(ending, expected);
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
    owner.audio(&[0.0; 20 * FRAME_SAMPLES]);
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
    worker(|job| job.failed(), &work, &handle.mailbox, &handle.control);
    handle.end_of_input();
    // The feeder gets its wake even if the owner never takes a message.
    let room = handle.room.get_mut().expect("room");
    assert_eq!(room.try_recv(), Err(TryRecvError::Empty));
    handle.control.stop();
    handle.control.stop();
    assert_eq!(room.try_recv(), Ok(()));
    assert!(matches!(
        handle.mailbox.try_send(Message::Shutdown),
        Err(TrySendError::Full(_))
    ));
    assert_eq!(messages.try_iter().count(), MAILBOX);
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
