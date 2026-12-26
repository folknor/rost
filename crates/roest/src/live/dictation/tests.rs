use super::*;
use crate::listen::Heard;
use crate::vad::{EndpointOptions, FRAME_SAMPLES, Score};

fn driver(
    listener: Listener,
    decode: impl FnMut(Job) -> Reply + Send + 'static,
) -> (Dictation, Updates) {
    Dictation::start_with(
        LiveListener::new(listener, None),
        Settings::default(),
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
    assert!(driver.shutdown.load(Ordering::SeqCst));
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
        let shutdown = Arc::clone(&driver.shutdown);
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
        assert_eq!(shutdown.load(Ordering::SeqCst), stop);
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

#[test]
fn a_cancel_before_done_is_sent_always_wins() {
    use crate::listen::Observation;

    // Nothing here is speech, so the text is all there once the word is heard.
    let mut frame = 0;
    let (ended, end) = mpsc::sync_channel(1);
    let (release, blocked) = mpsc::sync_channel(1);
    let listener = Listener::scripted(
        move || {
            frame += 1;
            let heard = Heard {
                wake: frame == 1,
                submit: frame == 2,
                ..Heard::default()
            };
            (heard, Score::heard(0.1))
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
    let (mut driver, updates) = driver(listener, |job| job.failed());
    driver.push(&[0.0; 2 * FRAME_SAMPLES]).expect("audio");
    let id = end.recv_timeout(Duration::from_secs(5)).expect("id");
    driver.cancel(id);
    release.send(()).expect("owner");
    driver.end_of_input();
    let all = drain(&updates);
    assert!(
        matches!(all.as_slice(), [Update::Started { .. }, Update::Ended { .. }, Update::Abandoned { id: gone, reason: Dropped::Cancelled }] if *gone == id),
        "{all:?}"
    );
    driver.join();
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
fn observer_can_drop_the_driver() {
    let (send, handle) = mpsc::sync_channel::<Dictation>(1);
    let mut first = true;
    let listener = speech().with_observer(move |_, _| {
        if std::mem::take(&mut first) {
            drop(handle.recv_timeout(Duration::from_secs(5)).expect("handle"));
        }
    });
    let (mut driver, updates) = driver(listener, |job| job.failed());
    let shutdown = Arc::clone(&driver.shutdown);
    driver.push(&[0.0; FRAME_SAMPLES]).expect("wake");
    send.send(driver).expect("observer");
    drain(&updates);
    assert!(shutdown.load(Ordering::SeqCst));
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
        let shutdown = Arc::clone(&driver.shutdown);
        driver.push(&[0.0; 20 * FRAME_SAMPLES]).expect("speech");
        driver.lost();
        send.send(driver).expect("worker");
        drain(&updates);
        assert!(shutdown.load(Ordering::SeqCst));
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
