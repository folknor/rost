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
        decode,
    )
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

fn assert_stopped(mut driver: Dictation, message: &str, stop: impl FnOnce(Dictation)) {
    assert!(driver.stopped());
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
