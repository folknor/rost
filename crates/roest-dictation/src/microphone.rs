use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::Result;
use roest::live::{Dictation, PushError};
use tracing::{debug, info, warn};

use crate::{audio, devices};

/// How long to wait between attempts to open a lost microphone.
const REOPEN_INTERVAL: Duration = Duration::from_secs(2);

pub(crate) fn listen(
    audio_stream: &mut audio::AudioStream,
    dictation: &mut Dictation,
    shutdown: &AtomicBool,
    mut refresh: impl FnMut(),
) {
    receive_until_shutdown(
        audio_stream,
        shutdown,
        audio::AudioStream::recv,
        |audio_stream, received| {
            match received {
                Ok(chunk) => match dictation.push(&chunk) {
                    Ok(()) => {}
                    Err(PushError::Overflow) => warn!(
                        "Audio comes faster than it is handled. The dictation going on is cut short"
                    ),
                    Err(PushError::Stopped) => shutdown.store(true, Ordering::SeqCst),
                },
                Err(e) => {
                    warn!(microphone = %audio_stream.device_name(), error = %format_args!("{e:#}"), "Audio interrupted. Opening the microphone again");
                    dictation.lost();
                    reopen_until_shutdown(
                        shutdown,
                        || audio_stream.reopen(),
                        || {
                            refresh();
                            std::thread::park_timeout(REOPEN_INTERVAL);
                        },
                    );
                }
            }
            refresh();
        },
    );
    info!("Stopping microphone capture");
}

/// A handler may reopen the stream. Check shutdown again before waiting for
/// its first packet, as well as after a receive returns.
fn receive_until_shutdown<S, T>(
    source: &mut S,
    shutdown: &AtomicBool,
    mut receive: impl FnMut(&mut S) -> T,
    mut handle: impl FnMut(&mut S, T),
) {
    while !shutdown.load(Ordering::SeqCst) {
        let received = receive(source);
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        handle(source, received);
    }
}

/// Keep trying to open the microphone until it works or røst is stopped.
fn reopen_until_shutdown(
    shutdown: &AtomicBool,
    mut reopen: impl FnMut() -> Result<(), devices::OpenError>,
    mut wait: impl FnMut(),
) {
    let mut last_error = None;
    while !shutdown.load(Ordering::SeqCst) {
        match reopen() {
            Ok(()) => {
                info!("The microphone is open again");
                return;
            }
            Err(e) => {
                if last_error
                    .as_ref()
                    .is_some_and(|previous| e.same_cause(previous))
                {
                    debug!("Cannot open the microphone yet: {e:#}");
                } else {
                    warn!("Cannot open the microphone yet: {e:#}");
                }
                last_error = Some(e);
            }
        }
        wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_reopen_waits_once_and_can_be_interrupted() {
        let shutdown = AtomicBool::new(false);
        let mut attempts = 0;
        reopen_until_shutdown(
            &shutdown,
            || {
                attempts += 1;
                Err(devices::OpenError::NotFound {
                    wanted: "mic".into(),
                    available: String::new(),
                })
            },
            || shutdown.store(true, Ordering::SeqCst),
        );
        assert_eq!(attempts, 1);
    }

    #[test]
    fn shutdown_during_successful_reopen_skips_next_receive() {
        let shutdown = AtomicBool::new(false);
        let mut reopened = false;
        receive_until_shutdown(
            &mut reopened,
            &shutdown,
            |reopened| {
                assert!(!*reopened, "the reopened stream has no packet");
                Err::<(), _>("microphone disconnected")
            },
            |reopened, received| {
                assert!(received.is_err());
                shutdown.store(true, Ordering::SeqCst);
                *reopened = true;
            },
        );
        assert!(reopened);
    }
}
