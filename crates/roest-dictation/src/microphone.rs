use std::sync::atomic::{AtomicBool, Ordering};

use roest::live::{Dictation, PushError};
use tracing::{info, warn};

use crate::audio;

pub(crate) fn listen(
    audio_stream: &mut audio::AudioStream,
    dictation: &mut Dictation,
    shutdown: &AtomicBool,
) {
    let mut recovery = audio::Recovery::default();
    receive_until_shutdown(
        audio_stream,
        shutdown,
        |stream| stream.recv(shutdown),
        |audio_stream, received| match received {
            Ok(chunk) => {
                recovery.heard(chunk.len());
                match dictation.push(&chunk) {
                    Ok(()) => {}
                    Err(PushError::Overflow) => {
                        warn!(
                            "Audio comes faster than it is handled. The dictation going on is cut short"
                        );
                    }
                    Err(PushError::Stopped) => shutdown.store(true, Ordering::SeqCst),
                }
            }
            Err(e) => {
                warn!(microphone = %audio_stream.device_name(), error = %format_args!("{e:#}"), "Opening the microphone again");
                dictation.lost();
                recovery.reopen(audio_stream, shutdown, None);
            }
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

#[cfg(test)]
mod tests {
    use super::*;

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
