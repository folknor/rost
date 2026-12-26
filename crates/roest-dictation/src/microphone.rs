use roest::live::{Dictation, PushError};
use tracing::{info, warn};

use crate::Stop;
use crate::audio;
use crate::stt::JobLog;

pub(crate) struct Driver {
    pub(crate) dictation: Dictation,
    pub(crate) jobs: JobLog,
}

pub(crate) fn listen(audio_stream: &mut audio::AudioStream, driver: &mut Driver, stop: &Stop) {
    let Driver { dictation, jobs } = driver;
    let mut recovery = audio::Recovery::default();
    let mut overflow = Overflow::default();
    receive_until_shutdown(
        audio_stream,
        stop,
        |stream| stream.recv(stop),
        |audio_stream, received| {
            jobs.drain();
            match received {
                Ok(chunk) => {
                    recovery.heard(chunk.len());
                    if overflow.observe(dictation.push(&chunk)) == Err(PushError::Stopped) {
                        stop.request();
                    }
                }
                Err(e) => {
                    warn!(microphone = %audio_stream.device_name(), error = %format_args!("{e:#}"), "Opening the microphone again");
                    dictation.lost();
                    recovery.reopen(audio_stream, stop, None);
                }
            }
        },
    );
    jobs.finish();
    let dropped = dictation.diagnostics_dropped();
    if dropped > 0 {
        warn!(dropped, "Lost transcription diagnostics");
    }
    overflow.finish(false);
    info!("Stopping microphone capture");
}

/// The driver joins refusals until it accepts more audio, even across
/// reopen attempts. Warn immediately and count the whole gap once.
#[derive(Default)]
struct Overflow(usize);

impl Overflow {
    fn observe(&mut self, result: Result<(), PushError>) -> Result<(), PushError> {
        match result {
            Ok(()) => self.finish(true),
            Err(PushError::Overflow) => {
                self.0 += 1;
                if self.0 == 1 {
                    warn!(
                        "Audio comes faster than it is handled. The current dictation is cut short"
                    );
                }
            }
            // The capture has already ended at such a sample, so none gets here.
            Err(PushError::NotAudio(error)) => warn!(%error, "The driver refused audio"),
            Err(PushError::Stopped) => {}
        }
        result
    }

    fn finish(&mut self, recovered: bool) {
        let lost_chunks = std::mem::take(&mut self.0);
        if lost_chunks > 0 {
            warn!(lost_chunks, recovered, "Audio refused by the driver");
        }
    }
}

/// A handler may reopen the stream. Check shutdown again before waiting for
/// its first packet, as well as after a receive returns.
fn receive_until_shutdown<S, T>(
    source: &mut S,
    stop: &Stop,
    mut receive: impl FnMut(&mut S) -> T,
    mut handle: impl FnMut(&mut S, T),
) {
    while !stop.requested() {
        let received = receive(source);
        if stop.requested() {
            break;
        }
        handle(source, received);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_gap_warns_once_then_reports_the_count_even_at_shutdown() {
        let log = crate::sink::capture(tracing::Level::WARN, || {
            let mut overflow = Overflow::default();
            for result in [
                Err(PushError::Overflow),
                Err(PushError::Overflow),
                Ok(()),
                Ok(()),
                Err(PushError::Overflow),
                Err(PushError::Stopped),
            ] {
                assert_eq!(overflow.observe(result), result);
            }
            overflow.finish(false);
        });
        let lines: Vec<_> = log.lines().collect();
        assert_eq!(lines.len(), 4, "{log}");
        assert!(lines[1].contains("lost_chunks=2") && lines[1].contains("recovered=true"));
        assert!(lines[3].contains("lost_chunks=1") && lines[3].contains("recovered=false"));
    }

    #[test]
    fn shutdown_during_successful_reopen_skips_next_receive() {
        let stop = Stop::without_driver();
        let mut reopened = false;
        receive_until_shutdown(
            &mut reopened,
            &stop,
            |reopened| {
                assert!(!*reopened, "the reopened stream has no packet");
                Err::<(), _>("microphone disconnected")
            },
            |reopened, received| {
                assert!(received.is_err());
                stop.request();
                *reopened = true;
            },
        );
        assert!(reopened);
    }
}
