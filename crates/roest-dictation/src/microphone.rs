use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use roest::listen::{Role, WordObservation};
use roest::live::{Dictation, PushError};
use tracing::{info, warn};

use crate::Stop;
use crate::audio;
use crate::stt::JobLog;

pub(crate) struct Driver {
    pub(crate) dictation: Dictation,
    pub(crate) jobs: JobLog,
    pub(crate) idle: Idle,
}

pub(crate) fn listen(audio_stream: &mut audio::AudioStream, driver: &mut Driver, stop: &Stop) {
    let Driver {
        dictation,
        jobs,
        idle,
    } = driver;
    let mut recovery = audio::Recovery::default();
    let mut overflow = Overflow::default();
    let mut batch = Batch::default();
    while !stop.requested() {
        let received = audio_stream.recv(stop);
        if stop.requested() {
            break;
        }
        jobs.drain();
        match received {
            Ok(chunk) => {
                recovery.heard(chunk.len());
                if !batch.hold(chunk, idle) {
                    batch.send(dictation, &mut overflow, stop);
                }
            }
            Err(e) => {
                warn!(microphone = %audio_stream.device_name(), error = %format_args!("{e:#}"), "Opening the microphone again");
                // Even a tail can contain a word. Send it before the gap.
                batch.send(dictation, &mut overflow, stop);
                dictation.lost();
                batch.gap();
                recovery.reopen(audio_stream, stop, None);
            }
        }
    }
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

/// The last wake score that could not start a recording. One hint
/// buys at most one hop. A missed or late hint just sends smaller chunks.
/// The driver's mailbox remains the only queue and handles all wakes.
#[derive(Clone, Default)]
pub(crate) struct Idle(Arc<AtomicU64>);

impl Idle {
    pub(crate) fn observe(&self, words: WordObservation<'_>) {
        for (at, role, score) in words.scores() {
            if role == Role::Wake && !score.rose {
                self.0.store(at.get(), Ordering::Relaxed);
            }
        }
    }
}

#[derive(Default)]
struct Batch {
    samples: Vec<f32>,
    accepted: u64,
    last_gap: u64,
}

impl Batch {
    fn hold(&mut self, frame: &[f32], idle: &Idle) -> bool {
        self.samples.extend_from_slice(frame);
        let scored = idle.0.load(Ordering::Relaxed);
        // Positions count only accepted samples. Ignore even a score
        // published after a gap if it belongs to the old recording.
        scored > self.last_gap
            && scored <= self.accepted
            && self.accepted + (self.samples.len() as u64) < scored + roest::wake::HOP as u64
    }

    fn send(&mut self, dictation: &mut Dictation, overflow: &mut Overflow, stop: &Stop) {
        if self.samples.is_empty() {
            return;
        }
        match overflow.observe(dictation.push(&self.samples)) {
            Ok(()) => self.accepted += self.samples.len() as u64,
            Err(PushError::Stopped) => stop.request(),
            Err(_) => self.gap(),
        }
        self.samples.clear();
    }

    fn gap(&mut self) {
        self.last_gap = self.accepted;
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
    fn a_rise_does_not_delay_the_first_frame_of_speech() {
        use roest::Probability;
        use roest::audio::StreamPosition;
        use roest::listen::{Classification, Score};

        let idle = Idle::default();
        let at = StreamPosition::START + 10 * crate::CHUNK_SAMPLES;
        let scores = [Classification {
            at,
            role: Role::Wake,
            result: Ok(Score {
                confidence: Probability::new(1.0).expect("valid"),
                rose: true,
            }),
        }];
        idle.observe(WordObservation::Chunk {
            samples: crate::CHUNK_SAMPLES,
            peak: 1.0,
            classifications: Ok(&scores),
        });
        let mut batch = Batch {
            accepted: at.get(),
            ..Batch::default()
        };
        assert!(!batch.hold(&[0.5; crate::CHUNK_SAMPLES], &idle));
    }

    #[test]
    fn only_idle_frames_before_the_next_hop_wait() {
        use crate::CHUNK_SAMPLES;
        let idle = Idle::default();
        let mut batch = Batch::default();
        let frame = [0.5; CHUNK_SAMPLES];
        let mut sends = 0;
        // Four seconds of steady idle input. Publish a score only
        // after the frame containing its end has reached the owner.
        let mut score = roest::wake::FrontEnd::FIRST_EMBEDDING_SAMPLES as u64;
        batch.accepted = score.next_multiple_of(CHUNK_SAMPLES as u64);
        idle.0.store(score, Ordering::Relaxed);
        for _ in 0..125 {
            if !batch.hold(&frame, &idle) {
                sends += 1;
                batch.accepted += batch.samples.len() as u64;
                batch.samples.clear();
                score += roest::wake::HOP as u64;
                assert!((score..score + CHUNK_SAMPLES as u64).contains(&batch.accepted));
                idle.0.store(score, Ordering::Relaxed);
            }
        }
        assert_eq!(sends, 50);
        assert!(batch.samples.is_empty());
        batch.gap();
        assert!(!batch.hold(&frame, &idle));
    }

    #[test]
    #[ignore = "requires the configured wake, VAD and Whisper models"]
    fn idle_mailbox_sends_at_microphone_speed() -> anyhow::Result<()> {
        use crate::{CHUNK_SAMPLES, commands, config, listener};
        use std::time::Duration;

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config.toml");
        let config = config::Config::load(Some(&path))?;
        let listener = listener::new(&config.listen()?, || {})?;
        let (mut driver, _updates) = commands::start(
            listener,
            config.stt()?,
            false,
            roest::live::Settings::default(),
        )?;
        let stop = Stop::without_driver();
        let mut overflow = Overflow::default();
        let mut batch = Batch::default();
        let clock = crate::clock::Clock::default();
        let start = clock.now();
        let mut sends = 0;
        // Three seconds for the first score, then four seconds at 31.25 frames/s.
        for i in 0..219 {
            let deadline = start + Duration::from_millis(i * 32);
            clock.park_until(deadline, || stop.requested());
            if !batch.hold(&[0.0; CHUNK_SAMPLES], &driver.idle) {
                batch.send(&mut driver.dictation, &mut overflow, &stop);
                if i >= 94 {
                    sends += 1;
                }
            }
        }
        batch.send(&mut driver.dictation, &mut overflow, &stop);
        assert_eq!(batch.accepted, 219 * CHUNK_SAMPLES as u64);
        assert_eq!(driver.dictation.join(), 0);
        println!("{sends} mailbox sends for 125 idle frames (4 s)");
        assert!((50..125).contains(&sends));
        Ok(())
    }
}
