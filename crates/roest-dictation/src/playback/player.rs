use std::sync::Arc;
use std::thread::JoinHandle;

use tracing::{debug, info, warn};

use super::clip::SoundClip;
use crate::config::DeviceChoice;
use crate::devices;
use crate::pulse::{Connection, Direction, Interrupt, Target};

/// Plays a clip on the configured speaker.
///
/// Each time gets a connection of its own, so a sound server that was
/// restarted or that hangs costs one sound and nothing else.
pub struct AudioPlayer {
    audio: Arc<[f32]>,
    rate: u32,
    output: DeviceChoice,
    /// The last sound, which may be playing still.
    thread: Option<JoinHandle<Target>>,
    stop: Arc<Interrupt>,
}

impl AudioPlayer {
    pub fn new(clip: &SoundClip, output: DeviceChoice, volume: f32) -> Self {
        info!(?output, volume, "Audio playback ready");
        Self {
            audio: clip.samples.iter().map(|s| s * volume).collect(),
            rate: clip.sample_rate,
            output,
            thread: None,
            stop: Arc::default(),
        }
    }

    /// A wake sound belongs to this wake only. Retrying it on a timer would
    /// play a stale cue during dictation. The next wake tries independently.
    ///
    /// Play the clip without waiting for it. Does nothing if the last one is
    /// not over yet.
    pub fn play(&mut self) {
        if self.thread.as_ref().is_some_and(|t| !t.is_finished()) {
            debug!("The last sound is still playing");
            return;
        }
        let audio = Arc::clone(&self.audio);
        let rate = self.rate;
        let previous = self.thread.take().map_or(Target::Default, |thread| {
            thread.join().unwrap_or_else(|_| {
                warn!("Wake sound thread panicked");
                Target::Default
            })
        });
        let output = self.output.clone();
        let stop = Arc::clone(&self.stop);
        let spawned = std::thread::Builder::new()
            .name("wake-sound".into())
            .spawn(move || {
                let mut selected = None;
                let mut routed_sink = None;
                let result = Connection::open_with(|socket| stop.register(socket))
                    .map_err(anyhow::Error::from)
                    .and_then(|mut connection| {
                        let sink = devices::choose(
                            &mut connection,
                            Direction::Playback,
                            &output,
                            previous.name(),
                        )?;
                        connection.play(selected.insert(sink), &audio, rate, &mut routed_sink)
                    });
                stop.finish(|| {
                    let Err(e) = result else { return };
                    if let Some(sink) = routed_sink.map(Target::Named).as_ref().or(selected.as_ref()) {
                        warn!(%sink, error = %format_args!("{e:#}"), "Could not play the sound");
                    } else {
                        warn!(?output, error = %format_args!("{e:#}"), "Could not select a speaker");
                    }
                });
                selected.unwrap_or(previous)
            });
        match spawned {
            Ok(thread) => self.thread = Some(thread),
            Err(e) => {
                warn!(output = ?self.output, error = %e, "Could not start playing the sound");
            }
        }
    }
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        self.stop.stop();
        // Detach on drop. Even connection setup can block in a log writer.
        // The worker owns its data and stopping prevents socket registration.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    #[test]
    fn drop_does_not_wait_for_a_blocked_report() {
        let mut player = AudioPlayer {
            audio: Arc::from([]),
            rate: 16000,
            output: DeviceChoice::default(),
            thread: None,
            stop: Arc::default(),
        };
        let stop = Arc::clone(&player.stop);
        let (entered, writing) = std::sync::mpsc::sync_channel(1);
        let (release, blocked) = std::sync::mpsc::sync_channel(1);
        player.thread = Some(std::thread::spawn(move || {
            stop.finish(|| {
                entered.send(()).expect("test waiting");
                blocked
                    .recv_timeout(crate::TEST_TIMEOUT * 2)
                    .expect("release writer");
            });
            Target::Default
        }));
        writing
            .recv_timeout(crate::TEST_TIMEOUT)
            .expect("report started");
        let (done, dropped) = std::sync::mpsc::sync_channel(1);
        let worker = std::thread::spawn(move || {
            drop(player);
            done.send(()).expect("test waiting");
        });
        let result = dropped.recv_timeout(crate::TEST_TIMEOUT);
        release.send(()).expect("writer waiting");
        result.expect("drop waited for reporting");
        crate::wait_until(|| worker.is_finished());
        worker.join().expect("drop thread");
    }

    /// Against a real sound server, like the one in `audio::tests`.
    #[test]
    #[ignore = "needs a sound server and a speaker named in ROST_TEST_OUTPUT"]
    fn a_real_server_plays() -> Result<()> {
        let output = devices::test_device("ROST_TEST_OUTPUT")?;
        let tone: Vec<f32> = (0..66_150)
            .map(|i| 0.5 * (i as f32 * std::f32::consts::TAU / 50.0).sin())
            .collect();
        // Shorter than the server wants before it starts, and longer than it
        // takes at once.
        for samples in [&tone[..500], &tone] {
            let started = std::time::Instant::now();
            let mut connection = Connection::open()?;
            let sink = devices::choose(&mut connection, Direction::Playback, &output, None)?;
            connection.play(&sink, samples, 22_050, &mut None)?;
            let sound = samples.len() as f32 / 22_050.0;
            let took = started.elapsed();
            println!("{sound:.2}s of sound took {took:?}");
            // A sound that was cut off ends early, and a busy machine only makes this longer.
            // The short one is over within one buffer of the server, so its time says nothing.
            if sound > 1.0 {
                assert!(took.as_secs_f32() >= sound * 0.9, "the sound was cut off");
            }
        }
        Ok(())
    }
}
