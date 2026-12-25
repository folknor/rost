use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::ensure;
use tracing::{debug, info, warn};

use super::clip::SoundClip;
use crate::config::DeviceChoice;
use crate::devices;
use crate::pulse::{Connection, Direction, Target};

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
    stop: Arc<Mutex<PlaybackStop>>,
}

#[derive(Default)]
struct PlaybackStop {
    stopping: bool,
    socket: Option<UnixStream>,
}

impl PlaybackStop {
    fn finish(stop: &Mutex<Self>, report: impl FnOnce()) {
        let stopping = {
            let mut state = stop
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.socket = None;
            state.stopping
        };
        if !stopping {
            report();
        }
    }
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
                let result = Connection::open_with(|socket| {
                    let mut stop = stop
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    ensure!(!stop.stopping, "Playback stopped");
                    stop.socket = Some(socket.try_clone()?);
                    Ok(())
                })
                .and_then(|mut connection| {
                    let sink = devices::choose(&mut connection, Direction::Playback, &output, previous.name())?;
                    connection.play(selected.insert(sink), &audio, rate, &mut routed_sink)
                });
                PlaybackStop::finish(&stop, || {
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
        {
            let mut stop = self
                .stop
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            stop.stopping = true;
            if let Some(socket) = stop.socket.take() {
                socket.shutdown(Shutdown::Both).ok();
            }
        }
        if self
            .thread
            .take()
            .is_some_and(|thread| thread.join().is_err())
        {
            warn!("Wake sound thread panicked");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    #[test]
    fn blocked_log_writer_leaves_stop_available() {
        let stop = Mutex::new(PlaybackStop::default());
        let (entered, writing) = std::sync::mpsc::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        let blocked = Mutex::new(blocked);
        std::thread::scope(|scope| {
            let state = &stop;
            scope.spawn(move || {
                let subscriber = tracing_subscriber::fmt()
                    .with_writer(move || {
                        entered.send(()).expect("test is waiting");
                        let blocked = blocked.lock().expect("one writer");
                        blocked.recv().expect("release");
                        std::io::sink()
                    })
                    .finish();
                tracing::subscriber::with_default(subscriber, || {
                    PlaybackStop::finish(state, || warn!("Playback failed"));
                });
            });
            writing.recv().expect("log writer");
            let available = stop.try_lock().is_ok();
            release.send(()).expect("writer is waiting");
            assert!(available);
        });
    }

    /// Against a real sound server, like the one in `audio::tests`.
    #[test]
    #[ignore = "needs a sound server"]
    fn a_real_server_plays() -> Result<()> {
        let output = crate::env::var("ROST_TEST_OUTPUT")
            .and_then(|value| value.into_string().ok())
            .map(DeviceChoice::from)
            .unwrap_or_default();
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
            println!("{sound:.2}s of sound took {:?}", started.elapsed());
            assert!(started.elapsed().as_secs_f32() >= sound * 0.9);
        }
        Ok(())
    }
}
