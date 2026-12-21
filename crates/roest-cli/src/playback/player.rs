use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Result, ensure};
use tracing::{debug, info, warn};

use super::clip::SoundClip;
use crate::audio::choose_device;
use crate::config::DeviceChoice;
use crate::pulse::{Connection, Direction, SERVER_LIMIT};

/// Plays a clip on the configured speaker.
///
/// Each time gets a connection of its own, so a sound server that was
/// restarted or that hangs costs one sound and nothing else.
pub struct AudioPlayer {
    audio: Arc<[f32]>,
    rate: u32,
    limit: Duration,
    sink: Option<String>,
    /// The last sound, which may be playing still.
    thread: Option<JoinHandle<()>>,
    stop: Arc<Mutex<PlaybackStop>>,
}

#[derive(Default)]
struct PlaybackStop {
    stopping: bool,
    socket: Option<UnixStream>,
}

impl AudioPlayer {
    /// Fails if the sound server cannot be reached or has no such speaker.
    pub fn new(clip: &SoundClip, output_device: &DeviceChoice, volume: f32) -> Result<Self> {
        let mut connection = Connection::open()?;
        let sink = choose_device(&mut connection, Direction::Playback, output_device, None)?;
        info!(
            device = ?sink,
            volume, "Audio playback ready"
        );
        Ok(Self {
            audio: clip.samples.iter().map(|s| s * volume).collect(),
            rate: clip.sample_rate,
            limit: Duration::from_secs_f64(clip.samples.len() as f64 / f64::from(clip.sample_rate))
                + SERVER_LIMIT,
            sink,
            thread: None,
            stop: Arc::default(),
        })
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
        let limit = self.limit;
        let sink = self.sink.clone();
        let stop = Arc::clone(&self.stop);
        let spawned = std::thread::Builder::new()
            .name("wake-sound".into())
            .spawn(move || {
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
                    connection.set_deadline(limit);
                    connection.play(sink.as_deref(), &audio, rate, &mut routed_sink)
                });
                let mut stop = stop
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                stop.socket = None;
                if let Err(e) = result
                    && !stop.stopping
                {
                    let sink = routed_sink.as_deref().or(sink.as_deref());
                    warn!(sink = sink.unwrap_or("server default"), error = %format_args!("{e:#}"), "Could not play the sound");
                }
            });
        match spawned {
            Ok(thread) => self.thread = Some(thread),
            Err(e) => {
                warn!(sink = self.sink.as_deref().unwrap_or("server default"), error = %e, "Could not start playing the sound");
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

    /// Against a real sound server, like the one in `audio::tests`.
    #[test]
    #[ignore = "needs a sound server"]
    fn a_real_server_plays() -> Result<()> {
        let output = crate::audio::env::var("ROST_TEST_OUTPUT")
            .and_then(|value| value.into_string().ok())
            .map(DeviceChoice::from)
            .unwrap_or_default();
        let mut connection = Connection::open()?;
        let sink = choose_device(&mut connection, Direction::Playback, &output, None)?;
        let tone: Vec<f32> = (0..66_150)
            .map(|i| 0.5 * (i as f32 * std::f32::consts::TAU / 50.0).sin())
            .collect();
        // Shorter than the server wants before it starts, and longer than it
        // takes at once.
        for samples in [&tone[..500], &tone] {
            let started = std::time::Instant::now();
            let mut connection = Connection::open()?;
            connection.set_deadline(Duration::from_secs(10));
            connection.play(sink.as_deref(), samples, 22_050, &mut None)?;
            let sound = samples.len() as f32 / 22_050.0;
            println!("{sound:.2}s of sound took {:?}", started.elapsed());
            assert!(started.elapsed().as_secs_f32() >= sound * 0.9);
        }
        Ok(())
    }
}
