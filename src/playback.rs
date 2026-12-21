use std::fs::File;
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;
use tracing::{debug, info, warn};

use crate::audio::choose_device;
use crate::config::DeviceChoice;
use crate::pulse::{Connection, Direction, SERVER_LIMIT};

const MAX_CLIP_SECONDS: usize = 10;
const MAX_CLIP_SAMPLES: usize = 1_920_000;

/// A sound file decoded to mono samples.
pub struct SoundClip {
    samples: Arc<[f32]>,
    sample_rate: u32,
}

impl SoundClip {
    /// Load a WAV, MP3, OGG, FLAC, MP4 or AAC file into memory.
    pub fn load(path: &str) -> Result<Self> {
        let (samples, sample_rate) =
            decode(Path::new(path)).with_context(|| format!("Failed to decode sound: {path}"))?;
        info!(
            path,
            sample_rate,
            samples = samples.len(),
            "Loaded sound clip"
        );
        Ok(Self {
            samples: samples.into(),
            sample_rate,
        })
    }
}

/// The samples, averaged over the channels, and their rate.
fn decode(path: &Path) -> Result<(Vec<f32>, u32)> {
    let file = File::open(path).context("Failed to open it")?;
    let stream = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());
    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(extension);
    }
    let mut format = symphonia::default::get_probe().probe(
        &hint,
        stream,
        FormatOptions::default(),
        MetadataOptions::default(),
    )?;
    let track = format
        .default_track(TrackType::Audio)
        .context("There is no sound in it")?;
    let id = track.id;
    let codec = track
        .codec_params
        .as_ref()
        .and_then(|c| c.audio())
        .context("Unknown kind of sound")?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(codec, &AudioDecoderOptions::default())?;

    let mut samples = Vec::new();
    let mut rate = None;
    let mut interleaved: Vec<f32> = Vec::new();
    while let Some(packet) = format.next_packet()? {
        if packet.track_id != id {
            continue;
        }
        let audio = match decoder.decode(&packet) {
            Ok(audio) => audio,
            // Losing one packet is better than losing the sound.
            Err(Error::DecodeError(e)) => {
                debug!("Skipped a damaged part of {path:?}: {e}");
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        let channels = audio.num_planes();
        if audio.is_empty() || channels == 0 {
            continue;
        }
        let this = audio.spec().rate();
        ensure!(
            *rate.get_or_insert(this) == this,
            "Its sample rate changes on the way"
        );
        let max_samples = MAX_CLIP_SAMPLES.min((this as usize).saturating_mul(MAX_CLIP_SECONDS));
        ensure!(
            audio.frames() <= max_samples.saturating_sub(samples.len()),
            "Wake sound exceeds {MAX_CLIP_SECONDS} seconds or {MAX_CLIP_SAMPLES} samples"
        );
        audio.copy_to_vec_interleaved(&mut interleaved);
        samples.extend(
            interleaved
                .chunks_exact(channels)
                .map(|frame| frame.iter().sum::<f32>() / channels as f32),
        );
    }
    let rate = rate.filter(|&r| r > 0).context("There is no sound in it")?;
    Ok((samples, rate))
}

/// Plays a clip on the configured speaker.
///
/// Each time gets a connection of its own, so a sound server that was
/// restarted or that hangs costs one sound and nothing else.
pub struct AudioPlayer {
    audio: Arc<[u8]>,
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
            audio: clip
                .samples
                .iter()
                .flat_map(|s| (s * volume).to_le_bytes())
                .collect(),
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
                    connection.play(sink.as_deref(), &audio, rate)
                });
                let mut stop = stop
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                stop.socket = None;
                if let Err(e) = result
                    && !stop.stopping
                {
                    warn!("Could not play the sound: {e:#}");
                }
            });
        match spawned {
            Ok(thread) => self.thread = Some(thread),
            Err(e) => warn!("Could not start playing the sound: {e}"),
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
fn play(audio: &[u8], rate: u32, sink: Option<&str>, limit: Duration) -> Result<()> {
    let mut connection = Connection::open()?;
    connection.set_deadline(limit);
    connection.play(sink, audio, rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A WAV file with 16 bits per sample.
    fn wav(channels: u16, rate: u32, samples: &[i16]) -> Vec<u8> {
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let length = u32::try_from(data.len()).unwrap_or(0);
        let mut file = b"RIFF".to_vec();
        file.extend((36 + length).to_le_bytes());
        file.extend(b"WAVEfmt ");
        file.extend(16u32.to_le_bytes());
        file.extend(1u16.to_le_bytes());
        file.extend(channels.to_le_bytes());
        file.extend(rate.to_le_bytes());
        file.extend((rate * u32::from(channels) * 2).to_le_bytes());
        file.extend((channels * 2).to_le_bytes());
        file.extend(16u16.to_le_bytes());
        file.extend(b"data");
        file.extend(length.to_le_bytes());
        file.extend(data);
        file
    }

    #[test]
    fn stereo_files_become_mono_at_their_own_rate() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let path = folder.path().join("wake.wav");
        std::fs::write(&path, wav(2, 44_100, &[16384, 0, -16384, -16384]))?;
        let clip = SoundClip::load(&path.to_string_lossy())?;
        assert_eq!(clip.sample_rate, 44_100);
        assert_eq!(*clip.samples, [0.25, -0.5]);
        Ok(())
    }

    #[test]
    fn every_promised_format_can_be_decoded() -> Result<()> {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/playback");
        for name in ["wav", "mp3", "ogg", "flac", "m4a", "aac"] {
            let path = folder.join(format!("tone.{name}"));
            let (samples, rate) = decode(&path).with_context(|| name.to_string())?;
            assert_eq!(rate, 22_050, "{name}");
            // Half a second of 441 Hz at half volume. Some encoders pad it.
            assert!((11_000..14_500).contains(&samples.len()), "{name}");
            let middle = &samples[4000..8000];
            let crossings = middle
                .windows(2)
                .filter(|pair| pair[0] < 0.0 && pair[1] >= 0.0)
                .count();
            assert!((79..=81).contains(&crossings), "{name}: {crossings}");
            let peak = middle.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            assert!((0.45..0.55).contains(&peak), "{name}: {peak}");
        }
        Ok(())
    }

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
            let audio: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
            play(&audio, 22_050, sink.as_deref(), Duration::from_secs(10))?;
            let sound = samples.len() as f32 / 22_050.0;
            println!("{sound:.2}s of sound took {:?}", started.elapsed());
            assert!(started.elapsed().as_secs_f32() >= sound * 0.9);
        }
        Ok(())
    }

    #[test]
    fn oversized_wake_sound_is_refused() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let path = folder.path().join("wake.wav");
        let samples = vec![0; 8_000 * MAX_CLIP_SECONDS + 1];
        std::fs::write(&path, wav(1, 8_000, &samples))?;
        let error = decode(&path).expect_err("oversized wake sound");
        assert!(error.to_string().contains("Wake sound exceeds"));
        Ok(())
    }

    #[test]
    fn other_files_are_refused() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let path = folder.path().join("wake.wav");
        std::fs::write(&path, b"not a sound at all")?;
        assert!(SoundClip::load(&path.to_string_lossy()).is_err());
        assert!(SoundClip::load("no such file").is_err());
        Ok(())
    }
}
