use anyhow::{Context, Result};
use core::num::NonZero;
use cpal::traits::{DeviceTrait, HostTrait};
use rodio::buffer::SamplesBuffer;
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player, Source};
use tracing::{debug, info};

/// Pre-loaded sound clip (WAV decoded to f32 samples).
pub struct SoundClip {
    samples: Vec<f32>,
    sample_rate: u32,
}

impl SoundClip {
    /// Load a WAV/OGG/MP3/FLAC file into memory as f32 samples.
    pub fn load(path: &str) -> Result<Self> {
        use rodio::Decoder;
        use rodio::Source;

        let file =
            std::fs::File::open(path).with_context(|| format!("Failed to open sound: {path}"))?;
        let reader = std::io::BufReader::new(file);
        let decoder = Decoder::new(reader)
            .map_err(|e| anyhow::anyhow!("Failed to decode sound {path}: {e}"))?;

        let sample_rate = decoder.sample_rate().get();
        let channels = decoder.channels();

        // Collect all samples as f32, convert to mono if needed
        let raw: Vec<f32> = decoder.collect();
        let samples = if channels.get() == 1 {
            raw
        } else {
            let ch = channels.get() as usize;
            raw.chunks_exact(ch)
                .map(|frame| frame.iter().sum::<f32>() / ch as f32)
                .collect()
        };

        info!(
            path,
            sample_rate,
            samples = samples.len(),
            "Loaded sound clip"
        );
        Ok(Self {
            samples,
            sample_rate,
        })
    }
}

/// Audio playback via rodio 0.22.
///
/// Holds the output device sink alive and provides methods to play raw PCM
/// samples (speech) and pre-loaded sound clips (effects).
pub struct AudioPlayer {
    sink: MixerDeviceSink,
    speech_volume: f32,
    sound_volume: f32,
}

impl AudioPlayer {
    /// Create a new player, optionally targeting a named output device.
    pub fn new(output_device: &str, speech_volume: f32, sound_volume: f32) -> Result<Self> {
        let sink = if output_device == "default" {
            DeviceSinkBuilder::open_default_sink()
                .context("Failed to open default audio output device")?
        } else {
            let host = cpal::default_host();
            let device = host
                .output_devices()
                .context("Failed to enumerate output devices")?
                .find(|d| {
                    d.description()
                        .map(|desc| desc.to_string().contains(output_device))
                        .unwrap_or(false)
                })
                .with_context(|| format!("Output device not found: {output_device}"))?;
            info!("Using output device: {:?}", device.description());
            DeviceSinkBuilder::from_device(device)
                .context("Failed to configure output device")?
                .open_stream()
                .context("Failed to open output device stream")?
        };

        info!(speech_volume, sound_volume, "Audio playback initialized");
        Ok(Self {
            sink,
            speech_volume,
            sound_volume,
        })
    }

    /// Play raw i16 PCM samples at the given sample rate (mono).
    /// Blocks until playback is complete or the interrupt counter changes.
    /// Returns `true` if playback finished normally, `false` if interrupted.
    pub fn play_blocking(&self, samples: &[i16], sample_rate: u32, expected: u64) -> bool {
        if samples.is_empty() {
            return true;
        }

        let duration = samples.len() as f32 / sample_rate as f32;
        debug!(duration_s = duration, sample_rate, "Playing audio");

        // Convert i16 to f32
        let f32_samples: Vec<f32> = samples
            .iter()
            .map(|&s| s as f32 / i16::MAX as f32)
            .collect();

        let source = mono_source(f32_samples, sample_rate).amplify(self.speech_volume);
        let player = Player::connect_new(self.sink.mixer());
        player.append(source);
        wait_or_interrupt(&player, expected)
    }

    /// Play a pre-loaded sound clip. Blocks until playback is complete
    /// or the interrupt counter changes. Returns `true` if it finished normally.
    pub fn play_sound_blocking(&self, clip: &SoundClip, expected: u64) -> bool {
        if clip.samples.is_empty() {
            return true;
        }

        let source = mono_source(clip.samples.clone(), clip.sample_rate)
            .amplify(self.sound_volume);
        let player = Player::connect_new(self.sink.mixer());
        player.append(source);
        wait_or_interrupt(&player, expected)
    }

    /// Play a pre-loaded sound clip without blocking.
    /// Useful for wake sounds that shouldn't delay the main loop.
    pub fn play_sound(&self, clip: &SoundClip) {
        if clip.samples.is_empty() {
            return;
        }

        let source = mono_source(clip.samples.clone(), clip.sample_rate)
            .amplify(self.sound_volume);
        let player = Player::connect_new(self.sink.mixer());
        player.append(source);
        player.detach(); // Don't block - fire and forget
    }
}

/// Create a mono SamplesBuffer from f32 samples at the given sample rate.
fn mono_source(samples: Vec<f32>, sample_rate: u32) -> SamplesBuffer {
    let channels = NonZero::new(1).expect("1 is nonzero");
    let rate = NonZero::new(sample_rate).expect("sample rate is nonzero");
    SamplesBuffer::new(channels, rate, samples)
}

/// Block until the player has drained, or until the interrupt counter
/// no longer matches `expected`. On interrupt, the player is stopped so
/// the queued audio is dropped instead of finishing.
///
/// Returns `true` on natural completion, `false` if interrupted.
fn wait_or_interrupt(player: &Player, expected: u64) -> bool {
    use std::time::Duration;
    loop {
        if player.empty() {
            return true;
        }
        if crate::is_interrupted(expected) {
            player.stop();
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}
