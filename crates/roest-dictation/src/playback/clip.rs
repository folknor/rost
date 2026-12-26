use std::fmt;
use std::io::Cursor;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use roest::diagnostic;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;
use tracing::{debug, info};

const MAX_CLIP_SECONDS: usize = 10;
// Enough for eight 32-bit channels at the sample limit, plus metadata.
const MAX_CLIP_BYTES: usize = 64 * 1024 * 1024;
// Bound memory even if the source advertises a very high sample rate.
const MAX_CLIP_SAMPLES: usize = MAX_CLIP_SECONDS * 192_000;

#[derive(Debug)]
struct ClipTooLarge;

impl fmt::Display for ClipTooLarge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Wake sound exceeds {MAX_CLIP_SECONDS} seconds or {MAX_CLIP_SAMPLES} samples"
        )
    }
}

impl std::error::Error for ClipTooLarge {}

/// A sound file decoded to mono samples.
pub struct SoundClip {
    pub(super) samples: Vec<f32>,
    pub(super) sample_rate: u32,
}

impl SoundClip {
    /// Load a WAV, MP3, OGG, FLAC, MP4 or AAC file into memory.
    pub fn load(path: &Path) -> Result<Self> {
        let (samples, sample_rate) = decode(path)
            .with_context(|| format!("Failed to decode sound: {}", diagnostic::path(path)))?;
        info!(
            path = %diagnostic::path(path),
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

/// The samples, averaged over the channels, and their rate.
fn decode(path: &Path) -> Result<(Vec<f32>, u32)> {
    let file = Cursor::new(roest::input::read(path, MAX_CLIP_BYTES).context("Failed to read it")?);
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
                debug!("Skipped a damaged part of {}: {e}", diagnostic::path(path));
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
            ClipTooLarge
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A WAV file with 16 bits per sample.
    fn wav(channels: u16, rate: u32, samples: &[i16]) -> Vec<u8> {
        let count = u32::try_from(samples.len()).expect("fixture fits RIFF");
        let header = roest::wav::pcm16_header(count, rate, channels).expect("valid fixture");
        let mut file = header.to_vec();
        file.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
        file
    }

    #[test]
    fn stereo_files_become_mono_at_their_own_rate() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let path = folder.path().join("wake.wav");
        std::fs::write(&path, wav(2, 44_100, &[16384, 0, -16384, -16384]))?;
        let clip = SoundClip::load(&path)?;
        assert_eq!(clip.sample_rate, 44_100);
        assert_eq!(clip.samples, [0.25, -0.5]);
        Ok(())
    }

    #[test]
    fn every_promised_format_can_be_decoded() -> Result<()> {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/playback/clip");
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

    #[test]
    fn oversized_wake_sound_is_refused() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let path = folder.path().join("wake.wav");
        let mut samples = vec![0; 8_000 * MAX_CLIP_SECONDS];
        std::fs::write(&path, wav(1, 8_000, &samples))?;
        let (decoded, _) = decode(&path)?;
        assert_eq!(decoded.len(), samples.len());

        samples.push(0);
        std::fs::write(&path, wav(1, 8_000, &samples))?;
        let error = decode(&path).expect_err("oversized wake sound");
        assert!(error.is::<ClipTooLarge>(), "{error:#}");
        Ok(())
    }

    #[test]
    fn wake_sound_must_be_a_bounded_regular_file() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let path = folder.path().join("large.wav");
        std::fs::File::create(&path)?.set_len(MAX_CLIP_BYTES as u64 + 1)?;
        for (input, kind) in [
            (folder.path(), std::io::ErrorKind::InvalidInput),
            (path.as_path(), std::io::ErrorKind::InvalidData),
        ] {
            let error = decode(input).expect_err("rejected before probing");
            let cause = error
                .downcast_ref::<std::io::Error>()
                .context("I/O error")?;
            assert_eq!(cause.kind(), kind);
        }
        Ok(())
    }

    #[test]
    fn other_files_are_refused() -> Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let path = folder.path().join("wake.wav");
        std::fs::write(&path, b"not a sound at all")?;
        assert!(SoundClip::load(&path).is_err());
        assert!(SoundClip::load(&folder.path().join("missing.wav")).is_err());
        Ok(())
    }
}
