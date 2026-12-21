mod writer;
pub use writer::Writer;

use std::path::Path;

use crate::error::{Context, bail, ensure};
pub use crate::error::{Error, Result};

/// The rate as a header has it.
#[allow(clippy::cast_possible_truncation)]
const HEADER_RATE: u32 = crate::audio::SAMPLE_RATE as u32;

pub const MAX_MONO_SAMPLES: u32 = (u32::MAX - 36) / 2;

// Recording dumps and probes use symmetric full scale. Keep this conversion
// paired with the dump writer to preserve existing recordings.
pub const PCM_FULL_SCALE: f32 = i16::MAX as f32;

/// Reads a 16 kHz mono PCM-16 WAV file, using the same full scale as the dump writer.
pub fn read(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    parse(&bytes).with_context(|| format!("cannot use {}", path.display()))
}

pub fn parse(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "not a WAV file"
    );
    let (size, payload) = bytes[4..]
        .split_first_chunk::<4>()
        .context("missing RIFF size")?;
    let size = usize::try_from(u32::from_le_bytes(*size))?;
    let mut rest = payload
        .get(4..size)
        .context("invalid or truncated RIFF container")?;
    let mut format_is_right = None;
    while let Some((header, body)) = rest.split_first_chunk::<8>() {
        let [a, b, c, d, size @ ..] = *header;
        let size = usize::try_from(u32::from_le_bytes(size))?;
        let Some(chunk) = body.get(..size) else {
            bail!("a chunk is cut off");
        };
        match &[a, b, c, d] {
            b"fmt " => {
                let rate = HEADER_RATE.to_le_bytes();
                format_is_right = Some(
                    chunk.len() >= 16
                        && chunk[..4] == [1, 0, 1, 0]
                        && chunk[4..8] == rate
                        && chunk[14..16] == [16, 0],
                );
            }
            b"data" => {
                let valid = format_is_right.context("data chunk precedes the fmt chunk")?;
                ensure!(valid, "not 16 kHz mono 16-bit PCM");
                let (samples, remainder) = chunk.as_chunks::<2>();
                ensure!(remainder.is_empty(), "incomplete PCM-16 sample");
                ensure!(!samples.is_empty(), "no audio");
                return Ok(samples
                    .iter()
                    .map(|s| f32::from(i16::from_le_bytes(*s)) / PCM_FULL_SCALE)
                    .collect());
            }
            _ => {}
        }
        // Chunks start at even offsets.
        rest = body.get(size + size % 2..).unwrap_or_default();
    }
    bail!("missing data chunk")
}

/// Builds the header for a recording in the format accepted by the reader.
pub fn wav_header(num_samples: u32) -> [u8; 44] {
    pcm16_header(num_samples, HEADER_RATE, 1)
}

/// Builds a PCM-16 header. The sample count includes all channels.
pub fn pcm16_header(num_samples: u32, sample_rate: u32, channels: u16) -> [u8; 44] {
    let bits: u16 = 16;
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let block_align = channels * 2;
    let data_size = num_samples.min(MAX_MONO_SAMPLES) * 2;
    let riff_size = 36 + data_size;

    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&riff_size.to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    h[22..24].copy_from_slice(&channels.to_le_bytes());
    h[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    h[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    h[32..34].copy_from_slice(&block_align.to_le_bytes());
    h[34..36].copy_from_slice(&bits.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_size.to_le_bytes());
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(channels: u8) -> Vec<u8> {
        let mut bytes = b"RIFF\0\0\0\0WAVEjunk\x01\0\0\0x\0fmt \x10\0\0\0".to_vec();
        bytes.extend([1, 0, channels, 0, 0x80, 0x3e, 0, 0, 0, 0, 0, 0, 2, 0, 16, 0]);
        bytes.extend(b"data\x04\0\0\0\xff\x7f\x01\x80");
        set_riff_size(&mut bytes);
        bytes
    }

    fn set_riff_size(bytes: &mut [u8]) {
        let size = u32::try_from(bytes.len() - 8).expect("fixture fits RIFF");
        bytes[4..8].copy_from_slice(&size.to_le_bytes());
    }

    #[test]
    fn riff_bounds_the_chunks() {
        let mut bytes = file(1);
        bytes.extend(b"outside RIFF");
        assert!(parse(&bytes).is_ok());
        bytes[4..8].copy_from_slice(&42u32.to_le_bytes());
        assert!(parse(&bytes).is_err());
        bytes[4..8].copy_from_slice(&100u32.to_le_bytes());
        assert!(parse(&bytes).is_err());
    }

    #[test]
    fn samples_come_from_the_data_chunk() {
        let samples = parse(&file(1)).expect("a good file");
        assert_eq!(
            samples.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            [1.0f32, -1.0].map(f32::to_bits)
        );
    }

    #[test]
    fn other_formats_and_cut_off_files_are_refused() {
        assert!(parse(&file(2)).is_err());
        let good = file(1);
        assert!(parse(&good[..good.len() - 1]).is_err());
        assert!(parse(&good[..40]).is_err());
        assert!(parse(b"hello").is_err());
        assert!(parse(b"RIFF\0\0\0\0WAVEdata\x02\0\0\0\0\0").is_err());
        let mut empty = good[..good.len() - 4].to_vec();
        empty[good.len() - 8] = 0;
        set_riff_size(&mut empty);
        assert!(parse(&empty).is_err());
    }
}
