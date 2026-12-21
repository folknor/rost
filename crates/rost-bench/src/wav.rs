use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rost_whisper::SAMPLE_RATE;

/// Reads a 16 kHz mono PCM-16 WAV file, scaled as røst scales it.
pub fn read(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    parse(&bytes).with_context(|| format!("cannot use {}", path.display()))
}

pub fn parse(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "not a WAV file"
    );
    let mut rest = &bytes[12..];
    let mut format_is_right = false;
    while let Some((header, body)) = rest.split_first_chunk::<8>() {
        let [a, b, c, d, size @ ..] = *header;
        let size = usize::try_from(u32::from_le_bytes(size))?;
        let Some(chunk) = body.get(..size) else {
            bail!("a chunk is cut off");
        };
        match &[a, b, c, d] {
            b"fmt " => {
                let rate = u32::try_from(SAMPLE_RATE)?.to_le_bytes();
                format_is_right = chunk.len() >= 16
                    && chunk[..4] == [1, 0, 1, 0]
                    && chunk[4..8] == rate
                    && chunk[14..16] == [16, 0];
            }
            b"data" => {
                ensure!(format_is_right, "not 16 kHz mono 16-bit PCM");
                let (samples, _) = chunk.as_chunks::<2>();
                ensure!(!samples.is_empty(), "no audio");
                return Ok(samples
                    .iter()
                    .map(|s| f32::from(i16::from_le_bytes(*s)) / f32::from(i16::MAX))
                    .collect());
            }
            _ => {}
        }
        // Chunks start at even offsets.
        rest = body.get(size + size % 2..).unwrap_or_default();
    }
    bail!("no audio")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(channels: u8) -> Vec<u8> {
        let mut bytes = b"RIFF\0\0\0\0WAVEjunk\x01\0\0\0x\0fmt \x10\0\0\0".to_vec();
        bytes.extend([1, 0, channels, 0, 0x80, 0x3e, 0, 0, 0, 0, 0, 0, 2, 0, 16, 0]);
        bytes.extend(b"data\x04\0\0\0\xff\x7f\x01\x80");
        bytes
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
    }
}
