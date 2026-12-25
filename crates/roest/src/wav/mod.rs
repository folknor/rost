//! 16 kHz mono PCM-16 WAV files, read whole and written as the audio comes.

mod error;
mod writer;
pub use error::{ReadError, WavError};
pub use writer::Writer;

use std::fmt;
use std::path::Path;

use crate::audio::from_pcm16;

/// The rate as a header has it.
#[allow(clippy::cast_possible_truncation)]
const HEADER_RATE: u32 = crate::audio::SAMPLE_RATE as u32;

pub const MAX_MONO_SAMPLES: u32 = (u32::MAX - 36) / 2;

/// What a fmt chunk says about the samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    /// The format tag. 1 is PCM.
    pub encoding: u16,
    pub channels: u16,
    pub sample_rate: u32,
    pub bits: u16,
}

impl Format {
    /// The only format that is read.
    pub const SUPPORTED: Self = Self {
        encoding: 1,
        channels: 1,
        sample_rate: HEADER_RATE,
        bits: 16,
    };

    fn from_chunk(chunk: &[u8]) -> Option<(Self, u32, u16)> {
        let &[
            e0,
            e1,
            c0,
            c1,
            r0,
            r1,
            r2,
            r3,
            v0,
            v1,
            v2,
            v3,
            a0,
            a1,
            b0,
            b1,
        ] = chunk.first_chunk()?;
        Some((
            Self {
                encoding: u16::from_le_bytes([e0, e1]),
                channels: u16::from_le_bytes([c0, c1]),
                sample_rate: u32::from_le_bytes([r0, r1, r2, r3]),
                bits: u16::from_le_bytes([b0, b1]),
            },
            u32::from_le_bytes([v0, v1, v2, v3]),
            u16::from_le_bytes([a0, a1]),
        ))
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.encoding == 1 {
            f.write_str("PCM")?;
        } else {
            write!(f, "encoding {:#06x}", self.encoding)?;
        }
        write!(
            f,
            " with {} bits, {} Hz and {} channel{}",
            self.bits,
            self.sample_rate,
            self.channels,
            if self.channels == 1 { "" } else { "s" }
        )
    }
}

/// Reads a WAV file in the [supported format](Format::SUPPORTED).
pub fn read(path: &Path) -> Result<Vec<f32>, ReadError> {
    let bytes = std::fs::read(path).map_err(|source| ReadError::Io {
        path: path.to_owned(),
        source,
    })?;
    parse(&bytes).map_err(|source| ReadError::Wav {
        path: path.to_owned(),
        source,
    })
}

/// Reads the contents of a WAV file in the [supported format](Format::SUPPORTED).
pub fn parse(bytes: &[u8]) -> Result<Vec<f32>, WavError> {
    let Some((&[b'R', b'I', b'F', b'F', size @ .., b'W', b'A', b'V', b'E'], payload)) =
        bytes.split_first_chunk::<12>()
    else {
        return Err(WavError::NotWav);
    };
    // The size counts the four bytes before the chunks too.
    let mut rest = u32::from_le_bytes(size)
        .checked_sub(4)
        .and_then(|size| payload.get(..size as usize))
        .ok_or(WavError::Truncated)?;
    let mut format = None;
    let mut data = None;
    while let Some((&[a, b, c, d, size @ ..], body)) = rest.split_first_chunk::<8>() {
        let size = u32::from_le_bytes(size) as usize;
        let chunk = body.get(..size).ok_or(WavError::Truncated)?;
        match &[a, b, c, d] {
            b"fmt " => format = Format::from_chunk(chunk),
            b"data" if data.is_none() => {
                let (format, rate, align) = format.ok_or(WavError::NoFormat)?;
                if format != Format::SUPPORTED {
                    return Err(WavError::UnsupportedFormat(format));
                }
                if rate != HEADER_RATE * 2 || align != 2 {
                    return Err(WavError::InvalidHeader);
                }
                data = Some(chunk);
            }
            _ => {}
        }
        // Chunks start at even offsets.
        rest = body.get(size + size % 2..).unwrap_or_default();
    }
    // Part of a chunk header can be left over.
    if !rest.is_empty() {
        return Err(WavError::Truncated);
    }
    samples(data.ok_or(WavError::NoData)?)
}

fn samples(data: &[u8]) -> Result<Vec<f32>, WavError> {
    let (samples, remainder) = data.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(WavError::PartialSample);
    }
    if samples.is_empty() {
        return Err(WavError::Empty);
    }
    Ok(samples
        .iter()
        .map(|&s| from_pcm16(i16::from_le_bytes(s)))
        .collect())
}

/// Builds the header for a recording in the format accepted by the reader.
/// A count above [`MAX_MONO_SAMPLES`] gives the header of a full file, which is
/// where [`Writer`] stops. [`pcm16_header`] refuses such a count instead.
pub fn wav_header(num_samples: u32) -> [u8; 44] {
    header(
        num_samples.min(MAX_MONO_SAMPLES),
        HEADER_RATE,
        1,
        HEADER_RATE * 2,
        2,
    )
}

/// Builds a PCM-16 header. The sample count includes all channels.
/// Rejects zero rates and channels, incomplete frames and sizes that cannot fit.
pub fn pcm16_header(
    num_samples: u32,
    sample_rate: u32,
    channels: u16,
) -> Result<[u8; 44], WavError> {
    if channels == 0
        || sample_rate == 0
        || num_samples > MAX_MONO_SAMPLES
        || !num_samples.is_multiple_of(u32::from(channels))
    {
        return Err(WavError::InvalidHeader);
    }
    let block_align = channels.checked_mul(2).ok_or(WavError::InvalidHeader)?;
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or(WavError::InvalidHeader)?;
    Ok(header(
        num_samples,
        sample_rate,
        channels,
        byte_rate,
        block_align,
    ))
}

fn header(
    num_samples: u32,
    sample_rate: u32,
    channels: u16,
    byte_rate: u32,
    block_align: u16,
) -> [u8; 44] {
    let bits: u16 = 16;
    let data_size = num_samples * 2;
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

    const MONO: &[u8] = &[1, 0, 1, 0, 0x80, 0x3e, 0, 0, 0, 0x7d, 0, 0, 2, 0, 16, 0];
    const STEREO: &[u8] = &[1, 0, 2, 0, 0x44, 0xac, 0, 0, 0x10, 0xb1, 2, 0, 4, 0, 16, 0];
    /// The highest and the lowest value.
    const DATA: &[u8] = &[0xff, 0x7f, 0x00, 0x80];

    /// A file with these chunks, padded to even offsets.
    fn file(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut bytes = b"RIFF\0\0\0\0WAVE".to_vec();
        for (id, body) in chunks {
            bytes.extend(*id);
            bytes.extend(length(body.len()));
            bytes.extend(*body);
            bytes.extend(&[0][..body.len() % 2]);
        }
        resize(&mut bytes);
        bytes
    }

    fn length(bytes: usize) -> [u8; 4] {
        u32::try_from(bytes).expect("fixture fits").to_le_bytes()
    }

    /// Declare the whole of the bytes as the file.
    fn resize(bytes: &mut [u8]) {
        let size = length(bytes.len() - 8);
        bytes[4..8].copy_from_slice(&size);
    }

    fn good() -> Vec<u8> {
        file(&[(b"junk", b"x"), (b"fmt ", MONO), (b"data", DATA)])
    }

    #[test]
    fn samples_come_from_the_data_chunk() {
        let samples = parse(&good()).expect("a good file");
        assert_eq!(samples, [from_pcm16(i16::MAX), -1.0]);
        assert_eq!(
            parse(&[&wav_header(2)[..], DATA].concat()).as_ref(),
            Ok(&samples)
        );
    }

    #[test]
    fn riff_bounds_the_chunks() {
        let mut bytes = good();
        bytes.extend(b"outside RIFF");
        assert!(parse(&bytes).is_ok());
        let inside = bytes.len() - 8;
        bytes[4..8].copy_from_slice(&length(inside + 1));
        assert_eq!(parse(&bytes), Err(WavError::Truncated));
        bytes[4..8].copy_from_slice(&length(0));
        assert_eq!(parse(&bytes), Err(WavError::Truncated));
    }

    #[test]
    fn a_file_cut_off_anywhere_says_so() {
        let good = good();
        for len in 12..good.len() {
            assert_eq!(parse(&good[..len]), Err(WavError::Truncated), "{len}");
            // Also if it declares the length it was cut to, unless that is the
            // end of a chunk. The first chunk is whole without its padding.
            let mut cut = good[..len].to_vec();
            resize(&mut cut);
            let expected = if [12, 21, 22, 46].contains(&len) {
                WavError::NoData
            } else {
                WavError::Truncated
            };
            assert_eq!(parse(&cut), Err(expected), "{len}");
        }
        assert_eq!(parse(&good[..11]), Err(WavError::NotWav));
        assert_eq!(parse(b"RIFF\x04\0\0\0AVI "), Err(WavError::NotWav));
    }

    #[test]
    fn the_last_format_before_the_samples_counts() {
        let short = &MONO[..8];
        let stereo = WavError::UnsupportedFormat(Format {
            encoding: 1,
            channels: 2,
            sample_rate: 44_100,
            bits: 16,
        });
        let cases: [(&[&[u8]], _); 6] = [
            (&[MONO], Ok(())),
            (&[short, MONO], Ok(())),
            (&[STEREO, MONO], Ok(())),
            (&[MONO, STEREO], Err(stereo)),
            (&[MONO, short], Err(WavError::NoFormat)),
            (&[], Err(WavError::NoFormat)),
        ];
        for (formats, expected) in cases {
            let mut chunks: Vec<_> = formats.iter().map(|&body| (b"fmt ", body)).collect();
            assert_eq!(parse(&file(&chunks)), Err(WavError::NoData));
            chunks.push((b"data", DATA));
            assert_eq!(parse(&file(&chunks)).map(drop), expected);
        }
        assert_eq!(
            stereo.to_string(),
            "expected PCM with 16 bits, 16000 Hz and 1 channel, \
             got PCM with 16 bits, 44100 Hz and 2 channels"
        );
    }

    #[test]
    fn the_samples_must_be_whole_and_present() {
        let with = |data| parse(&file(&[(b"fmt ", MONO), (b"data", data)]));
        assert_eq!(with(&DATA[..3]), Err(WavError::PartialSample));
        assert_eq!(with(&[]), Err(WavError::Empty));
    }

    #[test]
    fn a_failed_read_names_the_file_and_leaves_the_cause_to_its_source() {
        use std::error::Error;

        let missing = read(Path::new("no such file.wav")).expect_err("missing");
        assert!(matches!(missing, ReadError::Io { .. }));
        assert_eq!(missing.to_string(), "cannot read no such file.wav");
        let cause = missing.source().expect("why");
        assert!(cause.is::<std::io::Error>());

        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let other = read(&path).expect_err("not audio");
        assert_eq!(other.to_string(), format!("cannot use {}", path.display()));
        let cause = other.source().expect("why");
        assert_eq!(cause.downcast_ref(), Some(&WavError::NotWav));
    }
}

#[cfg(test)]
mod validation {
    use super::*;

    #[test]
    fn header_limits() {
        for (count, rate, channels) in [
            (0, 0, 1),
            (0, 1, 0),
            (0, u32::MAX, 1),
            (0, 1, 32768),
            (1, 1, 2),
            (MAX_MONO_SAMPLES + 1, 1, 1),
        ] {
            assert_eq!(
                pcm16_header(count, rate, channels),
                Err(WavError::InvalidHeader)
            );
        }
        assert_eq!(
            pcm16_header(MAX_MONO_SAMPLES, HEADER_RATE, 1),
            Ok(wav_header(MAX_MONO_SAMPLES))
        );
    }

    #[test]
    fn check_layout_and_trailing_chunks() {
        let mut bytes = wav_header(1).to_vec();
        bytes.extend([0, 0]);
        for offset in [28, 32] {
            bytes[offset] ^= 1;
            assert_eq!(parse(&bytes), Err(WavError::InvalidHeader));
            bytes[offset] ^= 1;
        }
        bytes.extend(b"JUNK\x02\0\0\0xy");
        for end in 47..=56 {
            bytes[4..8].copy_from_slice(&(end - 8u32).to_le_bytes());
            assert_eq!(parse(&bytes[..end as usize]).is_ok(), end == 56);
        }
    }
}
