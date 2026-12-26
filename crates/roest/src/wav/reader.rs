use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::path::Path;

use super::{Format, HEADER_RATE, ReadError, WavError};
use crate::audio::from_pcm16;

// A little over two hours. Longer recordings need an explicit memory budget.
const DEFAULT_SAMPLES: usize = (512 << 20) / size_of::<f32>();

/// Decode a regular PCM-16 file into at most 512 MiB of samples.
/// Use [`read_with_limit`] for longer recordings.
pub fn read(path: &Path) -> Result<Vec<f32>, ReadError> {
    read_with_limit(path, DEFAULT_SAMPLES)
}

/// Decode at most `max_samples` samples (four bytes each), up to the RIFF limit.
/// The file must fit in a RIFF container including its eight-byte prefix.
pub fn read_with_limit(path: &Path, max_samples: usize) -> Result<Vec<f32>, ReadError> {
    open(path, |file, len| decode(file, len, max_samples))
}

/// A regular file checked through the last RIFF chunk before any audio is returned.
pub struct Reader {
    file: io::BufReader<std::fs::File>,
    path: std::path::PathBuf,
    remaining: usize,
}

impl Reader {
    /// Open up to the RIFF limit, without allocating space for the recording.
    pub fn open(path: &Path) -> Result<Self, ReadError> {
        open(path, |mut file, len| {
            let remaining = locate(&mut file, len, super::MAX_MONO_SAMPLES as usize)?;
            Ok(Self {
                file: io::BufReader::new(file),
                path: path.to_owned(),
                remaining,
            })
        })
    }

    /// Number of samples still to read from the first data chunk.
    pub fn remaining(&self) -> usize {
        self.remaining
    }

    /// Fill the buffer or reach the end of the data, returning the sample count.
    /// A short file is an error. After an error discard the reader.
    pub fn read_samples(&mut self, out: &mut [f32]) -> io::Result<usize> {
        let count = out.len().min(self.remaining);
        read_samples(&mut self.file, &mut out[..count]).map_err(|source| {
            io::Error::new(
                source.kind(),
                ReadError::Io {
                    path: self.path.clone(),
                    source,
                },
            )
        })?;
        self.remaining -= count;
        Ok(count)
    }
}

fn open<T>(
    path: &Path,
    read: impl FnOnce(std::fs::File, u64) -> Result<T, Failure>,
) -> Result<T, ReadError> {
    let io = |source| ReadError::Io {
        path: path.to_owned(),
        source,
    };
    let (file, len) = crate::input::open(path, u64::from(u32::MAX) + 8).map_err(io)?;
    read(file, len).map_err(|error| match error {
        Failure::Io(source) => io(source),
        Failure::Format(source) => ReadError::Wav {
            path: path.to_owned(),
            source,
        },
    })
}

/// Decode PCM-16 bytes into at most 512 MiB of samples.
pub fn parse(bytes: &[u8]) -> Result<Vec<f32>, WavError> {
    decode(Cursor::new(bytes), bytes.len() as u64, DEFAULT_SAMPLES).map_err(|error| match error {
        Failure::Format(error) => error,
        Failure::Io(_) => WavError::Truncated,
    })
}

#[derive(Debug)]
enum Failure {
    Io(io::Error),
    Format(WavError),
}

impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<WavError> for Failure {
    fn from(error: WavError) -> Self {
        Self::Format(error)
    }
}

// Validate even the chunks after the first data chunk before allocating.
// Offsets are u64 so padding and the RIFF prefix fit even on 32-bit hosts.
fn locate(file: &mut (impl Read + Seek), len: u64, limit: usize) -> Result<usize, Failure> {
    if len < 12 {
        return Err(WavError::NotWav.into());
    }
    let mut header = [0; 12];
    file.read_exact(&mut header)?;
    let [b'R', b'I', b'F', b'F', size @ .., b'W', b'A', b'V', b'E'] = header else {
        return Err(WavError::NotWav.into());
    };
    let end = 8 + u64::from(u32::from_le_bytes(size));
    if !(12..=len).contains(&end) {
        return Err(WavError::Truncated.into());
    }
    let mut format = None;
    let mut data = None;
    let mut pos = 12;
    while pos < end {
        if end - pos < 8 {
            return Err(WavError::Truncated.into());
        }
        file.seek(SeekFrom::Start(pos))?;
        let mut chunk = [0; 8];
        file.read_exact(&mut chunk)?;
        let [a, b, c, d, size @ ..] = chunk;
        let size = u32::from_le_bytes(size);
        let start = pos + 8;
        pos = start + u64::from(size);
        if pos > end {
            return Err(WavError::Truncated.into());
        }
        pos += pos % 2;
        match &[a, b, c, d] {
            b"fmt " if size >= 16 => {
                let mut bytes = [0; 16];
                file.read_exact(&mut bytes)?;
                format = Format::from_chunk(&bytes);
            }
            b"fmt " => format = None,
            b"data" if data.is_none() => {
                let (found, rate, align) = format.ok_or(WavError::NoFormat)?;
                if found != Format::SUPPORTED {
                    return Err(WavError::UnsupportedFormat(found).into());
                }
                if rate != HEADER_RATE * 2 || align != 2 {
                    return Err(WavError::InvalidHeader.into());
                }
                data = Some((start, size as usize));
            }
            _ => {}
        }
    }
    let (start, size) = data.ok_or(WavError::NoData)?;
    if size == 0 {
        return Err(WavError::Empty.into());
    }
    if !size.is_multiple_of(2) {
        return Err(WavError::PartialSample.into());
    }
    if size / 2 > limit {
        return Err(WavError::TooLarge.into());
    }
    file.seek(SeekFrom::Start(start))?;
    Ok(size / 2)
}

fn decode(mut file: impl Read + Seek, len: u64, limit: usize) -> Result<Vec<f32>, Failure> {
    let count = locate(&mut file, len, limit)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(count)
        .map_err(|_| WavError::TooLarge)?;
    samples.resize(count, 0.0);
    read_samples(&mut file, &mut samples)?;
    Ok(samples)
}

fn read_samples(file: &mut impl Read, out: &mut [f32]) -> io::Result<()> {
    let mut block = [0; 8192];
    for chunk in out.chunks_mut(block.len() / 2) {
        let bytes = &mut block[..chunk.len() * 2];
        file.read_exact(bytes)?;
        for (sample, &pair) in chunk.iter_mut().zip(bytes.as_chunks().0) {
            *sample = from_pcm16(i16::from_le_bytes(pair));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_stops_at_data_and_reports_a_file_cut_short() -> io::Result<()> {
        let folder = crate::fixtures::TestFolder::new("wav-stream")?;
        let path = folder.path().join("input.wav");
        let mut bytes = super::super::wav_header(4099).to_vec();
        for i in -2049i16..=2049 {
            bytes.extend(i.to_le_bytes());
        }
        bytes.extend([1; 8]);
        std::fs::write(&path, &bytes)?;
        let mut reader = Reader::open(&path).map_err(io::Error::other)?;
        assert_eq!(reader.remaining(), 4099);
        let mut out = vec![0.0; 4100];
        assert_eq!(reader.read_samples(&mut out[..1])?, 1);
        assert_eq!(reader.read_samples(&mut out[1..])?, 4098);
        assert_eq!(reader.read_samples(&mut out)?, 0);
        assert_eq!(out[..4099], parse(&bytes).map_err(io::Error::other)?);
        let mut reader = Reader::open(&path).map_err(io::Error::other)?;
        std::fs::File::create(&path)?;
        assert!(
            matches!(reader.read_samples(&mut out), Err(e) if e.kind() == io::ErrorKind::UnexpectedEof)
        );
        Ok(())
    }

    #[test]
    fn budget_counts_decoded_samples_across_blocks() {
        let mut bytes = super::super::wav_header(4097).to_vec();
        bytes.resize(44 + 8194, 0);
        bytes[44 + 8192] = 1;
        let len = bytes.len() as u64;
        assert!(matches!(
            decode(Cursor::new(&bytes), len, 4096),
            Err(Failure::Format(WavError::TooLarge))
        ));
        let samples = decode(Cursor::new(&bytes), len, 4097).expect("exact");
        assert_eq!(samples.last(), Some(&from_pcm16(1)));
    }
}
