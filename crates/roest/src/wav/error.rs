use std::fmt;
use std::path::PathBuf;

use super::Format;

/// Why a WAV file cannot be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WavError {
    NotWav,
    /// The byte rate or block alignment does not match the format, or no header can hold the
    /// rate, channels and sample count asked for.
    InvalidHeader,
    /// The file, a chunk or the header of a chunk is shorter than it should be.
    Truncated,
    /// The last fmt chunk before the samples is too short to describe them, or there is none.
    NoFormat,
    /// The file declares another format than [`Format::SUPPORTED`].
    UnsupportedFormat(Format),
    /// The file has no data chunk.
    NoData,
    /// The data chunk ends in the middle of a sample.
    PartialSample,
    /// The data chunk is empty.
    Empty,
    /// Decoding would exceed the sample budget or available memory.
    TooLarge,
}

impl fmt::Display for WavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotWav => "not a WAV file",
            Self::InvalidHeader => "invalid WAV rate, channels, block alignment or sample count",
            Self::Truncated => "the file is cut off",
            Self::NoFormat => "missing or incomplete fmt chunk before the samples",
            Self::UnsupportedFormat(found) => {
                return write!(f, "expected {}, got {found}", Format::SUPPORTED);
            }
            Self::NoData => "missing data chunk",
            Self::PartialSample => "incomplete PCM-16 sample",
            Self::Empty => "no audio",
            Self::TooLarge => "decoded WAV exceeds the sample budget or available memory",
        })
    }
}

impl std::error::Error for WavError {}

/// Why a WAV file could not be read from its path.
#[derive(Debug)]
pub enum ReadError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Wav {
        path: PathBuf,
        source: WavError,
    },
}

/// Names the file only. The cause is the source, for whoever prints the whole chain.
impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => crate::diagnostic::file(f, path, source),
            Self::Wav { path, source } => crate::diagnostic::file(f, path, source),
        }
    }
}

impl std::error::Error for ReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(match self {
            Self::Io { source, .. } => source,
            Self::Wav { source, .. } => source,
        })
    }
}
