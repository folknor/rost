use super::ModelError;
use std::fmt;
use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, Error>;

/// What can go wrong for a caller.
#[derive(Debug)]
pub enum Error {
    /// Only the path-based Silero loader opens a file.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The model could not be loaded.
    Model(ModelError),
    /// An option has a value that cannot work.
    Options(OptionError),
    /// The samples cannot be audio with a full scale of 1.
    Audio,
    /// The detector produced a non-finite result or state.
    Diverged,
}

impl From<ModelError> for Error {
    fn from(source: ModelError) -> Self {
        Self::Model(source)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "cannot read {}: {source}", path.display()),
            Self::Model(source) => fmt::Display::fmt(source, f),
            Self::Options(what) => write!(f, "invalid option: {what}"),
            Self::Diverged => {
                f.write_str("the speech detector produced a non-finite result or state")
            }
            Self::Audio => {
                f.write_str("the audio has samples that are not finite or far too large")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Model(source) => Some(source),
            _ => None,
        }
    }
}

/// Which input to speech detection is invalid.
#[derive(Debug)]
pub enum OptionError {
    Threshold(f32),
    FrameCount {
        expected: usize,
        actual: usize,
        samples: usize,
    },
    RangeTooShort {
        max_ms: u32,
    },
}

impl fmt::Display for OptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Threshold(speech) => write!(
                f,
                "the speech threshold is {speech}, but must be above 0 and at most 1"
            ),
            Self::FrameCount {
                expected,
                actual,
                samples,
            } => write!(
                f,
                "{samples} samples need {expected} frame probabilities, got {actual}"
            ),
            Self::RangeTooShort { max_ms } => write!(
                f,
                "ranges of at most {max_ms} ms are too short to divide speech into"
            ),
        }
    }
}
