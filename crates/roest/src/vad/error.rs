use std::fmt;
use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, Error>;

/// What can go wrong for a caller.
#[derive(Debug)]
pub enum Error {
    /// The model file could not be read.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The model uses an unrecognized network.
    UnknownNetwork { fingerprint: u64, supported: String },
    /// The ONNX structure or tensor data cannot be read.
    Damaged(crate::onnx::Error),
    /// A model weight contains a non-finite value.
    NonFiniteWeight { name: String },
    /// The model violates a requirement of the Silero implementation.
    Model(String),
    /// An option has a value that cannot work.
    Options(OptionError),
    /// The samples cannot be audio with a full scale of 1.
    Audio,
    /// The detector produced a non-finite result or state.
    Diverged,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "cannot read {}: {source}", path.display()),
            Self::Model(what) => write!(f, "unusable speech detection model: {what}"),
            Self::UnknownNetwork {
                fingerprint,
                supported,
            } => write!(
                f,
                "unsupported Silero VAD network {fingerprint:#018x}. Supported versions: {supported}"
            ),
            Self::Damaged(source) => write!(f, "damaged speech detection model: {source}"),
            Self::NonFiniteWeight { name } => write!(f, "{name} has values that are not finite"),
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
            Self::Damaged(source) => Some(source),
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
