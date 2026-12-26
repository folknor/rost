use super::ModelError;
use crate::audio::NotAudio;
use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

pub type Result<T> = std::result::Result<T, Error>;

/// The path loader shares this error with whole-clip callers so they can
/// keep using one result from loading through transcription. Only loading
/// can return `Io` or `Model`. Individual frames return [`FrameError`].
///
/// Those two name the file, so a caller need not. What was wrong with it is
/// their source, which their text does not repeat.
#[derive(Debug)]
pub enum Error {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The file is not a model that can be used.
    Model { path: PathBuf, source: ModelError },
    /// An option has a value that cannot work.
    Options(OptionError),
    /// A sample in the clip or frame is not audio.
    Audio(NotAudio),
    /// The detector produced a non-finite result or state.
    Diverged,
}

/// Why a single frame could not be scored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    /// Never from the listener, since the driver takes in only audio.
    Audio(NotAudio),
    Diverged,
}

impl From<FrameError> for Error {
    fn from(error: FrameError) -> Self {
        match error {
            FrameError::Audio(bad) => Self::Audio(bad),
            FrameError::Diverged => Self::Diverged,
        }
    }
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Error::from(*self).fmt(f)
    }
}

impl std::error::Error for FrameError {}

impl From<OptionError> for Error {
    fn from(source: OptionError) -> Self {
        Self::Options(source)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => crate::diagnostic::file(f, path, source),
            Self::Model { path, source } => crate::diagnostic::file(f, path, source),
            Self::Options(_) => {
                f.write_str("invalid option")?;
                if f.alternate() {
                    crate::diagnostic::sources(self, f)?;
                }
                Ok(())
            }
            Self::Diverged => {
                f.write_str("the speech detector produced a non-finite result or state")
            }
            Self::Audio(bad) => bad.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Model { source, .. } => Some(source),
            Self::Options(source) => Some(source),
            Self::Audio(_) | Self::Diverged => None,
        }
    }
}

/// Which input to speech detection is invalid.
#[derive(Debug)]
pub enum OptionError {
    Threshold(f32),
    Probability {
        frame: usize,
        value: f32,
    },
    FrameCount {
        expected: usize,
        actual: usize,
        samples: usize,
    },
    RangeTooShort {
        max: Duration,
    },
}

impl std::error::Error for OptionError {}

impl fmt::Display for OptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Threshold(speech) => write!(
                f,
                "the speech threshold is {speech}, but must be above 0 and at most 1"
            ),
            Self::Probability { frame, value } => {
                write!(f, "frame {frame} has invalid speech probability {value}")
            }
            Self::FrameCount {
                expected,
                actual,
                samples,
            } => write!(
                f,
                "{samples} samples need {expected} frame probabilities, got {actual}"
            ),
            Self::RangeTooShort { max } => write!(
                f,
                "ranges of at most {max:?} are too short to divide speech into"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    #[test]
    fn options_retain_their_type_and_are_shown_once() {
        let error = Error::from(OptionError::Threshold(0.0));
        let cause = error.source().expect("invalid threshold");
        assert!(cause.is::<OptionError>());
        assert_eq!(format!("{error:#}"), format!("invalid option: {cause}"));
    }
}
