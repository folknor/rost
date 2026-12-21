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
    /// The model file is damaged, or not a network that is known here.
    Model(String),
    /// An option has a value that cannot work.
    Options(String),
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
            Self::Model(_) | Self::Options(_) | Self::Audio | Self::Diverged => None,
        }
    }
}
