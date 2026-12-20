use std::fmt;
use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, Error>;

/// What can go wrong for a caller. Broken contracts between the crate's own modules, such as a
/// slice of the wrong length, panic instead.
#[derive(Debug)]
pub enum Error {
    /// A file could not be read.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The model file is damaged or of a kind the engine does not support.
    Model(String),
    /// Not a language code Whisper knows.
    UnknownLanguage(String),
    /// An option has a value that cannot work, alone or with this model.
    Options(String),
    /// The threads of the pool could not be started.
    Threads(std::io::Error),
    /// The caller asked to stop.
    Cancelled,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "cannot read {}: {source}", path.display()),
            Self::Model(what) => write!(f, "unusable model: {what}"),
            Self::UnknownLanguage(code) => write!(f, "unknown language code {code:?}"),
            Self::Options(what) => write!(f, "invalid option: {what}"),
            Self::Threads(source) => write!(f, "cannot start worker threads: {source}"),
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } | Self::Threads(source) => Some(source),
            Self::Model(_) | Self::UnknownLanguage(_) | Self::Options(_) | Self::Cancelled => None,
        }
    }
}
