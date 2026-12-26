use std::fmt;

use crate::audio::NotAudio;

/// Why a clip has no clean text.
#[derive(Debug)]
pub enum Error {
    /// A sample of the clip is not audio, see [`check`](crate::audio::check). The engine itself
    /// would take it, and count a sample that is not finite as silence.
    Audio(NotAudio),
    Engine(roest_whisper::Error),
}

impl From<roest_whisper::Error> for Error {
    fn from(error: roest_whisper::Error) -> Self {
        Self::Engine(error)
    }
}

/// The text is that of the cause, which is therefore not the source as well.
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Audio(bad) => bad.fmt(f),
            Self::Engine(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Audio(bad) => bad.source(),
            Self::Engine(error) => error.source(),
        }
    }
}
