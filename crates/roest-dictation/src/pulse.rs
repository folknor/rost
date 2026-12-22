//! A small client for the PulseAudio protocol, which PipeWire speaks too.
//!
//! It talks to the sound server over its Unix socket, so nothing native is
//! linked. The server converts to and from the sample rate that is asked for.
//!
//! The protocol layout comes from the `pulseaudio` crate. We do not use the crate
//! itself because, from reading its source when this was written, its reactor never
//! reports a stream that was killed, moved or suspended, and røst must notice those to
//! open the microphone again.

use std::fmt;
use std::io::ErrorKind;
use std::time::Duration;

use wire::Reader;

mod connection;
mod device;
mod discover;
mod play;
mod record;
mod wire;

pub use connection::Connection;
pub use device::{Device, DeviceName, Direction, Target};
pub use record::Recording;

pub const SERVER_LIMIT: Duration = Duration::from_secs(5);

/// A refusal from the PulseAudio protocol. NOENTITY is also used for missing devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    AccessDenied,
    InvalidArgument,
    NoSuchEntity,
    ConnectionRefused,
    Timeout,
    BadState,
    TooLarge,
    NotSupported,
    Busy,
    Other(u32),
}

impl Refusal {
    fn from_code(code: u32) -> Self {
        match code {
            1 => Self::AccessDenied,
            3 => Self::InvalidArgument,
            5 => Self::NoSuchEntity,
            6 => Self::ConnectionRefused,
            8 => Self::Timeout,
            15 => Self::BadState,
            18 => Self::TooLarge,
            19 => Self::NotSupported,
            26 => Self::Busy,
            code => Self::Other(code),
        }
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (code, meaning) = match *self {
            Self::AccessDenied => (1, "access denied"),
            Self::InvalidArgument => (3, "invalid argument"),
            Self::NoSuchEntity => (5, "no such device"),
            Self::ConnectionRefused => (6, "connection refused"),
            Self::Timeout => (8, "timeout"),
            Self::BadState => (15, "bad state"),
            Self::TooLarge => (18, "too large"),
            Self::NotSupported => (19, "not supported"),
            Self::Busy => (26, "device busy"),
            Self::Other(code) => (code, "see the error codes of PulseAudio"),
        };
        write!(f, "The sound server refused: {meaning} ({code})")
    }
}

impl std::error::Error for Refusal {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SetupCause {
    NoServer,
    Refused(Refusal),
    NotAMicrophone,
    Io(ErrorKind),
}

#[derive(Debug)]
pub(crate) struct SetupError {
    pub cause: Option<SetupCause>,
    detail: anyhow::Error,
}

impl SetupError {
    fn new(cause: SetupCause, detail: anyhow::Error) -> Self {
        Self {
            cause: Some(cause),
            detail,
        }
    }

    pub fn context(mut self, message: impl fmt::Display + Send + Sync + 'static) -> Self {
        self.detail = self.detail.context(message);
        self
    }
}

impl From<anyhow::Error> for SetupError {
    fn from(detail: anyhow::Error) -> Self {
        // Socket and wire helpers use anyhow. Classify OS failures as they enter setup.
        let cause = detail
            .downcast_ref::<std::io::Error>()
            .map(|e| SetupCause::Io(e.kind()));
        Self { cause, detail }
    }
}

impl fmt::Display for SetupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.detail, f)
    }
}

impl std::error::Error for SetupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.detail.source()
    }
}

fn refusal(body: &[u8]) -> SetupError {
    match Reader(body).u32() {
        Ok(code) => {
            let refusal = Refusal::from_code(code);
            SetupError::new(SetupCause::Refused(refusal), refusal.into())
        }
        Err(error) => error.into(),
    }
}

#[cfg(test)]
pub(crate) mod fake;
#[cfg(test)]
mod tests;
