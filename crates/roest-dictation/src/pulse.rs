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
mod dispatch;
mod interrupt;
mod play;
mod record;
mod wire;

pub use connection::Connection;
pub use device::{Device, DeviceName, Direction, Target};
pub(crate) use interrupt::Interrupt;
pub use record::Recording;

pub const SERVER_LIMIT: Duration = Duration::from_secs(5);

// NOENTITY is also used for missing devices.
macro_rules! refusals {
    ($($name:ident = $code:literal => $meaning:literal),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum Refusal {
            $($name,)*
            Other(u32),
        }

        impl Refusal {
            fn from_code(code: u32) -> Self {
                match code {
                    $($code => Self::$name,)*
                    other => Self::Other(other),
                }
            }

            fn details(self) -> (u32, &'static str) {
                match self {
                    $(Self::$name => ($code, $meaning),)*
                    Self::Other(code) => (code, "see the error codes of PulseAudio"),
                }
            }
        }

        #[cfg(test)]
        #[test]
        fn refusal_codes_round_trip() {
            for (code, refusal) in [$(($code, Refusal::$name),)* (999, Refusal::Other(999))] {
                assert_eq!(Refusal::from_code(code), refusal);
                assert_eq!(refusal.details().0, code);
            }
        }
    };
}

refusals! {
    AccessDenied = 1 => "access denied",
    InvalidArgument = 3 => "invalid argument",
    NoSuchEntity = 5 => "no such device",
    ConnectionRefused = 6 => "connection refused",
    Timeout = 8 => "timeout",
    BadState = 15 => "bad state",
    TooLarge = 18 => "too large",
    NotSupported = 19 => "not supported",
    Busy = 26 => "device busy",
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (code, meaning) = self.details();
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
    // Keep the outer message separate so the first typed error is a source
    // and each message appears exactly once in the chain.
    context: Option<String>,
    detail: anyhow::Error,
}

impl SetupError {
    fn new(cause: SetupCause, detail: anyhow::Error) -> Self {
        Self {
            cause: Some(cause),
            context: None,
            detail,
        }
    }

    pub fn context(mut self, message: impl Into<String>) -> Self {
        if let Some(inner) = self.context.replace(message.into()) {
            self.detail = self.detail.context(inner);
        }
        self
    }
}

impl From<anyhow::Error> for SetupError {
    fn from(detail: anyhow::Error) -> Self {
        // Socket and wire helpers use anyhow. Classify OS failures as they enter setup.
        let cause = detail
            .downcast_ref::<std::io::Error>()
            .map(|e| SetupCause::Io(e.kind()));
        Self {
            cause,
            context: None,
            detail,
        }
    }
}

impl fmt::Display for SetupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if f.alternate() {
            return write!(f, "{}", roest::diagnostic::chain(self));
        }
        f.write_str(self.context.as_deref().unwrap_or("Sound server error"))
    }
}

impl std::error::Error for SetupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.detail.as_ref())
    }
}

fn refusal(body: &[u8]) -> SetupError {
    match Reader(body).only_u32() {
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
