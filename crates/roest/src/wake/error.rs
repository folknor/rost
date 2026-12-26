//! What went wrong, in words, and the error that caused it, if any.

use std::borrow::Cow;
use std::fmt;

type Source = Box<dyn std::error::Error + Send + Sync + 'static>;

/// A failure to read or run a model. The plain text leaves out the cause,
/// which is the source. `{e:#}` has both.
#[derive(Debug)]
pub struct Error {
    message: Cow<'static, str>,
    source: Option<Source>,
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    pub(crate) fn msg(message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            message: message.into(),
            source: None,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)?;
        // Like anyhow's alternate form, so `{e:#}` shows the whole chain.
        if f.alternate() {
            crate::diagnostic::sources(self, f)?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source
            .as_deref()
            .map(|s| s as &(dyn std::error::Error + 'static))
    }
}

impl From<crate::onnx::Error> for Error {
    fn from(error: crate::onnx::Error) -> Self {
        crate::onnx::recognize::ModelError::Damaged(error).into()
    }
}

impl From<crate::onnx::recognize::ModelError> for Error {
    fn from(error: crate::onnx::recognize::ModelError) -> Self {
        Self {
            message: Cow::Borrowed("invalid wake word model"),
            source: Some(Box::new(error)),
        }
    }
}

impl From<crate::audio::NotAudio> for Error {
    fn from(error: crate::audio::NotAudio) -> Self {
        Self {
            message: Cow::Borrowed("cannot listen for words"),
            source: Some(Box::new(error)),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self {
            message: Cow::Borrowed("wake word I/O failed"),
            source: Some(Box::new(error)),
        }
    }
}

impl From<std::num::TryFromIntError> for Error {
    fn from(error: std::num::TryFromIntError) -> Self {
        Self {
            message: Cow::Borrowed("invalid classifier dimension"),
            source: Some(Box::new(error)),
        }
    }
}

/// Describe a failure in the terms of the caller.
pub(crate) trait Context<T> {
    fn context(self, message: impl Into<Cow<'static, str>>) -> Result<T>;
    fn with_context<M: Into<Cow<'static, str>>>(self, message: impl FnOnce() -> M) -> Result<T>;
}

impl<T, E: std::error::Error + Send + Sync + 'static> Context<T> for Result<T, E> {
    fn context(self, message: impl Into<Cow<'static, str>>) -> Result<T> {
        self.with_context(|| message)
    }

    fn with_context<M: Into<Cow<'static, str>>>(self, message: impl FnOnce() -> M) -> Result<T> {
        self.map_err(|error| Error {
            message: message().into(),
            source: Some(Box::new(error)),
        })
    }
}

impl<T> Context<T> for Option<T> {
    fn context(self, message: impl Into<Cow<'static, str>>) -> Result<T> {
        self.ok_or_else(|| Error::msg(message))
    }

    fn with_context<M: Into<Cow<'static, str>>>(self, message: impl FnOnce() -> M) -> Result<T> {
        self.ok_or_else(|| Error::msg(message()))
    }
}

macro_rules! bail {
    ($($arg:tt)*) => {
        return Err($crate::wake::error::Error::msg(format!($($arg)*)))
    };
}

macro_rules! ensure {
    ($cond:expr, $($arg:tt)*) => {
        // NaN must fail the condition, as with anyhow's ensure.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !$cond {
            $crate::wake::error::bail!($($arg)*);
        }
    };
}

pub(crate) use {bail, ensure};

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    #[test]
    fn conversions_keep_the_original_cause_once() {
        let io = Error::from(std::io::Error::other("read failed"));
        assert!(io.source().expect("I/O cause").is::<std::io::Error>());
        assert_eq!(format!("{io:#}"), "wake word I/O failed: read failed");
        let int = Error::from(usize::try_from(-1).expect_err("negative dimension"));
        let cause = int.source().expect("integer cause");
        assert!(cause.is::<std::num::TryFromIntError>());
        assert_eq!(format!("{int:#}"), format!("{int}: {cause}"));
    }
}
