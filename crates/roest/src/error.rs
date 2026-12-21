//! The error of the wake word and WAV modules: what went wrong, in words, and
//! the error that caused it, if any.

use std::borrow::Cow;
use std::fmt;

type Source = Box<dyn std::error::Error + Send + Sync + 'static>;

/// A failure to read or run a model, or to read a recording.
#[derive(Debug)]
pub struct Error {
    message: Option<Cow<'static, str>>,
    source: Option<Source>,
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    pub(crate) fn msg(message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            message: Some(message.into()),
            source: None,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(message) = &self.message else {
            return self
                .source
                .as_ref()
                .map_or(Ok(()), |source| fmt::Display::fmt(source, f));
        };
        f.write_str(message)?;
        // Like anyhow's alternate form, so `{e:#}` shows the whole chain.
        if f.alternate() {
            let mut source = self.source.as_deref().map(|s| s as &dyn std::error::Error);
            while let Some(cause) = source {
                write!(f, ": {cause}")?;
                source = cause.source();
            }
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

#[cfg(feature = "wake")]
impl From<crate::onnx::Error> for Error {
    fn from(error: crate::onnx::Error) -> Self {
        crate::onnx::recognize::ModelError::Damaged(error).into()
    }
}

#[cfg(feature = "wake")]
impl From<crate::onnx::recognize::ModelError> for Error {
    fn from(error: crate::onnx::recognize::ModelError) -> Self {
        Self {
            message: None,
            source: Some(Box::new(error)),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self {
            message: Some(Cow::Owned(error.to_string())),
            source: None,
        }
    }
}

impl From<std::num::TryFromIntError> for Error {
    fn from(error: std::num::TryFromIntError) -> Self {
        Self {
            message: Some(Cow::Owned(error.to_string())),
            source: None,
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
            message: Some(message().into()),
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
        return Err($crate::error::Error::msg(format!($($arg)*)))
    };
}

macro_rules! ensure {
    ($cond:expr, $($arg:tt)*) => {
        // NaN must fail the condition, as with anyhow's ensure.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !$cond {
            $crate::error::bail!($($arg)*);
        }
    };
}

pub(crate) use {bail, ensure};
