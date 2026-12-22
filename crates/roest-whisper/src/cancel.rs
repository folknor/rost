use crate::error::{Error, Result};

/// Lets the caller stop a transcription that is running.
///
/// It is a question the engine asks, rather than a flag it owns, so that any source of
/// interruption fits: a flag, a counter compared with an expected value, a deadline. It is asked
/// at least once per encoder layer and once per pass through the decoder, from the calling thread. A
/// pass takes a whole prompt, or one more token of every text.
///
/// A transcription can still succeed just before the caller interrupts it, so a caller that must
/// not act on an interrupted transcription checks once more when it returns.
///
/// Keep the check quick and nonblocking, such as reading a flag. During a decoder pass the
/// pool's other threads spin while they wait for it, and other callers of the engine wait
/// their turn.
#[derive(Clone, Copy, Default)]
pub struct Cancel<'a>(Option<&'a dyn Fn() -> bool>);

impl<'a> Cancel<'a> {
    /// Stops when `asked` returns true.
    pub fn when(asked: &'a dyn Fn() -> bool) -> Self {
        Self(Some(asked))
    }

    /// Runs to the end.
    pub fn never() -> Self {
        Self(None)
    }

    /// [`Error::Cancelled`] if the caller wants to stop.
    pub fn check(&self) -> Result<()> {
        match self.0 {
            Some(asked) if asked() => Err(Error::Cancelled),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asks_the_caller_each_time() {
        let stop = std::cell::Cell::new(false);
        let asked = || stop.get();
        let cancel = Cancel::when(&asked);
        assert!(cancel.check().is_ok());
        stop.set(true);
        assert!(matches!(cancel.check(), Err(Error::Cancelled)));
        assert!(Cancel::never().check().is_ok());
    }
}
