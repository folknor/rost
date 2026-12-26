use crate::error::{Error, Result};

/// Lets the caller stop a transcription that is running.
///
/// It is a question the engine asks, rather than a flag it owns, so that any source of
/// interruption fits: a flag, a counter compared with an expected value, a deadline. It is asked
/// from the calling thread, between two pieces of work: one attention over an encoder window, the
/// products between two of those for up to 12 seconds of audio, a part of the projection of the audio
/// for the decoder, some layers of a decoder pass, or the scores of a pass. A pass takes a whole
/// prompt, or one more token of every text.
///
/// The engine holds none of its threads and locks while it asks. The check can use the same engine and
/// clip, or wait for another thread that does. The transcription waits for the answer, so a quick
/// check such as reading a flag is best. Work of other callers of the engine can come before
/// the next question.
///
/// A transcription can still succeed just before the caller interrupts it, so a caller that must
/// not act on an interrupted transcription checks once more when it returns.
#[derive(Clone, Copy, Default)]
pub struct Cancel<'a>(Option<&'a dyn Fn() -> bool>);

// There is no flag for the workers to read. Only the calling thread can ask, and it works in every
// loop itself, so it could not set one while they work without asking with the pool held.
// What cannot be interrupted is kept small instead, by cutting it into several loops.
//
// Pool tasks must be Sync and the body of a region Send, so neither can capture this type. That
// lasts only as long as it is not Send: then the second impl fits as well, and this is ambiguous.
const _: () = {
    trait NotSend<A> {
        const HOLDS: () = ();
    }
    impl<T> NotSend<()> for T {}
    impl<T: Send> NotSend<u8> for T {}
    let () = <Cancel<'static> as NotSend<_>>::HOLDS;
};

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
        let Some(asked) = self.0 else {
            return Ok(());
        };
        // Types only keep a task or region from capturing a Cancel, not from making one.
        assert!(
            !crate::pool::held(),
            "the caller was asked while a pool was held"
        );
        if asked() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::compute;
    use std::panic::{AssertUnwindSafe, catch_unwind};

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

    #[test]
    fn the_caller_is_never_asked_while_a_pool_is_held() {
        let compute = compute(2);
        let pool = compute.pool();
        let ask = || Cancel::when(&|| false).check().is_ok();
        let refused = |work: &dyn Fn()| {
            let result = catch_unwind(AssertUnwindSafe(work));
            let payload = result.expect_err("asked inside");
            assert!(
                payload
                    .downcast_ref::<&str>()
                    .is_some_and(|text| text.contains("held"))
            );
        };
        refused(&|| assert!(pool.region(ask)));
        refused(&|| pool.run(4, &|_| assert!(ask())));
        refused(&|| pool.for_each_band(&mut [()], &|()| assert!(ask())));
        refused(&|| pool.for_each_band(&mut [()], &|()| pool.run(4, &|_| assert!(ask()))));
        // Nobody else's code runs for this one.
        assert!(pool.region(|| Cancel::never().check().is_ok()));
        assert!(ask());
    }
}
