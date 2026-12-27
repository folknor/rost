//! The caller alone checks cancellation, even in a parallel transcription.
use crate::{Cancel, kernels::Compute};
use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct Trace {
    pub bands: Vec<Vec<Vec<usize>>>,
    pub projections: Vec<(bool, Duration)>,
    pub checks: usize,
    pub longest: Duration,
    pub stage: &'static str,
}

thread_local! {
    static ACTIVE: RefCell<Option<Trace>> = const {RefCell::new(None)};
    static STAGE: Cell<&'static str> = const {Cell::new("start")};
}

pub(crate) fn stage(name: &'static str) {
    STAGE.set(name);
}

pub(crate) fn window(compute: &Compute, count: usize) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(trace) = active {
            trace.bands.push(compute.partition(count));
        }
    });
}

/// One call at a time. A gap starts at a real question and ends at the
/// next one. Neither setup nor cleanup outside the questions is a gap.
pub fn observe<R>(trace_checks: bool, run: impl FnOnce(Cancel<'_>) -> R) -> (R, Trace) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.set(None);
        }
    }
    ACTIVE.with_borrow_mut(|slot| {
        assert!(slot.is_none());
        *slot = Some(Trace::default());
    });
    let _reset = Reset;
    stage("start");
    let last = Cell::new(None::<Instant>);
    let ask = || {
        let now = super::clock();
        ACTIVE.with_borrow_mut(|active| {
            let trace = active.as_mut().expect("inside observation");
            trace.checks += 1;
            if let Some(before) = last.replace(Some(now)) {
                let gap = now.duration_since(before);
                if gap > trace.longest {
                    trace.longest = gap;
                    trace.stage = STAGE.get();
                }
            }
        });
        false
    };
    let result = run(if trace_checks {
        Cancel::when(&ask)
    } else {
        Cancel::never()
    });
    (result, ACTIVE.take().expect("inside observation"))
}

pub(crate) fn projection(cold: bool, start: Instant) {
    let time = super::clock().duration_since(start);
    ACTIVE.with_borrow_mut(|active| {
        if let Some(trace) = active {
            trace.projections.push((cold, time));
        }
    });
}
