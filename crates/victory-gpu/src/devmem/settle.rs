//! When a retract's [`Mark`] holds the values the GPU must reach (`Host::reached`).
//!
//! Two things must have happened before the issued timeline values are a bound on everything that
//! may still name the retracted address: every list that began recording before the retract is
//! gone (its epoch drained), and every submission those lists were part of has *been issued*. A
//! submission a title queue holds behind a `Wait`, or the release worker has not issued yet
//! (`VICTORY_SUBMIT_ASYNC`), is in no lane's value: reading the issued values at the drain would
//! let the slot be reused under it. `crate::record::xqueue::gate`/`passed` name the backlog.

use victory_devmem::exec::Mark;

/// Advances `m` one step; `true` once `m.lanes` is final (`m.epoch` is then 0 and `m.drained` set).
/// Before the drain `m.epoch` is the retract's epoch; after it, the backlog epoch to wait for.
pub(super) fn settle(
    m: &mut Mark,
    epoch_drained: impl Fn(u64) -> bool,
    gate: impl Fn() -> u64,
    passed: impl Fn(u64) -> bool,
    issued: impl Fn() -> [u64; 2],
) -> bool {
    let fold = |m: &mut Mark| {
        let now = issued();
        m.lanes = [m.lanes[0].max(now[0]), m.lanes[1].max(now[1])];
        m.epoch = 0;
    };
    if !m.drained {
        if !epoch_drained(m.epoch) {
            return false;
        }
        m.epoch = gate();
        m.drained = true;
        if m.epoch == 0 {
            fold(m);
            return true;
        }
    }
    if m.epoch == 0 {
        return true;
    }
    if !passed(m.epoch) {
        return false;
    }
    fold(m);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn a_queued_submission_is_waited_for_before_the_issued_values_are_read() {
        // The retract was marked at graphics 5; a list of it is queued behind a hold (epoch 7) and
        // is issued as graphics 9 only later.
        let issued = Cell::new([5u64, 0]);
        let oldest = Cell::new(7u64);
        let mut m = Mark { lanes: [5, 0], epoch: 3, drained: false };
        let step = |m: &mut Mark| settle(m, |e| e == 3, || 7, |g| oldest.get() > g, || issued.get());
        assert!(!step(&mut m) && m.drained && m.lanes == [5, 0], "not issued yet: the bound is not known");
        issued.set([8, 0]);
        assert!(!step(&mut m), "other submissions moved the values, the queued one is still out");
        issued.set([9, 0]);
        oldest.set(u64::MAX);
        assert!(step(&mut m));
        assert_eq!((m.lanes, m.epoch), ([9, 0], 0), "the queued submission's value is in the bound");
        issued.set([20, 0]);
        assert!(step(&mut m) && m.lanes == [9, 0], "settled once: later submissions do not move it");
    }

    #[test]
    fn with_nothing_queued_the_drain_takes_the_issued_values_at_once() {
        let mut m = Mark { lanes: [2, 1], epoch: 3, drained: false };
        assert!(!settle(&mut m, |_| false, || 0, |_| true, || [4, 0]), "lists older than the retract still recording");
        assert!(settle(&mut m, |_| true, || 0, |_| true, || [4, 0]));
        assert_eq!(m.lanes, [4, 1]);
    }
}
