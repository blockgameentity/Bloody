//! A compute dispatch whose program is skipped by policy records nothing (`VICTORY_DEAD_DISPATCH`, default on, `=0` = the whole hook).
//!
//! w287: 1.68 M of the 5.56 M compute dispatches of the run (about 640 a world frame, `CS_RaytracingResolve` and the BVH programs with ray
//! tracing off) name a program that is bound as no pipeline. The device never sees them, yet each one walked its tables, noted what it
//! would write in the tile, shadow and rare-write books, flushed its root arguments (parameter slices included) and put a hint, a set
//! bind and a dispatch in the stream for the recorder to step over: the full 3-4 us of the hook, on the job threads the frame waits for.
//!
//! What leaving early changes: the list's root arguments stay dirty, so the next dispatch that runs flushes them, as if the title had
//! set them and not dispatched; and pages are no longer booked as written by a program that writes nothing. The taint of a policy skip
//! was already nothing (`policy_free`); its diagnostic notes (`taint.would_skip_*`, `VICTORY_TAINT_DRAWS=all`) need the whole hook, so
//! it runs under that mode, under `VICTORY_TAINT_POLICY=taint` and while a dump or audit asks for every dispatch.
//! Counter `taint.dead_dispatches`; the named list of the most dropped programs counts whole hooks only.

use crate::compute_hooks::Switch;

pub(crate) static DEAD: Switch = Switch::new("VICTORY_DEAD_DISPATCH", None);
static COUNT: crate::sharded::Sharded = crate::sharded::Sharded::new();

pub(super) fn count() -> u64 {
    COUNT.get()
}

/// Whether the compute program bound on `list` is one the policy skips. The lock-free summary may have forgotten it (lists share its cells),
/// so its "no" is asked again of the list's own record: w381 reported a structure-builder dispatch as lost for want of that.
pub(crate) fn policy_bound(list: usize) -> bool {
    (super::quick::enabled() && super::quick_summary().is_dead(list))
        || super::binds::global().lock(list).get(&list).is_some_and(|b| matches!(b.bound, super::Bound::Policy(_)))
}

/// The compute program bound on `list`.
pub(crate) fn bound_hash(list: usize) -> Option<std::sync::Arc<str>> {
    super::binds::global().lock(list).get(&list).map(|b| std::sync::Arc::clone(&b.hash))
}

/// Whether two lists share a cell of the lock-free summary.
#[cfg(test)]
pub(crate) fn same_cell(a: usize, b: usize) -> bool {
    super::quick::Quick::cell(a) == super::quick::Quick::cell(b)
}

/// Whether `list`'s next compute dispatch runs a program the policy skips and nothing of it has to be noted. Counts it as dropped.
#[inline]
pub(crate) fn dispatch(list: usize) -> bool {
    if !DEAD.on() || !super::enabled() || !super::policy_free() || !super::quick::enabled() {
        return false;
    }
    if !super::quick_summary().is_dead(list) || super::draws::mode() == super::draws::Mode::All {
        return false;
    }
    // Policy before Dropped: `bump(Tally::Dropped, 1)` flushes the whole thread batch at FLUSH_EVERY,
    // so bumping Dropped first permanently left DROPPED - POLICY_DROPPED == +1 per active thread.
    super::drop_fast::bump(super::drop_fast::Tally::Policy, 1);
    super::drop_fast::bump(super::drop_fast::Tally::Dropped, 1);
    COUNT.add(1);
    true
}
