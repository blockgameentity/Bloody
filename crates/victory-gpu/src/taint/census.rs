//! What a dispatch's roots write and read, for the placement census and the `VICTORY_DEVMEM` ledger.

use super::{Roots, roots_of, walk};

/// Fills `writes` and `reads` from `r` without allocating fresh vectors: table UAVs and root UAVs;
/// table views and root inputs the dispatch does not also write.
fn split_into(r: &Roots, writes: &mut Vec<(u64, u64)>, reads: &mut Vec<(u64, u64)>) {
    writes.clear();
    writes.extend_from_slice(&r.uav);
    writes.extend_from_slice(&r.raw);
    reads.clear();
    reads.extend_from_slice(&r.tables);
    reads.extend_from_slice(&r.raw_inputs);
    if !writes.is_empty() {
        if writes.len() <= 16 {
            reads.retain(|b| !writes.contains(b));
        } else {
            let set: rustc_hash::FxHashSet<(u64, u64)> = writes.iter().copied().collect();
            reads.retain(|b| !set.contains(b));
        }
    }
}

/// `(writes, reads)` as `(host address, bytes)`: table UAVs and root UAVs; table views and root inputs
/// the dispatch does not also write.
fn split(r: &Roots) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let mut writes = Vec::with_capacity(r.uav.len() + r.raw.len());
    let mut reads = Vec::with_capacity(r.tables.len() + r.raw_inputs.len());
    split_into(r, &mut writes, &mut reads);
    (writes, reads)
}

/// `VICTORY_DEVMEM` census: what the current roots write (table UAVs, root UAVs)
/// and only read (table SRV/CBV buffers, root inputs), as `(host address, bytes)`.
pub(crate) fn written_and_read(list: usize, compute: bool) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    split(&roots_of(list, compute))
}

/// `VICTORY_CENSUS_HANDOFF` (default on, `=0` = walk the tables again).
#[inline]
fn handoff_on() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_CENSUS_HANDOFF").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// [`written_and_read`] of the compute roots of a dispatch whose [`super::on_dispatch`] has run: the walk
/// that hook made (kept for the dispatch's hint, and left there for it) answers, so a census frame does not
/// walk every dispatch's tables a second time. Any other list, or a hook that made no walk, walks as before.
pub(crate) fn written_and_read_after_hook(list: usize) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    if handoff_on()
        && let Some(answer) = walk::peek_handoff(list, split)
    {
        return answer;
    }
    written_and_read(list, true)
}

/// Zero-allocation form of [`written_and_read_after_hook`], reusing caller-owned `writes`/`reads` buffers.
pub(crate) fn with_written_and_read_after_hook<R>(
    list: usize,
    writes: &mut Vec<(u64, u64)>,
    reads: &mut Vec<(u64, u64)>,
    f: impl FnOnce(&[(u64, u64)], &[(u64, u64)]) -> R,
) -> R {
    if handoff_on()
        && let Some(()) = walk::peek_handoff(list, |r| split_into(r, writes, reads))
    {
        return f(writes, reads);
    }
    let r = roots_of(list, true);
    split_into(&r, writes, reads);
    walk::pool_give(r);
    f(writes, reads)
}

/// Whether the compute program bound on `list` is dropped by policy (`Bound::Policy`: never recorded for the GPU). A pending
/// compile is not: the submission may still wait for it and run the dispatch.
pub(crate) fn policy_skipped(list: usize) -> bool {
    if !super::enabled() {
        return false;
    }
    if super::quick::enabled() && super::quick_summary().is_ready(list) {
        return false;
    }
    super::book_lock().policy_skipped(list)
}
