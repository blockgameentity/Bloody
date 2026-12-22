//! What a dispatch's roots write and read, for the placement census and the `VICTORY_DEVMEM` ledger.

use super::{Roots, roots_of, walk};

/// `(writes, reads)` as `(host address, bytes)`: table UAVs and root UAVs; table views and root inputs
/// the dispatch does not also write.
fn split(r: &Roots) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let mut writes = r.uav.clone();
    writes.extend_from_slice(&r.raw);
    let mut reads = r.tables.clone();
    reads.extend_from_slice(&r.raw_inputs);
    reads.retain(|b| !writes.contains(b));
    (writes, reads)
}

/// `VICTORY_DEVMEM` census: what the current roots write (table UAVs, root UAVs)
/// and only read (table SRV/CBV buffers, root inputs), as `(host address, bytes)`.
pub(crate) fn written_and_read(list: usize, compute: bool) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    split(&roots_of(list, compute))
}

/// `VICTORY_CENSUS_HANDOFF` (default on, `=0` = walk the tables again).
fn handoff_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CENSUS_HANDOFF").is_none_or(|v| v != "0"))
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

/// Whether the compute program bound on `list` is dropped by policy (`Bound::Policy`: never recorded for the GPU). A pending
/// compile is not: the submission may still wait for it and run the dispatch.
pub(crate) fn policy_skipped(list: usize) -> bool {
    super::enabled() && super::book_lock().policy_skipped(list)
}
