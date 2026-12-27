//! The marks of [`super`] that have settled.

use super::*;

/// A mark that has settled (`heap_fresh`).
pub(in crate::target) struct Settled {
    pub key: usize,
    pub first_ms: u64,
    pub last_ms: u64,
    pub seq: u64,
}

/// The marks quiet for `quiet` ms, or written for so long that nobody waits for quiet.
pub(in crate::target) fn settled(now: u64, quiet: u64) -> Vec<Settled> {
    let mut out = Vec::new();
    if !any_dirty() {
        return out;
    }
    for shard in DIRTY.iter().filter(|s| s.count.load(Acquire) != 0) {
        let guard = LOCK.lock(&shard.map);
        let marks = guard.as_ref().into_iter().flatten();
        let due = |m: &Mark| now.saturating_sub(m.last_ms) >= quiet || now.saturating_sub(m.first_ms) >= MAX_DEFER_MS;
        out.extend(marks.filter(|(_, m)| due(m)).map(|(&key, m)| Settled { key, first_ms: m.first_ms, last_ms: m.last_ms, seq: m.seq }));
    }
    out
}
