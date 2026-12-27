//! Thread-sharded pending-write queues for [`super::heap_roots::wrote`].
//!
//! Persistent CBV/SRV/UAV/placed descriptor writes inside the resource heap used to contend on a
//! single global `DIRTY_PENDING` mutex across all job threads. Behind `VICTORY_BIND_DESC_FAST=1`,
//! each thread locks its own cache-line-padded shard (preserving tail coalescing and avoiding
//! cross-core cache-line bouncing), and `drain_pending`, `set`, and `retire` visit all shards so
//! cross-thread visibility and heap replacement ordering remain identical.

use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::{Mutex, MutexGuard};

use super::DirtyPending;

pub(super) const SHARDS: usize = 16;

#[repr(align(128))]
pub(super) struct PaddedPending(pub(super) Mutex<DirtyPending>);

pub(super) static SHARDED_PENDING: [PaddedPending; SHARDS] =
    [const { PaddedPending(Mutex::new(DirtyPending::empty())) }; SHARDS];

static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(super) fn thread_slot() -> usize {
    thread_local! {
        static SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    }
    SLOT.with(|c| {
        let s = c.get();
        if s != usize::MAX {
            return s;
        }
        let assigned = NEXT_SLOT.fetch_add(1, Ordering::Relaxed) & (SHARDS - 1);
        c.set(assigned);
        assigned
    })
}

#[inline]
pub(super) fn lock_my_shard() -> MutexGuard<'static, DirtyPending> {
    SHARDED_PENDING[thread_slot()].0.lock()
}

/// Runs `f` while holding every shard lock in fixed index order (`0..SHARDS`), clearing each shard.
/// Used only on heap replacement/retire (`set`/`retire`).
pub(super) fn clear_all_and(f: impl FnOnce()) {
    let mut guards: Vec<MutexGuard<'static, DirtyPending>> =
        SHARDED_PENDING.iter().map(|s| s.0.lock()).collect();
    for g in &mut guards {
        g.clear();
    }
    f();
    drop(guards);
}

/// Clears all shards (for benches and tests).
#[cfg(test)]
pub(super) fn clear_all() {
    for s in &SHARDED_PENDING {
        s.0.lock().clear();
    }
}

/// Drains all shards into `dst` (same merge rules as `DirtyPending`).
pub(super) fn drain_all(mut f: impl FnMut(&mut DirtyPending)) {
    for s in &SHARDED_PENDING {
        let mut p = s.0.lock();
        f(&mut p);
    }
}
