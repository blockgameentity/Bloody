//! The counters of `placed_texture_cached` and the job-thread wait on a pending detile batch.

use std::sync::atomic::{AtomicU64, Ordering};

/// Waits for `owner`'s image to leave a pending detile batch: for a job thread only up to the
/// bound (false = still pending), for the texture makers as long as it takes.
pub(super) fn pending_done(owner: usize, job: bool) -> bool {
    if job {
        crate::target::gpu_detile::wait_if_pending_owner_job(owner)
    } else {
        crate::target::gpu_detile::wait_if_pending_owner(owner);
        true
    }
}

// Why `placed_texture_cached` answered as it did (`placed_cache.*` in the counters):
// a texture made again and again shows up as `desc`/`stale`/`rewritten`/`evicted`.
pub(super) static HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static MISS_ABSENT: AtomicU64 = AtomicU64::new(0);
pub(super) static MISS_VIEW: AtomicU64 = AtomicU64::new(0);
pub(super) static MISS_DESC: AtomicU64 = AtomicU64::new(0);
pub(super) static MISS_STALE: AtomicU64 = AtomicU64::new(0);
pub(super) static MISS_REWRITTEN: AtomicU64 = AtomicU64::new(0);
pub(super) static MISS_OWNER: AtomicU64 = AtomicU64::new(0);
pub(super) static MISS_EVICTED: AtomicU64 = AtomicU64::new(0);
pub(super) static MISS_PENDING: AtomicU64 = AtomicU64::new(0);

pub(super) fn cache_miss(which: &AtomicU64) {
    pub(super) static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(cache_fields));
    which.fetch_add(1, Ordering::Relaxed);
}

fn cache_fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("hit", &HITS),
        ("absent", &MISS_ABSENT),
        ("view", &MISS_VIEW),
        ("desc", &MISS_DESC),
        ("stale", &MISS_STALE),
        ("rewritten", &MISS_REWRITTEN),
        ("evicted", &MISS_EVICTED),
        ("owner_or_view", &MISS_OWNER),
        ("pending", &MISS_PENDING),
    ] {
        out.push((format!("placed_cache.{name}"), v.load(Ordering::Relaxed)));
    }
}
