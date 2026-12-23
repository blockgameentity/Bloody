//! The counters of `placed_texture_cached` and the job-thread wait on a pending detile batch.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::sharded::Sharded;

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
// sharded across threads so 5 `tex-make` + 6 recording threads do not bounce cache lines.
pub(super) static HITS: Sharded = Sharded::new();
pub(super) static MISS_ABSENT: Sharded = Sharded::new();
pub(super) static MISS_VIEW: Sharded = Sharded::new();
pub(super) static MISS_DESC: Sharded = Sharded::new();
pub(super) static MISS_STALE: Sharded = Sharded::new();
pub(super) static MISS_REWRITTEN: Sharded = Sharded::new();
pub(super) static MISS_OWNER: Sharded = Sharded::new();
pub(super) static MISS_EVICTED: Sharded = Sharded::new();
pub(super) static MISS_PENDING: Sharded = Sharded::new();

static REGISTERED: AtomicU8 = AtomicU8::new(0);

#[cold]
fn register_provider() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(cache_fields);
        REGISTERED.store(1, Relaxed);
    });
}

#[inline]
pub(super) fn cache_miss(which: &Sharded) {
    if REGISTERED.load(Relaxed) == 0 {
        register_provider();
    }
    which.add(1);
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
        out.push((format!("placed_cache.{name}"), v.get()));
    }
}
