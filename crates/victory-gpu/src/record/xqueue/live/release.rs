//! How long a hold's end waits for the release worker (`xqueue.release_*`): a hold ends (a writer issued, the
//! poll, a call), and the held submission is issued by the one `xqueue-release` thread, which may be
//! inside another submission's slot wait. `release_busy_*` counts the endings that found it there.

use super::*;

/// A hold ended at this `mono::ns` and no worker has picked the released work up yet (0 = none); the
/// worker's pick-up delay is the lag between a hold ending and the held submission being issued.
static RELEASE_AT: AtomicU64 = AtomicU64::new(0);
static RELEASE_N: AtomicU64 = AtomicU64::new(0);
static RELEASE_LAG_US: AtomicU64 = AtomicU64::new(0);
static RELEASE_LAG_MAX_US: AtomicU64 = AtomicU64::new(0);
/// The release worker is inside a ticket it is issuing (or a callback it runs).
pub(super) static WORKER_BUSY: AtomicBool = AtomicBool::new(false);
/// The ending in `RELEASE_AT` found the worker busy; endings that did, and their lag.
static RELEASE_BUSY: AtomicBool = AtomicBool::new(false);
static RELEASE_BUSY_N: AtomicU64 = AtomicU64::new(0);
static RELEASE_BUSY_LAG_US: AtomicU64 = AtomicU64::new(0);

/// A hold ended just now: the release worker's pick-up delay starts.
pub(super) fn released_now() {
    if RELEASE_AT.compare_exchange(0, crate::mono::ns(), Relaxed, Relaxed).is_ok() {
        RELEASE_BUSY.store(WORKER_BUSY.load(Relaxed), Relaxed);
    }
}

/// The release worker picked work up: the delay since a hold ended, once per ending.
pub(super) fn picked_up() {
    let at = RELEASE_AT.swap(0, Relaxed);
    if at != 0 {
        let us = crate::mono::ns().saturating_sub(at) / 1000;
        RELEASE_N.fetch_add(1, Relaxed);
        RELEASE_LAG_US.fetch_add(us, Relaxed);
        RELEASE_LAG_MAX_US.fetch_max(us, Relaxed);
        if RELEASE_BUSY.load(Relaxed) {
            RELEASE_BUSY_N.fetch_add(1, Relaxed);
            RELEASE_BUSY_LAG_US.fetch_add(us, Relaxed);
        }
    }
}

pub(super) fn counts() -> [(&'static str, u64); 5] {
    [
        ("release_n", RELEASE_N.load(Relaxed)),
        ("release_lag_us", RELEASE_LAG_US.load(Relaxed)),
        ("release_lag_max_us", RELEASE_LAG_MAX_US.load(Relaxed)),
        ("release_busy_n", RELEASE_BUSY_N.load(Relaxed)),
        ("release_busy_lag_us", RELEASE_BUSY_LAG_US.load(Relaxed)),
    ]
}
