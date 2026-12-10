//! A blocked `SetEventOnCompletion(value, NULL)` parks on a condition variable
//! that every fence write notifies, instead of `thread::sleep(1 ms)` polling
//! (up to 1 ms plus timer slack per blocking wait). Off until a live A/B: `VICTORY_WAIT_WAKE=1`
//! turns it on (default = the old polling). The park is bounded (2 ms)
//! so a value written straight into the fence's memory by something that does not notify is seen.

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

static EPOCH: Mutex<u64> = Mutex::new(0);
static CHANGED: Condvar = Condvar::new();
static WAITERS: AtomicU32 = AtomicU32::new(0);

#[cfg(not(windows))]
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WAIT_WAKE").is_ok_and(|v| v == "1"))
}

/// A fence value moved: wake the parked waiters.
#[inline]
pub(super) fn notify() {
    if WAITERS.load(Ordering::SeqCst) > 0 {
        *EPOCH.lock() += 1;
        CHANGED.notify_all();
    }
}

/// Parks until a fence notifies (or 2 ms pass; 1 ms of sleep when disabled).
#[cfg(not(windows))]
pub(super) fn park(fence: &super::Fence, value: u64) {
    if !enabled() {
        std::thread::sleep(Duration::from_millis(1));
        return;
    }
    WAITERS.fetch_add(1, Ordering::SeqCst);
    let seen = *EPOCH.lock();
    if fence.value.load(Ordering::Acquire) < value {
        let mut epoch = EPOCH.lock();
        if *epoch == seen {
            CHANGED.wait_for(&mut epoch, Duration::from_millis(2));
        }
    }
    WAITERS.fetch_sub(1, Ordering::SeqCst);
}
