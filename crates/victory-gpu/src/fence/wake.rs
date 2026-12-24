//! A blocked `SetEventOnCompletion(value, NULL)` parks on a condition variable
//! that every fence write notifies, instead of `thread::sleep(1 ms)` polling
//! (up to 1 ms plus timer slack per blocking wait). On by default
//! (`VICTORY_WAIT_WAKE=0` opts back into 1 ms polling). The park is bounded
//! (1 ms) so a value written straight into the fence's memory by something that
//! does not notify is still seen at least as quickly as the old poll.

use std::sync::atomic::{AtomicU32, Ordering, fence};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

static EPOCH: Mutex<u64> = Mutex::new(0);
static CHANGED: Condvar = Condvar::new();
static WAITERS: AtomicU32 = AtomicU32::new(0);

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_WAIT_WAKE").is_ok_and(|v| v.trim() == "0"))
}

/// A fence value moved: wake the parked waiters.
#[inline]
pub(super) fn notify() {
    // Full barrier paired with `WAITERS.fetch_add(1, SeqCst)` in `park`:
    // ensures the preceding Release write to `fence.value` is visible before
    // we decide no waiter is parked (prevents lost wakeups on weakly ordered CPUs).
    fence(Ordering::SeqCst);
    if WAITERS.load(Ordering::Relaxed) > 0 {
        let mut epoch = EPOCH.lock();
        *epoch = epoch.wrapping_add(1);
        drop(epoch);
        CHANGED.notify_all();
    }
}

/// Parks until a fence notifies (or 1 ms passes; 1 ms of sleep when disabled).
pub(super) fn park(fence: &super::Fence, value: u64) {
    if !enabled() {
        std::thread::sleep(Duration::from_millis(1));
        return;
    }
    WAITERS.fetch_add(1, Ordering::SeqCst);
    {
        let mut epoch = EPOCH.lock();
        if fence.value.load(Ordering::Acquire) < value {
            CHANGED.wait_for(&mut epoch, Duration::from_millis(1));
        }
    }
    WAITERS.fetch_sub(1, Ordering::SeqCst);
}
