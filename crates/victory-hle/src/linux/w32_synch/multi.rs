//! `WaitForMultipleObjects` without a sleep loop: a waiter parks on one global
//! condition variable and every signal (`SetEvent`, `ReleaseMutex`,
//! `ReleaseSemaphore`) bumps its epoch, so a wake costs a futex round trip
//! instead of up to 1 ms of `thread::sleep` polling (which also costs the
//! timer slack). Off until a live A/B: `VICTORY_WAIT_WAKE=1` turns it on (default = the old polling).

use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use super::{Deadline, WAIT_OBJECT_0, WAIT_TIMEOUT, Waitable};

static EPOCH: Mutex<u64> = Mutex::new(0);
static CHANGED: Condvar = Condvar::new();
/// Threads inside [`wait`]: a signal with nobody there costs one load.
static WAITERS: AtomicU32 = AtomicU32::new(0);
/// Longest park without a wake: a signal that reached an object some other way
/// (not through the three notify sites) is still seen within this.
const SAFETY_SLICE: Duration = Duration::from_millis(20);

#[inline]
pub(super) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init(flag: &AtomicU8) -> bool {
        let on = std::env::var("VICTORY_WAIT_WAKE").is_ok_and(|v| v == "1");
        flag.store(if on { 1 } else { 2 }, Ordering::Relaxed);
        on
    }
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => init(&ON),
    }
}

/// Called by every signaller after it changed an object (state lock may be held).
#[inline]
pub(super) fn wake() {
    if WAITERS.load(Ordering::SeqCst) > 0 {
        *EPOCH.lock() += 1;
        CHANGED.notify_all();
    }
}

/// The index (any) or `0` (all) of the first ready object, taking what toggles.
fn try_once(objects: &[&'static Waitable], all: bool) -> Option<u32> {
    if all {
        let ready = objects.iter().all(|o| Waitable::ready(&o.state.lock()));
        if !ready {
            return None;
        }
        for o in objects {
            let mut state = o.state.lock();
            if Waitable::toggles(&state) {
                Waitable::take(&mut state);
                o.sync_hint(&state);
            }
        }
        return Some(WAIT_OBJECT_0);
    }
    for (index, o) in objects.iter().enumerate() {
        let mut state = o.state.lock();
        if Waitable::ready(&state) {
            if Waitable::toggles(&state) {
                Waitable::take(&mut state);
                o.sync_hint(&state);
            }
            return Some(WAIT_OBJECT_0 + index as u32);
        }
    }
    None
}

pub(super) fn wait(objects: &[&'static Waitable], all: bool, milliseconds: u32, infinite: u32) -> u32 {
    if let Some(r) = try_once(objects, all) {
        return r;
    }
    if milliseconds == 0 {
        return WAIT_TIMEOUT;
    }
    let deadline = (milliseconds != infinite).then(|| Deadline::after(milliseconds));
    WAITERS.fetch_add(1, Ordering::SeqCst);
    let result = loop {
        let seen = *EPOCH.lock();
        if let Some(r) = try_once(objects, all) {
            break r;
        }
        let slice = match &deadline {
            None => SAFETY_SLICE,
            Some(d) => match d.left() {
                None => break WAIT_TIMEOUT,
                Some(left) => left.min(SAFETY_SLICE),
            },
        };
        let mut epoch = EPOCH.lock();
        if *epoch == seen {
            CHANGED.wait_for(&mut epoch, slice);
        }
    };
    WAITERS.fetch_sub(1, Ordering::SeqCst);
    result
}
