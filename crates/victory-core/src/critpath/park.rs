//! `VICTORY_FENCE_SPIN_PARK` (default off): a title thread that spins on one of our fences with `Sleep(0)` sleeps on a futex
//! the fence writers wake, instead of burning a core (and a trampoline call every 0.3 us).
//!
//! The title's fence wait (`game_scarlett_master.exe+0x4fb0ad0`) re-reads the counter, calls `Sleep(0)`, and loops until
//! the counter reaches its target. [`super::spin_call`] sees every such call; after [`PARK_AFTER`] calls from one site with
//! the same address and target, at an address registered here (a fence's own value, [`register`]), the call parks on
//! [`EPOCH`] instead of returning at once. Every write to a fence value or a label ([`published`], from
//! `critpath::value_write`) bumps the epoch and wakes the parked threads.
//!
//! **No lost wake.** A call compares against the epoch read at the *previous* call's entry, not its own: the title read the
//! counter after that previous call returned, so a write the title missed was made after that entry and has moved the
//! epoch already; `FUTEX_WAIT` on the old value then returns at once (`EAGAIN`). The writer bumps, then reads the waiter
//! count (both `SeqCst`), the parker counts itself, then lets the kernel compare, so one of the two sees the other. The
//! timeout ([`timeout_us`], default 1 ms) bounds a write nobody announced (the title writing the counter itself), and a
//! wake for another fence only makes the loop re-read its counter: the same as the `Sleep(0)` it replaces. Nothing here
//! dereferences the title's words: an address that is not a registered fence never parks.

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::{Relaxed, SeqCst}};

use parking_lot::RwLock;

/// Calls of one run at one registered address before the first park.
pub const PARK_AFTER: u64 = 16;

/// 0 undecided, 1 off, 2 on.
static MODE: AtomicU8 = AtomicU8::new(0);
static TIMEOUT_US: AtomicU32 = AtomicU32::new(1000);
/// Bumped by every announced write.
static EPOCH: AtomicU32 = AtomicU32::new(0);
/// Threads inside a futex wait.
static WAITERS: AtomicU32 = AtomicU32::new(0);
/// Addresses of live fence values, sorted.
static FENCES: RwLock<Vec<u64>> = RwLock::new(Vec::new());

static PARKS: AtomicU64 = AtomicU64::new(0);
static WAKES: AtomicU64 = AtomicU64::new(0);
static STALE: AtomicU64 = AtomicU64::new(0);
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static PARK_NS: AtomicU64 = AtomicU64::new(0);

/// Reads `VICTORY_FENCE_SPIN_PARK` (unset, `0`, `off` = off; anything else on) and `VICTORY_FENCE_SPIN_PARK_US` once. Call
/// it at import binding, on an ordinary stack; before it, and off Linux/glibc, [`enabled`] is false.
pub fn decide() -> bool {
    if MODE.load(Relaxed) == 0 {
        let on = cfg!(all(target_os = "linux", target_env = "gnu")) && std::env::var("VICTORY_FENCE_SPIN_PARK").is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off"));
        if let Some(us) = std::env::var("VICTORY_FENCE_SPIN_PARK_US").ok().and_then(|v| v.trim().parse::<u32>().ok()) {
            TIMEOUT_US.store(us.clamp(50, 100_000), Relaxed);
        }
        MODE.store(if on { 2 } else { 1 }, Relaxed);
    }
    enabled()
}

/// Whether spinning calls may park (one relaxed load).
#[inline]
pub fn enabled() -> bool {
    MODE.load(Relaxed) == 2
}

/// The longest one park lasts.
pub fn timeout_us() -> u32 {
    TIMEOUT_US.load(Relaxed)
}

/// The epoch now (0 while parking is off).
#[inline]
pub fn epoch() -> u32 {
    if enabled() { EPOCH.load(SeqCst) } else { 0 }
}

/// Makes `addr` (a fence's value) an address a spinning thread may park on.
pub fn register(addr: u64) {
    if enabled() {
        let mut v = FENCES.write();
        if let Err(i) = v.binary_search(&addr) {
            v.insert(i, addr);
        }
    }
}

/// The fence at `addr` is gone.
pub fn unregister(addr: u64) {
    if enabled() {
        let mut v = FENCES.write();
        if let Ok(i) = v.binary_search(&addr) {
            v.remove(i);
        }
    }
}

fn registered(addr: u64) -> bool {
    FENCES.read().binary_search(&addr).is_ok()
}

/// A write to a fence value or a label was made: wakes the parked threads.
#[inline]
pub fn published() {
    if enabled() {
        EPOCH.fetch_add(1, SeqCst);
        if WAITERS.load(SeqCst) > 0 {
            futex(Op::Wake);
        }
    }
}

/// One call of a spin run: parks when the run is long enough and polls a registered fence. `before` is the epoch at the
/// previous call's entry (the one to wait on), `now` the epoch at this call's. Returns whether it waited.
pub fn park_call(addr: u64, calls: u64, before: u32, now: u32) -> bool {
    if calls < PARK_AFTER || before != now || !registered(addr) {
        return false;
    }
    PARKS.fetch_add(1, Relaxed);
    let started = std::time::Instant::now();
    WAITERS.fetch_add(1, SeqCst);
    let r = futex(Op::Wait { expected: before, timeout_us: timeout_us() });
    WAITERS.fetch_sub(1, SeqCst);
    PARK_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    match r {
        Woke::Woken => WAKES.fetch_add(1, Relaxed),
        Woke::Stale => STALE.fetch_add(1, Relaxed),
        Woke::TimedOut => TIMEOUTS.fetch_add(1, Relaxed),
    };
    true
}

/// `(name, value)` of the park counters (`fence.spin_park_*` in `counters-*.json`).
pub fn counts() -> [(&'static str, u64); 5] {
    [
        ("spin_parks", PARKS.load(Relaxed)),
        ("spin_park_wakes", WAKES.load(Relaxed)),
        ("spin_park_stale", STALE.load(Relaxed)),
        ("spin_park_timeouts", TIMEOUTS.load(Relaxed)),
        ("spin_park_us", PARK_NS.load(Relaxed) / 1000),
    ]
}

#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
enum Op {
    Wait { expected: u32, timeout_us: u32 },
    Wake,
}

#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
enum Woke {
    Woken,
    /// The epoch had moved already.
    Stale,
    TimedOut,
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn futex(op: Op) -> Woke {
    let word = EPOCH.as_ptr();
    match op {
        Op::Wake => {
            // SAFETY: `FUTEX_WAKE` on a live static word.
            unsafe { libc::syscall(libc::SYS_futex, word, libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG, i32::MAX) };
            Woke::Woken
        }
        Op::Wait { expected, timeout_us } => {
            let ts = libc::timespec { tv_sec: i64::from(timeout_us / 1_000_000), tv_nsec: i64::from(timeout_us % 1_000_000) * 1000 };
            // SAFETY: `FUTEX_WAIT` on a live static word, a relative timeout that outlives the call.
            let r = unsafe { libc::syscall(libc::SYS_futex, word, libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG, expected, &ts as *const libc::timespec) };
            if r == 0 {
                return Woke::Woken;
            }
            match std::io::Error::last_os_error().raw_os_error() {
                Some(libc::EAGAIN) => Woke::Stale,
                Some(libc::ETIMEDOUT) => Woke::TimedOut,
                // EINTR: a signal; the loop reads its counter again.
                _ => Woke::Woken,
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn futex(_: Op) -> Woke {
    Woke::TimedOut
}

#[cfg(test)]
mod tests;
