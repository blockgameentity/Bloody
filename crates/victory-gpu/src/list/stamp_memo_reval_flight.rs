//! Bounded single-flight deduplication for `vram_tiles::keep_whole` inside
//! `stamp_memo_address::revalidate_host`.
//!
//! Live audit (`r200-w12-rt-warm/run-1-1.log`):
//! 97 `stamp_stall` warnings fired in `phase="memo revalidate"`, 76 of them in
//! `wchan=hrtimer_nanosleep` (`syscall=230`) and 15 in `wchan=__futex_wait`.
//! All 5 job threads concurrently called `vram_tiles::keep_whole` on the same
//! mixed `cpu_fault_quarantine` / `cooling` views (e.g. `0x730b130000`, 3.27 MB),
//! piling into `demote_overlapping_held` -> `tile.gate` + `vkWaitSemaphores`.
//!
//! This table ensures at most ONE thread runs `keep_whole(target, len)` for a
//! given `(target, len)` at a time; concurrent followers wait on a bounded
//! `parking_lot::Condvar` (`VICTORY_REVAL_FLIGHT_WAIT_MS`, default 5 ms; `0` =
//! non-blocking fallback) and never stack duplicate demote/GPU-wait calls.
//! Escape hatch: `VICTORY_REVAL_SINGLEFLIGHT=0|off|false`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

const SLOTS: usize = 64;

#[derive(Default)]
struct FlightState {
    active: bool,
    target: u64,
    len: u64,
    epoch: u64,
}

#[repr(align(64))]
struct Slot {
    state: Mutex<FlightState>,
    cv: Condvar,
}

static TABLE: [Slot; SLOTS] = [const {
    Slot {
        state: Mutex::new(FlightState { active: false, target: 0, len: 0, epoch: 0 }),
        cv: Condvar::new(),
    }
}; SLOTS];

static LEADERS: AtomicU64 = AtomicU64::new(0);
static JOINED: AtomicU64 = AtomicU64::new(0);
static TIMED_OUT: AtomicU64 = AtomicU64::new(0);
static COLLISIONS: AtomicU64 = AtomicU64::new(0);
static WINDOW_BDA_SKIPS: AtomicU64 = AtomicU64::new(0);
static MOVED_SKIPS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let off = std::env::var("VICTORY_REVAL_SINGLEFLIGHT")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"));
    let on = !off;
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
fn wait_bound() -> Duration {
    static MS: AtomicU64 = AtomicU64::new(u64::MAX);
    let v = MS.load(Relaxed);
    let ms = if v != u64::MAX { v } else { init_wait_ms(&MS) };
    Duration::from_millis(ms)
}

#[cold]
fn init_wait_ms(slot: &AtomicU64) -> u64 {
    let ms = std::env::var("VICTORY_REVAL_FLIGHT_WAIT_MS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(5);
    slot.store(ms, Relaxed);
    ms
}

#[inline]
fn slot_idx(target: u64, len: u64) -> usize {
    let h = target.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ len.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h >> 58) as usize & (SLOTS - 1)
}

#[inline]
pub(super) fn note_window_bda_skip() {
    WINDOW_BDA_SKIPS.fetch_add(1, Relaxed);
}

#[inline]
pub(super) fn note_moved_skip() {
    MOVED_SKIPS.fetch_add(1, Relaxed);
}

struct LeaderGuard<'a> {
    slot: &'a Slot,
}

impl Drop for LeaderGuard<'_> {
    fn drop(&mut self) {
        let mut s = self.slot.state.lock();
        s.active = false;
        s.target = 0;
        s.len = 0;
        s.epoch = s.epoch.wrapping_add(1);
        self.slot.cv.notify_all();
    }
}

/// Runs `f` as the single-flight leader for `(target, len)`, or waits up to `bound`
/// for the active leader covering the exact same `(target, len)` to finish.
pub(super) fn run_or_wait_with(
    target: u64,
    len: u64,
    bound: Duration,
    f: impl FnOnce(),
) -> bool {
    let slot = &TABLE[slot_idx(target, len)];
    let wait_epoch = {
        let mut s = slot.state.lock();
        if !s.active {
            s.active = true;
            s.target = target;
            s.len = len;
            None
        } else if s.target == target && s.len == len {
            Some(s.epoch)
        } else {
            COLLISIONS.fetch_add(1, Relaxed);
            drop(s);
            f();
            return true;
        }
    };

    if let Some(start_epoch) = wait_epoch {
        JOINED.fetch_add(1, Relaxed);
        if bound.is_zero() {
            TIMED_OUT.fetch_add(1, Relaxed);
            return false;
        }
        let deadline = Instant::now() + bound;
        let mut s = slot.state.lock();
        while s.active && s.target == target && s.len == len && s.epoch == start_epoch {
            if slot.cv.wait_until(&mut s, deadline).timed_out()
                && s.active
                && s.target == target
                && s.len == len
                && s.epoch == start_epoch
            {
                TIMED_OUT.fetch_add(1, Relaxed);
                return false;
            }
        }
        return true;
    }

    LEADERS.fetch_add(1, Relaxed);
    let _guard = LeaderGuard { slot };
    f();
    true
}

#[inline]
pub(super) fn run_or_wait(target: u64, len: u64, f: impl FnOnce()) -> bool {
    if !enabled() {
        f();
        return true;
    }
    run_or_wait_with(target, len, wait_bound(), f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, atomic::AtomicUsize};

    #[test]
    fn concurrent_followers_share_one_leader_and_skip_duplicate_work() {
        let target = 0x730b_1300_0000_u64;
        let len = 3_274_036_u64;
        let runs = Arc::new(AtomicUsize::new(0));
        let ok = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(std::sync::Barrier::new(5));
        let mut handles = Vec::new();
        for _ in 0..5 {
            let runs = runs.clone();
            let ok = ok.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                if run_or_wait_with(target, len, Duration::from_millis(200), || {
                    runs.fetch_add(1, Relaxed);
                    std::thread::sleep(Duration::from_millis(15));
                }) {
                    ok.fetch_add(1, Relaxed);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(runs.load(Relaxed), 1, "only one leader should execute keep_whole");
        assert_eq!(ok.load(Relaxed), 5, "all followers should wake cleanly");
    }

    #[test]
    fn follower_times_out_cleanly_when_leader_is_slow() {
        let target = 0x7319_fa04_0000_u64;
        let len = 654_720_u64;
        let started = Arc::new(AtomicU8::new(0));
        let done = Arc::new(AtomicU8::new(0));
        let (s2, d2) = (started.clone(), done.clone());
        let leader = std::thread::spawn(move || {
            run_or_wait_with(target, len, Duration::from_millis(200), move || {
                s2.store(1, Relaxed);
                while d2.load(Relaxed) == 0 {
                    std::thread::sleep(Duration::from_millis(2));
                }
            });
        });
        while started.load(Relaxed) == 0 { std::thread::yield_now(); }
        let t0 = Instant::now();
        let res = run_or_wait_with(target, len, Duration::from_millis(10), || panic!("follower must not run closure"));
        assert!(!res, "timed-out follower must return false");
        assert!(t0.elapsed() < Duration::from_millis(100));
        done.store(1, Relaxed);
        leader.join().unwrap();
    }

    #[test]
    fn zero_bound_follower_returns_immediately() {
        let target = 0x7399_c7bb_8000_u64;
        let len = 2_097_152_u64;
        let started = Arc::new(AtomicU8::new(0));
        let done = Arc::new(AtomicU8::new(0));
        let (s2, d2) = (started.clone(), done.clone());
        let leader = std::thread::spawn(move || {
            run_or_wait_with(target, len, Duration::from_millis(200), move || {
                s2.store(1, Relaxed);
                while d2.load(Relaxed) == 0 {
                    std::thread::sleep(Duration::from_millis(2));
                }
            });
        });
        while started.load(Relaxed) == 0 { std::thread::yield_now(); }
        assert!(!run_or_wait_with(target, len, Duration::ZERO, || panic!("must not run")));
        done.store(1, Relaxed);
        leader.join().unwrap();
    }
}
