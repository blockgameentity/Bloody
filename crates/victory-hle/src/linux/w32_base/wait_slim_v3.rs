//! `VICTORY_WAIT_SLIM_V3=1` (default OFF): adaptive `PAUSE -> yield -> sustained PAUSE/yield`
//! backoff for `Sleep(0)` (`yield_or_backoff`), eliminating blind `__sched_yield`
//! hammer-spinning on value-wait loops (e.g. `guest-19`: 114.8M calls in
//! `r200-w9-shaders-19-safe`) WITHOUT introducing blind `clock_nanosleep` stalls
//! (`r200-w9-shaders-19`: old 200 us `std::thread::sleep` caused `39.32 ms/f` Sleep
//! latency, 249 us avg, 306 ms max!).
//!
//! When `override_max_us > 0` (explicit `VICTORY_SLEEP0_BACKOFF=<us>`), sustained
//! spins after `PAUSE_ITERS + YIELD_ITERS` cap any park at `<= MAX_PARK_US` (25 us)
//! on a wakeable `parking_lot::Condvar` notified by [`notify_value_write`].
//! When `override_max_us == 0` (default `VICTORY_WAIT_SLIM_V3=1`), `Sleep(0)` NEVER
//! calls `clock_nanosleep`: it executes user-space `PAUSE` bursts with one periodic
//! `yield_now()` every [`SUSTAINED_YIELD_STRIDE`] calls (cutting syscalls >93% while
//! keeping fence-publication wakeup latency `< 4 us`).
//!
//! Portable across Linux and Windows. No shader cache key change.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::{Relaxed, SeqCst}};
use std::sync::{Once, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

/// First `PAUSE_ITERS` consecutive calls spin with CPU `PAUSE` hints (zero syscalls).
pub(super) const PAUSE_ITERS: u32 = 32;
/// Next `YIELD_ITERS` consecutive calls yield once to let runnable siblings proceed.
pub(super) const YIELD_ITERS: u32 = 32;
/// Idle gap after which a thread's spin streak resets back to Tier 1 `PAUSE`.
pub(super) const RESET_GAP_NS: u64 = 500_000;
/// Hard cap on any wakeable backoff sleep (us) when explicitly requested.
pub(super) const MAX_PARK_US: u64 = 25;
/// Pause hints per sustained Tier 3 user-space backoff (~1-3 us on Zen/Core).
pub(super) const SUSTAINED_PAUSE: u32 = 64;
/// In sustained Tier 3 without wakeable parking, yield once every `N` calls (>93% syscall cut).
pub(super) const SUSTAINED_YIELD_STRIDE: u32 = 16;
/// Thread-local batch threshold before flushing `calls`/`paused` to global atomics.
const FLUSH_BATCH: u64 = 64;

static YIELD_CALLS: AtomicU64 = AtomicU64::new(0);
static YIELD_PAUSED: AtomicU64 = AtomicU64::new(0);
static YIELD_PARKED: AtomicU64 = AtomicU64::new(0);

/// Wakeable fence/value-write hub (`parking_lot` only, zero missed wakes via SeqCst epoch).
static WAKE_EPOCH: AtomicU64 = AtomicU64::new(0);
static WAKE_WAITERS: AtomicU32 = AtomicU32::new(0);
static WAKE_LOCK: Mutex<()> = Mutex::new(());
static WAKE_CV: Condvar = Condvar::new();

/// Announces a fence publication or value write to wake any thread inside [`park_wakeable`].
#[inline]
#[allow(dead_code)]
pub(super) fn notify_value_write() {
    WAKE_EPOCH.fetch_add(1, SeqCst);
    if WAKE_WAITERS.load(SeqCst) > 0 {
        let _g = WAKE_LOCK.lock();
        WAKE_CV.notify_all();
    }
}

/// Parses `VICTORY_WAIT_SLIM_V3`: default OFF; `1|on|true` (trimmed, ASCII
/// case-insensitive) enables.
pub(super) fn parse_enabled(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

static ENABLED: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init_enabled() -> bool {
    let on = parse_enabled(std::env::var("VICTORY_WAIT_SLIM_V3").ok().as_deref());
    ENABLED.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        register_counters();
    }
    on
}

/// Whether `VICTORY_WAIT_SLIM_V3` is enabled (cached `AtomicU8`).
#[inline]
pub(super) fn enabled() -> bool {
    match ENABLED.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(),
    }
}

#[cold]
fn register_counters() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| victory_gpu::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("wait_slim_v3.yield_calls".to_owned(), YIELD_CALLS.load(Relaxed)));
    out.push(("wait_slim_v3.yield_paused".to_owned(), YIELD_PAUSED.load(Relaxed)));
    out.push(("wait_slim_v3.yield_parked".to_owned(), YIELD_PARKED.load(Relaxed)));
}

#[inline]
fn now_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let elapsed = EPOCH.get_or_init(Instant::now).elapsed();
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

#[inline]
fn pause_count(streak: u32) -> u32 {
    1u32 << (streak / 8).min(3)
}

#[inline]
fn park_us(park_step: u32, max_park_us: u64) -> u64 {
    let raw = match park_step {
        0..=3 => 5,
        4..=11 => 10,
        _ => MAX_PARK_US,
    };
    raw.min(max_park_us.clamp(1, MAX_PARK_US))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
    /// Emit `n` CPU `PAUSE` hints (zero syscalls, zero sleep).
    Pause(u32),
    /// Perform one OS thread yield (`sched_yield` / `SwitchToThread`).
    Yield,
    /// Capped wakeable wait in microseconds (only when `override_max_us > 0`
    /// and after `PAUSE_ITERS + YIELD_ITERS` consecutive calls).
    Park(u64),
}

#[derive(Clone, Copy, Default)]
pub(super) struct State {
    streak: u32,
    burst_start_ns: u64,
    last_ns: u64,
    last_wake_epoch: u64,
    last_fence_epoch: u32,
    pending_calls: u64,
    pending_paused: u64,
    pending_parked: u64,
}

impl State {
    /// Computes the next backoff action using `now` lazily so Tier 1 `PAUSE`
    /// iterations 2..=`PAUSE_ITERS` avoid clock reads altogether.
    ///
    /// `max_park_us == 0` disables sleeping completely (sustained `PAUSE` with
    /// periodic `Yield` every [`SUSTAINED_YIELD_STRIDE`] calls).
    /// `max_park_us > 0` enables wakeable parking capped to [`MAX_PARK_US`] (25 us)
    /// strictly after `PAUSE_ITERS + YIELD_ITERS` consecutive calls.
    #[inline]
    pub(super) fn step_with<F: FnOnce() -> u64>(&mut self, now_fn: F, max_park_us: u64) -> Action {
        if self.streak == 0 {
            let now = now_fn();
            self.streak = 1;
            self.burst_start_ns = now;
            self.last_ns = now;
            return Action::Pause(1);
        }
        if self.streak < PAUSE_ITERS {
            self.streak += 1;
            return Action::Pause(pause_count(self.streak));
        }
        let now = now_fn();
        let ref_ns = if self.streak == PAUSE_ITERS {
            self.burst_start_ns
        } else {
            self.last_ns
        };
        if now.saturating_sub(ref_ns) > RESET_GAP_NS {
            self.streak = 1;
            self.burst_start_ns = now;
            self.last_ns = now;
            return Action::Pause(1);
        }
        self.streak = self.streak.saturating_add(1);
        self.last_ns = now;
        if self.streak <= PAUSE_ITERS + YIELD_ITERS {
            Action::Yield
        } else if max_park_us > 0 {
            Action::Park(park_us(self.streak - PAUSE_ITERS - YIELD_ITERS - 1, max_park_us))
        } else {
            let sustained = self.streak - PAUSE_ITERS - YIELD_ITERS - 1;
            if sustained % SUSTAINED_YIELD_STRIDE == SUSTAINED_YIELD_STRIDE - 1 {
                Action::Yield
            } else {
                Action::Pause(SUSTAINED_PAUSE)
            }
        }
    }

    #[inline]
    fn flush(&mut self) {
        if self.pending_calls != 0 {
            YIELD_CALLS.fetch_add(self.pending_calls, Relaxed);
            self.pending_calls = 0;
        }
        if self.pending_paused != 0 {
            YIELD_PAUSED.fetch_add(self.pending_paused, Relaxed);
            self.pending_paused = 0;
        }
        if self.pending_parked != 0 {
            YIELD_PARKED.fetch_add(self.pending_parked, Relaxed);
            self.pending_parked = 0;
        }
    }
}

struct TlsState(Cell<State>);

impl Drop for TlsState {
    fn drop(&mut self) {
        let mut st = self.0.get();
        st.flush();
        self.0.set(st);
    }
}

thread_local! {
    static THREAD_STATE: TlsState = const {
        TlsState(Cell::new(State {
            streak: 0,
            burst_start_ns: 0,
            last_ns: 0,
            last_wake_epoch: 0,
            last_fence_epoch: 0,
            pending_calls: 0,
            pending_paused: 0,
            pending_parked: 0,
        }))
    };
}

#[inline]
fn cpu_pause(n: u32) {
    for _ in 0..n {
        #[cfg(target_arch = "x86_64")]
        core::arch::x86_64::_mm_pause();
        #[cfg(not(target_arch = "x86_64"))]
        std::hint::spin_loop();
    }
}

/// Waits up to `us` microseconds (`<= MAX_PARK_US`), returning immediately if
/// [`notify_value_write`] bumped `WAKE_EPOCH` since `seen_epoch`.
#[inline]
fn park_wakeable(seen_epoch: u64, us: u64) {
    if WAKE_EPOCH.load(SeqCst) != seen_epoch {
        return;
    }
    let timeout = Duration::from_micros(us.clamp(1, MAX_PARK_US));
    WAKE_WAITERS.fetch_add(1, SeqCst);
    let mut g = WAKE_LOCK.lock();
    if WAKE_EPOCH.load(SeqCst) == seen_epoch {
        let _ = WAKE_CV.wait_for(&mut g, timeout);
    }
    drop(g);
    WAKE_WAITERS.fetch_sub(1, SeqCst);
}

/// Adaptive `Sleep(0)` backoff when `VICTORY_WAIT_SLIM_V3=1`.
/// `override_max_us`: if `0`, never sleeps (uses `PAUSE` + periodic `Yield` only);
/// if `> 0`, allows wakeable `Condvar` parking capped at `<= MAX_PARK_US` (25 us)
/// after `PAUSE_ITERS + YIELD_ITERS` consecutive calls.
#[inline]
pub(super) fn yield_or_backoff(override_max_us: u64) {
    let max_park_us = if override_max_us > 0 {
        override_max_us.min(MAX_PARK_US)
    } else {
        0
    };
    let (action, seen_wake) = THREAD_STATE.with(|tls| {
        let mut st = tls.0.get();
        let fence_on = victory_core::critpath::park::enabled();
        let cur_fence = if fence_on {
            victory_core::critpath::park::epoch()
        } else {
            0
        };
        let cur_wake = if max_park_us > 0 {
            WAKE_EPOCH.load(SeqCst)
        } else {
            0
        };
        // Reset immediately when a fence publication or value write landed.
        if (fence_on && cur_fence != st.last_fence_epoch)
            || (max_park_us > 0 && st.streak > PAUSE_ITERS && cur_wake != st.last_wake_epoch)
        {
            st.streak = 0;
        }
        st.last_fence_epoch = cur_fence;
        st.last_wake_epoch = cur_wake;
        let action = st.step_with(now_ns, max_park_us);
        st.pending_calls += 1;
        match action {
            Action::Pause(_) => {
                st.pending_paused += 1;
                if st.pending_calls >= FLUSH_BATCH {
                    st.flush();
                }
            }
            Action::Yield => {
                if st.pending_calls >= FLUSH_BATCH {
                    st.flush();
                }
            }
            Action::Park(_) => {
                st.pending_parked += 1;
                st.flush();
            }
        }
        tls.0.set(st);
        (action, cur_wake)
    });
    match action {
        Action::Pause(n) => cpu_pause(n),
        Action::Yield => std::thread::yield_now(),
        Action::Park(us) => {
            park_wakeable(seen_wake, us);
            THREAD_STATE.with(|tls| {
                let mut st = tls.0.get();
                st.last_ns = now_ns();
                tls.0.set(st);
            });
        }
    }
}

#[cfg(test)]
pub(super) fn flush_current_thread_counters() {
    THREAD_STATE.with(|tls| {
        let mut st = tls.0.get();
        st.flush();
        tls.0.set(st);
    });
}

#[cfg(test)]
#[path = "wait_slim_v3_tests.rs"]
mod tests;
