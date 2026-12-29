//! `VICTORY_WAIT_SLIM_V3=1` (default OFF): adaptive `PAUSE -> yield -> short park`
//! backoff for `Sleep(0)` (`yield_or_backoff`), eliminating blind `__sched_yield`
//! hammer-spinning on value-wait loops (e.g. `guest-19`: 43.7% of all samples in
//! `yield_or_backoff -> __sched_yield` in `r200-w8-shaders-14`).
//!
//! Portable across Linux and Windows. No shader cache key change.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Once, OnceLock};
use std::time::{Duration, Instant};

/// First `PAUSE_ITERS` consecutive calls spin with CPU `PAUSE` hints (zero syscalls).
pub(super) const PAUSE_ITERS: u32 = 32;
/// Next `YIELD_ITERS` consecutive calls yield once to let runnable siblings proceed.
pub(super) const YIELD_ITERS: u32 = 2;
/// Idle gap after which a thread's spin streak resets back to Tier 1 `PAUSE`.
pub(super) const RESET_GAP_NS: u64 = 500_000;
/// Default max short-park sleep duration (us) for sustained value-wait spins.
pub(super) const DEFAULT_MAX_PARK_US: u64 = 200;
/// Thread-local batch threshold before flushing `calls`/`paused` to global atomics.
const FLUSH_BATCH: u64 = 64;

static YIELD_CALLS: AtomicU64 = AtomicU64::new(0);
static YIELD_PAUSED: AtomicU64 = AtomicU64::new(0);
static YIELD_PARKED: AtomicU64 = AtomicU64::new(0);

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
        0..=2 => 20,
        3..=6 => 50,
        7..=14 => 100,
        _ => 200,
    };
    raw.min(max_park_us.max(1))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
    /// Emit `n` CPU `PAUSE` hints (zero syscalls).
    Pause(u32),
    /// Perform one OS thread yield (`sched_yield` / `SwitchToThread`).
    Yield,
    /// Short adaptive sleep/park in microseconds.
    Park(u64),
}

#[derive(Clone, Copy, Default)]
pub(super) struct State {
    streak: u32,
    burst_start_ns: u64,
    last_ns: u64,
    pending_calls: u64,
    pending_paused: u64,
    pending_parked: u64,
}

impl State {
    /// Computes the next backoff action using `now` lazily so Tier 1 `PAUSE`
    /// iterations 2..=`PAUSE_ITERS` avoid clock reads altogether.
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
        } else {
            Action::Park(park_us(self.streak - PAUSE_ITERS - YIELD_ITERS, max_park_us))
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

/// Adaptive `Sleep(0)` backoff when `VICTORY_WAIT_SLIM_V3=1`.
/// `override_max_us`: if `> 0`, caps the park sleep to that value (respecting an
/// explicit `VICTORY_SLEEP0_BACKOFF=<us>`).
#[inline]
pub(super) fn yield_or_backoff(override_max_us: u64) {
    let max_park_us = if override_max_us > 0 {
        override_max_us
    } else {
        DEFAULT_MAX_PARK_US
    };
    let action = THREAD_STATE.with(|tls| {
        let mut st = tls.0.get();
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
                st.flush();
            }
            Action::Park(_) => {
                st.pending_parked += 1;
                st.flush();
            }
        }
        tls.0.set(st);
        action
    });
    match action {
        Action::Pause(n) => cpu_pause(n),
        Action::Yield => std::thread::yield_now(),
        Action::Park(us) => {
            std::thread::sleep(Duration::from_micros(us));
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
