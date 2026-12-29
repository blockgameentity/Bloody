//! Adaptive backoff for repeated `Sleep(0)` value-wait spin loops.
//!
//! Default OFF (`VICTORY_SLEEP0_BACKOFF` unset or `0`), keeping plain
//! `std::thread::yield_now()`. When enabled (`=1` for 25 us cap, or `=<1..=500>`
//! microseconds), the first [`FREE_YIELDS`] consecutive `Sleep(0)` calls on a
//! thread within [`RESET_GAP_NS`] remain zero-latency yields, after which calls
//! back off briefly with a real host sleep so fence-wait spin loops do not burn
//! millions of `sched_yield` syscalls and starve submission/driver threads.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[path = "wait_slim_v3.rs"]
mod wait_slim_v3;

const DEFAULT_BASE_US: u64 = 25;
const MAX_BASE_US: u64 = 500;
const FREE_YIELDS: u32 = 16;
const RAMP_YIELDS: u32 = 64;
const RAMP_MIN_US: u64 = 10;
const RESET_GAP_NS: u64 = 500_000;

/// Parses `VICTORY_SLEEP0_BACKOFF`: `0` means disabled (default).
pub(super) fn parse_base_us(val: Option<&str>) -> u64 {
    match val.map(str::trim) {
        None | Some("" | "0" | "off" | "false") => 0,
        Some("1" | "on" | "true") => DEFAULT_BASE_US,
        Some(raw) => raw
            .parse::<u64>()
            .ok()
            .filter(|&n| n > 0)
            .map_or(0, |n| n.clamp(1, MAX_BASE_US)),
    }
}

/// Sentinel encoding for `BASE_US`: `0` = uninitialized, `1` = disabled, `2 + us` = enabled.
static BASE_US_ENC: AtomicU64 = AtomicU64::new(0);

#[cold]
fn init_base_us() -> u64 {
    let us = parse_base_us(std::env::var("VICTORY_SLEEP0_BACKOFF").ok().as_deref());
    BASE_US_ENC.store(if us == 0 { 1 } else { us + 2 }, Relaxed);
    us
}

#[inline]
fn base_us() -> u64 {
    match BASE_US_ENC.load(Relaxed) {
        0 => init_base_us(),
        1 => 0,
        enc => enc - 2,
    }
}

fn now_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let elapsed = EPOCH.get_or_init(Instant::now).elapsed();
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

#[derive(Clone, Copy, Default)]
struct State {
    streak: u32,
    last_ns: u64,
}

impl State {
    fn step(&mut self, now_ns: u64, base_us: u64) -> Option<u64> {
        if base_us == 0 {
            return None;
        }
        if self.streak == 0 || now_ns.saturating_sub(self.last_ns) > RESET_GAP_NS {
            self.streak = 1;
        } else {
            self.streak = self.streak.saturating_add(1);
        }
        self.last_ns = now_ns;
        if self.streak <= FREE_YIELDS {
            None
        } else if self.streak < RAMP_YIELDS {
            Some(base_us.min(RAMP_MIN_US))
        } else {
            Some(base_us)
        }
    }
}

thread_local! {
    static THREAD_STATE: Cell<State> = const { Cell::new(State { streak: 0, last_ns: 0 }) };
}

/// Yields or sleeps briefly for `Sleep(0)` depending on `VICTORY_WAIT_SLIM_V3`
/// or `VICTORY_SLEEP0_BACKOFF`.
#[inline]
pub(super) fn yield_or_backoff() {
    if wait_slim_v3::enabled() {
        wait_slim_v3::yield_or_backoff(base_us());
        return;
    }
    let base = base_us();
    if base == 0 {
        std::thread::yield_now();
        return;
    }
    let sleep_us = THREAD_STATE.with(|cell| {
        let mut st = cell.get();
        let out = st.step(now_ns(), base);
        cell.set(st);
        out
    });
    match sleep_us {
        Some(us) => std::thread::sleep(Duration::from_micros(us)),
        None => std::thread::yield_now(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_defaults_off_and_clamps() {
        assert_eq!(parse_base_us(None), 0);
        assert_eq!(parse_base_us(Some("")), 0);
        assert_eq!(parse_base_us(Some("0")), 0);
        assert_eq!(parse_base_us(Some("off")), 0);
        assert_eq!(parse_base_us(Some("false")), 0);
        assert_eq!(parse_base_us(Some("invalid")), 0);
        assert_eq!(parse_base_us(Some("1")), DEFAULT_BASE_US);
        assert_eq!(parse_base_us(Some(" on ")), DEFAULT_BASE_US);
        assert_eq!(parse_base_us(Some("true")), DEFAULT_BASE_US);
        assert_eq!(parse_base_us(Some("40")), 40);
        assert_eq!(parse_base_us(Some("9999")), MAX_BASE_US);
    }

    #[test]
    fn state_yields_then_ramps_and_resets_after_gap() {
        let mut st = State::default();
        let mut t = 1_000_000u64;
        // Disabled always yields.
        assert_eq!(st.step(t, 0), None);
        // First 16 consecutive calls yield with zero sleep.
        for _ in 0..FREE_YIELDS {
            assert_eq!(st.step(t, 25), None);
            t += 1_000;
        }
        // Next calls ramp to min(base, 10) us.
        assert_eq!(st.step(t, 25), Some(10));
        assert_eq!(st.step(t, 5), Some(5));
        for _ in 0..(RAMP_YIELDS - FREE_YIELDS) {
            t += 1_000;
            let _ = st.step(t, 25);
        }
        // Sustained spin caps at base_us.
        assert_eq!(st.step(t + 1_000, 25), Some(25));
        // Idle gap resets the streak back to yields.
        assert_eq!(st.step(t + RESET_GAP_NS + 2_000, 25), None);
        assert_eq!(st.streak, 1);
    }
}
