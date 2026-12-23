//! Duty cap of the `vram-promote` worker after a drain that promoted nothing.
//!
//! w94-w97 (after the backoff of `vram_tiles_async`): 88 % of the drains were fruitless (1,277 of
//! 1,449 in w95) and the worker still held 50-64 % of a core, because the title keeps asking for
//! *new* ranges (streamed buffers, never the same pages twice) and each walk checks every page
//! (~25 ms of CPU a range). On a 4-core Steam Deck that core belongs to the title. A drain that
//! promoted nothing is now followed by a sleep that keeps the worker under `DUTY_PCT` of the wall
//! time (requests keep queueing and merge meanwhile); a drain that promoted something is never
//! delayed. `VICTORY_VRAM_PROMOTE_PACE=0` = old (no sleep), `VICTORY_VRAM_PROMOTE_DUTY_PCT=<1..99>`
//! (default 33), `VICTORY_VRAM_PROMOTE_PACE_MAX_MS` (default 100) bounds one sleep.

#[path = "vram_tiles_govern.rs"]
pub(super) mod govern;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// Sleeps taken, and their total (microseconds).
static SLEEPS: AtomicU64 = AtomicU64::new(0);
static SLEPT_US: AtomicU64 = AtomicU64::new(0);
static FRUITFUL_SLEEPS: AtomicU64 = AtomicU64::new(0);
static FRUITFUL_SLEPT_US: AtomicU64 = AtomicU64::new(0);

/// `(duty percent, longest sleep)`; duty 0 = pacing off.
fn config() -> (u64, Duration) {
    static CFG: OnceLock<(u64, Duration)> = OnceLock::new();
    *CFG.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        if std::env::var("VICTORY_VRAM_PROMOTE_PACE").is_ok_and(|v| v.trim() == "0") {
            return (0, Duration::ZERO);
        }
        let duty = var("VICTORY_VRAM_PROMOTE_DUTY_PCT").unwrap_or(33);
        let max_ms = var("VICTORY_VRAM_PROMOTE_PACE_MAX_MS").unwrap_or(100);
        (if (1..100).contains(&duty) { duty } else { 0 }, Duration::from_millis(max_ms))
    })
}

/// The pause that keeps a worker which was busy `busy` under `duty` percent of the time:
/// `busy * (100 - duty) / duty`, at most `cap`. `duty == 0` (or >= 100) = no pause.
pub(super) fn pause_for(busy: Duration, duty: u64, cap: Duration) -> Duration {
    if duty == 0 || duty >= 100 {
        return Duration::ZERO;
    }
    let micros = busy.as_micros().saturating_mul(u128::from(100 - duty)) / u128::from(duty);
    Duration::from_micros(micros.min(u128::from(u64::MAX)) as u64).min(cap)
}

/// Sleeps after a drain that was busy `busy` and promoted nothing.
pub(super) fn after_fruitless(busy: Duration) {
    let (duty, cap) = config();
    let pause = pause_for(busy, duty, cap);
    if pause.is_zero() {
        return;
    }
    SLEEPS.fetch_add(1, Relaxed);
    SLEPT_US.fetch_add(pause.as_micros() as u64, Relaxed);
    std::thread::sleep(pause);
}

/// `(duty percent, longest sleep)` after a drain that promoted something. Off by default: a promoting
/// drain is the placement that makes the kernels fast, and pacing it only delays the same work
/// (`VICTORY_VRAM_PROMOTE_DUTY_FRUITFUL_PCT=<1..99>`, `VICTORY_VRAM_PROMOTE_PACE_FRUITFUL_MAX_MS`,
/// default 50) -- a knob for a 4-core machine, where the worker's core is the title's.
fn fruitful_config() -> (u64, Duration) {
    static CFG: OnceLock<(u64, Duration)> = OnceLock::new();
    *CFG.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let duty = var("VICTORY_VRAM_PROMOTE_DUTY_FRUITFUL_PCT").unwrap_or(0);
        let max_ms = var("VICTORY_VRAM_PROMOTE_PACE_FRUITFUL_MAX_MS").unwrap_or(50);
        (if (1..100).contains(&duty) { duty } else { 0 }, Duration::from_millis(max_ms))
    })
}

/// Sleeps after a drain that was busy `busy` and promoted something (only with a fruitful duty set).
pub(super) fn after_fruitful(busy: Duration) {
    let (duty, cap) = fruitful_config();
    let pause = pause_for(busy, duty, cap);
    if pause.is_zero() {
        return;
    }
    FRUITFUL_SLEEPS.fetch_add(1, Relaxed);
    FRUITFUL_SLEPT_US.fetch_add(pause.as_micros() as u64, Relaxed);
    std::thread::sleep(pause);
}

pub(super) fn push(out: &mut Vec<(String, u64)>) {
    out.push(("vram_tiles.async.pace_sleeps".into(), SLEEPS.load(Relaxed)));
    out.push(("vram_tiles.async.pace_slept_us".into(), SLEPT_US.load(Relaxed)));
    out.push(("vram_tiles.async.pace_fruitful_sleeps".into(), FRUITFUL_SLEEPS.load(Relaxed)));
    out.push(("vram_tiles.async.pace_fruitful_slept_us".into(), FRUITFUL_SLEPT_US.load(Relaxed)));
    govern::push(out);
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: fn(u64) -> Duration = Duration::from_millis;

    #[test]
    fn pause_keeps_the_worker_under_its_duty() {
        // 33 %: busy 30 ms -> pause 60 ms (30 / 90 = 33 %).
        assert_eq!(pause_for(MS(30), 33, MS(500)), Duration::from_micros(30_000 * 67 / 33));
        // 50 %: pause = busy.
        assert_eq!(pause_for(MS(40), 50, MS(500)), MS(40));
        assert_eq!(pause_for(MS(40), 25, MS(500)), MS(120));
    }

    #[test]
    fn pause_is_capped_and_off_means_zero() {
        assert_eq!(pause_for(MS(400), 33, MS(100)), MS(100));
        assert_eq!(pause_for(MS(40), 0, MS(100)), Duration::ZERO);
        assert_eq!(pause_for(MS(40), 100, MS(100)), Duration::ZERO);
        assert_eq!(pause_for(Duration::ZERO, 33, MS(100)), Duration::ZERO);
    }
}
