//! The stage timers' clock. On x86_64 with an invariant TSC (CPUID
//! `0x8000_0007` EDX bit 8) a reading is one `rdtsc`, scaled by a factor
//! measured once against [`Instant`]; otherwise (or with
//! `VICTORY_STAGE_TIMERS=instant`) it is [`Instant`] itself.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Sentinel stored in [`SCALE_FAST`] when ticks are nanoseconds since [`base`].
const INSTANT_SENTINEL: u64 = u64::MAX;

/// Nanoseconds per tick as a 32.32 fixed-point number; `0` = uninitialized,
/// `INSTANT_SENTINEL` = [`Instant`] fallback. One relaxed load on the hot path.
static SCALE_FAST: AtomicU64 = AtomicU64::new(0);
static SCALE: OnceLock<Option<u64>> = OnceLock::new();

fn base() -> Instant {
    static BASE: OnceLock<Instant> = OnceLock::new();
    *BASE.get_or_init(Instant::now)
}

#[inline]
fn scale() -> Option<u64> {
    match SCALE_FAST.load(Relaxed) {
        0 => init_scale(),
        INSTANT_SENTINEL => None,
        m => Some(m),
    }
}

#[cold]
fn init_scale() -> Option<u64> {
    let s = *SCALE.get_or_init(|| {
        if std::env::var("VICTORY_STAGE_TIMERS").is_ok_and(|v| v.trim() == "instant") {
            return None;
        }
        calibrate()
    });
    SCALE_FAST.store(s.unwrap_or(INSTANT_SENTINEL), Relaxed);
    s
}

/// An opaque reading; only [`ns_since`] gives it a meaning.
#[inline]
pub(super) fn now() -> u64 {
    match scale() {
        Some(_) => ticks(),
        None => base().elapsed().as_nanos() as u64,
    }
}

/// Nanoseconds from the reading `began` to now.
#[inline]
pub(super) fn ns_since(began: u64) -> u64 {
    match scale() {
        Some(mult) => to_ns(ticks().saturating_sub(began), mult),
        None => (base().elapsed().as_nanos() as u64).saturating_sub(began),
    }
}

#[inline]
fn to_ns(ticks: u64, mult: u64) -> u64 {
    ((u128::from(ticks) * u128::from(mult)) >> 32) as u64
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn ticks() -> u64 {
    // SAFETY: every x86_64 CPU has `rdtsc`; it only reads a counter.
    unsafe { std::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
fn ticks() -> u64 {
    0
}

#[cfg(target_arch = "x86_64")]
fn invariant_tsc() -> bool {
    use std::arch::x86_64::__cpuid;
    __cpuid(0x8000_0000).eax >= 0x8000_0007 && __cpuid(0x8000_0007).edx & (1 << 8) != 0
}

/// A TSC reading and the [`Instant`] taken at it: the tightest of a few tries,
/// so a preemption between the two does not skew the factor.
#[cfg(target_arch = "x86_64")]
fn pair() -> (u64, Instant) {
    let mut best = (u64::MAX, 0, Instant::now());
    for _ in 0..16 {
        let before = ticks();
        let at = Instant::now();
        let width = ticks().wrapping_sub(before);
        if width < best.0 {
            best = (width, before + width / 2, at);
        }
    }
    (best.1, best.2)
}

/// Spins 2 ms, once per process.
#[cfg(target_arch = "x86_64")]
fn calibrate() -> Option<u64> {
    if !invariant_tsc() {
        return None;
    }
    let (t0, i0) = pair();
    while i0.elapsed() < std::time::Duration::from_millis(2) {
        std::hint::spin_loop();
    }
    let (t1, i1) = pair();
    let ticks = t1.checked_sub(t0).filter(|&t| t > 0)?;
    let ns = i1.duration_since(i0).as_nanos();
    u64::try_from((ns << 32) / u128::from(ticks)).ok().filter(|&m| m > 0)
}

#[cfg(not(target_arch = "x86_64"))]
fn calibrate() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clock_agrees_with_instant_over_a_sleep() {
        // Readings nested inside each other, so preemption can only widen the outer pair.
        let outer = Instant::now();
        let began = now();
        let inner = Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(100));
        let inner = inner.elapsed().as_nanos() as u64;
        let ns = ns_since(began);
        let outer = outer.elapsed().as_nanos() as u64;
        // 0.5 % for the calibration (and NTP slew of CLOCK_MONOTONIC).
        assert!(ns >= inner - inner / 200, "{ns} < inner {inner}");
        assert!(ns <= outer + outer / 200, "{ns} > outer {outer}");
    }

    #[test]
    fn ticks_scale_by_the_fixed_point_factor() {
        assert_eq!(to_ns(3_000, (1 << 32) / 3), 999);
        assert_eq!(to_ns(u64::MAX, 1 << 32), u64::MAX);
    }
}
