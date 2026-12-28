//! `VICTORY_CRIT_TSC=1` (off): [`super::now_ns`] by a plain `rdtsc` instead of `clock_gettime`.
//!
//! The vDSO's clock waits for every earlier instruction before it reads the counter (`lfence`/`rdtscp`). A record
//! hook reads it up to eight times a call, and its cold loads can then not overlap. A plain `rdtsc` is not ordered:
//! a part of a hook may be charged a few tens of ns of its neighbour's work, the sum is unchanged.
//!
//! Both give the same timeline, `CLOCK_MONOTONIC` since the recorder's origin. A thread ties its counter to the
//! clock again whenever its last tie is [`LIMIT`] ticks old (about a millisecond), with the rate measured since the first tie of the
//! process, so the two ways differ by the rate's error over one such stretch: under 0.5 us at the 500 ppm the kernel may slew by,
//! tens of ns otherwise. A flip in a run therefore changes the cost only. A thread's readings never go back.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::ab::live;

/// Ticks a tie is good for. With a 32-bit fraction and a rate under 256 ns a tick the product stays in 64 bits.
const LIMIT: u64 = 1 << 22;
/// The rate is measured over at least this long; until then the clock itself answers.
const RATE_NS: u64 = 20_000_000;
/// Two counter readings around a clock reading further apart than this were interrupted.
const PAIR_TICKS: u64 = 4_000;

/// Where a thread's counter stood on the clock.
#[derive(Clone, Copy)]
pub(super) struct Tie {
    tsc: u64,
    ns: u64,
    /// ns a tick, 32 fraction bits; 0 = no tie yet.
    rate: u64,
    /// The most the tie before this one can have answered.
    floor: u64,
}

impl Tie {
    const NONE: Tie = Tie { tsc: 0, ns: 0, rate: 0, floor: 0 };

    #[inline]
    fn at(&self, ticks: u64) -> u64 {
        (self.ns + ((ticks * self.rate) >> 32)).max(self.floor)
    }

    /// The time at `tsc`, `None` when the tie is too old, or there is none.
    #[inline]
    fn read(&self, tsc: u64) -> Option<u64> {
        let ticks = tsc.wrapping_sub(self.tsc);
        (ticks < LIMIT && self.rate != 0).then(|| self.at(ticks))
    }

    /// The tie that follows this one, from a fresh pair and the process's first.
    fn next(&self, first: (u64, u64), (tsc, ns): (u64, u64)) -> Tie {
        let (ticks, passed) = (tsc.wrapping_sub(first.0), ns.saturating_sub(first.1));
        if passed < RATE_NS || ticks == 0 {
            return *self;
        }
        let rate = ((u128::from(passed) << 32) / u128::from(ticks)).min(1 << 40) as u64;
        let floor = if self.rate == 0 { 0 } else { self.at(LIMIT - 1) };
        Tie { tsc, ns, rate, floor }
    }
}

/// `VICTORY_CRIT_TSC`: 0 = not read yet, 1 = off, 2 = on.
static ON: AtomicU8 = AtomicU8::new(0);

thread_local! {
    static TIE: Cell<Tie> = const { Cell::new(Tie::NONE) };
}

#[inline]
fn on() -> bool {
    match live::get(live::Live::CritTsc) {
        Some(on) => on && usable(),
        None => match ON.load(Relaxed) {
            1 => false,
            2 => true,
            _ => init(),
        },
    }
}

#[cold]
fn init() -> bool {
    let on = std::env::var("VICTORY_CRIT_TSC")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
        && usable();
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether the counter runs at one rate on every core: the CPU says so and the kernel keeps its own time by it.
fn usable() -> bool {
    static USABLE: OnceLock<bool> = OnceLock::new();
    *USABLE.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::__cpuid;
            let invariant = __cpuid(0x8000_0000).eax >= 0x8000_0007 && __cpuid(0x8000_0007).edx & (1 << 8) != 0;
            invariant
                && std::fs::read_to_string("/sys/devices/system/clocksource/clocksource0/current_clocksource")
                    .is_ok_and(|s| s.trim() == "tsc")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

#[inline]
fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: every x86_64 CPU has `rdtsc`; it only reads a counter.
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// The recorder's time, or `None` where the clock has to be asked (`clock` = ns on the same timeline).
#[inline]
pub(super) fn now(clock: fn() -> u64) -> Option<u64> {
    if !on() {
        return None;
    }
    TIE.try_with(|tie| tie.get().read(ticks()).or_else(|| tie_again(tie, clock))).ok().flatten()
}

#[cold]
#[inline(never)]
fn tie_again(tie: &Cell<Tie>, clock: fn() -> u64) -> Option<u64> {
    static FIRST: OnceLock<(u64, u64)> = OnceLock::new();
    let pair = pair(clock)?;
    let next = tie.get().next(*FIRST.get_or_init(|| pair), pair);
    tie.set(next);
    next.read(pair.0)
}

/// The counter and the clock at one moment; `None` when every try was interrupted.
fn pair(clock: fn() -> u64) -> Option<(u64, u64)> {
    (0..4).find_map(|_| {
        let a = ticks();
        let ns = clock();
        let gap = ticks().wrapping_sub(a);
        (gap < PAIR_TICKS).then(|| (a + gap / 2, ns))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GHZ_3_4: u64 = 34;

    /// ns -> ticks of a counter at 3.4 GHz whose clock is slewed by `ppm`.
    fn tsc_at(ns: u64, ppm: i64) -> u64 {
        let real = i128::from(ns) * 1_000_000 / (1_000_000 + i128::from(ppm));
        (real as u64) * GHZ_3_4 / 10 + 777
    }

    /// Drives a thread's ties over a made-up counter; returns the largest error against the clock.
    fn drive(ppm: impl Fn(u64) -> i64, step: impl Fn(u64) -> u64) -> u64 {
        let (mut ns, mut tsc) = (1u64, 777u64);
        let first = (tsc, ns);
        let (mut tie, mut last, mut worst) = (Tie::NONE, 0, 0);
        for i in 0..200_000 {
            let d = step(i);
            ns += d;
            tsc += tsc_at(d * 1000, ppm(ns)).wrapping_sub(777) / 1000;
            let now = tie.read(tsc).or_else(|| {
                tie = tie.next(first, (tsc, ns));
                tie.read(tsc)
            });
            if ns < RATE_NS {
                assert_eq!(now, None, "no rate yet: the clock answers");
                continue;
            }
            let now = now.unwrap();
            assert!(now >= last, "time went back at {ns}: {last} -> {now}");
            (last, worst) = (now, worst.max(now.abs_diff(ns)));
        }
        worst
    }

    #[test]
    fn the_counter_follows_the_clock_and_never_goes_back() {
        let steps = |i: u64| if i % 1000 == 999 { 7_000_000 } else { 100 + i * 7919 % 9000 };
        assert!(drive(|_| 0, steps) < 40, "a steady clock");
        assert!(drive(|_| 30, steps) < 40, "a clock at another rate from the start on");
        // The kernel slews by 500 ppm at most: over one tie that is 0.6 us.
        assert!(drive(|ns| if ns / 400_000_000 % 2 == 0 { 500 } else { -500 }, steps) < 1_300);
    }

    #[test]
    fn an_old_tie_a_counter_that_went_back_and_no_tie_ask_the_clock() {
        let tie = Tie { tsc: 1_000, ns: 5, rate: 1 << 32, floor: 0 };
        assert_eq!(tie.read(1_010), Some(15));
        assert_eq!(tie.read(1_000 + LIMIT), None);
        assert_eq!(tie.read(999), None, "a core behind this one");
        assert_eq!(Tie::NONE.read(3), None);
    }

    #[test]
    fn on_this_machine_both_ways_name_the_same_moment() {
        if !usable() {
            return;
        }
        let clock = || super::super::clock_ns();
        let tie = Cell::new(Tie::NONE);
        let _ = tie_again(&tie, clock);
        std::thread::sleep(std::time::Duration::from_nanos(RATE_NS + 5_000_000));
        let (mut near, mut last) = (0, 0);
        for _ in 0..200_000 {
            let a = clock();
            let Some(t) = tie.get().read(ticks()).or_else(|| tie_again(&tie, clock)) else { continue };
            let b = clock();
            assert!(t >= last);
            last = t;
            near += u32::from(t + 1_000 >= a && t <= b + 1_000);
        }
        assert!(near > 199_000, "{near} of 200000 within 1 us of the clock");
    }
}
