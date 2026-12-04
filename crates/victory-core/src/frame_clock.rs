//! A title clock locked to presents (`VICTORY_FRAME_STEP=<ms>`, PLAN §24 R1).
//!
//! Every capture of a free-running title is a different moment: an animated
//! panel is pink in one run and black in the next, and TAA, auto-exposure and
//! denoisers read history, so two runs' frame N cannot be compared. With a
//! frame step, the title's clock (QPC, `GetTickCount64`) advances by exactly
//! `step` per present, so frame N carries the same game time in every run.
//!
//! - **Within a frame** each thread sees `floor + k * TICK` on its k-th query,
//!   capped below the next frame's floor: spin loops terminate and a thread
//!   that queries the same number of times per frame sees the same values.
//!   Different threads may see values up to one step apart (Windows' QPC is
//!   consistent across threads; this one is only per thread).
//! - **Breaking lock:** a title that waits on *time* before it presents (a
//!   frame limiter, a boot timer) would wait forever on a clock that only moves
//!   with presents. After [`break_after`] of real time without a present the
//!   clock free-runs at real speed from the next floor, and re-locks at the next
//!   present above anything it has returned. Each break is counted
//!   ([`breaks`]): frames reached through a break are not deterministic.
//! - The clock stays monotonic per thread through all of it.
//!
//! Inert (one `OnceLock` check) when the variable is unset.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The step between two queries of one thread inside a frame.
pub const TICK_NS: u64 = 1_000;

struct Clock {
    step: u64,
    /// The current frame's floor, virtual ns.
    floor: AtomicU64,
    /// The largest value any query returned.
    high: AtomicU64,
    /// Real ns (caller's clock) of the last present.
    last_present: AtomicU64,
    presents: AtomicU64,
    breaks: AtomicU64,
    /// The frame (present count) the last break was counted in, plus one.
    broken_in: AtomicU64,
}

thread_local! {
    /// (present count this thread last saw, queries since).
    static LOCAL: Cell<(u64, u64)> = const { Cell::new((u64::MAX, 0)) };
}

fn clock() -> Option<&'static Clock> {
    static CLOCK: OnceLock<Option<Clock>> = OnceLock::new();
    CLOCK
        .get_or_init(|| {
            let ms = parse_step(std::env::var("VICTORY_FRAME_STEP").ok().as_deref())?;
            tracing::info!(ms, "the title's clock advances one step per present (VICTORY_FRAME_STEP)");
            Some(Clock::new((ms * 1.0e6) as u64))
        })
        .as_ref()
}

/// `"16.667"` -> 16.667; anything not a positive finite number is off.
pub fn parse_step(text: Option<&str>) -> Option<f64> {
    text?.trim().parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.01)
}

/// Whether the frame clock is on.
pub fn enabled() -> bool {
    clock().is_some()
}

/// Real ns since the first use: the one clock presents and queries share.
fn real_ns() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

/// Called once per title present.
pub fn note_present() {
    if let Some(c) = clock() {
        c.present(real_ns());
        // Lock breaks, logged at 1, 2, 4, 8...: frames after one are not deterministic.
        let breaks = c.breaks.load(Ordering::Acquire);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if breaks.is_power_of_two() && LOGGED.fetch_max(breaks, Ordering::AcqRel) < breaks {
            tracing::warn!(
                breaks,
                presents = c.presents.load(Ordering::Acquire),
                "frame clock: the title waited on time with no present, the clock ran on real time"
            );
        }
    }
}

/// The title's time in ns, or `None` when the frame clock is off.
pub fn now() -> Option<u64> {
    clock().map(|c| c.now(real_ns()))
}

/// The current title frame: presents seen so far (`0` before the first), or
/// `None` when the frame clock is off, because frame numbers do not exist
/// without a locked clock. Input scripts key on this (`VICTORY_PAD`'s `f<N>:`).
pub fn frame() -> Option<u64> {
    clock().map(|c| c.presents.load(Ordering::Acquire))
}

/// Presents seen, and lock breaks (frames reached by real time).
pub fn presents() -> u64 {
    clock().map_or(0, |c| c.presents.load(Ordering::Acquire))
}

pub fn breaks() -> u64 {
    clock().map_or(0, |c| c.breaks.load(Ordering::Acquire))
}

/// Real time without a present after which the clock free-runs.
pub fn break_after(step: u64) -> u64 {
    (step * 6).max(100_000_000)
}

impl Clock {
    fn new(step: u64) -> Clock {
        Clock {
            step: step.max(2 * TICK_NS),
            floor: AtomicU64::new(0),
            high: AtomicU64::new(0),
            last_present: AtomicU64::new(0),
            presents: AtomicU64::new(0),
            breaks: AtomicU64::new(0),
            broken_in: AtomicU64::new(0),
        }
    }

    fn present(&self, real_ns: u64) {
        let high = self.high.load(Ordering::Acquire);
        let floor = self.floor.load(Ordering::Acquire);
        // Above anything returned, so no thread sees time go back.
        self.floor.store((floor + self.step).max(high + TICK_NS), Ordering::Release);
        self.last_present.store(real_ns, Ordering::Release);
        self.presents.fetch_add(1, Ordering::AcqRel);
    }

    fn now(&self, real_ns: u64) -> u64 {
        let presents = self.presents.load(Ordering::Acquire);
        let floor = self.floor.load(Ordering::Acquire);
        let since = real_ns.saturating_sub(self.last_present.load(Ordering::Acquire));
        let wait = break_after(self.step);
        let value = if since > wait {
            if self.broken_in.swap(presents + 1, Ordering::AcqRel) != presents + 1 {
                self.breaks.fetch_add(1, Ordering::AcqRel);
            }
            floor + self.step + (since - wait)
        } else {
            let k = LOCAL.with(|l| {
                let (seen, k) = l.get();
                let k = if seen == presents { k } else { 0 };
                l.set((presents, k + 1));
                k
            });
            floor + (k * TICK_NS).min(self.step - TICK_NS)
        };
        self.high.fetch_max(value, Ordering::AcqRel);
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    #[test]
    fn the_step_parses() {
        assert_eq!(parse_step(Some("16.667")), Some(16.667));
        assert_eq!(parse_step(Some(" 33 ")), Some(33.0));
        for bad in ["0", "-1", "nan", "inf", "x", ""] {
            assert_eq!(parse_step(Some(bad)), None, "{bad}");
        }
        assert_eq!(parse_step(None), None);
    }

    #[test]
    fn each_present_is_one_step_whatever_the_real_time() {
        for gap in [1, 7, 40] {
            let c = Clock::new(16 * MS);
            let mut real = 0;
            let mut seen = Vec::new();
            for _ in 0..4 {
                real += gap * MS;
                c.present(real);
                seen.push(c.now(real));
            }
            assert_eq!(seen, vec![16 * MS, 32 * MS, 48 * MS, 64 * MS], "gap {gap} ms");
        }
    }

    #[test]
    fn queries_tick_inside_a_frame_and_stop_below_the_next() {
        let c = Clock::new(16 * MS);
        c.present(MS);
        let first = c.now(MS);
        let second = c.now(MS);
        assert_eq!(second - first, TICK_NS);
        let mut last = second;
        for _ in 0..100_000 {
            last = c.now(MS);
        }
        assert_eq!(last, 32 * MS - TICK_NS);
        c.present(2 * MS);
        assert_eq!(c.now(2 * MS), 32 * MS);
    }

    #[test]
    fn a_title_waiting_on_time_breaks_the_lock_and_stays_monotonic() {
        let c = Clock::new(16 * MS);
        c.present(0);
        let locked = c.now(10 * MS);
        let wait = break_after(16 * MS);
        let free = c.now(wait + 50 * MS);
        assert!(free > locked);
        assert_eq!(free, 16 * MS + 16 * MS + 50 * MS);
        assert_eq!(c.breaks.load(Ordering::Acquire), 1);
        assert_eq!(c.now(wait + 60 * MS), free + 10 * MS);
        assert_eq!(c.breaks.load(Ordering::Acquire), 1, "one break per frame");
        c.present(wait + 61 * MS);
        let relocked = c.now(wait + 61 * MS);
        assert!(relocked > free + 10 * MS, "{relocked}");
    }

    #[test]
    fn a_boot_with_no_present_runs_on_real_time() {
        let c = Clock::new(16 * MS);
        let wait = break_after(16 * MS);
        assert_eq!(c.now(wait + 2_000 * MS), 16 * MS + 2_000 * MS);
    }
}
