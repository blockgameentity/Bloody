//! `VICTORY_DRAW_BIND_WAIT_MS=<ms>` (default 50, `0` = off, at most 400; runtime, no warm): how long the submissions of one frame may wait, all
//! together, for graphics pipelines the warm book holds.
//!
//! **The loss (w355, a warm cache).** 910 graphics pipelines were bound before they were made. A cached make takes 14 ms (p50; 61 at p95), but in
//! a burst (291 first binds in the world's first second) it stands in a queue for 27 ms (p50; 301 at p90), and a submission waited 20 ms for a
//! make a worker was on and 0.5 ms for one still queued. 1,092 draws were submitted without a pipeline.
//!
//! **The bounds.** The submitting thread is the title's, with a 30 s watchdog behind it. The makes run side by side, so what one wait costs the next
//! one need not wait for: one share a *frame* serves them all. It is the switch's value, or a tenth of the frame before (a loading frame of two
//! seconds may take 200 ms more), never over [`MOST`]. One pipeline is waited for no longer than one share in all, whatever the frames; and once
//! [`BUDGET`] went into waits that brought nothing, no submission waits here again. A pipeline the book does not hold (a real
//! compile) is never waited for here. Out of the share, a submission does what it did before (`Slot::wait_for_mode`).
//!
//! **A burst (2026-12-27, `VICTORY_DRAW_BURST_WAIT`, default on, `=0` = old).** The first world frame and a cut ask for many cached pipelines at once
//! (w405: 21 draws of the first world frame lost, 60 weathering pipelines queued up to 190 ms behind one another), and 50 ms went by while the
//! queue was being worked off. While [`BURST`] or more cached makes are under way a frame may wait [`MOST`], and for one pipeline as long:
//! the wait is once, the lost draw is seen. The budget of failed waits stays.
//!
//! Counters `draw_bind_wait.{made,made_us,late,late_us,longest_us,no_share,burst}` (`burst` = waits given the larger share).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{AcqRel, Relaxed}};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

const DEFAULT_MS: u64 = 50;
/// The most a frame waits.
const MOST: Duration = Duration::from_millis(400);
/// The part of the frame before that a frame may wait.
const PART: u32 = 10;
/// Time all waits of a run may lose to pipelines that did not come in time.
const BUDGET: Duration = Duration::from_secs(4);
/// Cached makes under way at once that make a burst.
const BURST: u64 = 8;

/// Cached makes queued or on a worker.
static OPEN: AtomicU64 = AtomicU64::new(0);

/// Whether a pipeline is one of the cached makes under way; it counts once however often it is told.
#[derive(Default)]
pub(super) struct Open(AtomicBool);

impl Open {
    pub(super) fn begin(&self) {
        if !self.0.swap(true, AcqRel) {
            OPEN.fetch_add(1, Relaxed);
        }
    }

    pub(super) fn end(&self) {
        if self.0.swap(false, AcqRel) {
            OPEN.fetch_sub(1, Relaxed);
        }
    }
}

/// Whether many cached makes are under way.
pub(super) fn burst() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    OPEN.load(Relaxed) >= BURST && *ON.get_or_init(|| std::env::var("VICTORY_DRAW_BURST_WAIT").map_or(true, |v| v.trim() != "0"))
}

#[derive(Default)]
struct Frame {
    number: u64,
    began: Option<Instant>,
    share: Duration,
    spent: Duration,
}

pub(super) struct Share {
    limit: Duration,
    frame: Mutex<Frame>,
    made: AtomicU64,
    made_us: AtomicU64,
    late: AtomicU64,
    late_us: AtomicU64,
    longest_us: AtomicU64,
    no_share: AtomicU64,
    burst: AtomicU64,
}

fn parse(v: Option<&str>) -> Duration {
    Duration::from_millis(v.and_then(|s| s.trim().parse().ok()).unwrap_or(DEFAULT_MS)).min(MOST)
}

/// The run's.
pub(super) fn share() -> &'static Share {
    static SHARE: OnceLock<Share> = OnceLock::new();
    SHARE.get_or_init(|| {
        crate::counters::register_provider(|out| share().counts(out));
        Share::new(parse(std::env::var("VICTORY_DRAW_BIND_WAIT_MS").ok().as_deref()))
    })
}

impl Share {
    pub(super) fn new(limit: Duration) -> Share {
        let n = || AtomicU64::new(0);
        Share { limit, frame: Mutex::default(), made: n(), made_us: n(), late: n(), late_us: n(), longest_us: n(), no_share: n(), burst: n() }
    }

    /// How long a submission of frame `number` may wait at `now` for a pipeline that was waited for `before` already. `None`: not out of the share;
    /// zero: this pipeline had its time. `burst`: many cached makes are under way ([`burst`]).
    pub(super) fn left(&self, number: u64, now: Instant, before: Duration, burst: bool) -> Option<Duration> {
        if self.limit.is_zero() || self.late_us.load(Relaxed) >= BUDGET.as_micros() as u64 {
            return None;
        }
        let mut f = self.frame.lock();
        if f.began.is_none() || number > f.number {
            // Frames without a wait lie between: their time is not one frame's.
            let last = match f.began {
                Some(at) if number == f.number + 1 => now.saturating_duration_since(at),
                _ => Duration::ZERO,
            };
            *f = Frame { number, began: Some(now), share: self.limit.max(last / PART).min(MOST), spent: Duration::ZERO };
        }
        let share = if burst { MOST } else { f.share };
        if before >= share {
            return Some(Duration::ZERO);
        }
        let left = share.saturating_sub(f.spent).min(share - before);
        if left.is_zero() {
            self.no_share.fetch_add(1, Relaxed);
            return None;
        }
        if share > f.share {
            self.burst.fetch_add(1, Relaxed);
        }
        Some(left)
    }

    /// A wait of `took` ended, with the pipeline `made` or not.
    pub(super) fn spent(&self, took: Duration, made: bool) {
        self.frame.lock().spent += took;
        let us = took.as_micros() as u64;
        let (n, total) = if made { (&self.made, &self.made_us) } else { (&self.late, &self.late_us) };
        n.fetch_add(1, Relaxed);
        total.fetch_add(us, Relaxed);
        self.longest_us.fetch_max(us, Relaxed);
    }

    fn counts(&self, out: &mut Vec<(String, u64)>) {
        for (name, v) in [
            ("made", &self.made),
            ("made_us", &self.made_us),
            ("late", &self.late),
            ("late_us", &self.late_us),
            ("longest_us", &self.longest_us),
            ("no_share", &self.no_share),
            ("burst", &self.burst),
        ] {
            out.push((format!("draw_bind_wait.{name}"), v.load(Relaxed)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn the_switch_has_a_default_and_a_cap() {
        assert_eq!(parse(None), ms(DEFAULT_MS));
        assert_eq!(parse(Some("junk")), ms(DEFAULT_MS));
        assert_eq!(parse(Some(" 0 ")), Duration::ZERO);
        assert_eq!(parse(Some("99999")), MOST);
        assert_eq!(Share::new(ms(0)).left(1, Instant::now(), ms(0), false), None);
    }

    #[test]
    fn the_waits_of_a_frame_share_one_limit() {
        let (s, t) = (Share::new(ms(50)), Instant::now());
        assert_eq!(s.left(7, t, ms(0), false), Some(ms(50)));
        s.spent(ms(30), true);
        assert_eq!(s.left(7, t, ms(0), false), Some(ms(20)));
        s.spent(ms(20), false);
        assert_eq!(s.left(7, t, ms(0), false), None, "used up");
        assert_eq!(s.no_share.load(Relaxed), 1);
        assert_eq!(s.left(8, t, ms(0), false), Some(ms(50)), "the next frame has its own");
    }

    #[test]
    fn a_slow_frame_gives_the_next_one_a_tenth_of_its_time() {
        let (s, t) = (Share::new(ms(50)), Instant::now());
        s.left(1, t, ms(0), false);
        assert_eq!(s.left(2, t + ms(2_000), ms(0), false), Some(ms(200)));
        assert_eq!(s.left(3, t + ms(2_060), ms(0), false), Some(ms(50)));
        assert_eq!(s.left(4, t + ms(30_000), ms(0), false), Some(MOST));
        assert_eq!(s.left(90, t + ms(60_000), ms(0), false), Some(ms(50)), "a time over many frames says nothing");
    }

    #[test]
    fn one_pipeline_gets_one_share_over_all_frames() {
        let (s, t) = (Share::new(ms(50)), Instant::now());
        assert_eq!(s.left(1, t, ms(35), false), Some(ms(15)));
        assert_eq!(s.left(2, t, ms(50), false), Some(Duration::ZERO));
    }

    #[test]
    fn a_burst_of_cached_makes_may_take_the_most_a_frame_waits() {
        let (s, t) = (Share::new(ms(50)), Instant::now());
        assert_eq!(s.left(1, t, ms(0), true), Some(MOST));
        s.spent(ms(150), true);
        assert_eq!(s.left(1, t, ms(0), true), Some(MOST - ms(150)));
        assert_eq!(s.left(1, t, ms(0), false), None, "over: the frame had its 50 ms");
        assert_eq!(s.left(2, t, ms(60), true), Some(MOST - ms(60)), "one that waited 60 ms may wait on");
        assert_eq!(s.left(2, t, MOST, true), Some(Duration::ZERO));
        s.spent(BUDGET, false);
        assert_eq!(s.left(3, t, ms(0), true), None);
        assert_eq!(Share::new(ms(0)).left(1, t, ms(0), true), None, "switched off");
    }

    #[test]
    fn waits_that_bring_nothing_end_the_waiting() {
        let (s, t) = (Share::new(ms(50)), Instant::now());
        s.spent(BUDGET, true);
        assert!(s.left(1, t, ms(0), false).is_some());
        s.spent(BUDGET, false);
        assert_eq!(s.left(2, t, ms(0), false), None);
    }

    #[test]
    fn lagged_older_frame_does_not_roll_back_or_reset_share() {
        let (s, t) = (Share::new(ms(50)), Instant::now());
        assert_eq!(s.left(10, t, ms(0), false), Some(ms(50)));
        s.spent(ms(35), true);
        // A thread lagging on frame 9 must not reset frame 10's spent budget.
        assert_eq!(s.left(9, t, ms(0), false), Some(ms(15)));
        assert_eq!(s.left(10, t, ms(0), false), Some(ms(15)));
        s.spent(ms(15), false);
        assert_eq!(s.left(9, t, ms(0), false), None);
        assert_eq!(s.left(11, t + ms(100), ms(0), false), Some(ms(50)));
    }
}
