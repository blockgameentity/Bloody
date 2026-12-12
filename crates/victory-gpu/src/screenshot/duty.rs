//! `VICTORY_SCREENSHOT_DUTY=<percent>` (default 10, `0` = off): the share of wall
//! time the periodic screenshot (`all`, `last`, `after:N`) may take.
//!
//! "One a second" was the only limit, and it is not one once frames are slow: in
//! `target/loop/dl1` (world load, 1.06 fps, `--screenshot last` plus `--dump-at`,
//! which turns on `VICTORY_PASS_TARGETS`) every presented frame was captured, and
//! each capture -- the 4K frame plus ~16 pass targets read back, each after the
//! queue went idle, then PNG-encoded -- ran 550-630 ms of a 941 ms frame on the
//! title's present thread (log: frame 5595, first `a screenshot reads the frame`
//! at 25.381 s after the last recorded command at 25.303 s, `a screenshot was
//! written` at 25.931 s). The GPU sat idle meanwhile: that is most of the run's
//! "GPU idle 646 ms/frame". So a periodic capture now also waits until the time
//! since the last one ended is at least `cost * (100 - duty) / duty`: with the
//! default 10 % a 600 ms capture is taken every ~5.4 s, a 20 ms one still every
//! second.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The last periodic capture's cost and when it ended, in us since [`epoch`].
static COST_US: AtomicU64 = AtomicU64::new(0);
static ENDED_US: AtomicU64 = AtomicU64::new(0);
/// Captures the duty limit held back, for the log.
static SKIPPED: AtomicU64 = AtomicU64::new(0);

fn epoch() -> Instant {
    static E: OnceLock<Instant> = OnceLock::new();
    *E.get_or_init(Instant::now)
}

fn now_us() -> u64 {
    epoch().elapsed().as_micros() as u64
}

/// The duty in percent; `0` turns the limit off.
fn duty_pct() -> u64 {
    static PCT: OnceLock<u64> = OnceLock::new();
    *PCT.get_or_init(|| {
        std::env::var("VICTORY_SCREENSHOT_DUTY").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(10, |p| p.min(100))
    })
}

/// Whether a capture costing `cost_us` that ended `since_end_us` ago leaves room
/// for the next one under `pct` percent.
pub(super) fn allows(pct: u64, cost_us: u64, since_end_us: u64) -> bool {
    if pct == 0 || pct >= 100 || cost_us == 0 {
        return true;
    }
    since_end_us >= cost_us.saturating_mul(100 - pct) / pct
}

/// [`allows`] for the clock now; counts and now and then logs what it holds back.
pub(super) fn allows_now() -> bool {
    let ok = allows(duty_pct(), COST_US.load(Relaxed), now_us().saturating_sub(ENDED_US.load(Relaxed)));
    if !ok {
        let n = SKIPPED.fetch_add(1, Relaxed) + 1;
        if n == 1 || n.is_power_of_two() {
            tracing::info!(
                skipped = n,
                last_cost_ms = COST_US.load(Relaxed) / 1000,
                duty_pct = duty_pct(),
                "a periodic screenshot was held back to keep captures under their share of wall time (VICTORY_SCREENSHOT_DUTY)"
            );
        }
    }
    ok
}

/// Times one periodic capture, from its start to its drop.
pub(super) struct Cost(u64);

impl Cost {
    pub(super) fn start() -> Cost {
        Cost(now_us())
    }
}

impl Drop for Cost {
    fn drop(&mut self) {
        let end = now_us();
        COST_US.store(end.saturating_sub(self.0), Relaxed);
        ENDED_US.store(end, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::allows;

    #[test]
    fn a_slow_capture_waits_nine_times_its_cost_at_ten_percent() {
        // dl1's capture: 600 ms; the next may start 5.4 s after it ended.
        assert!(!allows(10, 600_000, 1_000_000));
        assert!(!allows(10, 600_000, 5_399_999));
        assert!(allows(10, 600_000, 5_400_000));
        // A cheap capture is not held back past the one-a-second rule.
        assert!(allows(10, 20_000, 1_000_000));
    }

    #[test]
    fn zero_or_full_duty_and_the_first_capture_are_never_held_back() {
        assert!(allows(0, 600_000, 0));
        assert!(allows(100, 600_000, 0));
        assert!(allows(10, 0, 0));
    }
}
