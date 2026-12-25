//! `VICTORY_PRODUCER_WAIT_MS=<ms>` (0 = off, the default): a bind of an
//! indirect-argument producer (`compute::args_producer`: meshlet/instance
//! culling) whose compile is **already running on a worker** waits up to that
//! long, once per pipeline, for it, instead of dropping the dispatch.
//!
//! A dropped producer dispatch costs more than its own work: every
//! `ExecuteIndirect` reading its arguments is taint-skipped (`crate::taint`),
//! so a G-buffer pass draws nothing that frame. But the wait is on the title's
//! recording thread (a Subrender job thread binding at `SetPipelineState`),
//! and an unbounded one there is what fired the title's 30 s hang watchdog
//! (`+0x23cf683`, AGENTS.md; `VICTORY_SUBMIT_PIPELINE_WAIT_MS` bounds the
//! graphics form to 20 ms). Hence: bounded, once per pipeline (a compile that
//! outlived it is never waited for again), and only for a job a worker has
//! popped -- a queued one would not finish within milliseconds, so waiting on
//! it is pure loss. Worst case per run: producers x `<ms>` (~30 x 10 ms).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The switch, in ms (0 = off).
pub(crate) fn limit() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| parse(std::env::var("VICTORY_PRODUCER_WAIT_MS").ok().as_deref())))
}

/// `VICTORY_PRODUCER_WAIT_MS`, capped at 50 ms (a hang watchdog is on the other side).
pub(crate) fn parse(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0).min(50)
}

static WAITED: AtomicU64 = AtomicU64::new(0);
static RESCUED: AtomicU64 = AtomicU64::new(0);

/// Whether this bind should wait: switch on, a producer, its compile running,
/// and no bind waited for it before (`waited` is the slot's flag, set here).
pub(crate) fn should_wait(limit: Duration, producer: bool, running: bool, waited: &AtomicBool) -> bool {
    !limit.is_zero() && producer && running && !waited.swap(true, Ordering::AcqRel)
}

/// Polls `ready` every 1 ms until it answers `true` or `limit` passes; whether it did.
pub(crate) fn wait_until(limit: Duration, ready: impl Fn() -> bool) -> bool {
    let deadline = Instant::now() + limit;
    loop {
        if ready() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Counts one wait and logs the first ones and powers of two.
pub(crate) fn note(hash: &str, rescued: bool, waited_for: Duration) {
    let n = WAITED.fetch_add(1, Ordering::Relaxed) + 1;
    let r = RESCUED.load(Ordering::Relaxed) + u64::from(rescued);
    if rescued {
        RESCUED.fetch_add(1, Ordering::Relaxed);
    }
    if n <= 8 || n.is_power_of_two() {
        tracing::info!(
            hash,
            rescued,
            us = waited_for.as_micros() as u64,
            waits = n,
            rescued_total = r,
            "an indirect-argument producer's bind waited for its running compile"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_by_default_and_capped() {
        let _serial = crate::test_serial::lock();
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("junk")), 0);
        assert_eq!(parse(Some(" 8 ")), 8);
        assert_eq!(parse(Some("5000")), 50);
    }

    #[test]
    fn only_a_running_producer_is_waited_for_and_only_once() {
        let _serial = crate::test_serial::lock();
        let ms = Duration::from_millis(5);
        let flag = AtomicBool::new(false);
        assert!(!should_wait(Duration::ZERO, true, true, &flag), "off");
        assert!(!should_wait(ms, false, true, &flag), "not a producer");
        assert!(!should_wait(ms, true, false, &flag), "still queued");
        assert!(should_wait(ms, true, true, &flag));
        assert!(!should_wait(ms, true, true, &flag), "a second bind does not wait again");
    }

    #[test]
    fn the_wait_is_bounded_and_ends_when_ready() {
        let _serial = crate::test_serial::lock();
        let t = Instant::now();
        assert!(!wait_until(Duration::from_millis(5), || false));
        let spent = t.elapsed();
        assert!(spent >= Duration::from_millis(5) && spent < Duration::from_millis(200), "{spent:?}");
        let calls = AtomicU64::new(0);
        assert!(wait_until(Duration::from_secs(5), || calls.fetch_add(1, Ordering::Relaxed) >= 2));
    }
}
