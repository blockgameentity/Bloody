//! Asking the driver again after a `VK_ERROR_UNKNOWN` instead of remembering
//! the refusal for the run.
//!
//! Every world load in `target/loop/b7`..`b11` (2026-12-12) had a burst of
//! 18-48 `vkCreateGraphicsPipelines` answers of `VK_ERROR_UNKNOWN`, lasting
//! 1.6-9 s from the moment the world first appears: GPL parts and whole
//! pipelines the warm built and an earlier run made in 6-26 ms. A refused part
//! was a `None` in its `OnceLock` and a refused key a `None` in its slot, both
//! for the rest of the run (`b11`: 43 keys never made).
//!
//! Now a refusal whose text carries `VK_ERROR_UNKNOWN`
//! ([`victory_vulkan::driver_error::is_unknown`]) is *transient*: the GPL part
//! it hit is forgotten (`linked::part`) and the key's slot goes back to
//! "asked for, not started" with a backoff of 1, 2, 4, 8, 16 s
//! ([`backoff`]), so the next bind after it starts the compile again
//! (`vulkan::build_async`). `VICTORY_RETRY_UNKNOWN=<n>` is the number of
//! attempts (default 5; `0` = the old latching). Every other refusal (a module
//! that does not translate, a stage not supported, a layout refused) stays
//! final.
//!
//! The flag is thread-local: the refusal is noted where the error is in hand
//! ([`note`], from `vulkan::refused` and `linked::made`), and the worker that
//! ran the build reads it right after (`take`), on the same thread.
//!
//! Counters (`counters-*.json`): `pipeline.retry_unknown` (retries scheduled),
//! `pipeline.retry_made` (keys made on a retry), `pipeline.retry_exhausted`
//! (keys refused after the last attempt), `pipeline.retry_parts_forgotten`
//! (GPL parts dropped so a later link asks again), `pipeline.unknown_refusals`
//! (every `VK_ERROR_UNKNOWN` refusal seen).

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

thread_local! {
    static TRANSIENT: Cell<bool> = const { Cell::new(false) };
}

pub(super) static SCHEDULED: AtomicU64 = AtomicU64::new(0);
pub(super) static MADE_ON_RETRY: AtomicU64 = AtomicU64::new(0);
pub(super) static EXHAUSTED: AtomicU64 = AtomicU64::new(0);
pub(super) static PARTS_FORGOTTEN: AtomicU64 = AtomicU64::new(0);
static UNKNOWN: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("pipeline.retry_unknown", &SCHEDULED),
        ("pipeline.retry_made", &MADE_ON_RETRY),
        ("pipeline.retry_exhausted", &EXHAUSTED),
        ("pipeline.retry_parts_forgotten", &PARTS_FORGOTTEN),
        ("pipeline.unknown_refusals", &UNKNOWN),
    ] {
        out.push((name.to_owned(), v.load(Relaxed)));
    }
}

fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

/// Attempts after the first refusal: `VICTORY_RETRY_UNKNOWN` (default 5, `0` = off).
pub(crate) fn max_attempts() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| parse_attempts(std::env::var("VICTORY_RETRY_UNKNOWN").ok().as_deref()))
}

/// [`max_attempts`] for a value of the variable.
pub(crate) fn parse_attempts(value: Option<&str>) -> u32 {
    value
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(5)
        .min(16)
}

/// Whether transient refusals are retried at all.
pub(crate) fn enabled() -> bool {
    max_attempts() > 0
}

/// Notes a refusal on this thread; `true` when it is transient (`VK_ERROR_UNKNOWN`).
/// Also tells the driver gate, which holds new creates back while refusals keep coming.
pub(crate) fn note(why: &str) -> bool {
    if !victory_vulkan::driver_error::is_unknown(why) {
        return false;
    }
    if TRANSIENT.get() {
        // Already noted in this build (a part's refusal, then the key's).
        return true;
    }
    register();
    UNKNOWN.fetch_add(1, Relaxed);
    TRANSIENT.set(true);
    super::driver_gate::refused_unknown();
    true
}

/// Notes on this thread a transient refusal that another thread working for the same build
/// saw (`par_parts`): `noted` is what that thread's [`scoped`] answered.
pub(crate) fn forward(noted: bool) {
    if noted {
        TRANSIENT.set(true);
    }
}

/// Forgets an earlier note on this thread (before a build starts).
pub(crate) fn clear() {
    TRANSIENT.set(false);
}

/// Whether a transient refusal was noted on this thread since [`clear`].
#[cfg(test)]
pub(crate) fn pending() -> bool {
    TRANSIENT.get()
}

/// [`pending`], clearing it.
pub(crate) fn take() -> bool {
    TRANSIENT.replace(false)
}

/// Runs `f` and answers whether *it* noted a transient refusal; afterwards the
/// flag is set when it was before or `f` set it.
pub(crate) fn scoped<R>(f: impl FnOnce() -> R) -> (R, bool) {
    let before = take();
    let out = f();
    let noted = take();
    TRANSIENT.set(before || noted);
    (out, noted)
}

/// The wait before attempt `attempt` (1-based): 1 s doubled per attempt, at most 16 s.
pub(crate) fn backoff(attempt: u32) -> Duration {
    Duration::from_secs(1u64 << attempt.saturating_sub(1).min(4))
}

/// What a build that made nothing does next: `Some(wait)` = ask again after
/// `wait` (attempt `attempts + 1`), `None` = the refusal is final.
pub(crate) fn decide(transient: bool, attempts: u32, max: u32) -> Option<Duration> {
    (transient && attempts < max).then(|| backoff(attempts + 1))
}

/// Counts a retry scheduled (and registers the counters).
pub(crate) fn scheduled() {
    register();
    SCHEDULED.fetch_add(1, Relaxed);
}

/// Counts a key made after at least one retry.
pub(crate) fn made_on_retry() {
    MADE_ON_RETRY.fetch_add(1, Relaxed);
}

/// Counts a key refused after its last attempt.
pub(crate) fn exhausted() {
    register();
    EXHAUSTED.fetch_add(1, Relaxed);
}

/// Counts a GPL part forgotten so a later link asks the driver again.
pub(crate) fn part_forgotten() {
    register();
    PARTS_FORGOTTEN.fetch_add(1, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    const UNKNOWN_TEXT: &str = "vkCreateGraphicsPipelines: An unknown error has occurred, due to an implementation or application bug";

    #[test]
    fn only_an_unknown_error_is_transient_and_the_flag_is_per_thread() {
        let _serial = crate::test_serial::lock();
        clear();
        assert!(!note("pixel 0123 is not a module: invalid"));
        assert!(!pending());
        assert!(note(UNKNOWN_TEXT));
        assert!(pending());
        let other = std::thread::spawn(pending).join().unwrap();
        assert!(!other, "another thread's build does not see this refusal");
        assert!(take());
        assert!(!take(), "take clears");
        super::super::driver_gate::reset_for_tests();
    }

    #[test]
    fn scoped_tells_what_its_own_call_noted_and_keeps_an_earlier_note() {
        let _serial = crate::test_serial::lock();
        clear();
        let ((), noted) = scoped(|| {});
        assert!(!noted && !pending());
        let ((), noted) = scoped(|| {
            note(UNKNOWN_TEXT);
        });
        assert!(noted && pending(), "the build sees the part's refusal");
        let ((), noted) = scoped(|| {});
        assert!(!noted, "an earlier note is not this call's");
        assert!(pending(), "but it is kept for the build");
        clear();
        super::super::driver_gate::reset_for_tests();
    }

    #[test]
    fn backoff_doubles_from_one_second_and_stops_at_sixteen() {
        let s: Vec<u64> = (1..=7).map(|a| backoff(a).as_secs()).collect();
        assert_eq!(s, [1, 2, 4, 8, 16, 16, 16]);
    }

    #[test]
    fn a_transient_refusal_is_retried_until_the_attempts_run_out() {
        assert_eq!(decide(true, 0, 5), Some(Duration::from_secs(1)));
        assert_eq!(decide(true, 4, 5), Some(Duration::from_secs(16)));
        assert_eq!(decide(true, 5, 5), None, "the sixth refusal is final");
        assert_eq!(
            decide(false, 0, 5),
            None,
            "a non-transient refusal is final at once"
        );
        assert_eq!(
            decide(true, 0, 0),
            None,
            "VICTORY_RETRY_UNKNOWN=0: the old latching"
        );
    }

    #[test]
    fn the_attempts_switch_parses_with_a_default_and_a_ceiling() {
        assert_eq!(parse_attempts(None), 5);
        assert_eq!(parse_attempts(Some("0")), 0);
        assert_eq!(parse_attempts(Some(" 3 ")), 3);
        assert_eq!(parse_attempts(Some("999")), 16);
        assert_eq!(parse_attempts(Some("x")), 5);
    }
}
