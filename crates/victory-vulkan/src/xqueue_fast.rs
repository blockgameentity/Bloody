//! `VICTORY_XQUEUE_FAST=1` (default OFF; runtime, no warm): lower `xqueue-release`
//! wall time, peak `pre_submit` stalls, and retained worker `mimalloc` overhead.
//!
//! Enables:
//! - `sparse_window`: skip `queue_lock` and synchronous unbind flushes on `xqueue-release`
//!   when only unbinds or soft-overdue passes are pending (`Take::BindsOnly`, wake
//!   `sparse-ahead` instead of running `Take::All` every 64 submits, hard fallback at
//!   `8 * OVERDUE`), zero-alloc chunk submission when `lead == 0`, and shrink empty
//!   oversized pending queues.
//! - `command::inplace`: `SmallVec` work splitting (zero heap allocs for <= 16 lists),
//!   bundle threshold aligned with `parallel::worthwhile` (`64` commands instead of
//!   `128` so multi-list submissions stop recording 100% inline after running
//!   `plan_layouts`/`commit_layouts`), and rate-limited `arena::trim_thread_soon()` on
//!   `vk-record-*` workers.
//! - `list::heap_urgent`: non-blocking ready pass before blocking `stamp_claims`, and
//!   defer stripe-contended slots to the end of the same claim.
//! - `record::execute`: `SmallVec` task/final-layout storage for parallel submissions.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

static ON: AtomicU8 = AtomicU8::new(0);

/// Parses `VICTORY_XQUEUE_FAST` (`1|on|true` enables; unset or anything else keeps OFF).
#[inline]
pub fn setting(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on" | "true"))
}

/// Whether `VICTORY_XQUEUE_FAST=1` is enabled.
#[inline]
pub fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    let on = setting(std::env::var("VICTORY_XQUEUE_FAST").ok().as_deref());
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `VICTORY_XQUEUE_FAST` forced to `on` on the current thread.
#[cfg(test)]
pub fn with<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = FORCED.replace(Some(on));
    let out = f();
    FORCED.set(prev);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_off_and_parses_opt_in_values() {
        assert!(!setting(None));
        assert!(!setting(Some("")));
        assert!(!setting(Some("0")));
        assert!(!setting(Some("off")));
        assert!(!setting(Some("false")));
        assert!(setting(Some("1")));
        assert!(setting(Some(" 1 ")));
        assert!(setting(Some("on")));
        assert!(setting(Some("true")));
    }

    #[test]
    fn thread_local_override_restores_previous_value() {
        let base = enabled();
        with(true, || {
            assert!(enabled());
            with(false, || assert!(!enabled()));
            assert!(enabled());
        });
        assert_eq!(enabled(), base);
    }
}
