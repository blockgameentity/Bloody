//! Time-aware `VICTORY_FRAME_DUMP_AFTER` gate for `record/xqueue`.
//!
//! Previously, `xqueue::async_on()`, `present_defer_on()`, `fuse::enabled()`,
//! `drain::enabled()`, and `batch::{enabled,merge_enabled}()` checked
//! `!crate::frame_dump::enabled()`, disabling async submission and submission fusion
//! for the **entire** run whenever `VICTORY_FRAME_DUMP_AFTER=<s>` was set — even
//! long before the dump frame arrived.
//!
//! Under `VICTORY_RECORD_FAST_V3=1`, `blocks_async()` keeps async/fuse active while
//! `since_first_present() < VICTORY_FRAME_DUMP_AFTER` (unless an image-dump round is
//! active via `img_dump::round_frame()`, or `VICTORY_FRAME_DUMP_AFTER <= 0.0`), and
//! latches to blocking once the dump window opens.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Once the dump window has opened (`elapsed >= dump_after`), stay blocked for the
/// rest of the run (monotonic clock never goes backwards).
static LATCHED: AtomicBool = AtomicBool::new(false);

/// Parsed `VICTORY_FRAME_DUMP_AFTER` seconds (`0.0` when unset or invalid), matching
/// `frame_dump/present.rs::dump_after`.
#[inline]
fn dump_after_s() -> f64 {
    static S: OnceLock<f64> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_FRAME_DUMP_AFTER")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0)
    })
}

/// Pure decision helper shared by production code and unit tests.
///
/// Returns `true` when `xqueue` must disable async submission / fusion / coalescing
/// / deferred present because a frame dump is due now (or can fire immediately).
#[inline]
pub(super) fn should_block(
    fast_v3: bool,
    dump_enabled: bool,
    dump_after_s: f64,
    elapsed_s: Option<f64>,
    round_active: bool,
) -> bool {
    if !dump_enabled {
        return false;
    }
    if !fast_v3 || round_active || !dump_after_s.is_finite() || dump_after_s <= 0.0 {
        return true;
    }
    elapsed_s.unwrap_or(0.0) >= dump_after_s
}

/// Whether `frame_dump` currently requires `record/xqueue` to stay synchronous / unfused.
#[inline]
pub(crate) fn blocks_async() -> bool {
    if !crate::frame_dump::enabled() {
        return false;
    }
    if !crate::list::roots::fast_v3::enabled() {
        return true;
    }
    if LATCHED.load(Relaxed) {
        return true;
    }
    let after = dump_after_s();
    let round_active = crate::img_dump::round_frame().is_some();
    let elapsed = if after > 0.0 && !round_active {
        crate::settled::since_first_present()
    } else {
        None
    };
    let block = should_block(true, true, after, elapsed, round_active);
    // Latch only when the monotonic time threshold itself has passed (not for a
    // transient `img_dump::round_frame()` that may finish later).
    if block && after > 0.0 && elapsed.unwrap_or(0.0) >= after {
        LATCHED.store(true, Relaxed);
    }
    block
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dump_disabled_never_blocks() {
        assert!(!should_block(false, false, 0.0, None, false));
        assert!(!should_block(true, false, 0.0, None, false));
        assert!(!should_block(true, false, 25.0, Some(99.0), true));
    }

    #[test]
    fn legacy_mode_always_blocks_when_dump_enabled() {
        assert!(should_block(false, true, 25.0, None, false));
        assert!(should_block(false, true, 25.0, Some(0.5), false));
        assert!(should_block(false, true, 25.0, Some(24.99), false));
    }

    #[test]
    fn fast_v3_only_blocks_at_or_after_dump_window_or_immediate_dump() {
        // Immediate dump (no / zero / negative / NaN dump_after) still blocks immediately.
        assert!(should_block(true, true, 0.0, None, false));
        assert!(should_block(true, true, -1.0, Some(0.0), false));
        assert!(should_block(true, true, f64::NAN, Some(0.0), false));
        // Before first present or before dump_after: stays async/fused!
        assert!(!should_block(true, true, 25.0, None, false));
        assert!(!should_block(true, true, 25.0, Some(0.0), false));
        assert!(!should_block(true, true, 25.0, Some(24.999), false));
        // Forced image dump round overrides early grace window.
        assert!(should_block(true, true, 25.0, Some(5.0), true));
        // At or after dump_after: blocks!
        assert!(should_block(true, true, 25.0, Some(25.0), false));
        assert!(should_block(true, true, 25.0, Some(40.5), false));
    }
}
