//! `VICTORY_RECORD_FAST_V3=1` (`1|on|true`, trimmed ASCII case-insensitive, default OFF):
//! runtime fast paths for `set_pipeline`, `list/roots/set`, and `record/xqueue` dump gating.
//!
//! No shader cache key or translation output changes. All fast paths are strictly conservative
//! and keep exact functional parity with the baseline paths.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

static STATE: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
pub(crate) static TEST_FORCE: AtomicU8 = AtomicU8::new(0);

/// Parses a `VICTORY_RECORD_FAST_V3` env value (default OFF; accepts `1|on|true`,
/// trimmed ASCII case-insensitive).
#[inline]
pub(crate) fn parse_flag(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

#[cold]
fn init() -> bool {
    let on = parse_flag(std::env::var("VICTORY_RECORD_FAST_V3").ok().as_deref());
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_RECORD_FAST_V3=1` is enabled (default OFF).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Test/benchmark override: `Some(true)` = ON, `Some(false)` = OFF, `None` = env.
#[cfg(test)]
pub(crate) fn force_for_test(on: Option<bool>) {
    TEST_FORCE.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Relaxed,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_trimmed_ascii_case_insensitive_flags() {
        assert!(!parse_flag(None));
        for off in ["", "0", "off", "false", "no", "2", " OFF "] {
            assert!(!parse_flag(Some(off)), "expected false for {off:?}");
        }
        for on in ["1", " 1 ", "on", "ON", " On ", "true", "TRUE", " True\n"] {
            assert!(parse_flag(Some(on)), "expected true for {on:?}");
        }
    }
}

#[cfg(test)]
#[path = "fast_v3_tests.rs"]
mod parity_tests;
