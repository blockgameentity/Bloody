//! How a default-on emitter switch is read: unset or anything else is on; `0`, `off` and `false` are the rollback.

use std::ffi::OsStr;

/// Whether `value` asks for the rollback.
fn is_off(value: Option<&OsStr>) -> bool {
    value
        .and_then(OsStr::to_str)
        .is_some_and(|v| ["0", "off", "false"].iter().any(|off| v.trim().eq_ignore_ascii_case(off)))
}

/// Whether the default-on switch `name` is on (read per call, so tests can toggle it).
pub(crate) fn default_on(name: &str) -> bool {
    !is_off(std::env::var_os(name).as_deref())
}

/// Turns `name` off for the rest of this test: for a test of the shape another pass leaves, which this one
/// rewrites. nextest runs each test in a process of its own.
#[cfg(test)]
pub(crate) fn off_in_this_test(name: &str) {
    // SAFETY: one test per process, and no other thread of it reads the environment yet.
    unsafe { std::env::set_var(name, "0") };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_is_on_and_only_the_rollback_words_are_off() {
        assert!(!is_off(None));
        for on in ["", "1", "on", "true", "late"] {
            assert!(!is_off(Some(OsStr::new(on))), "{on:?}");
        }
        for off in ["0", "off", "false", "OFF", " 0 "] {
            assert!(is_off(Some(OsStr::new(off))), "{off:?}");
        }
    }

    /// The switches this module reads are on in a plain run, and each has its rollback.
    #[test]
    fn the_promoted_passes_are_on_unless_rolled_back() {
        use super::super::{
            cfg_simplify, const_fold_late, finite_flow, flag_pack, guard_coalesce,
            image_query_cse, lane_batch, late_gvn, private_promote, sampler_hoist,
        };
        #[allow(clippy::type_complexity)] let passes: [(&str, fn() -> bool); 10] = [
            ("VICTORY_GUARD_COALESCE", guard_coalesce::enabled),
            ("VICTORY_FINITE_FLOW", finite_flow::enabled),
            ("VICTORY_IMAGE_QUERY_CSE", image_query_cse::enabled),
            ("VICTORY_FLAG_PACK", flag_pack::enabled),
            ("VICTORY_LANE_BATCH", lane_batch::enabled),
            ("VICTORY_SAMPLER_HOIST", sampler_hoist::enabled),
            ("VICTORY_CONST_FOLD_LATE", const_fold_late::enabled),
            ("VICTORY_PRIVATE_PROMOTE", private_promote::enabled),
            ("VICTORY_LATE_GVN", late_gvn::enabled),
            ("VICTORY_CFG_SIMPLIFY", cfg_simplify::enabled),
        ];
        for (name, enabled) in passes {
            // SAFETY: nextest runs each test in a process of its own.
            unsafe { std::env::remove_var(name) };
            assert!(enabled(), "{name} unset");
            off_in_this_test(name);
            assert!(!enabled(), "{name}=0");
        }
    }
}
