//! `VICTORY_RAYBIN_COUNTER` (default on since 2026-12-21, `=0` = old): the ray-binning counter in VRAM.
//!
//! `CS_ScreenProbes_EvaluateRayRequests_RayBinning` (`151fe94a`, 57,600 groups x 32 rays) ends every thread with
//! one `buffer_atomic_add` on a 480-byte (120-dword) counter. The counter is title memory that shares its 64 KiB
//! page with indirect arguments (`placement-kernel|...|host.not_promoted ... reason=indirect_args`), so no tile
//! can hold it, and at 480 B it is under `_SMALL_MIN` (1024) and `_MIN_KIB` (256): the default policy never
//! proposes it. Every warp's atomic then crosses PCIe, ~50 ns each and serialised on one address:
//! 57,600 x 50 ns = 2.9 ms per dispatch, once a frame (w221: 2.855 ms, the #2 GPU cost).
//!
//! The opt-in small shadow of w160-w181 (`SMALL=1 SMALL_MIN=480 SMALL_MAX_KIB=1 SMALL_KERNELS=151fe94a
//! MEDIUM=0 SMALL_REFRESH=1` plus `REPAIR_SMALL_STAMP=1 REPAIR_SMALL_BYTES=480 REPAIR_SMALL_KERNELS=<five stages>`)
//! served it from VRAM and cut the kernel from 2.5-3.1 to 0.11-0.20 ms/bind (w161 0.120 vs w162 3.111; w177 0.150
//! vs w175 2.513; w180 0.203 vs w181 2.812), 5 runs clean (no Xid, no stale issue after the repair, all 700+ ray
//! grids non-empty). It stayed behind five env vars; this module is those vars as one keyed-free runtime preset.
//!
//! Subgroup-aggregating the atomic does not help: the hardware already folds one warp's same-address atomics
//! into one PCIe transaction, and 57,600 groups is the floor of a per-group aggregate (w157/158: 2.995 -> 2.738).
//!
//! An explicit env var always wins over the preset (`var`), so every A/B of the old switches still works.

use std::sync::OnceLock;

/// Program hash prefix whose counter view is proposed.
pub(crate) const KERNEL: &str = "151fe94a";
/// The five stages that bind the counter (clear, binning, offset generation, ...): `before_submit` repairs a slot they
/// recorded before the shadow existed (w173: promoted between recording and issue).
const REPAIR_KERNELS: &str = "151fe94a,c92ddcce,1e16f1bd,6397c5b9,1dd7bd29";

/// Whether the preset applies: `VICTORY_RAYBIN_COUNTER` not `0` and `VICTORY_VRAM_SHADOW` not `0`.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let off = |name: &str| std::env::var_os(name).is_some_and(|v| v == "0");
        let on = !off("VICTORY_RAYBIN_COUNTER") && !off("VICTORY_VRAM_SHADOW");
        if on && !crate::devmem::unified_memory() {
            tracing::info!("VICTORY_RAYBIN_COUNTER: small VRAM shadow of the 480-byte counter written by program {KERNEL}, with issue-time stamp repair (=0: off)");
        }
        on
    })
}

/// The preset's value of `name`, `None` when the preset is off or does not set it.
pub(crate) fn preset_for(on: bool, name: &str) -> Option<&'static str> {
    if !on {
        return None;
    }
    Some(match name {
        "VICTORY_VRAM_SHADOW_SMALL" => "1",
        "VICTORY_VRAM_SHADOW_SMALL_MIN" => "480",
        "VICTORY_VRAM_SHADOW_SMALL_MAX_KIB" => "1",
        "VICTORY_VRAM_SHADOW_SMALL_KERNELS" => KERNEL,
        "VICTORY_VRAM_SHADOW_SMALL_REFRESH" => "1",
        // Without it the kernel list would also shadow the 57,600-byte per-probe counter (VRAM pool already) as a medium range.
        "VICTORY_VRAM_SHADOW_MEDIUM" => "0",
        "VICTORY_REPAIR_SMALL_STAMP" => "1",
        "VICTORY_REPAIR_SMALL_BYTES" => "480",
        "VICTORY_REPAIR_SMALL_KERNELS" => REPAIR_KERNELS,
        _ => return None,
    })
}

/// `name` from the environment, else the preset's value.
pub(crate) fn var(name: &str) -> Option<String> {
    if super::counters::enabled() {
        return std::env::var(name).ok().or_else(|| super::counters::preset(name).map(str::to_owned));
    }
    var_with(|k| std::env::var(k).ok(), enabled(), name)
}

pub(crate) fn var_with(get: impl Fn(&str) -> Option<String>, on: bool, name: &str) -> Option<String> {
    get(name).or_else(|| preset_for(on, name).map(str::to_owned))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAMES: [&str; 9] = [
        "VICTORY_VRAM_SHADOW_SMALL",
        "VICTORY_VRAM_SHADOW_SMALL_MIN",
        "VICTORY_VRAM_SHADOW_SMALL_MAX_KIB",
        "VICTORY_VRAM_SHADOW_SMALL_KERNELS",
        "VICTORY_VRAM_SHADOW_SMALL_REFRESH",
        "VICTORY_VRAM_SHADOW_MEDIUM",
        "VICTORY_REPAIR_SMALL_STAMP",
        "VICTORY_REPAIR_SMALL_BYTES",
        "VICTORY_REPAIR_SMALL_KERNELS",
    ];

    #[test]
    fn off_sets_nothing() {
        for n in NAMES {
            assert_eq!(var_with(|_| None, false, n), None, "{n}");
        }
    }

    #[test]
    fn on_sets_exactly_the_w160_w177_switches() {
        let get = |n: &str| var_with(|_| None, true, n).unwrap();
        assert_eq!(get("VICTORY_VRAM_SHADOW_SMALL"), "1");
        assert_eq!(get("VICTORY_VRAM_SHADOW_SMALL_MIN"), "480");
        assert_eq!(get("VICTORY_VRAM_SHADOW_SMALL_MAX_KIB"), "1");
        assert_eq!(get("VICTORY_VRAM_SHADOW_SMALL_KERNELS"), "151fe94a");
        assert_eq!(get("VICTORY_VRAM_SHADOW_SMALL_REFRESH"), "1");
        assert_eq!(get("VICTORY_VRAM_SHADOW_MEDIUM"), "0");
        assert_eq!(get("VICTORY_REPAIR_SMALL_BYTES"), "480");
        assert_eq!(get("VICTORY_REPAIR_SMALL_KERNELS"), "151fe94a,c92ddcce,1e16f1bd,6397c5b9,1dd7bd29");
        assert_eq!(var_with(|_| None, true, "VICTORY_VRAM_SHADOW_BUDGET_MIB"), None);
    }

    #[test]
    fn an_explicit_variable_wins() {
        let env = |k: &str| (k == "VICTORY_VRAM_SHADOW_SMALL_MIN").then(|| "1024".to_string());
        assert_eq!(var_with(env, true, "VICTORY_VRAM_SHADOW_SMALL_MIN").as_deref(), Some("1024"));
        assert_eq!(var_with(env, true, "VICTORY_VRAM_SHADOW_SMALL_MAX_KIB").as_deref(), Some("1"));
        let off = |k: &str| (k == "VICTORY_VRAM_SHADOW_SMALL").then(|| "0".to_string());
        assert_eq!(var_with(off, true, "VICTORY_VRAM_SHADOW_SMALL").as_deref(), Some("0"));
    }

    #[test]
    fn the_kernel_filter_matters_only_for_a_list_with_a_small_range() {
        if !enabled() || super::super::counters::enabled() || std::env::var_os("VICTORY_VRAM_SHADOW_SMALL_KERNELS").is_some() {
            return;
        }
        assert!(super::super::is_small_len(480));
        assert!(super::super::kernel_filter_matters(&[(0x10000, 4096), (0x20000, 480)]));
        assert!(!super::super::kernel_filter_matters(&[(0x10000, 57_600), (0x20000, 6 << 20), (0x30000, 64)]));
        assert!(!super::super::kernel_filter_matters(&[]));
    }

    #[test]
    fn the_preset_arms_the_quiet_repair_for_the_five_stages() {
        let f = crate::list::roots::stamp_trace::parse_for_test(|k| var_with(|_| None, true, k)).unwrap();
        assert_eq!(f, (480, vec!["151fe94a".to_string(), "c92ddcce".into(), "1e16f1bd".into(), "6397c5b9".into(), "1dd7bd29".into()], true, false));
        assert!(crate::list::roots::stamp_trace::parse_for_test(|k| var_with(|_| None, false, k)).is_none());
    }

    #[test]
    fn the_preset_makes_the_counter_small_and_not_the_probe_counter() {
        // 480 B counter: >= SMALL_MIN (480) and <= SMALL_MAX (1 KiB). The 57,600 B per-probe counter is neither small
        // nor (MEDIUM=0) medium.
        let n = |name| var_with(|_| None, true, name).unwrap().parse::<u64>().unwrap();
        let (min, max) = (n("VICTORY_VRAM_SHADOW_SMALL_MIN"), n("VICTORY_VRAM_SHADOW_SMALL_MAX_KIB") << 10);
        assert!((min..=max).contains(&480));
        assert!(!(min..=max).contains(&57_600));
    }
}
