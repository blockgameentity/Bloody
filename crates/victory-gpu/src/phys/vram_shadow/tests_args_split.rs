//! Unit, coherency, and stress tests for `VICTORY_ARGS_SHADOW_SPLIT` (`args_split.rs`).

use super::*;
use crate::phys::vram_shadow::bans::{self, Bans, Kind};

const BASE_PAGE: u64 = 0xf63f_0000;
const ARGS_AT: u64 = 0xf63f_b900;
const ARGS_LEN: u64 = 480;

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("2"), Some("no")] {
        assert!(!parse_enabled(off), "{off:?} must be off");
    }
    for on in [
        Some("1"),
        Some(" 1 "),
        Some("on"),
        Some("ON"),
        Some(" On "),
        Some("true"),
        Some("TRUE"),
        Some("\tTrue\n"),
    ] {
        assert!(parse_enabled(on), "{on:?} must be on");
    }
}

#[test]
fn sub_range_tracker_distinguishes_exact_overlap_from_page_mate_disjoint() {
    let _serial = crate::test_serial::lock();
    test_reset();
    note_args_range(ARGS_AT, ARGS_LEN, 1000);

    // Same 64 KiB page, completely disjoint bytes (e.g. a neighbor buffer).
    assert_eq!(classify_range(BASE_PAGE, 0x4000), Overlap::PageMateDisjoint);
    assert_eq!(classify_range(ARGS_AT + ARGS_LEN, 1024), Overlap::PageMateDisjoint);
    // Exact overlap (interior, head straddle, tail straddle).
    assert_eq!(classify_range(ARGS_AT, ARGS_LEN), Overlap::ExactArgs);
    assert_eq!(classify_range(ARGS_AT - 16, 32), Overlap::ExactArgs);
    assert_eq!(classify_range(ARGS_AT + ARGS_LEN - 1, 64), Overlap::ExactArgs);
    // Unrelated page.
    assert_eq!(classify_range(BASE_PAGE + GRANULE, 4096), Overlap::Clear);
    assert_eq!(classify_range(BASE_PAGE - GRANULE, 4096), Overlap::Clear);
    test_reset();
}

#[test]
fn gpu_only_args_flag_clears_after_cpu_touch_and_expires_after_keep_ms() {
    let _serial = crate::test_serial::lock();
    test_reset();
    note_args_range(ARGS_AT, ARGS_LEN, 1000);
    assert!(is_gpu_only_args(ARGS_AT, ARGS_AT + ARGS_LEN, 2000));
    assert!(!is_gpu_only_args(ARGS_AT, ARGS_AT + ARGS_LEN, 1000 + KEEP_MS + 1));

    // Adjacent non-overlapping insertion must not taint or merge.
    note_args_range(ARGS_AT + ARGS_LEN, 32, 2000);
    mark_cpu_touched(ARGS_AT, ARGS_AT + ARGS_LEN);
    assert!(!is_gpu_only_args(ARGS_AT, ARGS_AT + ARGS_LEN, 2500));
    assert!(is_gpu_only_args(ARGS_AT + ARGS_LEN, ARGS_AT + ARGS_LEN + 32, 2500));
    test_reset();
}

#[test]
fn seal_needed_skips_non_args_and_catches_straddling_args() {
    assert!(!seal_needed(0x1000, 0x2000, 0x1500, 0), "copy/IB note_place entries do not force a seal");
    assert!(seal_needed(0x1000, 0x2000, 0x1000, 12));
    assert!(seal_needed(0x1000, 0x2000, 0x0ff8, 12), "straddling start of range must seal");
    assert!(!seal_needed(0x1000, 0x2000, 0x0ff0, 12), "ends before range_start");
    assert!(!seal_needed(0x1000, 0x2000, 0x2000, 12), "starts at range_end");
}

#[test]
fn split_bans_isolate_overlapping_wings_and_never_widen_neighbors() {
    let mut b = Bans::default();
    let big_start = 0x73_0000_0000u64;
    let big_end = big_start + (6 << 20);
    let tiny_start = big_start + 0x10_0000;
    let tiny_end = tiny_start + 480;

    // Existing Soft ban on a 6 MiB range.
    b.add_with_split(big_start, big_end, Kind::Soft, 0, true, 4000, 4, true, false);
    assert!(b.blocks(big_start, big_end, 500));
    assert!(!b.blocks(big_start, big_end, 1000), "split first Soft cooldown is 1 s");

    // Overlapping tiny ban at t=500ms: only the tiny 480B gets strike 2 (4 s).
    b.add_with_split(tiny_start, tiny_end, Kind::Soft, 500, true, 4000, 4, true, false);
    assert_eq!(b.strikes(tiny_start, tiny_end), 2);
    assert!(b.blocks(tiny_start, tiny_end, 4499));
    assert!(!b.blocks(tiny_start, tiny_end, 4500));

    // Left and right wings of the 6 MiB buffer kept their original strike 1 and expiry (1000 ms).
    assert_eq!(b.strikes(big_start, big_start + 4096), 1);
    assert_eq!(b.strikes(tiny_end + 4096, big_end), 1);
    assert!(!b.blocks(big_start, tiny_start, 1000), "left wing lifted at 1 s, not poisoned to 4.5 s");
    assert!(!b.blocks(tiny_end, big_end, 1000), "right wing lifted at 1 s, not poisoned to 4.5 s");
}

#[test]
fn split_bans_preserve_hard_ban_without_poisoning_adjacent_bytes() {
    let mut b = Bans::default();
    let hard_lo = 0xf65f_ffc0u64;
    let hard_hi = hard_lo + 32;
    let neighbor_lo = 0xf65f_0000u64;
    let neighbor_hi = 0xf660_0000u64;

    b.add_with_split(hard_lo, hard_hi, Kind::Hard, 0, true, 4000, 4, true, false);
    // Soft ban spanning the whole page containing the Hard tiny range.
    b.add_with_split(neighbor_lo, neighbor_hi, Kind::Soft, 100, true, 4000, 4, true, false);

    // Hard 32B stays blocked forever.
    assert!(b.blocks(hard_lo, hard_hi, 10_000_000_000));
    // Disjoint neighbor bytes on the same page expire after 1 s instead of inheriting forever.
    assert!(b.blocks(neighbor_lo, hard_lo, 1099));
    assert!(!b.blocks(neighbor_lo, hard_lo, 1100));
    assert!(!b.blocks(hard_hi, neighbor_hi, 1100));

    // Re-adding Soft strictly inside Hard is a no-op and never weakens Hard.
    b.add_with_split(hard_lo, hard_hi, Kind::Soft, 200, true, 4000, 4, true, false);
    assert!(b.blocks(hard_lo, hard_hi, 10_000_000_000));
}

#[test]
fn split_bans_decay_strikes_after_quiet_window_and_keep_store_thrash_protection() {
    let mut b = Bans::default();
    let s = 0x73_1000_0000u64;
    let e = s + (1 << 20);

    // Strike 1 (GPU-only args Soft): 500 ms.
    b.add_with_split(s, e, Kind::Soft, 0, true, 4000, 4, true, true);
    assert!(b.blocks(s, e, 499) && !b.blocks(s, e, 500));

    // Quiet for SPLIT_DECAY_QUIET_MS (20 s) -> previous strike decays 1 -> 0, next Soft is still strike 1!
    let t1 = 500 + SPLIT_DECAY_QUIET_MS;
    b.add_with_split(s, e, Kind::Soft, t1, true, 4000, 4, true, false);
    assert_eq!(b.strikes(s, e), 1, "decayed back to strike 1 after quiet period");
    assert!(!b.blocks(s, e, t1 + 1000));

    // Store still has weight 2: first store = 4 s (vs 16 s legacy), second store right away = permanent!
    let mut st = Bans::default();
    st.add_with_split(s, e, Kind::Store, 0, true, 4000, 4, true, false);
    assert_eq!(st.strikes(s, e), 2);
    assert!(st.blocks(s, e, 3999) && !st.blocks(s, e, 4000));
    st.add_with_split(s, e, Kind::Store, 5000, true, 4000, 4, true, false);
    assert_eq!(st.strikes(s, e), 4);
    assert!(st.blocks(s, e, 10_000_000_000), "two consecutive stores remain banned for the run");
}

#[test]
fn calm_budget_switches_to_fast_mode_after_consecutive_give_ups() {
    let _serial = crate::test_serial::lock();
    test_reset();
    assert_eq!(calm_budget(0), (SPLIT_CALM_MS, 100, false));
    assert_eq!(calm_budget(1), (SPLIT_CALM_MS, 100, false));
    assert_eq!(calm_budget(2), (SPLIT_CALM_MS, SPLIT_FAST_MOST_MS, true));

    record_calm_outcome(true, false);
    assert!(!current_calm_budget().2);
    record_calm_outcome(true, false);
    assert!(current_calm_budget().2);
    record_calm_outcome(true, true);
    assert!(!current_calm_budget().2, "calm moment resets streak");
    test_reset();
}

#[test]
fn edge_echo_skip_is_strictly_bounded_per_shadow() {
    let _serial = crate::test_serial::lock();
    test_reset();
    for _ in 0..MAX_ECHO_SKIPS_PER_SHADOW {
        assert!(allow_edge_echo_skip(42, 4));
    }
    assert!(!allow_edge_echo_skip(42, 4), "capped per shadow");
    assert!(allow_edge_echo_skip(43, 4), "other shadow has its own budget");
    test_reset();
}

#[test]
fn tracker_and_bans_stay_bounded_under_stress_and_export_all_counters() {
    let _serial = crate::test_serial::lock();
    test_reset();
    for i in 0..(MAX_RANGES as u64 * 2) {
        let addr = 0xf500_0000 + i * 0x1000;
        note_args_range(addr, 480, i * 10);
    }
    assert!(TRACKER.read().ranges.len() <= MAX_RANGES);

    let mut b = Bans::default();
    for i in 0..2000u64 {
        let s = 0x73_0000_0000 + i * 0x2000;
        b.add_with_split(s, s + 4096, Kind::Soft, i, true, 100, 4, true, i % 3 == 0);
        if i % 5 == 0 {
            // Partially overlap previous entry to exercise splitting path heavily.
            b.add_with_split(s + 512, s + 1024, Kind::Soft, i + 1, true, 100, 4, true, false);
        }
    }
    assert!(b.live(0) > 0);
    let _ = bans::split_cooldown_ms(Kind::Soft, 1, true, 4000, 4, true);

    let mut out = Vec::new();
    counts(&mut out);
    for key in [
        "vram_shadow.args_split.on",
        "vram_shadow.args_split.args_ranges_tracked",
        "vram_shadow.args_split.args_ranges_noted",
        "vram_shadow.args_split.args_ranges_evicted",
        "vram_shadow.args_split.classify_clear",
        "vram_shadow.args_split.classify_page_mate_disjoint",
        "vram_shadow.args_split.classify_exact_args",
        "vram_shadow.args_split.seal_matched_args",
        "vram_shadow.args_split.seal_skipped_non_args",
        "vram_shadow.args_split.named_args_only",
        "vram_shadow.args_split.named_place_only",
        "vram_shadow.args_split.ban_split_remainders",
        "vram_shadow.args_split.ban_strikes_decayed",
        "vram_shadow.args_split.ban_fast_cooldown",
        "vram_shadow.args_split.ban_cpu_touched_args",
        "vram_shadow.args_split.calm_fast_waits",
        "vram_shadow.args_split.calm_ms_saved_est",
        "vram_shadow.args_split.edge_echo_skipped",
        "vram_shadow.args_split.edge_echo_bytes",
        "vram_shadow.args_split.edge_args_overlap",
        "vram_shadow.args_split.edge_page_mate_disjoint",
        "vram_shadow.args_split.args_views_disjoint",
        "vram_shadow.args_split.args_views_overlap",
    ] {
        assert!(out.iter().any(|(k, _)| k == key), "missing counter {key}");
    }
    test_reset();
}
