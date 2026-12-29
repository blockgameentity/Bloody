use super::*;

#[test]
fn switch_is_default_off_and_accepts_truthy_values() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("maybe")] {
        assert!(!parse_enabled(off), "{off:?} must be off");
    }
    for on in [Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some("True")] {
        assert!(parse_enabled(on), "{on:?} must be on");
    }
}

#[test]
fn pool_batch_sort_puts_largest_priority_buffer_first_only_when_v3_is_on() {
    let f462 = (0x70_f462_0000u64, 24u64 << 20);
    let small_pool = (0x70_e1c7_0000u64, 3_686_400u64);
    let regular = (0x73_0000_0000u64, 512u64 << 10);
    let mut off = vec![(small_pool, true), (f462, true), (regular, false)];
    off.sort_by_key(|&((s, l), p)| pool_batch_sort_key(false, p, l, s));
    assert_eq!(off[0].0, small_pool, "legacy puts smallest priority first");
    assert_eq!(off[1].0, f462);
    assert_eq!(off[2].0, regular);

    let mut on = vec![(small_pool, true), (f462, true), (regular, false)];
    on.sort_by_key(|&((s, l), p)| pool_batch_sort_key(true, p, l, s));
    assert_eq!(on[0].0, f462, "v3 puts 24 MiB pool buffer first in Batch #1");
    assert_eq!(on[1].0, small_pool);
    assert_eq!(on[2].0, regular, "non-priority stays behind priority");
}

#[test]
fn cap_until_hold_bounds_excess_without_shortening_cause_hold() {
    // Cause ends at 160, planned quarantine escalated to 960 -> capped to 224 (160 + 64).
    let (until, saved) = cap_until_hold(960, 160);
    assert_eq!(until, 224);
    assert_eq!(saved, 736);
    // Already within cause_hold + EXTRA_HOLD_CAP -> untouched.
    assert_eq!(cap_until_hold(200, 160), (200, 0));
    // Never shortens below cause_hold (prevents fallback_demote storm).
    assert_eq!(cap_until_hold(100, 160), (160, 0));
    // Non-grid cause_hold rounds cap up to FINE_GRID (16).
    assert_eq!(cap_until_hold_with(500, 101, EXTRA_HOLD_CAP), (176, 324));
    // With args_split active, extra cap tightens to 16 frames, never below cause_hold.
    assert_eq!(cap_until_hold_with(500, 160, 16), (176, 324));
    assert_eq!(cap_until_hold_with(100, 160, 16), (160, 0));

    let _serial = crate::test_serial::lock();
    super::super::vram_shadow::args::split::set_test_override(Some(true));
    assert_eq!(cap_until_hold(500, 160), (176, 324));
    super::super::vram_shadow::args::split::set_test_override(Some(false));
    assert_eq!(cap_until_hold(500, 160), (224, 276));
    super::super::vram_shadow::args::split::set_test_override(None);
}

#[test]
fn reask_book_enforces_gap_and_per_page_cap() {
    let mut book = ReaskBook::default();
    let t0 = Instant::now();
    let page = 0x73_1000_0000u64;
    assert!(book.allow(page, t0), "1st re-ask allowed");
    assert!(!book.allow(page, t0 + Duration::from_millis(200)), "gap enforced");
    assert!(book.allow(page, t0 + REASK_GAP), "2nd re-ask allowed after gap");
    assert!(book.allow(page, t0 + REASK_GAP * 2), "3rd re-ask allowed after gap");
    assert!(!book.allow(page, t0 + REASK_GAP * 3), "capped at REASK_CAP");
    assert!(book.allow(page + GRANULE, t0), "distinct page has its own budget");
}

#[test]
fn args_edge_only_vs_overlap_distinguishes_sub_page_neighbours() {
    let _serial = crate::test_serial::lock();
    set_test_override(Some(true));
    let page = 0x73_4dab_0000u64;
    let args_va = page + 0x5310;
    let args_len = 3072u64;
    let view_va = page + 0x6a10;
    let view_len = 5_990_400u64;
    super::super::vram_tiles::written::args::test_mark_range(args_va, args_len);

    assert!(super::super::vram_tiles::written::args::contains(view_va), "page stays blocked for sparse tiles");
    assert!(!super::super::vram_tiles::written::args::overlaps_bytes(view_va, view_len));
    assert!(super::super::vram_tiles::written::args::edge_only_disjoint(view_va, view_len));
    assert!(!super::super::vram_tiles::written::args::edge_only_disjoint(args_va, args_len));

    let b0 = C_ARGS_EDGE_B.load(Relaxed);
    let o0 = C_ARGS_OVERLAP_B.load(Relaxed);
    note_args_view(view_va, view_len);
    note_args_view(args_va, args_len);
    assert_eq!(C_ARGS_EDGE_B.load(Relaxed) - b0, view_len);
    assert_eq!(C_ARGS_OVERLAP_B.load(Relaxed) - o0, args_len);

    super::super::vram_tiles::written::args::test_forget_page(page, 1);
    set_test_override(None);
}

#[test]
fn counts_exports_all_v3_metrics() {
    let mut out = Vec::new();
    counts(&mut out);
    for key in [
        "pcie_slim_v3.on",
        "pcie_slim_v3.pool_batch_reordered",
        "pcie_slim_v3.quiet_backoff_lifted",
        "pcie_slim_v3.quiet_expired_now",
        "pcie_slim_v3.cool_quarantine_capped",
        "pcie_slim_v3.cool_frames_saved",
        "pcie_slim_v3.cool_collateral_views",
        "pcie_slim_v3.cool_collateral_frames",
        "pcie_slim_v3.np_quiet.coherent_defer_views",
        "pcie_slim_v3.np_quiet.no_views_views",
        "pcie_slim_v3.np_quiet.other_ready_views",
        "pcie_slim_v3.np_quiet.reasked_views",
        "pcie_slim_v3.np_quiet.reask_capped_views",
        "pcie_slim_v3.args.edge_only_views",
        "pcie_slim_v3.args.overlap_views",
    ] {
        assert!(out.iter().any(|(k, _)| k == key), "missing counter {key}");
    }
}
