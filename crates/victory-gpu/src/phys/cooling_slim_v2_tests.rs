use super::*;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{PageKey, TileRegistry};

#[test]
fn switch_parser_accepts_only_explicit_truthy_values() {
    assert!(!parse_enabled(None));
    assert!(!parse_enabled(Some("")));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("false")));
    assert!(!parse_enabled(Some("off")));
    assert!(!parse_enabled(Some("yes")));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some(" 1 ")));
    assert!(parse_enabled(Some("on")));
    assert!(parse_enabled(Some("ON")));
    assert!(parse_enabled(Some("true")));
    assert!(parse_enabled(Some(" True ")));
}

#[test]
fn collateral_and_until_caps_preserve_cause_holds_and_never_shorten_when_off() {
    assert_eq!(cap_collateral_with(false, 500, 100), (500, 0));
    assert_eq!(cap_collateral_with(true, 500, 100), (100 + COLLATERAL_CAP_FRAMES, 500 - (100 + COLLATERAL_CAP_FRAMES)));
    assert_eq!(cap_collateral_with(true, 120, 100), (120, 0));

    // Until cap never cuts below cause_hold and caps excess to EXTRA_HOLD_CAP=16 (grid-aligned to 16).
    assert_eq!(cap_until_with(false, 900, 100), (900, 0));
    assert_eq!(cap_until_with(true, 900, 100), (128, 772)); // (100 + 16) rounded up to 16 = 128
    assert_eq!(cap_until_with(true, 900, 700), (720, 180)); // (700 + 16) rounded up to 16 = 720
    assert_eq!(cap_until_with(true, 500, 700), (700, 0), "never shortens below cause_hold");
}

#[test]
fn join_limits_break_collateral_domino_chains_and_bound_root_fanout() {
    assert_eq!(join_page_limit_for(false, false, true), 0);
    assert_eq!(join_page_limit_for(false, true, false), usize::MAX);
    assert_eq!(join_page_limit_for(false, true, true), usize::MAX);
    assert_eq!(join_page_limit_for(true, true, false), 0, "collateral views never join neighbours");
    assert_eq!(join_page_limit_for(true, true, true), MAX_JOIN_PAGES);
}

#[test]
fn tiered_pool_priority_filter_moves_mega_buffers_ahead_of_giant_and_small() {
    assert!(tiered_priority_filter(false, false, 3, 160));
    assert!(tiered_priority_filter(true, true, 3, 160), "pcie_slim_v3 already sorts largest-first");
    assert!(tiered_priority_filter(true, false, 0, 160), "tier 0: small buffers keep prio");
    // When a 24-48 MiB mega buffer is pending (max_tier = 3), 12-20 MiB and smaller defer.
    assert!(!tiered_priority_filter(true, false, 3, 160));
    assert!(!tiered_priority_filter(true, false, 3, 4 << 20));
    assert!(!tiered_priority_filter(true, false, 3, 16 << 20));
    assert!(tiered_priority_filter(true, false, 3, 24 << 20));
    assert!(tiered_priority_filter(true, false, 3, 36 << 20));
    assert!(tiered_priority_filter(true, false, 3, 48 << 20));
    // Once mega finishes (max_tier = 2), 12-20 MiB run ahead of 4-11 MiB and < 4 MiB.
    assert!(!tiered_priority_filter(true, false, 2, 8 << 20));
    assert!(tiered_priority_filter(true, false, 2, 16 << 20));
}

#[test]
fn subpage_digest_detects_edge_only_single_and_multi_changes() {
    let base = vec![0u8; GRANULE as usize];
    let d0 = SubpageDigest::of_page(&base);
    assert_eq!(d0.diff_mask(&d0), 0);

    let mut edge = base.clone();
    edge[0] = 1;
    let d_edge = SubpageDigest::of_page(&edge);
    assert_eq!(d0.diff_mask(&d_edge), 1);

    let mut both_edges = edge.clone();
    both_edges[GRANULE as usize - 1] = 2;
    let d_both = SubpageDigest::of_page(&both_edges);
    assert_eq!(d0.diff_mask(&d_both), EDGE_SUBPAGE_MASK);

    let mut interior = base.clone();
    interior[5 * SUBPAGE_BYTES + 12] = 9;
    let d_int = SubpageDigest::of_page(&interior);
    assert_eq!(d0.diff_mask(&d_int), 1 << 5);
}

#[test]
fn probe_book_releases_unchanged_after_gap_and_pins_changed_pages() {
    let mut book = ProbeBook::default();
    let page_a = vec![0xAAu8; GRANULE as usize];
    let mut page_b = page_a.clone();
    page_b[0] = 0xBB;
    let da = SubpageDigest::of_page(&page_a);
    let db = SubpageDigest::of_page(&page_b);

    let k_clean: PageKey = (1, 10);
    let k_dirty: PageKey = (1, 11);

    assert_eq!(book.observe(k_clean, 0x10_0000, da, 100), ProbeVerdict::Pending);
    assert_eq!(
        book.observe(k_clean, 0x10_0000, da, 100 + PROBE_MIN_GAP_FRAMES - 1),
        ProbeVerdict::Pending,
        "too soon to release"
    );
    assert_eq!(
        book.observe(k_clean, 0x10_0000, da, 100 + PROBE_MIN_GAP_FRAMES),
        ProbeVerdict::Release,
        "unchanged across full gap"
    );

    assert_eq!(book.observe(k_dirty, 0x11_0000, da, 100), ProbeVerdict::Pending);
    assert_eq!(book.observe(k_dirty, 0x11_0000, db, 108), ProbeVerdict::Changed(1));
    assert_eq!(
        book.observe(k_dirty, 0x11_0000, db, 200),
        ProbeVerdict::Pending,
        "changed page must never release early even if later quiet"
    );
}

#[test]
fn may_probe_release_never_touches_banned_or_cpu_struck_pages() {
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let (k_coll, k_struck, k_banned, k_live) = ((7, 0), (7, 1), (7, 2), (7, 3));
    for (k, va) in [(k_coll, 0x10_0000), (k_struck, 0x20_0000), (k_banned, 0x30_0000), (k_live, 0x40_0000)] {
        reg.insert_tile(k, 0, &[va], false);
    }

    // Collateral quarantine page (no strike, no ban): eligible.
    reg.quarantine_pages(&[k_coll], 500, 100, 100, 64);
    reg.demote_page_hold(k_coll, 500);
    assert!(may_probe_release(&reg, k_coll, 120));

    // CPU-struck page: NEVER eligible while struck.
    reg.demote_page_cooldown(k_struck, 100, 120, 3, false);
    reg.mark_cpu_struck(k_struck);
    reg.quarantine_pages(&[k_struck], 500, 220, 100, 64);
    assert!(!may_probe_release(&reg, k_struck, 120));

    // Permanently banned page: NEVER eligible.
    reg.demote_page_cooldown(k_banned, 100, 30, 0, false);
    reg.quarantine_pages(&[k_banned], 500, 100, 100, 64);
    assert!(!may_probe_release(&reg, k_banned, 120));

    // Live tile: NEVER eligible.
    assert!(!may_probe_release(&reg, k_live, 120));

    // Releasing the collateral page frees it immediately without touching struck/banned pages.
    assert!(reg.shorten_quarantine(k_coll, 0, 120));
    assert!(!reg.is_host_or_cooling(k_coll, 120));
    assert!(reg.is_host_or_cooling(k_struck, 120));
    assert!(reg.is_host(k_banned));
}

#[test]
fn telemetry_exports_cooling_slim_v2_namespace() {
    let mut out = Vec::new();
    counts(&mut out);
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.cooling_slim_v2.on"));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.cooling_slim_v2.probe_released"));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.cooling_slim_v2.probe_released_bytes"));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.cooling_slim_v2.probe_changed_pinned"));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.cooling_slim_v2.probe_changed_evicted"));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.cooling_slim_v2.probe_ineligible_dropped"));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.cooling_slim_v2.probe_cursor_wraps"));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.cooling_slim_v2.pool_mega_prioritized"));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.cooling_slim_v2.pool_giant_prioritized"));
    assert!(out.iter().all(|(k, _)| k.starts_with("vram_tiles.cooling_slim_v2.")));
}

#[test]
fn pool_promote_tiers_mega_giant_large_and_sub_mib_buffers() {
    let _serial = crate::test_serial::lock();
    super::super::test_reset();
    let mega = 0x70_5f8f_0000u64;
    let mega_len = 48 << 20;
    let giant = 0x70_5b4f_0000u64;
    let giant_len = 16 << 20;
    let small = 0x70_5b4e_0000u64;
    let small_len = 64 << 10;
    crate::devmem::pool::reserved(mega, mega_len, 0x2404, 0x23);
    crate::devmem::pool::reserved(giant, giant_len, 0x2404, 0x23);
    crate::devmem::pool::reserved(small, small_len, 0x2404, 0x23);

    super::super::set_test_override(Some(true));
    crate::phys::pcie_slim_v3::set_test_override(Some(false));
    set_test_override(Some(true));

    assert!(super::super::fast_track(small, small_len, 64 << 20), "64 KiB aligned pool buffer qualifies");
    assert!(super::super::fast_track(giant, giant_len, 64 << 20));
    assert!(super::super::fast_track(mega, mega_len, 64 << 20));
    assert!(super::super::is_priority(mega, mega_len), "48 MiB mega buffer must lead Batch #1");
    assert!(!super::super::is_priority(giant, giant_len), "16 MiB waits behind 48 MiB");
    assert!(!super::super::is_priority(small, small_len), "64 KiB waits behind 48 MiB");

    super::super::finish_priority(mega, mega_len, true);
    assert!(super::super::is_priority(giant, giant_len), "once mega finishes, 16 MiB leads");
    assert!(!super::super::is_priority(small, small_len), "64 KiB still waits behind 16 MiB");

    super::super::finish_priority(giant, giant_len, true);
    assert!(super::super::is_priority(small, small_len), "once giant finishes, 64 KiB gets priority");

    set_test_override(None);
    crate::phys::pcie_slim_v3::set_test_override(None);
    super::super::set_test_override(None);
    crate::devmem::pool::released(small);
    crate::devmem::pool::released(giant);
    crate::devmem::pool::released(mega);
    super::super::test_reset();
}

#[test]
fn rotating_probe_cursor_sweeps_past_front_slice_and_changed_evicts_under_pressure() {
    let mut book = ProbeBook::default();
    let base_va = 0x73_0000_0000u64;
    let page_a = vec![0x11u8; GRANULE as usize];
    let mut page_b = page_a.clone();
    page_b[0] = 0x22;
    let da = SubpageDigest::of_page(&page_a);
    let db = SubpageDigest::of_page(&page_b);

    // Fill with 1200 old changed entries and remaining clean entries up to PROBE_SLOTS.
    for i in 0..1200u64 {
        let k = (0x50, i);
        assert_eq!(book.observe(k, base_va + i * GRANULE, da, 100), ProbeVerdict::Pending);
        assert_eq!(book.observe(k, base_va + i * GRANULE, db, 108), ProbeVerdict::Changed(1));
    }
    for i in 1200..(PROBE_SLOTS as u64) {
        let k = (0x50, i);
        assert_eq!(book.observe(k, base_va + i * GRANULE, da, 180), ProbeVerdict::Pending);
    }
    assert_eq!(book.entries.len(), PROBE_SLOTS);
    assert_eq!(book.changed_count(), 1200);

    // Inserting a new clean page at frame 200 evicts aged changed entries (> 32 frames old)
    // instead of silently dropping the clean candidate.
    let k_new = (0x50, 9999);
    assert_eq!(book.observe(k_new, base_va + 9999 * GRANULE, da, 200), ProbeVerdict::Pending);
    assert!(book.entries.contains_key(&k_new));
    assert_eq!(book.changed_count(), 0);

    // Verify rotating cursor visits held_vas past the first batch without getting stuck at index 0.
    let total_held = PROBE_BATCH * 2 + 88;
    let held: Vec<u64> = (0..total_held as u64).map(|i| 0x74_0000_0000 + i * GRANULE).collect();
    let key_at = |va: u64| Some((0x74, (va - 0x74_0000_0000) / GRANULE));
    let (c1, cur1, wrap1) = probe::select_candidates(None, 200, &held, 0, PROBE_BATCH, 128, &key_at);
    assert_eq!(c1.len(), PROBE_BATCH);
    assert_eq!(cur1, PROBE_BATCH);
    assert!(!wrap1);
    let (c2, cur2, wrap2) = probe::select_candidates(None, 200, &held, cur1, PROBE_BATCH, 128, &key_at);
    assert_eq!(c2[0].1, held[PROBE_BATCH]);
    assert_eq!(cur2, PROBE_BATCH * 2);
    assert!(!wrap2);
    let (_c3, cur3, wrap3) = probe::select_candidates(None, 200, &held, cur2, PROBE_BATCH, 128, &key_at);
    assert!(wrap3);
    assert!(cur3 < total_held);
}

#[test]
fn cooling_hold_time_model_shrinks_collateral_and_releases_clean_cohort_in_two_ticks() {
    let _serial = crate::test_serial::lock();
    // Model 256 quarantined collateral pages across 2 ticks (~18 frames/tick) at 18 fps.
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let base_va = 0x73_5000_0000u64;
    let total = 256u64;
    let keys: Vec<PageKey> = (0..total).map(|i| (0x88, i)).collect();
    let held_vas: Vec<u64> = (0..total).map(|i| base_va + i * GRANULE).collect();
    let legacy_until = cap_collateral_with(false, 100 + 600, 100).0;
    let slim_until = cap_collateral_with(true, 100 + 600, 100).0;
    assert_eq!(legacy_until, 700);
    assert_eq!(slim_until, 100 + COLLATERAL_CAP_FRAMES);
    assert!(slim_until - 100 <= 24, "collateral hold capped at 24 frames (vs 48 before)");

    reg.quarantine_pages(&keys, 100 + 600, 100, 100, 1024);
    let key_at = |va: u64| Some((0x88, (va - base_va) / GRANULE));
    let clean = SubpageDigest::of_page(&vec![0x5Au8; GRANULE as usize]);
    let reg_cell = std::cell::RefCell::new(reg);

    // Tick 1 (frame 100): registers all 256 pages in one PROBE_BATCH=256.
    let r1 = probe_and_release_with(
        100,
        &held_vas,
        key_at,
        |cands| {
            let r = reg_cell.borrow();
            cands.iter().copied().filter(|&(k, _)| may_probe_release(&r, k, 100)).collect()
        },
        |_va, _buf| Some(clean),
        |ks| {
            let mut r = reg_cell.borrow_mut();
            ks.iter().filter(|&&k| may_probe_release(&r, k, 100) && r.shorten_quarantine(k, 0, 100)).count() as u64
        },
    );
    assert!(!r1);

    // Tick 2 (frame 118, +18 frames): PROBE_VERIFY_CAP=256 releases all 256 pages in ONE tick!
    let released = probe_and_release_with(
        118,
        &held_vas,
        key_at,
        |cands| {
            let r = reg_cell.borrow();
            cands.iter().copied().filter(|&(k, _)| may_probe_release(&r, k, 118)).collect()
        },
        |_va, _buf| Some(clean),
        |ks| {
            let mut r = reg_cell.borrow_mut();
            ks.iter().filter(|&&k| may_probe_release(&r, k, 118) && r.shorten_quarantine(k, 0, 118)).count() as u64
        },
    );
    assert!(released);
    let r = reg_cell.borrow();
    let still_held = keys.iter().filter(|&&k| r.is_host_or_cooling(k, 118)).count();
    assert_eq!(still_held, 0, "all 256 unchanged collateral pages released in 1 verify tick");
    if let Some(b) = PROBE_BOOK.lock().as_mut() {
        b.drop_keys(&keys);
    }
}

#[test]
fn probe_and_release_with_frees_unchanged_collateral_and_keeps_dirty_page_held() {
    let _serial = crate::test_serial::lock();
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let (k_clean, k_dirty) = ((99, 1), (99, 2));
    let (va_clean, va_dirty) = (0x99_0001_0000u64, 0x99_0002_0000u64);
    reg.quarantine_pages(&[k_clean, k_dirty], 500, 100, 100, 64);
    let key_at = |va: u64| match va {
        v if v == va_clean => Some(k_clean),
        v if v == va_dirty => Some(k_dirty),
        _ => None,
    };
    let page_a = vec![0x33u8; GRANULE as usize];
    let mut page_b = page_a.clone();
    page_b[42] = 0x77;
    let d_a = SubpageDigest::of_page(&page_a);
    let d_b = SubpageDigest::of_page(&page_b);

    // First observation at frame 100: nothing released yet.
    let reg_cell = std::cell::RefCell::new(reg);
    let released1 = probe_and_release_with(
        100,
        &[va_clean, va_dirty],
        key_at,
        |cands| {
            let r = reg_cell.borrow();
            cands.iter().copied().filter(|&(k, _)| may_probe_release(&r, k, 100)).collect()
        },
        |_va, _buf| Some(d_a),
        |keys| {
            let mut r = reg_cell.borrow_mut();
            keys.iter().filter(|&&k| may_probe_release(&r, k, 100) && r.shorten_quarantine(k, 0, 100)).count() as u64
        },
    );
    assert!(!released1);

    // Second observation after PROBE_MIN_GAP_FRAMES: clean releases, dirty stays held!
    let now = 100 + PROBE_MIN_GAP_FRAMES;
    let released2 = probe_and_release_with(
        now,
        &[va_clean, va_dirty],
        key_at,
        |cands| {
            let r = reg_cell.borrow();
            cands.iter().copied().filter(|&(k, _)| may_probe_release(&r, k, now)).collect()
        },
        |va, _buf| Some(if va == va_clean { d_a } else { d_b }),
        |keys| {
            let mut r = reg_cell.borrow_mut();
            keys.iter().filter(|&&k| may_probe_release(&r, k, now) && r.shorten_quarantine(k, 0, now)).count() as u64
        },
    );
    assert!(released2);
    let r = reg_cell.borrow();
    assert!(!r.is_host_or_cooling(k_clean, now), "unchanged collateral page released");
    assert!(r.is_host_or_cooling(k_dirty, now), "dirty page remains quarantined");
    // Clean up static probe book entry for k_dirty so tests stay isolated.
    if let Some(b) = PROBE_BOOK.lock().as_mut() {
        b.drop_keys(&[k_clean, k_dirty]);
    }
}

#[test]
fn probe_drops_ineligible_entries_and_uses_leftover_batch_budget() {
    let _serial = crate::test_serial::lock();
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let (k_stale, k_live) = ((0xab, 1), (0xab, 2));
    let (va_stale, va_live) = (0xab_0001_0000u64, 0xab_0002_0000u64);
    reg.quarantine_pages(&[k_stale, k_live], 500, 100, 100, 64);
    let key_at = |va: u64| match va {
        v if v == va_stale => Some(k_stale),
        v if v == va_live => Some(k_live),
        _ => None,
    };
    let clean = SubpageDigest::of_page(&vec![0x44u8; GRANULE as usize]);
    let reg_cell = std::cell::RefCell::new(reg);

    // Tick 1: both pages enter PROBE_BOOK.
    probe_and_release_with(
        100,
        &[va_stale, va_live],
        key_at,
        |cands| {
            let r = reg_cell.borrow();
            cands.iter().copied().filter(|&(k, _)| may_probe_release(&r, k, 100)).collect()
        },
        |_va, _buf| Some(clean),
        |_| 0,
    );
    assert!(PROBE_BOOK.lock().as_ref().is_some_and(|b| b.entries.contains_key(&k_stale)));

    // External promotion/ban makes k_stale ineligible before tick 2.
    reg_cell.borrow_mut().mark_host(k_stale);
    let now = 100 + PROBE_MIN_GAP_FRAMES;
    let released = probe_and_release_with(
        now,
        &[va_live],
        key_at,
        |cands| {
            let r = reg_cell.borrow();
            cands.iter().copied().filter(|&(k, _)| may_probe_release(&r, k, now)).collect()
        },
        |_va, _buf| Some(clean),
        |ks| {
            let mut r = reg_cell.borrow_mut();
            ks.iter().filter(|&&k| may_probe_release(&r, k, now) && r.shorten_quarantine(k, 0, now)).count() as u64
        },
    );
    assert!(released, "live clean page must still release");
    assert!(
        PROBE_BOOK.lock().as_ref().is_none_or(|b| !b.entries.contains_key(&k_stale)),
        "ineligible entry must be dropped immediately instead of pinning a probe slot"
    );
    assert!(reg_cell.borrow().is_host(k_stale), "banned page stays protected");

    // Leftover batch budget drains ready unchanged entries beyond `verify_cap`.
    let mut book = ProbeBook::default();
    for i in 0..10u64 {
        book.observe((0xac, i), 0xac_0000_0000 + i * GRANULE, clean, 100);
    }
    let (cands, _, _) = probe::select_candidates(Some(&book), 120, &[], 0, 8, 2, &|_| None);
    assert_eq!(cands.len(), 8, "should fill leftover batch budget beyond verify_cap=2");
    if let Some(b) = PROBE_BOOK.lock().as_mut() {
        b.drop_keys(&[k_stale, k_live]);
    }
}
