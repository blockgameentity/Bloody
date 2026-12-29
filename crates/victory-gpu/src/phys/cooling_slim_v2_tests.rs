use super::*;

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

    // Until cap never cuts below cause_hold and caps excess to EXTRA_HOLD_CAP (grid-aligned to 16).
    assert_eq!(cap_until_with(false, 900, 100), (900, 0));
    assert_eq!(cap_until_with(true, 900, 100), (144, 756)); // (100 + 32) rounded up to 16 = 144
    assert_eq!(cap_until_with(true, 900, 700), (736, 164)); // (700 + 32) rounded up to 16 = 736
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
fn giant_pool_priority_filter_moves_large_buffers_ahead_of_tiny_ones() {
    assert!(giant_priority_filter(false, false, true, 160));
    assert!(giant_priority_filter(true, true, true, 160), "pcie_slim_v3 already sorts largest-first");
    assert!(giant_priority_filter(true, false, false, 160), "no giant pending: small buffers keep prio");
    assert!(!giant_priority_filter(true, false, true, 160));
    assert!(!giant_priority_filter(true, false, true, 4 << 20));
    assert!(giant_priority_filter(true, false, true, 24 << 20));
    assert!(giant_priority_filter(true, false, true, 48 << 20));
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
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.cooling_slim_v2.pool_giant_prioritized"));
    assert!(out.iter().all(|(k, _)| k.starts_with("vram_tiles.cooling_slim_v2.")));
}

#[test]
fn pool_promote_prioritizes_giant_buffers_when_cooling_slim_v2_is_on() {
    let _serial = crate::test_serial::lock();
    super::super::test_reset();
    let giant = 0x70_7384_0000u64;
    let giant_len = 24 << 20;
    let small = 0x70_5b4e_0000u64;
    let small_len = 2 << 20;
    crate::devmem::pool::reserved(giant, giant_len, 0x2404, 0x23);
    crate::devmem::pool::reserved(small, small_len, 0x2404, 0x23);

    super::super::set_test_override(Some(true));
    crate::phys::pcie_slim_v3::set_test_override(Some(false));
    set_test_override(Some(true));

    assert!(super::super::fast_track(small, small_len, 64 << 20));
    assert!(super::super::fast_track(giant, giant_len, 64 << 20));
    assert!(super::super::is_priority(giant, giant_len), "24 MiB giant must keep priority");
    assert!(!super::super::is_priority(small, small_len), "2 MiB buffer must wait behind giant");

    super::super::finish_priority(giant, giant_len, true);
    assert!(super::super::is_priority(small, small_len), "once giant finishes, small gets priority back");

    set_test_override(None);
    crate::phys::pcie_slim_v3::set_test_override(None);
    super::super::set_test_override(None);
    crate::devmem::pool::released(small);
    crate::devmem::pool::released(giant);
    super::super::test_reset();
}

#[test]
fn probe_and_release_with_frees_unchanged_collateral_and_keeps_dirty_page_held() {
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
