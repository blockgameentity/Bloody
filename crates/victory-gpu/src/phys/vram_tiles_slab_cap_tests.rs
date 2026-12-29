//! Unit, budget, and stress tests for `vram_tiles_slab_cap`.

use super::*;

#[test]
fn switch_parser_is_default_off_trimmed_and_case_insensitive() {
    for off in [None, Some(""), Some("  "), Some("0"), Some("off"), Some("false"), Some("no"), Some("yes")] {
        assert!(!parse_switch(off), "{off:?}");
    }
    for on in [Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some(" true "), Some("True")] {
        assert!(parse_switch(on), "{on:?}");
    }
}

#[test]
fn max_mib_parser_rejects_zero_invalid_and_overflow() {
    assert_eq!(parse_max_mib(None), None);
    assert_eq!(parse_max_mib(Some("")), None);
    assert_eq!(parse_max_mib(Some("0")), None);
    assert_eq!(parse_max_mib(Some("abc")), None);
    assert_eq!(parse_max_mib(Some("-1")), None);
    assert_eq!(parse_max_mib(Some(&u64::MAX.to_string())), None);
    assert_eq!(parse_max_mib(Some(" 3072 ")), Some(3 * GIB));
    assert_eq!(parse_max_mib(Some("4096")), Some(4 * GIB));
}

#[test]
fn steam_deck_16gib_uma_keeps_cap_zero() {
    let d = compute_cap(&CapInputs {
        is_uma: true,
        device_local_bytes: 16 * GIB,
        driver_budget_bytes: 14 * GIB,
        driver_usage_bytes: 6 * GIB,
        driver_exact: true,
        override_max_bytes: Some(4 * GIB),
        ..Default::default()
    });
    assert_eq!(d.tier, CapTier::UmaOff);
    assert_eq!(d.cap_bytes, 0);
    assert!(d.cap_reached);
    assert!(d.tight_headroom);
}

#[test]
fn gtx_1060_6gib_stays_at_or_below_1gib_and_respects_headroom() {
    // Plenty of room: clamped to 1 GiB even if override asks for more.
    let roomy = compute_cap(&CapInputs {
        device_local_bytes: 6 * GIB,
        driver_budget_bytes: 5600 * MIB,
        driver_usage_bytes: 2 * GIB,
        driver_exact: true,
        ledger_total_bytes: 2 * GIB,
        ledger_image_block_bytes: 1536 * MIB,
        override_max_bytes: Some(4 * GIB),
        ..Default::default()
    });
    assert_eq!(roomy.tier, CapTier::SmallDiscrete);
    assert_eq!(roomy.cap_bytes, GIB);
    assert_eq!(roomy.headroom_reserve_bytes, 1536 * MIB);
    assert!(roomy.free_headroom_bytes >= 1536 * MIB);

    // Tight card: image blocks take 3.5 GiB of 5.5 GiB -> cap drops to 512 MiB.
    let tight = compute_cap(&CapInputs {
        device_local_bytes: 6 * GIB,
        driver_budget_bytes: 5632 * MIB,
        driver_usage_bytes: 3584 * MIB,
        driver_exact: true,
        ledger_total_bytes: 3584 * MIB,
        ledger_image_block_bytes: 3 * GIB,
        current_slab_bytes: 512 * MIB,
        ..Default::default()
    });
    assert_eq!(tight.cap_bytes, 512 * MIB);
    assert!(tight.cap_reached);

    // Over reserve: refuses new slabs (cap = 0) so render targets never starve.
    let starved = compute_cap(&CapInputs {
        device_local_bytes: 6 * GIB,
        driver_budget_bytes: 5632 * MIB,
        driver_usage_bytes: 4608 * MIB,
        driver_exact: true,
        ledger_total_bytes: 4608 * MIB,
        ledger_image_block_bytes: 4 * GIB,
        current_slab_bytes: 256 * MIB,
        ..Default::default()
    });
    assert_eq!(starved.cap_bytes, 0);
    assert!(starved.tight_headroom);
    assert!(starved.cap_reached);
}

#[test]
fn discrete_16gib_scales_to_3gib_and_honors_override() {
    let base = CapInputs {
        device_local_bytes: 16 * GIB,
        driver_budget_bytes: 15 * GIB,
        driver_usage_bytes: 7 * GIB,
        driver_exact: true,
        ledger_total_bytes: 7 * GIB,
        ledger_image_block_bytes: 5 * GIB,
        current_slab_bytes: GIB,
        ..Default::default()
    };
    let d = compute_cap(&base);
    assert_eq!(d.tier, CapTier::MediumDiscrete);
    assert_eq!(d.cap_bytes, 3 * GIB);
    assert!(d.free_headroom_bytes >= 3 * GIB);
    assert_eq!(d.cold_batch_tiles, HIGH_COLD_TILES);
    assert_eq!(d.cold_turn, HIGH_COLD_TURN);

    let ov = compute_cap(&CapInputs { override_max_bytes: Some(2 * GIB), ..base });
    assert_eq!(ov.cap_bytes, 2 * GIB);
}

#[test]
fn rtx_4090_live_w7_rt_safe_scales_to_4gib_with_over_4gib_headroom() {
    // Live values from r200-w7-rt-safe/report.txt and counters-1-1.json:
    // budget 21867 MiB, usage 13451 MiB, ledger total 13292257280, slab 1400897536, image_block 10267656192.
    let d = compute_cap(&CapInputs {
        is_uma: false,
        device_local_bytes: 24 * GIB,
        driver_budget_bytes: 21_867 * MIB,
        driver_usage_bytes: 13_451 * MIB,
        driver_exact: true,
        ledger_total_bytes: 13_292_257_280,
        ledger_slab_bytes: 1_400_897_536,
        ledger_image_block_bytes: 10_267_656_192,
        current_slab_bytes: 1_400_897_536,
        override_max_bytes: None,
    });
    assert_eq!(d.tier, CapTier::LargeDiscrete);
    assert_eq!(d.cap_bytes, 4 * GIB);
    assert!(d.free_headroom_bytes >= 4 * GIB, "got {} MiB", d.free_headroom_bytes >> 20);
    assert!(!d.cap_reached);
    assert!(!d.tight_headroom);
    assert_eq!(d.cap_bytes % SLAB_SIZE, 0);
    assert_eq!(d.cold_batch_tiles, HIGH_COLD_TILES);
    assert_eq!(d.cold_turn, HIGH_COLD_TURN);
}

#[test]
fn non_exact_driver_budget_falls_back_to_ledger_and_never_underflows() {
    let d = compute_cap(&CapInputs {
        device_local_bytes: 24 * GIB,
        driver_budget_bytes: 0,
        driver_usage_bytes: 0,
        driver_exact: false,
        ledger_total_bytes: 16 * GIB,
        ledger_slab_bytes: GIB,
        ledger_image_block_bytes: 14 * GIB,
        current_slab_bytes: GIB,
        ..Default::default()
    });
    assert_eq!(d.non_slab_used_bytes, 15 * GIB);
    assert_eq!(d.cap_bytes, 4 * GIB);
    assert_eq!(d.free_headroom_bytes, 5 * GIB);

    // Ledger spike beyond budget clamps cleanly to 0 without wrapping.
    let overflow = compute_cap(&CapInputs {
        device_local_bytes: 24 * GIB,
        driver_budget_bytes: 20 * GIB,
        driver_usage_bytes: 1 * GIB,
        driver_exact: true,
        ledger_total_bytes: 25 * GIB,
        ledger_slab_bytes: GIB,
        ledger_image_block_bytes: 24 * GIB,
        current_slab_bytes: 2 * GIB,
        ..Default::default()
    });
    assert_eq!(overflow.cap_bytes, 0);
    assert!(overflow.tight_headroom);
    assert!(overflow.cap_reached);
}

#[test]
fn drain_pause_doubles_to_cap_and_resets() {
    let mut p = DrainPause::new();
    assert_eq!(p.next_sleep(), Duration::from_millis(100));
    assert_eq!(p.next_sleep(), Duration::from_millis(200));
    assert_eq!(p.next_sleep(), Duration::from_millis(400));
    assert_eq!(p.next_sleep(), Duration::from_millis(500));
    assert_eq!(p.next_sleep(), Duration::from_millis(500));
    p.reset();
    assert_eq!(p.next_sleep(), Duration::from_millis(100));
}

#[test]
fn counters_export_all_dynamic_cap_fields() {
    let mut out = Vec::new();
    push(&mut out);
    assert!(out.iter().all(|(k, _)| k.starts_with("vram_tiles.dynamic_cap.")));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.dynamic_cap.on"));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.dynamic_cap.cap_bytes"));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.dynamic_cap.cap_paused_drains"));
    assert!(out.iter().any(|(k, _)| k == "vram_tiles.dynamic_cap.fruitless_at_cap"));
}
