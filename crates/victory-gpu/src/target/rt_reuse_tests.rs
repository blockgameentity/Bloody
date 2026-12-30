use super::*;

fn shape(bytes: u64) -> RtShape {
    RtShape {
        format_raw: 97, // R16G16B16A16_SFLOAT
        width: 3840,
        height: 2160,
        usage_raw: 0x1f,
        alloc_bytes: bytes,
    }
}

fn probe(key: usize, last_used_frame: u64, bytes: u64) -> RtProbe {
    RtProbe {
        key,
        shape: shape(bytes),
        last_used_frame,
        in_uploaded: false,
        gpu_writable: true,
        is_mapped: false,
        is_quiet: true,
        copied_must_stay: false,
        has_uav_twin: false,
        shared_image: false,
        is_2d: true,
        array_layers: 1,
        mip_levels: 1,
    }
}

#[test]
fn safety_predicate_protects_live_pools_luts_cubemaps_and_shared_targets() {
    let wf = 10_000;
    let wm = 40_000;
    let now_f = wf + PRE_WORLD_GRACE_FRAMES;
    let now_ms = wm + PRE_WORLD_GRACE_MS;

    // Valid pre-world 4K single-mip single-layer RT passes.
    let mut skips = SkipTally::default();
    let ok = probe(1, 2000, 64 << 20);
    assert_eq!(
        classify_candidate(&ok, now_f, now_ms, wf, wm, false, 0, &mut skips),
        Some(EvictReason::PreWorld)
    );
    assert_eq!(skips, SkipTally::default());

    // Pre-world entry gate: never evict before entering the world.
    let mut skips = SkipTally::default();
    assert_eq!(classify_candidate(&ok, now_f, now_ms, 0, 0, false, 0, &mut skips), None);
    assert_eq!(skips.young, 1);

    // Uploaded read-only streaming pool belongs to readonly_cap.
    let mut uploaded = ok;
    uploaded.in_uploaded = true;
    let mut skips = SkipTally::default();
    assert_eq!(classify_candidate(&uploaded, now_f, now_ms, wf, wm, false, 0, &mut skips), None);
    assert_eq!(skips.uploaded, 1);

    // Protected classes: non-writable, mapped, not quiet, copied, UAV twin.
    for mut p in [
        { let mut x = ok; x.gpu_writable = false; x },
        { let mut x = ok; x.is_mapped = true; x },
        { let mut x = ok; x.is_quiet = false; x },
        { let mut x = ok; x.copied_must_stay = true; x },
        { let mut x = ok; x.has_uav_twin = true; x },
    ] {
        p.key = 2;
        let mut skips = SkipTally::default();
        assert_eq!(classify_candidate(&p, now_f, now_ms, wf, wm, false, 0, &mut skips), None);
        assert_eq!(skips.protected, 1);
    }

    // Shared VkImage / aliased TrackedImage.
    let mut shared = ok;
    shared.shared_image = true;
    let mut skips = SkipTally::default();
    assert_eq!(classify_candidate(&shared, now_f, now_ms, wf, wm, false, 0, &mut skips), None);
    assert_eq!(skips.shared, 1);

    // Small LUTs, cubemaps/arrays, mip-chains, and non-2D volumes stay pinned.
    for shaped in [
        { let mut x = ok; x.shape.alloc_bytes = MIN_RT_BYTES - 1; x },
        { let mut x = ok; x.array_layers = 6; x },
        { let mut x = ok; x.mip_levels = 5; x },
        { let mut x = ok; x.is_2d = false; x },
    ] {
        let mut skips = SkipTally::default();
        assert_eq!(classify_candidate(&shaped, now_f, now_ms, wf, wm, false, 0, &mut skips), None);
        assert_eq!(skips.small_or_shaped, 1);
    }

    // Rebound-after-evict pinned key is never evicted again.
    let mut skips = SkipTally::default();
    assert_eq!(classify_candidate(&ok, now_f, now_ms, wf, wm, true, 0, &mut skips), None);
    assert_eq!(skips.pinned, 1);
}

#[test]
fn pre_world_and_steady_cold_require_both_frame_and_wall_time() {
    let wf = 10_000;
    let wm = 40_000;
    let pre = probe(10, 2000, 32 << 20);
    let mut skips = SkipTally::default();

    // Too few frames after world entry.
    assert_eq!(
        classify_candidate(
            &pre,
            wf + PRE_WORLD_GRACE_FRAMES - 1,
            wm + PRE_WORLD_GRACE_MS,
            wf,
            wm,
            false,
            0,
            &mut skips,
        ),
        None
    );
    // Too little wall time after world entry.
    assert_eq!(
        classify_candidate(
            &pre,
            wf + PRE_WORLD_GRACE_FRAMES,
            wm + PRE_WORLD_GRACE_MS - 1,
            wf,
            wm,
            false,
            0,
            &mut skips,
        ),
        None
    );
    // Both met -> eligible.
    assert_eq!(
        classify_candidate(
            &pre,
            wf + PRE_WORLD_GRACE_FRAMES,
            wm + PRE_WORLD_GRACE_MS,
            wf,
            wm,
            false,
            0,
            &mut skips,
        ),
        Some(EvictReason::PreWorld)
    );

    // Steady-state RT requires both STEADY_COLD_FRAMES and STEADY_COLD_MS.
    let steady = probe(11, wf + 100, 64 << 20);
    let now_f = wf + 100 + STEADY_COLD_FRAMES;
    assert_eq!(
        classify_candidate(&steady, now_f, wm + 90_000, wf, wm, false, STEADY_COLD_MS - 1, &mut skips),
        None
    );
    assert_eq!(
        classify_candidate(&steady, now_f - 1, wm + 90_000, wf, wm, false, STEADY_COLD_MS, &mut skips),
        None
    );
    assert_eq!(
        classify_candidate(&steady, now_f, wm + 90_000, wf, wm, false, STEADY_COLD_MS, &mut skips),
        Some(EvictReason::SteadyCold)
    );
}

#[test]
fn fence_ledger_holds_retired_targets_until_both_queues_complete() {
    let mut ledger = PoolLedger::default();
    let s1 = shape(64 << 20);
    let s2 = shape(32 << 20);
    ledger.note_retired(101, s1, 512, 10);
    ledger.note_retired(102, s2, 600, 12);
    assert_eq!(ledger.pending_len(), 2);
    assert_eq!(ledger.completed_reused(), 0);

    // Graphics done, compute still behind -> nothing released.
    assert_eq!(ledger.advance_fences(600, 9), 0);
    assert_eq!(ledger.pending_len(), 2);
    // Compute done, graphics still behind -> nothing released.
    assert_eq!(ledger.advance_fences(511, 20), 0);
    assert_eq!(ledger.pending_len(), 2);
    // Exact boundary for entry 101 only.
    assert_eq!(ledger.advance_fences(512, 10), 1);
    assert_eq!(ledger.pending_len(), 1);
    assert_eq!(ledger.completed_reused(), 1);
    assert_eq!(ledger.completed_reused_bytes(), 64 << 20);
    // Both past entry 102.
    assert_eq!(ledger.advance_fences(600, 12), 1);
    assert!(ledger.pending_bytes() == 0);
    assert_eq!(ledger.pending_len(), 0);
    assert_eq!(ledger.completed_reused(), 2);
    assert_eq!(ledger.completed_reused_bytes(), 96 << 20);
}

#[test]
fn retire_fix_switch_defaults_off_and_auto_activates_with_mem_slim_v3() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("auto")] {
        assert!(!parse_retire_fix(off, false), "{off:?}");
        assert!(parse_retire_fix(off, true), "mem_slim_v3 enables retire fix for {off:?}");
    }
    for on in [Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some(" True ")] {
        assert!(parse_retire_fix(on, false), "{on:?}");
    }
}

#[test]
fn fence_ledger_respects_xqueue_gate_and_tracks_exact_pending_bytes() {
    let mut ledger = PoolLedger::default();
    let s1 = shape(64 << 20);
    let s2 = shape(32 << 20);
    // Entry 201 is held behind xqueue gate 7; entry 202 has no gate.
    ledger.note_retired_with_gate(201, s1, 100, 10, 7);
    ledger.note_retired_with_gate(202, s2, 120, 10, 0);
    assert_eq!(ledger.pending_len(), 2);
    assert_eq!(ledger.pending_bytes(), 96 << 20);
    assert_eq!(ledger.gate_held_len(), 1);

    // Even when timelines pass due values, gate-held entry 201 MUST NOT complete.
    let p = ledger.advance_fences_with_gate(500, 50, |_| false, |g, c| (g.max(600), c.max(20)));
    assert_eq!(p, 1, "only ungated entry 202 completes");
    assert_eq!(ledger.pending_len(), 1);
    assert_eq!(ledger.pending_bytes(), 64 << 20);
    assert_eq!(ledger.gate_held_len(), 1);
    assert_eq!(ledger.completed_reused_bytes(), 32 << 20);

    // Gate 7 passes -> bumped to (600, 20); still held while GPU is at (500, 50).
    let p = ledger.advance_fences_with_gate(500, 50, |g| g == 7, |g, c| (g.max(600), c.max(20)));
    assert_eq!(p, 0, "must wait for bumped fence after gate clears");
    assert_eq!(ledger.gate_held_len(), 0);
    assert_eq!(ledger.pending_bytes(), 64 << 20);

    // GPU reaches (600, 20) -> entry 201 drains cleanly to zero pending bytes.
    let p = ledger.advance_fences_with_gate(600, 20, |_| true, |g, c| (g, c));
    assert_eq!(p, 1);
    assert_eq!(ledger.pending_len(), 0);
    assert_eq!(ledger.pending_bytes(), 0);
    assert_eq!(ledger.completed_reused(), 2);
    assert_eq!(ledger.completed_reused_bytes(), 96 << 20);
}

#[test]
fn fence_ledger_eviction_at_cap_keeps_pending_bytes_exact() {
    let mut ledger = PoolLedger::default();
    let unit = 2 << 20;
    for i in 0..=MAX_LEDGER_ENTRIES {
        ledger.note_retired_with_gate(i, shape(unit), 1000, 1, 0);
    }
    assert_eq!(ledger.pending_len(), MAX_LEDGER_ENTRIES);
    assert_eq!(ledger.pending_bytes(), MAX_LEDGER_ENTRIES as u64 * unit);
    assert_eq!(ledger.advance_fences(1000, 1), MAX_LEDGER_ENTRIES);
    assert_eq!(ledger.pending_bytes(), 0);
    assert_eq!(ledger.completed_reused_bytes(), MAX_LEDGER_ENTRIES as u64 * unit);
}

#[test]
fn rebind_after_eviction_permanently_pins_and_idle_clock_resets_on_touch() {
    let mut ledger = PoolLedger::default();
    ledger.note_retired(77, shape(32 << 20), 100, 1);
    assert!(!ledger.is_pinned(77));
    // Reappears live in TARGETS -> permanently pinned.
    assert_eq!(ledger.observe_live(&[77, 88]), 1);
    assert!(ledger.is_pinned(77));
    assert!(!ledger.is_pinned(88));
    assert_eq!(ledger.recreated_pinned(), 1);
    // Observing again does not double-count.
    assert_eq!(ledger.observe_live(&[77]), 0);
    assert_eq!(ledger.recreated_pinned(), 1);

    // Idle wall-clock resets whenever `last_used_frame` advances.
    assert_eq!(ledger.idle_elapsed_ms(88, 500, 10_000), 0);
    assert_eq!(ledger.idle_elapsed_ms(88, 500, 25_000), 15_000);
    assert_eq!(ledger.idle_elapsed_ms(88, 501, 26_000), 0);
    assert_eq!(ledger.idle_elapsed_ms(88, 501, 56_000), 30_000);
}

#[test]
fn pick_victims_prefers_pre_world_then_largest_and_caps_batch() {
    let c = vec![
        (probe(1, 10_500, 128 << 20), EvictReason::SteadyCold),
        (probe(2, 2000, 32 << 20), EvictReason::PreWorld),
        (probe(3, 2100, 64 << 20), EvictReason::PreWorld),
        (probe(4, 10_400, 64 << 20), EvictReason::SteadyCold),
    ];
    let picked = pick_victims(c, 3);
    let keys: Vec<usize> = picked.into_iter().map(|(p, _)| p.key).collect();
    assert_eq!(keys, vec![3, 2, 1]);
}

#[test]
fn pick_victims_split_drains_pre_world_faster_while_capping_steady() {
    let mut c = Vec::new();
    for i in 0..40 {
        c.push((probe(100 + i, 2000, (10 + i as u64) << 20), EvictReason::PreWorld));
    }
    for i in 0..25 {
        c.push((probe(200 + i, 10_400, (20 + i as u64) << 20), EvictReason::SteadyCold));
    }
    let picked = pick_victims_split(c, MAX_RECLAIM_PRE_WORLD_PER_SWEEP, MAX_RECLAIM_STEADY_PER_SWEEP);
    let pre: Vec<_> = picked.iter().filter(|(_, r)| *r == EvictReason::PreWorld).collect();
    let steady: Vec<_> = picked.iter().filter(|(_, r)| *r == EvictReason::SteadyCold).collect();
    assert_eq!(pre.len(), MAX_RECLAIM_PRE_WORLD_PER_SWEEP);
    assert_eq!(steady.len(), MAX_RECLAIM_STEADY_PER_SWEEP);
    // Largest-first within each tier.
    assert_eq!(pre[0].0.key, 139);
    assert_eq!(steady[0].0.key, 224);
}

#[test]
fn counters_report_expected_rt_reuse_names() {
    let mut out = Vec::new();
    fields(&mut out);
    for name in [
        "rt_reuse.enabled",
        "rt_reuse.retire_fix_enabled",
        "rt_reuse.evict_written_enabled",
        "rt_reuse.sweeps",
        "rt_reuse.evicted_pre_world",
        "rt_reuse.evicted_cold_steady",
        "rt_reuse.evicted_gpu_written",
        "rt_reuse.freed_bytes",
        "rt_reuse.retired_bytes",
        "rt_reuse.fence_completed_bytes",
        "rt_reuse.recreated_pinned",
        "rt_reuse.pending_fence_retire",
        "rt_reuse.pending_fence_bytes",
        "rt_reuse.fence_gate_held",
        "rt_reuse.fence_polls",
        "rt_reuse.fence_completed_reused",
        "rt_reuse.vram_ledger_total_bytes",
        "rt_reuse.vram_ledger_image_block_bytes",
        "rt_reuse.skip_uploaded",
        "rt_reuse.skip_shared",
        "rt_reuse.skip_small_or_shaped",
        "rt_reuse.skip_young",
        "rt_reuse.skip_pinned",
        "rt_reuse.skip_protected",
        "rt_reuse.skip_raced",
        "mem_budget_v2.rt_retired_bytes",
        "mem_budget_v2.rt_fence_completed_bytes",
        "mem_budget_v2.rt_pending_fence",
        "mem_budget_v2.rt_pending_fence_bytes",
        "mem_budget_v2.rt_recreated_pinned",
        "mem_budget_v2.vram_ledger_total_bytes",
        "mem_budget_v2.vram_ledger_image_block_bytes",
        "mem_budget_v2.vram_ledger_over_6gib_bytes",
    ] {
        assert!(out.iter().any(|(k, _)| k == name), "missing counter {name}");
    }
}

#[test]
fn evict_written_switch_defaults_on_and_allows_legacy_opt_out() {
    for on in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("auto")] {
        assert!(parse_evict_written(on), "{on:?}");
    }
    for off in [Some("0"), Some(" 0 "), Some("off"), Some("OFF"), Some("false"), Some(" False ")] {
        assert!(!parse_evict_written(off), "{off:?}");
    }
}
