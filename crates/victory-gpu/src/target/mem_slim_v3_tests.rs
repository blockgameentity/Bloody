//! Unit, fence-lifetime, counter-schema, and 6 GB / 16 GB UMA / 24 GB budget simulation tests
//! for `VICTORY_MEM_SLIM_V3=1`.

use super::*;
use victory_vulkan::blocks::GpuClass;

const MIB: u64 = 1 << 20;

#[test]
fn switch_defaults_off_and_accepts_truthy_values() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("auto")] {
        assert!(!parse_switch(off), "{off:?}");
    }
    for on in [Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some(" True ")] {
        assert!(parse_switch(on), "{on:?}");
    }
}

#[test]
fn fence_reclaim_queue_never_frees_before_timeline_completes() {
    let mut q: FenceReclaimQueue<&str> = FenceReclaimQueue::default();
    q.push(10, 64 * MIB, "overflow_10");
    q.push(5, 32 * MIB, "overflow_5");
    q.push(20, 16 * MIB, "target_20");
    assert_eq!(q.pending_count(), 3);
    assert_eq!(q.pending_bytes(), 112 * MIB);

    // Timeline at 4: nothing may be freed.
    assert!(q.drain_completed(4).is_empty());
    assert_eq!(q.pending_bytes(), 112 * MIB);

    // Out-of-order completion: value 5 completes even though value 10 sits at index 0.
    let d5 = q.drain_completed(5);
    assert_eq!(d5, vec![(32 * MIB, "overflow_5")]);
    assert_eq!(q.pending_count(), 2);
    assert_eq!(q.pending_bytes(), 80 * MIB);
    assert_eq!(q.completed_count(), 1);
    assert_eq!(q.completed_bytes(), 32 * MIB);

    // Timeline at 9: 10 and 20 remain safely pending.
    assert!(q.drain_completed(9).is_empty());

    // Timeline at 10: only 10 frees.
    let d10 = q.drain_completed(10);
    assert_eq!(d10, vec![(64 * MIB, "overflow_10")]);
    assert_eq!(q.pending_bytes(), 16 * MIB);

    // Timeline at 25: final item frees cleanly, zero residual bytes.
    let d25 = q.drain_completed(25);
    assert_eq!(d25, vec![(16 * MIB, "target_20")]);
    assert_eq!((q.pending_count(), q.pending_bytes()), (0, 0));
    assert_eq!((q.completed_count(), q.completed_bytes()), (3, 112 * MIB));
}

#[test]
fn budget_simulation_6gb_16gb_uma_and_24gb_rtx4090() {
    // Live measurements from r200-w7-rt-all / r200-w7-rt-safe (`smaps.t40.*`).
    let rt_all = BudgetSnapshot {
        vram_live_bytes: 13_451_378_688,
        host_staging_bytes: 128 * MIB,
        host_other_bytes: 54 * MIB,
        image_rounding_bytes: 163_993_600,
        image_slack_bytes: 49_377_280,
        image_initial_overhead_bytes: 2 * 256 * MIB,
        dead_targets_bytes: 463_704_064, // alias_census reclaimed in rt-all
        staging_overflow_live_bytes: 182 * MIB, // peak 364 - steady 182 MiB
    };

    // 24 GB RTX 4090 discrete GPU.
    let r24 = simulate_budget(false, RTX_4090_VRAM_BUDGET_BYTES, rt_all);
    assert_eq!(r24.profile.class, GpuClass::LargeDiscrete);
    assert_eq!(r24.staging_saved_bytes, 64 * MIB);
    assert_eq!(r24.initial_block_saved_bytes, 256 * MIB);
    assert!(r24.rounding_saved_bytes >= 70 * MIB);
    assert_eq!(r24.dead_reclaimed_bytes, 463_704_064 + 182 * MIB);
    assert_eq!(r24.over_vram_budget_bytes, 0, "fits comfortably inside 24 GB");
    assert!(
        r24.saved_bytes >= 1000 * MIB,
        "expected >= 1000 MiB combined savings on rt-all, got {} MiB",
        r24.saved_bytes >> 20
    );

    // 16 GB Steam Deck UMA (shared host + VRAM budget).
    let uma_snap = BudgetSnapshot {
        vram_live_bytes: 7_500 * MIB,
        host_staging_bytes: 128 * MIB,
        host_other_bytes: 1_800 * MIB,
        image_rounding_bytes: 160 * MIB,
        image_slack_bytes: 150 * MIB,
        image_initial_overhead_bytes: 512 * MIB,
        dead_targets_bytes: 450 * MIB,
        staging_overflow_live_bytes: 128 * MIB,
    };
    let r16 = simulate_budget(true, STEAM_DECK_UMA_BUDGET_BYTES, uma_snap);
    assert_eq!(r16.profile.class, GpuClass::Uma);
    assert_eq!(r16.staging_saved_bytes, 96 * MIB);
    assert_eq!(r16.initial_block_saved_bytes, 384 * MIB);
    assert!(r16.slim_combined_bytes < r16.baseline_combined_bytes);
    assert_eq!(r16.over_vram_budget_bytes, 0, "shared UMA fits under 16 GB");
    assert_eq!(r16.over_series_x_bytes, 0, "shared UMA fits under 13.5 GiB Series X target");

    // 6 GB GTX 1060 discrete GPU.
    let g6_snap = BudgetSnapshot {
        vram_live_bytes: 5_200 * MIB,
        host_staging_bytes: 128 * MIB,
        host_other_bytes: 1_800 * MIB,
        image_rounding_bytes: 120 * MIB,
        image_slack_bytes: 150 * MIB,
        image_initial_overhead_bytes: 512 * MIB,
        dead_targets_bytes: 400 * MIB,
        staging_overflow_live_bytes: 128 * MIB,
    };
    let r6 = simulate_budget(false, GTX_1060_VRAM_BUDGET_BYTES, g6_snap);
    assert_eq!(r6.profile.class, GpuClass::SmallDiscrete);
    assert_eq!(r6.staging_saved_bytes, 96 * MIB);
    assert_eq!(r6.initial_block_saved_bytes, 384 * MIB);
    assert_eq!(r6.over_vram_budget_bytes, 0, "slim VRAM stays under 6 GiB");
    assert_eq!(r6.over_series_x_bytes, 0, "combined host+VRAM stays under 13.5 GiB");
}

#[test]
fn counter_fields_export_complete_mem_slim_v3_schema() {
    let mut out = Vec::new();
    fields(&mut out);
    let get = |name: &str| out.iter().find(|(k, _)| k == name).map(|(_, v)| *v);
    for key in [
        "mem_slim_v3.enabled",
        "mem_slim_v3.sweeps",
        "mem_slim_v3.image_block_bytes",
        "mem_slim_v3.image_block_used_bytes",
        "mem_slim_v3.image_block_needed_bytes",
        "mem_slim_v3.image_block_rounding_bytes",
        "mem_slim_v3.image_block_slack_bytes",
        "mem_slim_v3.image_block_slab_free_bytes",
        "mem_slim_v3.image_block_hole_bytes",
        "mem_slim_v3.image_block_count",
        "mem_slim_v3.image_block_small_count",
        "mem_slim_v3.image_block_made",
        "mem_slim_v3.image_block_freed",
        "mem_slim_v3.image_block_freed_bytes",
        "mem_slim_v3.image_block_slabs",
        "mem_slim_v3.image_block_slab_images",
        "mem_slim_v3.blocks_trimmed",
        "mem_slim_v3.blocks_trimmed_bytes",
        "mem_slim_v3.slabs_trimmed",
        "mem_slim_v3.slabs_trimmed_bytes",
        "mem_slim_v3.staging_ring_bytes",
        "mem_slim_v3.staging_ring_high_bytes",
        "mem_slim_v3.staging_overflow_live_bytes",
        "mem_slim_v3.staging_overflow_peak_bytes",
        "mem_slim_v3.staging_overflow_reclaimed",
        "mem_slim_v3.staging_overflow_reclaimed_bytes",
        "mem_slim_v3.staging_refused",
        "mem_slim_v3.targets_reclaimed_n",
        "mem_slim_v3.targets_reclaimed_bytes",
        "mem_slim_v3.vram_ledger_total_bytes",
        "mem_slim_v3.vram_ledger_host_bytes",
        "mem_slim_v3.vram_ledger_over_6gib_bytes",
        "mem_slim_v3.vram_ledger_over_13_5gib_bytes",
        "mem_slim_v3.combined_host_vram_bytes",
        "mem_slim_v3.budget_target_13_5gib_bytes",
    ] {
        assert!(get(key).is_some(), "missing counter {key}");
    }
    assert_eq!(get("mem_slim_v3.budget_target_13_5gib_bytes"), Some(SERIES_X_BUDGET_BYTES));
}
