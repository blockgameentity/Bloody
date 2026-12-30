//! Unit, rate-limit, concurrency, budget-gap, and counter-schema tests for `VICTORY_MEM_SERIESX_V4=1`.

use super::*;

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
fn sweep_rate_limit_and_non_blocking_claim_prevent_overlapping_purges() {
    let last = AtomicU64::new(0);
    let active = AtomicBool::new(false);

    // First sweep is always due when last == 0.
    assert!(sweep_due(0, 10, MIN_SWEEP_INTERVAL_MS));
    assert!(try_claim_sweep(&last, &active, 100, MIN_SWEEP_INTERVAL_MS));
    assert!(active.load(Relaxed));
    assert_eq!(last.load(Relaxed), 100);

    // While active, another caller immediately backs off (zero blocking).
    assert!(!try_claim_sweep(&last, &active, 10_000, MIN_SWEEP_INTERVAL_MS));

    // Released before interval elapsed: still rate-limited.
    active.store(false, Relaxed);
    assert!(!sweep_due(100, 100 + MIN_SWEEP_INTERVAL_MS - 1, MIN_SWEEP_INTERVAL_MS));
    assert!(!try_claim_sweep(&last, &active, 100 + MIN_SWEEP_INTERVAL_MS - 1, MIN_SWEEP_INTERVAL_MS));

    // At exact interval boundary: next sweep is allowed.
    assert!(sweep_due(100, 100 + MIN_SWEEP_INTERVAL_MS, MIN_SWEEP_INTERVAL_MS));
    assert!(try_claim_sweep(&last, &active, 100 + MIN_SWEEP_INTERVAL_MS, MIN_SWEEP_INTERVAL_MS));
    active.store(false, Relaxed);
}

#[test]
fn seriesx_gap_matches_r200_w10_measurements() {
    // r200-w10-vis-fixed t=40s PSS: 16,138 MiB (15.76 GiB) vs 13,824 MiB (13.5 GiB).
    let vis_fixed = evaluate_seriesx_gap(16_138 * MIB);
    assert_eq!(vis_fixed.target_bytes, SERIES_X_BUDGET_BYTES);
    assert_eq!(vis_fixed.over_target_bytes, 2_314 * MIB);
    assert_eq!(vis_fixed.under_target_bytes, 0);

    // r200-w10-all-warm t=40s PSS: 16,522 MiB (16.13 GiB) vs 13,824 MiB (13.5 GiB).
    let all_warm = evaluate_seriesx_gap(16_522 * MIB);
    assert_eq!(all_warm.over_target_bytes, 2_698 * MIB);
    assert_eq!(all_warm.under_target_bytes, 0);

    // Exact target / below target reports zero overage and exact headroom.
    let fit = evaluate_seriesx_gap(13_500 * MIB);
    assert_eq!(fit.over_target_bytes, 0);
    assert_eq!(fit.under_target_bytes, 324 * MIB);
}

#[test]
fn counter_fields_export_complete_mem_seriesx_v4_schema() {
    let mut out = Vec::new();
    fields(&mut out);
    let get = |name: &str| out.iter().find(|(k, _)| k == name).map(|(_, v)| *v);
    for key in [
        "mem_seriesx_v4.enabled",
        "mem_seriesx_v4.sweeps",
        "mem_seriesx_v4.skipped_busy",
        "mem_seriesx_v4.allocator_purges",
        "mem_seriesx_v4.glibc_trim_calls",
        "mem_seriesx_v4.glibc_trim_freed",
        "mem_seriesx_v4.target_map_shrinks",
        "mem_seriesx_v4.purge_epoch",
        "mem_seriesx_v4.worker_purges",
        "mem_seriesx_v4.boot_phase_purges",
        "mem_seriesx_v4.mimalloc_tuned",
        "mem_seriesx_v4.dead_caches_dropped",
        "mem_seriesx_v4.mapped_orphans_freed",
        "mem_seriesx_v4.mapped_orphans_bytes",
        "mem_seriesx_v4.mapped_idle_freed",
        "mem_seriesx_v4.mapped_idle_bytes",
        "mem_seriesx_v4.mapped_slack_bytes",
        "mem_seriesx_v4.mapped_maps_shrunk",
        "mem_seriesx_v4.mapped_skipped_busy",
        "mem_seriesx_v4.pipeline_blobs_released",
        "mem_seriesx_v4.pipeline_blob_bytes_released",
        "mem_seriesx_v4.pipeline_blob_advised_bytes",
        "mem_seriesx_v4.pipeline_blob_madvise_calls",
        "mem_seriesx_v4.pipeline_blob_madvise_failed",
        "mem_seriesx_v4.last_pss_before_kb",
        "mem_seriesx_v4.last_pss_after_kb",
        "mem_seriesx_v4.last_pss_reclaimed_kb",
        "mem_seriesx_v4.total_pss_reclaimed_kb",
        "mem_seriesx_v4.pss_over_series_x_bytes",
        "mem_seriesx_v4.budget_target_13_5gib_bytes",
    ] {
        assert!(get(key).is_some(), "missing counter {key}");
    }
    assert_eq!(get("mem_seriesx_v4.budget_target_13_5gib_bytes"), Some(SERIES_X_BUDGET_BYTES));
}

#[test]
fn epoch_triggered_worker_purge_fires_once_per_epoch_and_tracks_dead_caches() {
    let before_worker = WORKER_PURGES.load(Relaxed);
    let mut last_epoch = 5;
    let mut calls = 0usize;

    // Same epoch: zero work.
    assert!(!maybe_purge_thread_at(&mut last_epoch, 5, || calls += 1));
    assert_eq!(calls, 0);

    // Advanced epoch: purges exactly once and updates caller's epoch cursor.
    assert!(maybe_purge_thread_at(&mut last_epoch, 6, || calls += 1));
    assert_eq!(calls, 1);
    assert_eq!(last_epoch, 6);
    assert_eq!(WORKER_PURGES.load(Relaxed), before_worker + 1);

    // Repeating same epoch does not re-purge.
    assert!(!maybe_purge_thread_at(&mut last_epoch, 6, || calls += 1));
    assert_eq!(calls, 1);

    // Dead cache drop accounting ignores zero and accumulates positive counts.
    let dead_before = DEAD_CACHES_DROPPED.load(Relaxed);
    note_dead_cache_dropped(0);
    note_dead_cache_dropped(743);
    assert_eq!(DEAD_CACHES_DROPPED.load(Relaxed), dead_before + 743);
}

#[test]
fn glibc_trim_helper_tracks_calls_on_linux_gnu() {
    let calls_before = GLIBC_TRIM_CALLS.load(Relaxed);
    let _ = trim_glibc_pages();
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    assert!(GLIBC_TRIM_CALLS.load(Relaxed) > calls_before || !glibc_trim_allowed());
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    assert_eq!(GLIBC_TRIM_CALLS.load(Relaxed), calls_before);
}
