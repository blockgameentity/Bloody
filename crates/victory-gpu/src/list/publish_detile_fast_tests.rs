//! Unit and concurrency stress tests for `VICTORY_PUBLISH_DETILE_FAST`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::*;

#[test]
fn switch_parser_matches_contract_and_defaults_off() {
    assert!(!victory_vulkan::detile::parse_publish_detile_fast_switch(None));
    assert!(!victory_vulkan::detile::parse_publish_detile_fast_switch(Some("")));
    assert!(!victory_vulkan::detile::parse_publish_detile_fast_switch(Some("0")));
    assert!(!victory_vulkan::detile::parse_publish_detile_fast_switch(Some("false")));
    assert!(!victory_vulkan::detile::parse_publish_detile_fast_switch(Some("off")));
    for v in ["1", " 1 ", "on", "ON", "true", "TrUe", "  TRUE  "] {
        assert!(
            victory_vulkan::detile::parse_publish_detile_fast_switch(Some(v)),
            "expected on for {v:?}"
        );
    }
}

#[test]
fn counters_provider_exports_all_five_fields() {
    let mut fields = Vec::new();
    export_counters(&mut fields);
    for key in [
        "publish_detile_fast.publish_chunks",
        "publish_detile_fast.publish_max_us",
        "publish_detile_fast.detile_flushes_capped",
        "publish_detile_fast.detile_prep_unlocked_us",
        "publish_detile_fast.scan_skipped",
    ] {
        assert!(
            fields.iter().any(|(k, _)| k == key),
            "missing exported counter {key}: {fields:?}"
        );
    }
}

#[test]
fn chunked_publish_caps_single_lock_hold_and_drops_zero_publishes() {
    // Simulate a giant 9,291-job burst like r200-w8-shaders-14 n=216 (726.8 ms).
    let total_jobs = 9_291usize;
    let mut queue: Vec<usize> = (0..total_jobs).collect();
    let shared_lock = Arc::new(Mutex::new(Vec::<usize>::with_capacity(total_jobs)));
    let max_lock_hold_us = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let contender_max_wait_us = Arc::new(AtomicU64::new(0));
    let contender_probes = Arc::new(AtomicUsize::new(0));

    // Concurrent guest/submit thread continuously probing the shared lock.
    let lock_bg = Arc::clone(&shared_lock);
    let done_bg = Arc::clone(&done);
    let wait_bg = Arc::clone(&contender_max_wait_us);
    let probes_bg = Arc::clone(&contender_probes);
    let contender = std::thread::spawn(move || {
        while !done_bg.load(Ordering::Relaxed) {
            let t = Instant::now();
            let g = lock_bg.lock();
            let waited = t.elapsed().as_micros() as u64;
            wait_bg.fetch_max(waited, Ordering::Relaxed);
            probes_bg.fetch_add(1, Ordering::Relaxed);
            std::hint::black_box(g.len());
            drop(g);
            std::thread::yield_now();
        }
    });

    let mut results = Vec::new();
    let mut passes = 0usize;
    let mut yielded_passes = 0usize;
    while !queue.is_empty() {
        let batch = std::mem::take(&mut queue);
        passes += 1;
        let (_done, yielded) = stamp_chunked_with(
            &batch,
            PUBLISH_CHUNK_JOBS,
            PUBLISH_BUDGET_US,
            &mut results,
            |slice, out| {
                // Simulate unlocked stamping cost (~8 us per job -> ~74 ms if monolithic).
                for &idx in slice {
                    std::thread::sleep(Duration::from_micros(4));
                    out.push(idx);
                }
            },
            |committed| {
                // Only hold shared lock during the small chunk commit.
                let t = Instant::now();
                let mut g = shared_lock.lock();
                g.extend_from_slice(committed);
                let hold = t.elapsed().as_micros() as u64;
                max_lock_hold_us.fetch_max(hold, Ordering::Relaxed);
            },
            |rest| {
                queue.extend_from_slice(rest);
            },
        );
        if yielded {
            yielded_passes += 1;
        }
    }
    done.store(true, Ordering::Relaxed);
    contender.join().unwrap();

    let committed = shared_lock.lock();
    assert_eq!(committed.len(), total_jobs, "zero dropped publishes");
    let mut sorted = committed.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..total_jobs).collect::<Vec<_>>());
    assert!(passes > 1, "large burst must split across multiple time-sliced passes");
    assert!(yielded_passes >= 1, "expected at least one budget yield");
    assert!(
        max_lock_hold_us.load(Ordering::Relaxed) < 15_000,
        "single commit lock hold must be well below 15 ms, got {} us",
        max_lock_hold_us.load(Ordering::Relaxed)
    );
    assert!(
        contender_max_wait_us.load(Ordering::Relaxed) < 15_000,
        "contender wait must be well below 15 ms, got {} us",
        contender_max_wait_us.load(Ordering::Relaxed)
    );
    assert!(contender_probes.load(Ordering::Relaxed) > 0);
}

#[test]
fn chunked_publish_always_makes_forward_progress_even_when_one_chunk_exceeds_budget() {
    let jobs: Vec<usize> = (0..5).collect();
    let mut results = Vec::new();
    let mut requeued = Vec::new();
    let (processed, yielded) = stamp_chunked_with(
        &jobs,
        2,
        0, // zero budget: must still process first chunk and requeue remainder
        &mut results,
        |slice, out| out.extend_from_slice(slice),
        |_| {},
        |rest| requeued.extend_from_slice(rest),
    );
    assert_eq!(processed, 2);
    assert!(yielded);
    assert_eq!(requeued, vec![2, 3, 4]);
}

#[test]
fn leftover_queue_preserves_matching_geometry_and_drops_stale() {
    let _serial = crate::test_serial::lock();
    clear_leftover();
    assert!(!has_leftover());

    push_leftover(0x1000, 64, 32, [1, 5, 63, 70]);
    assert!(has_leftover());

    let mut out = Vec::new();
    drain_leftover_ranges(0x1000, 64, 32, 64, &mut out);
    assert!(!has_leftover());
    assert_eq!(out, vec![(1, 2), (5, 6), (63, 64)]);

    // Geometry mismatch drops stale leftover entries safely.
    push_leftover(0x1000, 64, 32, [2, 3]);
    out.clear();
    drain_leftover_ranges(0x2000, 64, 32, 64, &mut out);
    assert!(out.is_empty());
    assert!(!has_leftover());
}

#[test]
fn clean_blocks_skip_clean_sweeps_invalidate_on_write_and_expire_on_ttl() {
    let blocks = CleanBlocks::new();
    let t0 = 100u64;
    // Block 0 (0..1024) and block 1 (1024..2048).
    blocks.mark_sweep_clean(0, 2048, t0);
    assert!(blocks.is_range_clean(0, 1024, t0 + 1));
    assert!(blocks.is_range_clean(1024, 2048, t0 + CLEAN_TTL_MS - 1));
    assert!(!blocks.is_range_clean(0, 1024, t0 + CLEAN_TTL_MS));

    // Announced write in block 0 invalidates only block 0.
    blocks.mark_dirty_addr(0x10_000, 32, 0x10_000 + 10 * 32, 2);
    assert!(!blocks.is_range_clean(0, 1024, t0 + 1));
    assert!(blocks.is_range_clean(1024, 2048, t0 + 1));

    // Unaligned partial sweep (< SKIP_BLOCK_SLOTS) never marks whole block clean.
    blocks.mark_sweep_clean(0, 512, t0);
    assert!(!blocks.is_range_clean(0, 1024, t0 + 1));

    // Clear resets everything.
    blocks.clear();
    assert!(!blocks.is_range_clean(1024, 2048, t0 + 1));
}

#[test]
fn filter_sweep_ranges_accounts_skipped_slots() {
    let _serial = crate::test_serial::lock();
    clear_clean_blocks();
    let (_, _, before) = local_stats();
    let t0 = 500u64;
    mark_sweep_ranges_clean(&[(0, 1024)], t0);
    let mut ranges = vec![(0, 1024), (1024, 2048)];
    filter_sweep_ranges(&mut ranges, t0 + 5);
    assert_eq!(ranges, vec![(1024, 2048)]);
    let (_, _, after) = local_stats();
    assert_eq!(after - before, 1024);
    clear_clean_blocks();
}

#[test]
fn legacy_mode_override_disables_fast_path() {
    TEST_ON.with(|c| c.set(Some(false)));
    assert!(!enabled());
    TEST_ON.with(|c| c.set(Some(true)));
    assert!(enabled());
    TEST_ON.with(|c| c.set(None));
}
