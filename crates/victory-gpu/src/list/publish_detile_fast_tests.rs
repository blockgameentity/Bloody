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

#[test]
fn lows_v4_adaptive_micro_chunking_cuts_first_commit_and_max_chunk_latency() {
    let jobs: Vec<usize> = (0..512).collect();
    let measure = |v4: bool| -> (u64, u64, usize) {
        lows_v4::TEST_ON.with(|c| c.set(Some(v4)));
        let mut results = Vec::new();
        let mut queue = jobs.clone();
        let mut committed = Vec::with_capacity(jobs.len());
        let mut first_commit_us = None;
        let mut max_chunk_us = 0u64;
        let mut chunks = 0usize;
        let t0 = Instant::now();
        while !queue.is_empty() {
            let batch = std::mem::take(&mut queue);
            stamp_chunked_with(
                &batch,
                PUBLISH_CHUNK_JOBS,
                PUBLISH_BUDGET_US,
                &mut results,
                |slice, out| {
                    let c0 = Instant::now();
                    for &idx in slice {
                        // Simulate ~60 us per job (256 jobs -> ~15 ms monolithic chunk).
                        std::thread::sleep(Duration::from_micros(60));
                        out.push(idx);
                    }
                    max_chunk_us = max_chunk_us.max(c0.elapsed().as_micros() as u64);
                    chunks += 1;
                },
                |done| {
                    if first_commit_us.is_none() {
                        first_commit_us = Some(t0.elapsed().as_micros() as u64);
                    }
                    committed.extend_from_slice(done);
                },
                |rest| queue.extend_from_slice(rest),
            );
        }
        lows_v4::TEST_ON.with(|c| c.set(None));
        assert_eq!(committed, jobs, "v4={v4}: exact order, zero drops");
        (first_commit_us.unwrap(), max_chunk_us, chunks)
    };

    let (base_first, base_max, _base_chunks) = measure(false);
    let (v4_first, v4_max, v4_chunks) = measure(true);
    assert!(
        v4_first < base_first / 2,
        "expected v4 first commit ({v4_first} us) << base ({base_first} us)"
    );
    assert!(
        v4_max < base_max / 2,
        "expected v4 max chunk ({v4_max} us) << base ({base_max} us)"
    );
    assert!(v4_chunks >= 8, "expected micro-chunks under v4, got {v4_chunks}");
}

#[test]
fn lows_v4_subblock_clean_tracking_skips_partial_ranges_and_isolates_writes() {
    let blocks = CleanBlocks::new();
    let t0 = 1_000u64;
    // Mark a partial sweep (128 slots = 2 sub-blocks, far below 1024).
    blocks.mark_sweep_clean_sub(0, 128, t0);
    assert!(blocks.is_range_clean_sub(0, 64, t0 + 1));
    assert!(blocks.is_range_clean_sub(64, 128, t0 + CLEAN_TTL_MS - 1));
    assert!(!blocks.is_range_clean_sub(128, 192, t0 + 1));
    assert!(!blocks.is_range_clean_sub(0, 64, t0 + CLEAN_TTL_MS));

    // Dirtying slot 10 invalidates only sub-block 0 (0..64), leaving 64..128 clean.
    blocks.mark_dirty_indices(10, 11);
    assert!(!blocks.is_range_clean_sub(0, 64, t0 + 1));
    assert!(blocks.is_range_clean_sub(64, 128, t0 + 1));

    // Multi-thread dirty vs clean stress: no panics and final clear resets everything.
    let blocks = Arc::new(blocks);
    blocks.mark_sweep_clean_sub(0, 4096, t0);
    std::thread::scope(|s| {
        for w in 0..4usize {
            let b = Arc::clone(&blocks);
            s.spawn(move || {
                for i in 0..256usize {
                    let slot = w * 1024 + (i * 4);
                    if i % 2 == 0 {
                        b.mark_dirty_indices(slot, slot + 1);
                    } else {
                        b.mark_sweep_clean_sub(slot & !63, (slot & !63) + 64, t0 + 2);
                    }
                    let _ = b.is_range_clean_sub(slot, slot + 1, t0 + 3);
                }
            });
        }
    });
    blocks.clear();
    assert!(!blocks.is_range_clean_sub(0, 64, t0 + 1));
    assert!(!blocks.is_range_clean_sub(64, 128, t0 + 1));
}

#[test]
fn filter_sweep_ranges_splits_mixed_window_and_counts_subblock_skips() {
    let _serial = crate::test_serial::lock();
    clear_clean_blocks();
    lows_v4::TEST_ON.with(|c| c.set(Some(true)));
    let mut before_fields = Vec::new();
    lows_v4::export_counters(&mut before_fields);
    let skips_before = before_fields
        .iter()
        .find(|(k, _)| k == "lows_v4.publish_subblock_skips")
        .map_or(0, |(_, v)| *v);

    let t0 = 2_000u64;
    mark_sweep_ranges_clean(&[(0, 1024)], t0);
    // Dirty a single slot inside sub-block 4 (256..320); other 15 sub-blocks stay clean.
    note_dirty_indices(300, 301);
    let mut ranges = vec![(0, 1024)];
    filter_sweep_ranges(&mut ranges, t0 + 50);
    assert_eq!(ranges, vec![(256, 320)]);

    let mut after_fields = Vec::new();
    lows_v4::export_counters(&mut after_fields);
    let skips_after = after_fields
        .iter()
        .find(|(k, _)| k == "lows_v4.publish_subblock_skips")
        .map_or(0, |(_, v)| *v);
    assert_eq!(skips_after - skips_before, 960);

    lows_v4::TEST_ON.with(|c| c.set(None));
    clear_clean_blocks();
}

#[test]
fn mark_sweep_clean_sub_ttl_refreshes_half_aged_block() {
    let blocks = CleanBlocks::new();
    let t0 = 5_000u64;
    let half_plus = CLEAN_TTL_SUBBLOCK_MS / 2 + 50;
    blocks.mark_sweep_clean_sub_ttl(0, 64, t0, CLEAN_TTL_SUBBLOCK_MS);
    assert!(blocks.is_range_clean_sub(0, 64, t0 + CLEAN_TTL_SUBBLOCK_MS / 2));

    // Past 50% aged, marking sub-block 1 must start a fresh window instead of
    // truncating sub-block 1 to the old expiry.
    blocks.mark_sweep_clean_sub_ttl(64, 128, t0 + half_plus, CLEAN_TTL_SUBBLOCK_MS);
    let after_old_exp = t0 + CLEAN_TTL_SUBBLOCK_MS + 100;
    assert!(blocks.is_range_clean_sub(64, 128, after_old_exp));
    assert!(!blocks.is_range_clean_sub(0, 64, after_old_exp));
    assert!(!blocks.is_range_clean_sub(64, 128, t0 + half_plus + CLEAN_TTL_SUBBLOCK_MS));
}

#[test]
fn subblock_ttl_survives_full_342k_heap_sweep_wrap_and_invalidates_on_write() {
    let _serial = crate::test_serial::lock();
    clear_clean_blocks();
    lows_v4::TEST_ON.with(|c| c.set(Some(true)));

    // Model r200-w12-rt-warm: 341,783 live slots, 1,024-slot window, ~4.77 ms/sweep
    // => full wrap ~1,612 ms. Previously 250 ms expired 6x before revisit => 0 skips.
    let wrap_ms = 1_612u64;
    let t0 = 10_000u64;
    mark_sweep_ranges_clean(&[(0, 1024)], t0);
    // Announced write in sub-block 2 (128..192) still invalidates immediately.
    note_dirty_indices(140, 141);
    let mut ranges = vec![(0, 1024)];
    filter_sweep_ranges(&mut ranges, t0 + wrap_ms);
    assert_eq!(ranges, vec![(128, 192)], "other 15 sub-blocks must be skipped after one wrap");

    lows_v4::TEST_ON.with(|c| c.set(None));
    clear_clean_blocks();
}
