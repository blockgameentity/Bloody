//! Unit and multi-threaded tail-latency stress tests for [`super`] (`VICTORY_LOW_LATENCY_V3`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::*;

#[test]
fn parses_flag_trimmed_ascii_case_insensitive_and_defaults_off() {
    assert!(!parse_flag(None));
    for off in ["", "0", "off", "false", "no", "2", " OFF ", " False\n"] {
        assert!(!parse_flag(Some(off)), "expected false for {off:?}");
    }
    for on in ["1", " 1 ", "on", "ON", " On ", "true", "TRUE", " True\n", "\t1\t"] {
        assert!(parse_flag(Some(on)), "expected true for {on:?}");
    }
}

#[test]
fn fields_exports_all_low_latency_v3_telemetry_keys() {
    let mut out = Vec::new();
    fields(&mut out);
    let keys: Vec<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
    for required in [
        "low_latency_v3.enabled",
        "low_latency_v3.heap_fresh_chunks",
        "low_latency_v3.heap_fresh_yields",
        "low_latency_v3.heap_fresh_time_stops",
        "low_latency_v3.heap_fresh_deferred",
        "low_latency_v3.heap_fresh_max_chunk_us",
        "low_latency_v3.heap_fresh_max_pass_us",
        "low_latency_v3.heap_fresh_unnamed_skipped",
        "low_latency_v3.prep_outside_lock_calls",
        "low_latency_v3.prep_outside_lock_us",
        "low_latency_v3.lock_hold_max_us",
        "low_latency_v3.lock_hold_over_1ms",
    ] {
        assert!(keys.contains(&required), "missing counter {required}");
    }
}

#[test]
fn run_chunked_splits_items_yields_and_never_drops_or_starves() {
    let items: Vec<usize> = (0..13).collect();
    let mut seen = Vec::new();
    let mut yields = 0usize;
    let pol = Policy {
        heap_fresh_max_items_per_chunk: 4,
        heap_fresh_chunk_time_budget_us: 100_000,
        heap_fresh_pass_time_budget_us: 100_000,
        ..DEFAULT_POLICY
    };
    let stats = run_chunked(&items, pol, |&x| seen.push(x), |_| yields += 1);
    assert_eq!(seen, items);
    assert_eq!(stats.processed, 13);
    assert_eq!(stats.deferred, 0);
    assert_eq!(stats.chunks, 4); // 4 + 4 + 4 + 1
    assert_eq!(stats.yields, 3);
    assert_eq!(yields, 3);
    assert!(!stats.time_stopped);
}

#[test]
fn run_chunked_respects_pass_time_budget_and_guarantees_forward_progress() {
    let items: Vec<usize> = (0..20).collect();
    let mut seen = Vec::new();
    let pol = Policy {
        heap_fresh_max_items_per_chunk: 2,
        heap_fresh_chunk_time_budget_us: 500,
        heap_fresh_pass_time_budget_us: 2_500,
        ..DEFAULT_POLICY
    };
    let mut cursor = 0usize;
    let mut passes = 0usize;
    while cursor < items.len() {
        passes += 1;
        let stats = run_chunked(
            &items[cursor..],
            pol,
            |&x| {
                std::thread::sleep(Duration::from_millis(2));
                seen.push(x);
            },
            |_| std::thread::yield_now(),
        );
        assert!(stats.processed >= 1, "must always make forward progress");
        assert_eq!(stats.processed + stats.deferred, items.len() - cursor);
        cursor += stats.processed;
        if cursor < items.len() {
            assert!(stats.time_stopped);
        }
        assert!(passes <= items.len());
    }
    assert_eq!(seen, items, "100% items processed in order with zero drops/dups");
    assert!(passes >= 5, "expected bounded multi-pass slicing, got {passes}");
}

#[test]
fn run_chunked_empty_is_noop() {
    let stats = run_chunked::<u32>(&[], DEFAULT_POLICY, |_| panic!("unreachable"), |_| panic!("unreachable"));
    assert_eq!(stats, ChunkRunStats::default());
}

fn percentile_us(samples: &mut [u64], pct_num: usize, pct_den: usize) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    samples.sort_unstable();
    let idx = ((samples.len() - 1) * pct_num) / pct_den;
    samples[idx]
}

fn run_lock_contention_scenario(prep_outside_lock: bool) -> (u64, u64, u64, u64, Vec<u64>) {
    const ITEMS: usize = 24;
    const PREP_US: u64 = 1_500;
    const READERS: usize = 2;

    let shared = Arc::new(Mutex::new(Vec::<u64>::with_capacity(ITEMS)));
    let done = Arc::new(AtomicBool::new(false));
    let max_hold_us = Arc::new(AtomicU64::new(0));
    let started = Arc::new(AtomicUsize::new(0));

    let pol = Policy {
        heap_fresh_max_items_per_chunk: 2,
        heap_fresh_chunk_time_budget_us: 1_500,
        heap_fresh_pass_time_budget_us: 1_000_000,
        heap_fresh_yield_pause_us: 250,
        ..DEFAULT_POLICY
    };

    let reader_handles: Vec<_> = (0..READERS)
        .map(|_| {
            let shared = Arc::clone(&shared);
            let done = Arc::clone(&done);
            let started = Arc::clone(&started);
            std::thread::spawn(move || {
                let mut waits = Vec::with_capacity(4096);
                started.fetch_add(1, Relaxed);
                while !done.load(Relaxed) {
                    let t0 = Instant::now();
                    let g = shared.lock();
                    let wait_us = t0.elapsed().as_micros() as u64;
                    std::hint::black_box(g.len());
                    drop(g);
                    waits.push(wait_us);
                    std::thread::sleep(Duration::from_micros(100));
                }
                waits
            })
        })
        .collect();

    while started.load(Relaxed) < READERS {
        std::thread::yield_now();
    }

    let payload: Vec<u64> = (0..ITEMS as u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5).collect();
    if prep_outside_lock {
        run_chunked(
            &payload,
            pol,
            |&val| {
                let (_, _, hold_us) = with_prep_outside_lock(
                    &shared,
                    || {
                        std::thread::sleep(Duration::from_micros(PREP_US));
                        val.rotate_left(7)
                    },
                    |g, prepared| {
                        g.push(prepared);
                    },
                );
                max_hold_us.fetch_max(hold_us, Relaxed);
            },
            |chunk_us| yield_between_chunks(chunk_us, pol.heap_fresh_yield_pause_us),
        );
    } else {
        for &val in &payload {
            let mut g = shared.lock();
            let h0 = Instant::now();
            std::thread::sleep(Duration::from_micros(PREP_US));
            g.push(val.rotate_left(7));
            let hold_us = h0.elapsed().as_micros() as u64;
            max_hold_us.fetch_max(hold_us, Relaxed);
            drop(g);
        }
    }

    done.store(true, Relaxed);
    let mut all_waits = Vec::new();
    for h in reader_handles {
        all_waits.extend(h.join().unwrap());
    }
    let committed = shared.lock().clone();
    let p50 = percentile_us(&mut all_waits, 50, 100);
    let p99 = percentile_us(&mut all_waits, 99, 100);
    let max_wait = all_waits.iter().copied().max().unwrap_or(0);
    (p50, p99, max_wait, max_hold_us.load(Relaxed), committed)
}

#[test]
fn stress_prep_outside_lock_slashes_tail_latency_with_full_integrity() {
    let (base_p50, base_p99, base_max, base_hold, base_data) = run_lock_contention_scenario(false);
    let (v3_p50, v3_p99, v3_max, v3_hold, v3_data) = run_lock_contention_scenario(true);

    eprintln!(
        "low_latency_v3 stress (24 items x 1.5ms prep, 2 readers): \
         baseline p50={base_p50}us p99={base_p99}us max={base_max}us hold_max={base_hold}us | \
         v3 p50={v3_p50}us p99={v3_p99}us max={v3_max}us hold_max={v3_hold}us"
    );

    // 100% data integrity: identical committed elements in exact order.
    assert_eq!(base_data, v3_data);
    assert_eq!(v3_data.len(), 24);

    // Prep outside lock keeps lock hold strictly bounded (< 1 ms vs >= 1.5 ms baseline).
    assert!(base_hold >= 1_000, "baseline should hold lock during prep, got {base_hold}us");
    assert!(
        v3_hold * 4 < base_hold,
        "expected >=4x lower lock hold (base={base_hold}us, v3={v3_hold}us)"
    );

    // Critical-path reader p99 & max wait must drop sharply.
    assert!(
        v3_p99 * 2 < base_p99 || v3_p99 < 500,
        "expected sharp p99 reduction (base={base_p99}us, v3={v3_p99}us)"
    );
    assert!(
        v3_max < base_max || v3_max < 1_000,
        "expected sharp max reduction (base={base_max}us, v3={v3_max}us)"
    );
}
