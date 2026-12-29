use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::*;

#[test]
fn parse_on_accepts_1_on_true_only() {
    for val in ["1", " 1 ", "on", "ON", "true", "True", " TRUE "] {
        assert!(parse_on(Some(val)), "expected true for {val:?}");
    }
    for val in ["", "0", "off", "false", "yes", "2"] {
        assert!(!parse_on(Some(val)), "expected false for {val:?}");
    }
    assert!(!parse_on(None));
}

#[test]
fn concurrent_range_callers_share_one_leader_import() {
    let _serial = crate::test_serial::lock();
    // A joiner that waits out the other threads' start must not give up: no join bound here.
    // SAFETY: nextest runs each test in its own process; set before the switch is first read.
    unsafe { std::env::set_var("VICTORY_IMPORT_JOIN_MS", "0") };
    let sf = Arc::new(SingleFlight::<(u64, u64), u64>::new());
    let leaders = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for tid in 0..8u64 {
        let sf = Arc::clone(&sf);
        let leaders = Arc::clone(&leaders);
        handles.push(std::thread::spawn(move || {
            let addr = 0x1_0000_0000 + tid * 4096;
            match sf.acquire_range(addr, (0x1_0000_0000, 64 << 20)) {
                Flight::Leader(g) => {
                    leaders.fetch_add(1, Ordering::Relaxed);
                    // Fly until the other seven have joined (each holds the slot): a caller that a
                    // loaded machine starts after the flight ended would rightly lead one of its own.
                    while Arc::strong_count(&g.slot) < 9 {
                        std::thread::yield_now();
                    }
                    g.finish(Some(0xDEAD_BEEF));
                    Some(0xDEAD_BEEF)
                }
                Flight::Joined(res) => res,
            }
        }));
    }
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(leaders.load(Ordering::Relaxed), 1);
    assert!(results.iter().all(|&r| r == Some(0xDEAD_BEEF)));
}

/// A leader that never finishes (a driver call that does not return) parks a joiner for
/// the join bound only, and the joiner gets `None` (b19: the title's 30 s watchdog).
#[test]
fn a_joiner_gives_up_on_a_stuck_leader_within_the_bound() {
    let _serial = crate::test_serial::lock();
    let sf = SingleFlight::<(u64, u64), u64>::new();
    let key = (0x3000_0000, 0x10_0000);
    let Flight::Leader(_stuck) = sf.acquire_key(key) else { panic!("expected leader") };
    let before = join_expired();
    let t = Instant::now();
    let Flight::Joined(res) = sf.acquire_key(key) else { panic!("expected a joiner") };
    let took = t.elapsed();
    assert_eq!(res, None);
    assert!(took >= Duration::from_millis(90) && took < Duration::from_millis(1500), "{took:?}");
    assert!(join_expired() > before);
}

#[test]
fn dropped_leader_guard_wakes_waiters_with_none_and_clears_slot() {
    let _serial = crate::test_serial::lock();
    let sf = Arc::new(SingleFlight::<(u64, u64), u64>::new());
    let key = (0x2000_0000, 0x10_0000);
    let Flight::Leader(guard) = sf.acquire_key(key) else {
        panic!("expected leader");
    };
    let sf2 = Arc::clone(&sf);
    let waiter = std::thread::spawn(move || match sf2.acquire_key(key) {
        Flight::Joined(res) => res,
        Flight::Leader(_) => panic!("expected waiter to join active key"),
    });
    // `map` + `guard.slot` = 2; once `waiter` clones the slot it reaches 3.
    while Arc::strong_count(&guard.slot) < 3 {
        std::thread::yield_now();
    }
    drop(guard);
    assert_eq!(waiter.join().unwrap(), None);
    // Key is cleaned up, so a fresh caller becomes leader cleanly.
    match sf.acquire_key(key) {
        Flight::Leader(g) => g.finish(Some(42)),
        Flight::Joined(_) => panic!("expected fresh leader"),
    }
}

#[test]
fn covering_flight_is_preferred_over_partial_overlap() {
    let mut map: HashMap<(u64, u64), Arc<Slot<u64>>> = HashMap::default();
    let partial = Arc::new(Slot::new());
    let covering = Arc::new(Slot::new());
    map.insert((0x1000, 0x3000), Arc::clone(&partial)); // [0x1000, 0x4000) partial overlap
    map.insert((0x2000, 0x10_000), Arc::clone(&covering)); // [0x2000, 0x12000) covers [0x3000, 0x6000)
    let (kind, chosen) = find_best_overlap(&map, 0x3500, (0x3000, 0x3000)).unwrap();
    assert_eq!(kind, JoinKind::Covering);
    assert!(Arc::ptr_eq(&chosen, &covering));
    // Exact wins over covering.
    let exact = Arc::new(Slot::new());
    map.insert((0x3000, 0x3000), Arc::clone(&exact));
    let (kind, chosen) = find_best_overlap(&map, 0x3500, (0x3000, 0x3000)).unwrap();
    assert_eq!(kind, JoinKind::Exact);
    assert!(Arc::ptr_eq(&chosen, &exact));
    // Partial picks the largest overlap.
    map.remove(&(0x3000, 0x3000));
    map.remove(&(0x2000, 0x10_000));
    let bigger = Arc::new(Slot::new());
    map.insert((0x4500, 0x5000), Arc::clone(&bigger)); // overlaps [0x4500, 0x6000) = 0x1b00 > 0x1000
    let (kind, chosen) = find_best_overlap(&map, 0x3500, (0x3000, 0x3000)).unwrap();
    assert_eq!(kind, JoinKind::Partial);
    assert!(Arc::ptr_eq(&chosen, &bigger));
}

#[test]
fn coalesce_ranges_merges_adjacent_and_respects_caps() {
    let ranges = [
        (0x1000, 0x1000),
        (0x2000, 0x2000), // adjacent
        (0x5000, 0x1000), // gap 0x1000 <= max_gap
        (0x20_0000, 0x10_0000), // far away
        (0x30_0000, 0x10_0000), // adjacent, would hit max_span 0x20_0000
        (0x40_0000, 0x10_0000), // exceeds max_span 0x20_0000
        (0x50_0000, 0), // empty ignored
    ];
    let out = coalesce_ranges(&ranges, 0x2000, 0x20_0000);
    assert_eq!(
        out,
        vec![
            (0x1000, 0x5000),
            (0x20_0000, 0x20_0000),
            (0x40_0000, 0x10_0000),
        ]
    );
}

#[test]
fn batch_range_flight_finds_covering_and_nested_overlaps_in_log_n() {
    let flight = BatchRangeFlight::<u64>::new();
    let BatchFlight::Leader(g_big) = flight.acquire_range(0x10_0000, (0x10_0000, 0x100_0000)) else {
        panic!("expected leader for big range");
    };
    let BatchFlight::Leader(g_disjoint) = flight.acquire_range(0x200_0000, (0x200_0000, 0x10_0000)) else {
        panic!("expected leader for disjoint range");
    };
    // Nested inside g_big while a disjoint range sits after it: must still find g_big via prefix_max_hi.
    let g_big_slot = Arc::clone(&g_big.slot);
    g_big_slot.complete(Some(77));
    match flight.acquire_range(0x50_0000, (0x50_0000, 0x20_0000)) {
        BatchFlight::Joined(kind, val) => {
            assert_eq!(kind, JoinKind::Covering);
            assert_eq!(val, Some(77));
        }
        BatchFlight::Leader(_) => panic!("expected covering join"),
    }
    g_big.finish(Some(77));
    g_disjoint.finish(Some(88));
    // After finish, both ranges are free again.
    let BatchFlight::Leader(g_new) = flight.acquire_range(0x50_0000, (0x50_0000, 0x20_0000)) else {
        panic!("expected fresh leader after finish");
    };
    g_new.finish(Some(99));
}

/// CPU micro-bench comparing unsorted HashMap linear scan vs sorted `BatchRangeFlight` lookup.
/// Run with: `cargo nextest run -p victory-gpu --lib --release --run-ignored only bench_import_dedup --no-capture`
#[test]
#[ignore = "timing micro-bench"]
fn bench_import_dedup_lookup_throughput() {
    const N: u64 = 128;
    const ITERS: u64 = 50_000;
    let mut map: HashMap<(u64, u64), Arc<Slot<u64>>> = HashMap::default();
    let flight = BatchRangeFlight::<u64>::new();
    let mut guards = Vec::new();
    for i in 0..N {
        let base = 0x1_0000_0000 + i * (1 << 20);
        let len = 512 << 10;
        map.insert((base, len), Arc::new(Slot::new()));
        let BatchFlight::Leader(g) = flight.acquire_range(base, (base, len)) else { panic!() };
        guards.push(g);
    }
    let t_hash = Instant::now();
    let mut hits_hash = 0u64;
    for i in 0..ITERS {
        let base = 0x1_0000_0000 + ((i * 7) % (N * 2)) * (1 << 20) + (128 << 10);
        if find_best_overlap(&map, base, (base, 64 << 10)).is_some() {
            hits_hash += 1;
        }
    }
    let d_hash = t_hash.elapsed();

    let t_sorted = Instant::now();
    let mut hits_sorted = 0u64;
    for i in 0..ITERS {
        let base = 0x1_0000_0000 + ((i * 7) % (N * 2)) * (1 << 20) + (128 << 10);
        let q_lo = base;
        let q_hi = base + (64 << 10);
        let entries = flight.entries.lock();
        let mut idx = entries.partition_point(|e| e.lo < q_hi);
        let mut found = false;
        while idx > 0 {
            idx -= 1;
            let e = &entries[idx];
            if e.prefix_max_hi <= q_lo {
                break;
            }
            if q_lo < e.hi && q_hi > e.lo {
                found = true;
                break;
            }
        }
        if found {
            hits_sorted += 1;
        }
    }
    let d_sorted = t_sorted.elapsed();
    assert_eq!(hits_hash, hits_sorted);
    for g in guards {
        g.finish(Some(1));
    }
    println!(
        "import_dedup lookup (N={N}, iters={ITERS}, hits={hits_hash}): hashmap_scan={d_hash:?} sorted_prefix_max={d_sorted:?} speedup={:.2}x",
        d_hash.as_secs_f64() / d_sorted.as_secs_f64().max(1e-9)
    );
}