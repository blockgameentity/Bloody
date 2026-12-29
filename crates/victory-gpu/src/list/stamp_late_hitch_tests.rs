//! Deterministic tests and tail-latency stress benchmarks for `VICTORY_STAMP_HITCH_FREE=1`.
//!
//! Run unit tests:
//!   `cargo test -p victory-gpu --lib hitch_tests`
//! Run tail-latency stress benchmark:
//!   `cargo test -p victory-gpu --release --lib bench_stamp_hitch_free_tail -- --ignored --nocapture`

use std::sync::atomic::Ordering::SeqCst;
use std::time::{Duration, Instant};

use super::*;
use crate::list::{List, VALUE_WAITS, VALUE_WAITS_COUNT, ValueWait, create, take_value_waits, wait_for};

fn hitch_mode(on: Option<bool>) {
    stamp_late::TEST_HITCH_FREE.with(|f| f.set(on));
}

fn pct(sorted: &[u64], num: usize, den: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) * num) / den;
    sorted[idx]
}

fn fmt_stats(label: &str, samples_us: &mut [u64]) -> String {
    samples_us.sort_unstable();
    format!(
        "{label:<22} n={:>4}  p50={:>6} us  p95={:>6} us  p99={:>6} us  p999={:>6} us  max={:>6} us",
        samples_us.len(),
        pct(samples_us, 50, 100),
        pct(samples_us, 95, 100),
        pct(samples_us, 99, 100),
        pct(samples_us, 999, 1000),
        samples_us.last().copied().unwrap_or(0),
    )
}

#[test]
fn hitch_free_preserves_bytes_and_cache_across_seeds() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let (base, hf) = (Slots::low(PAGE + 1, 0x7b_3000_0000), Slots::low(PAGE + 1, 0x7b_3400_0000));
    let slots = TABLES * CELL;
    for seed in [0x11u64, 0x4242, 0xcafe_babe] {
        fresh();
        hitch_mode(Some(false));
        stream(seed, &heap, &base, |_| false, false);
        let want = answers(&base);

        fresh();
        hitch_mode(Some(true));
        stream(seed, &heap, &hf, |_| true, false);
        let got = answers(&hf);

        assert!(bytes(&base, slots) == bytes(&hf, slots), "seed {seed:#x}: {}", first_difference(&base, &hf, slots));
        assert!(want.iter().zip(&got).all(|(w, g)| *w || !g), "seed {seed:#x}: cache entry outlived retire");
    }
    hitch_mode(None);
    assert_eq!(counter("panicked"), 0);
    done(heap);
}

#[test]
fn hitch_free_preserves_bytes_across_five_threads() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    import(0);
    let page = |t: u64, on: u64| Slots::low(PAGE + 1, 0x7b_4000_0000 + (t * 2 + on) * 0x400_0000);
    let pages: Vec<_> = (0..5).map(|t| (page(t, 0), page(t, 1))).collect();
    let slots = TABLES * CELL;

    fresh();
    for (t, (here, _)) in pages.iter().enumerate() {
        hitch_mode(Some(false));
        stream(200 + t as u64, &heap, here, |_| false, true);
    }
    fresh();
    std::thread::scope(|s| {
        for (t, (_, behind)) in pages.iter().enumerate() {
            let heap = &heap;
            s.spawn(move || {
                hitch_mode(Some(true));
                stream(200 + t as u64, heap, behind, |_| true, true);
                hitch_mode(None);
            });
        }
    });
    for (t, (here, behind)) in pages.iter().enumerate() {
        assert!(bytes(here, slots) == bytes(behind, slots), "thread {t}: {}", first_difference(here, behind, slots));
    }
    hitch_mode(None);
    done(heap);
}

/// Ensures rings 1..3 are initialized, locks ring 0's `claim` to simulate a stalled helper
/// (e.g., `keep_whole` / `mprotect` / `madvise`), queues tables on rings 1..3, and verifies
/// hitch-free `settle_all` drains rings 1..3 BEFORE ring 0's stall ends and parks on `SETTLE_CV`.
#[test]
fn hitch_free_eliminates_head_of_line_blocking_and_parks() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let pages: Vec<Slots> = (0..4).map(|t| Slots::low(PAGE + 1, 0x7b_5000_0000 + t * 0x400_0000)).collect();
    for p in &pages {
        filled(&heap, p, 16);
    }
    // Ensure at least 4 rings exist.
    std::thread::scope(|s| {
        for p in &pages {
            s.spawn(move || {
                late(Some(true));
                hitch_mode(Some(true));
                let _ = queue::my_ring();
                stamp_late::ensure(p.at(0));
                late(None);
                hitch_mode(None);
            });
        }
    });
    stamp_late::join();
    queue::HOLD.store(true, SeqCst);

    // Queue work on rings 0..3.
    let targets: Vec<u64> = (0..4).map(|r| pages[r].at(CELL)).collect();
    std::thread::scope(|s| {
        for (r, &tbl) in targets.iter().enumerate() {
            let p = &pages[r];
            s.spawn(move || {
                late(Some(true));
                hitch_mode(Some(true));
                for k in 0..8 {
                    stamp_late::ensure(p.at(k * CELL));
                }
                let _ = tbl;
                late(None);
                hitch_mode(None);
            });
        }
    });

    // Measure default vs hitch-free under a 12 ms stall on ring 0.
    let run_case = |hf: bool| -> (bool, u64, u64) {
        let before_parks = queue::hitch::test_settle_parks();
        let before_tails: Vec<u64> = (0..4).map(queue::hitch::test_ring_tail).collect();
        // Queue fresh tables on 4 distinct rings (barrier holds seats simultaneously).
        let bar = std::sync::Barrier::new(4);
        std::thread::scope(|s| {
            for p in &pages {
                let bar = &bar;
                s.spawn(move || {
                    late(Some(true));
                    hitch_mode(Some(hf));
                    let _ = queue::my_ring();
                    for k in 0..8 {
                        stamp_late::ensure(p.at(k * CELL));
                    }
                    bar.wait();
                    late(None);
                    hitch_mode(None);
                });
            }
        });
        let ring0_guard = queue::hitch::test_try_lock_ring(0).expect("ring 0 unlocked while HOLD=true");
        let after_tails: Vec<u64> = (0..4).map(queue::hitch::test_ring_tail).collect();
        assert!(
            (0..4).all(|r| after_tails[r] > before_tails[r]),
            "every ring 0..4 must receive queued tables: before={before_tails:?} after={after_tails:?}"
        );
        let t0 = Instant::now();
        // Give `hf` generous headroom for loaded debug CI VMs (Windows runner hit 65 ms once)
        // while still proving rings 1..3 drain before ring 0 is unlocked.
        let limit = if hf { Duration::from_millis(500) } else { Duration::from_millis(12) };
        let drained_before_unlock = std::thread::scope(|s| {
            let waiter = s.spawn(move || {
                hitch_mode(Some(hf));
                stamp_late::settle(Why::Submit);
                hitch_mode(None);
            });
            let mut others_done = false;
            while t0.elapsed() < limit {
                if (1..4).all(|r| queue::hitch::test_ring_done(r) >= after_tails[r]) {
                    others_done = true;
                    if !hf || queue::hitch::test_settle_parks() > before_parks {
                        break;
                    }
                }
                // Yield instead of `sleep(200 us)`: Windows' default 15.6 ms timer tick
                // would sleep past the entire 12 ms window on the first iteration.
                std::thread::yield_now();
            }
            let elapsed_us = t0.elapsed().as_micros() as u64;
            drop(ring0_guard);
            waiter.join().unwrap();
            let _ = before_tails;
            (others_done, elapsed_us)
        });
        (drained_before_unlock.0, drained_before_unlock.1, queue::hitch::test_settle_parks() - before_parks)
    };

    let (default_done, _default_us, default_parks) = run_case(false);
    let (hf_done, hf_us, hf_parks) = run_case(true);
    assert!(!default_done, "baseline should head-of-line block rings 1..3 behind ring 0");
    assert_eq!(default_parks, 0, "baseline should never park on SETTLE_CV");
    assert!(hf_done, "hitch-free must drain rings 1..3 while ring 0 is stalled ({hf_us} us)");
    assert!(hf_parks > 0, "hitch-free must park instead of yield-spinning on stalled ring 0");

    queue::HOLD.store(false, SeqCst);
    stamp_late::join();
    hitch_mode(None);
    done(heap);
}

#[test]
fn value_waits_check_hold_reads_once_and_matches_semantics() {
    let label: Box<u64> = Box::new(0x1_0000_0005);
    let addr = &*label as *const u64 as u64;
    let w_met = ValueWait { seq: 1, address: addr, comparison: 7, reference: 5, wide: false };
    assert_eq!(w_met.check_hold(), None);

    let w_unmet = ValueWait { seq: 2, address: addr, comparison: 7, reference: 6, wide: false };
    let (fence, reference, now) = w_unmet.check_hold().expect("unmet 32-bit wait");
    assert_eq!((fence, reference, now), (crate::list::label_fence(addr, false), 6, 5));

    let w_wide_met = ValueWait { seq: 3, address: addr, comparison: 7, reference: 0x1_0000_0005, wide: true };
    assert_eq!(w_wide_met.check_hold(), None);

    let w_wide_unmet = ValueWait { seq: 4, address: addr, comparison: 7, reference: 0x1_0000_0009, wide: true };
    let (_, reference, now) = w_wide_unmet.check_hold().expect("unmet 64-bit wait");
    assert_eq!((reference, now), (0x1_0000_0009, 0x1_0000_0005));

    let w_null = ValueWait { seq: 5, address: 0, comparison: 7, reference: 1, wide: true };
    assert_eq!(w_null.check_hold(), None);
}

#[test]
fn hitch_free_value_waits_fast_skips_clean_submissions() {
    let _serial = crate::test_serial::lock();
    let raws: Vec<*mut List> = (0..33).map(|_| Box::into_raw(create::boxed(0, std::ptr::null(), false))).collect();
    let lists: Vec<crate::object::This> = raws.iter().map(|p| p.cast_const().cast()).collect();
    {
        let mut w = VALUE_WAITS.lock();
        w.clear();
        VALUE_WAITS_COUNT.store(0, SeqCst);
    }
    let label: Box<u64> = Box::new(0);
    let label_addr = &*label as *const u64 as u64;
    // Only list 32 has a wait; lists 0..32 are clean.
    wait_for(lists[32], label_addr, 7, 1, true);
    assert_eq!(VALUE_WAITS_COUNT.load(SeqCst), 1);

    hitch_mode(Some(true));
    let (found, per) = take_value_waits(0, &lists[..32]);
    assert!(!found);
    assert!(per.iter().all(Vec::is_empty));
    assert_eq!(VALUE_WAITS_COUNT.load(SeqCst), 1, "list 32's wait stays intact");

    let (found, per) = take_value_waits(0, &lists[32..33]);
    assert!(found);
    assert_eq!(per[0].len(), 1);
    assert_eq!(VALUE_WAITS_COUNT.load(SeqCst), 0);
    hitch_mode(None);

    for raw in raws {
        // SAFETY: allocated with `Box::into_raw` above.
        drop(unsafe { Box::from_raw(raw) });
    }
}

#[test]
#[ignore = "tail-latency stress benchmark comparing default vs VICTORY_STAMP_HITCH_FREE=1"]
fn bench_stamp_hitch_free_tail() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let pages: Vec<Slots> = (0..4).map(|t| Slots::low(PAGE + 1, 0x7b_6000_0000 + t * 0x400_0000)).collect();
    for p in &pages {
        filled(&heap, p, 64);
    }
    std::thread::scope(|s| {
        for p in &pages {
            s.spawn(move || {
                late(Some(true));
                let _ = queue::my_ring();
                stamp_late::ensure(p.at(0));
                late(None);
            });
        }
    });
    stamp_late::join();
    queue::HOLD.store(true, SeqCst);

    println!("=== Scenario A: Head-of-line stall (ring 0 held 5 ms, rings 1..3 burst 24 tables each) ===");
    for hf in [false, true] {
        let mut other_drain_us = Vec::with_capacity(20);
        let mut total_us = Vec::with_capacity(20);
        for _ in 0..20 {
            let bar = std::sync::Barrier::new(4);
            std::thread::scope(|s| {
                for p in &pages {
                    let bar = &bar;
                    s.spawn(move || {
                        late(Some(true));
                        hitch_mode(Some(hf));
                        let _ = queue::my_ring();
                        for k in 0..24 {
                            stamp_late::ensure(p.at(k * CELL));
                        }
                        bar.wait();
                        late(None);
                        hitch_mode(None);
                    });
                }
            });
            let after_tails: Vec<u64> = (0..4).map(queue::hitch::test_ring_tail).collect();
            let guard = queue::hitch::test_try_lock_ring(0).expect("ring 0 free");
            let t0 = Instant::now();
            let (other_us, tot_us) = std::thread::scope(|s| {
                let waiter = s.spawn(move || {
                    hitch_mode(Some(hf));
                    stamp_late::settle(Why::Submit);
                    hitch_mode(None);
                    t0.elapsed().as_micros() as u64
                });
                let mut other = None;
                while t0.elapsed() < Duration::from_millis(5) {
                    if other.is_none() && (1..4).all(|r| queue::hitch::test_ring_done(r) >= after_tails[r]) {
                        other = Some(t0.elapsed().as_micros() as u64);
                    }
                    std::thread::sleep(Duration::from_micros(50));
                }
                drop(guard);
                let tot = waiter.join().unwrap();
                (other.unwrap_or(tot), tot)
            });
            other_drain_us.push(other_us);
            total_us.push(tot_us);
        }
        let tag = if hf { "hitch_free" } else { "default" };
        println!("  {}", fmt_stats(&format!("{tag} others"), &mut other_drain_us));
        println!("  {}", fmt_stats(&format!("{tag} total"), &mut total_us));
    }

    queue::HOLD.store(false, SeqCst);
    stamp_late::join();

    println!("=== Scenario C: Bursty 1-producer/4-helper join latency (cross-ring stealing) ===");
    for hf in [false, true] {
        let before_stolen = queue::hitch::test_stolen();
        let before_parks = queue::hitch::test_settle_parks();
        let mut join_us = Vec::with_capacity(60);
        hitch_mode(Some(hf));
        late(Some(true));
        for round in 0..60 {
            let p = &pages[round % 4];
            for k in 0..48 {
                stamp_late::ensure(p.at(k * CELL));
            }
            let t0 = Instant::now();
            stamp_late::join();
            join_us.push(t0.elapsed().as_micros() as u64);
        }
        late(None);
        hitch_mode(None);
        let tag = if hf { "hitch_free" } else { "default" };
        let stolen = queue::hitch::test_stolen() - before_stolen;
        let parks = queue::hitch::test_settle_parks() - before_parks;
        println!("  {}  stolen={stolen}  parks={parks}", fmt_stats(&format!("{tag} join"), &mut join_us));
    }

    println!("=== Scenario B: Value-wait clean 32-list submits (VALUE_WAITS_COUNT=1 on unrelated list) ===");
    let raws: Vec<*mut List> = (0..33).map(|_| Box::into_raw(create::boxed(0, std::ptr::null(), false))).collect();
    let lists: Vec<crate::object::This> = raws.iter().map(|p| p.cast_const().cast()).collect();
    {
        let mut w = VALUE_WAITS.lock();
        w.clear();
        VALUE_WAITS_COUNT.store(0, SeqCst);
    }
    let label: Box<u64> = Box::new(0);
    wait_for(lists[32], &*label as *const u64 as u64, 7, 1, true);
    for hf in [false, true] {
        hitch_mode(Some(hf));
        let mut ns = Vec::with_capacity(5000);
        for _ in 0..5000 {
            let t0 = Instant::now();
            let (found, _) = take_value_waits(0, &lists[..32]);
            assert!(!found);
            ns.push(t0.elapsed().as_nanos() as u64);
        }
        ns.sort_unstable();
        let tag = if hf { "hitch_free" } else { "default" };
        println!(
            "  {tag:<12} uncontended n=5000  p50={:>5} ns  p95={:>5} ns  p99={:>5} ns  p999={:>6} ns  max={:>6} ns",
            pct(&ns, 50, 100),
            pct(&ns, 95, 100),
            pct(&ns, 99, 100),
            pct(&ns, 999, 1000),
            ns.last().copied().unwrap_or(0),
        );
    }
    println!("=== Scenario D: Value-wait clean 32-list submits under 1 ms lock holder contention ===");
    for hf in [false, true] {
        let stop = std::sync::atomic::AtomicBool::new(false);
        let ready = std::sync::Barrier::new(2);
        let mut us = Vec::with_capacity(200);
        std::thread::scope(|s| {
            let holder = s.spawn(|| {
                ready.wait();
                while !stop.load(SeqCst) {
                    let _g = VALUE_WAITS.lock();
                    std::thread::sleep(Duration::from_micros(500));
                    drop(_g);
                    std::thread::sleep(Duration::from_micros(100));
                }
            });
            ready.wait();
            hitch_mode(Some(hf));
            for _ in 0..200 {
                let t0 = Instant::now();
                let (found, _) = take_value_waits(0, &lists[..32]);
                assert!(!found);
                us.push(t0.elapsed().as_micros() as u64);
                std::thread::sleep(Duration::from_micros(50));
            }
            stop.store(true, SeqCst);
            holder.join().unwrap();
        });
        let tag = if hf { "hitch_free" } else { "default" };
        println!("  {}", fmt_stats(&format!("{tag} contended"), &mut us));
    }
    hitch_mode(None);
    let _ = take_value_waits(0, &lists[32..33]);
    for raw in raws {
        // SAFETY: allocated with `Box::into_raw` above.
        drop(unsafe { Box::from_raw(raw) });
    }
    done(heap);
}
