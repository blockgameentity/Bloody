use super::*;

#[test]
fn classifies_indirect_kinds_and_nonzero_args() {
    let _serial = crate::test_serial::lock();
    assert_eq!(classify_args(10, &[4, 1, 1], None), Some((KIND_MESH, true)));
    assert_eq!(
        classify_args(10, &[0, 1, 1], None),
        Some((KIND_MESH, false))
    );
    assert_eq!(
        classify_args(10, &[4, 1, 1], Some(0)),
        Some((KIND_MESH, false))
    );
    assert_eq!(
        classify_args(1, &[36, 1, 0], Some(2)),
        Some((KIND_INDEXED, true))
    );
    assert_eq!(
        classify_args(1, &[36, 0, 0], None),
        Some((KIND_INDEXED, false))
    );
    assert_eq!(
        classify_args(2, &[8, 8, 1], None),
        Some((KIND_DISPATCH, true))
    );
    assert_eq!(
        classify_args(105, &[1, 0, 1], None),
        Some((KIND_DISPATCH, false))
    );
    assert_eq!(classify_args(0, &[3, 1], None), Some((KIND_DRAW, true)));
    assert_eq!(classify_args(99, &[1, 1, 1], None), None);
}

#[test]
fn clock_gate_polls_on_frame_change_and_stride_only() {
    let _serial = crate::test_serial::lock();
    let mut gate = ClockGate::new();
    assert!(gate.should_poll(10));
    for _ in 0..CLOCK_STRIDE {
        assert!(!gate.should_poll(10));
    }
    assert!(gate.should_poll(10));
    assert!(!gate.should_poll(10));
    assert!(gate.should_poll(11));
}

#[test]
fn window_advance_and_totals_snapshot_preserve_sums() {
    let _serial = crate::test_serial::lock();
    let next = AtomicU64::new(0);
    assert!(!try_advance_window(&next, 100));
    assert_eq!(next.load(Relaxed), 100 + WINDOW_MS);
    assert!(!try_advance_window(&next, 100 + WINDOW_MS - 1));
    assert!(try_advance_window(&next, 100 + WINDOW_MS));
    assert!(!try_advance_window(&next, 100 + WINDOW_MS + 1));

    let totals = [const { BucketTotals::new() }; KINDS];
    let log_state = Mutex::new(LogState {
        prev_calls: [0; KINDS],
        prev_nonzero: [0; KINDS],
    });
    totals[KIND_MESH].calls.fetch_add(10, Relaxed);
    totals[KIND_MESH].nonzero.fetch_add(4, Relaxed);
    let (wc1, wn1, tc1, tn1) = snapshot_window(&totals, &log_state);
    assert_eq!([wc1[0], wn1[0], tc1[0], tn1[0]], [10, 4, 10, 4]);

    totals[KIND_MESH].calls.fetch_add(7, Relaxed);
    totals[KIND_MESH].nonzero.fetch_add(2, Relaxed);
    let (wc2, wn2, tc2, tn2) = snapshot_window(&totals, &log_state);
    assert_eq!([wc2[0], wn2[0], tc2[0], tn2[0]], [7, 2, 17, 6]);
    assert_eq!((wc1[0] + wc2[0], wn1[0] + wn2[0]), (tc2[0], tn2[0]));
}

#[test]
fn concurrent_window_advance_emits_once_per_window_and_conserves_totals() {
    let _serial = crate::test_serial::lock();
    let next = AtomicU64::new(WINDOW_MS);
    let winners = std::sync::atomic::AtomicUsize::new(0);
    let totals = [const { BucketTotals::new() }; KINDS];
    let log_state = Mutex::new(LogState {
        prev_calls: [0; KINDS],
        prev_nonzero: [0; KINDS],
    });
    let win_sum = [const { AtomicU64::new(0) }; KINDS];
    let win_nz = [const { AtomicU64::new(0) }; KINDS];
    let (next_r, winners_r, totals_r, log_r, sum_r, nz_r) =
        (&next, &winners, &totals, &log_state, &win_sum, &win_nz);
    std::thread::scope(|s| {
        for t in 0..4usize {
            s.spawn(move || {
                for i in 0..500usize {
                    let b = (t + i) % KINDS;
                    totals_r[b].calls.fetch_add(1, Relaxed);
                    if i % 3 == 0 {
                        totals_r[b].nonzero.fetch_add(1, Relaxed);
                    }
                    if try_advance_window(next_r, WINDOW_MS + ((i as u64) / 250) * WINDOW_MS) {
                        winners_r.fetch_add(1, Relaxed);
                        let (wc, wn, _, _) = snapshot_window(totals_r, log_r);
                        for k in 0..KINDS {
                            sum_r[k].fetch_add(wc[k], Relaxed);
                            nz_r[k].fetch_add(wn[k], Relaxed);
                        }
                    }
                }
            });
        }
    });
    assert_eq!(winners.load(Relaxed), 2);
    let (wc, wn, tc, tn) = snapshot_window(&totals, &log_state);
    for k in 0..KINDS {
        assert_eq!(
            (
                win_sum[k].load(Relaxed) + wc[k],
                win_nz[k].load(Relaxed) + wn[k],
                tc[k]
            ),
            (tc[k], tn[k], 500)
        );
    }
}

/// This thread reads one call in `n` until dropped.
struct Every;

impl Every {
    fn set(n: u32) -> Self {
        sample::TEST_EVERY.with(|e| e.set(Some(n)));
        sample::reset_here();
        Self
    }
}

impl Drop for Every {
    fn drop(&mut self) {
        sample::TEST_EVERY.with(|e| e.set(None));
    }
}

fn sums() -> (u64, u64, u64) {
    let t = |f: fn(&BucketTotals) -> u64| TOTALS.iter().map(f).sum::<u64>();
    (t(|b| b.calls.load(Relaxed)), t(|b| b.nonzero.load(Relaxed)), t(|b| b.unread.load(Relaxed)))
}

#[test]
fn batched_counts_add_up_to_the_exact_counts_after_a_flush() {
    let _serial = crate::test_serial::lock();
    let _every = Every::set(1);
    let before = sums();
    for i in 0..1000usize {
        // An address below 0x10000 is never read: counted unread, zero words.
        note([10, 1, 2, 0][i % 4], 0x1000, None);
    }
    let seen = sums();
    assert_eq!(seen.0 - before.0, 768, "three full batches of 256 are visible, 232 calls are still in the thread");
    flush_here();
    let after = sums();
    assert_eq!((after.0 - before.0, after.1 - before.1, after.2 - before.2), (1000, 0, 1000));
}

#[test]
fn the_batch_switch_off_adds_every_call_at_once() {
    let _serial = crate::test_serial::lock();
    let before = sums();
    add(KIND_MESH, 1, 1, 0);
    assert_eq!(sums().0 - before.0, 1);
    assert_eq!(sums().1 - before.1, 1);
}

#[test]
fn readable_cache_hits_within_span_and_invalidates_on_gen_change() {
    READABLE_CACHE.with(|c| *c.borrow_mut() = ReadableCache::empty());
    let probes = Cell::new(0u32);
    let gens = Cell::new(Some((2u64, 1u64, 5u64, 3u64)));
    let host_ok = Cell::new(true);
    let check = |addr: u64, need: u64, end: u64| {
        span_readable_with(
            addr,
            need,
            |_, _| host_ok.get(),
            || gens.get(),
            |_| {
                probes.set(probes.get() + 1);
                Some(end)
            },
        )
    };
    assert!(check(0x10_0000, 12, 0x11_0000));
    assert_eq!(probes.get(), 1);
    // Any sub-range inside the cached span skips readable_end at the same gens.
    assert!(check(0x10_0000, 12, 0x11_0000));
    assert!(check(0x10_fffc, 4, 0x11_0000));
    assert_eq!(probes.get(), 1);
    // Past the span end misses and probes again.
    assert!(!check(0x10_fffe, 4, 0x11_0000));
    assert_eq!(probes.get(), 2);
    // host_may_read=false always blocks even on a cached span.
    host_ok.set(false);
    assert!(!check(0x10_0000, 12, 0x11_0000));
    host_ok.set(true);
    // Generation bump invalidates the cache.
    gens.set(Some((4, 1, 5, 3)));
    assert!(check(0x10_0000, 12, 0x11_0000));
    assert_eq!(probes.get(), 3);
    // Non-quiescent (None) bypasses the cache.
    gens.set(None);
    assert!(check(0x10_0000, 12, 0x11_0000));
    assert_eq!(probes.get(), 4);
}

#[test]
fn readable_cache_merges_down_and_holds_32_spans() {
    let mut cache = ReadableCache::empty();
    let g = (2, 1, 5, 3);
    cache.insert(g, 0x20_0000, 0x21_0000);
    // Same end, lower start merges into the existing slot instead of adding a second.
    cache.insert(g, 0x1f_8000, 0x21_0000);
    assert_eq!(cache.len, 1);
    assert!(cache.contains(g, 0x1f_c000, 0x1f_c010));
    // Duplicate contained span does not consume another slot.
    cache.insert(g, 0x20_1000, 0x20_8000);
    assert_eq!(cache.len, 1);
    // 31 more disjoint spans fit without evicting the first (old limit was 8).
    for i in 1..32u64 {
        let base = 0x30_0000 + i * 0x10_0000;
        cache.insert(g, base, base + 0x1000);
    }
    assert_eq!(cache.len, READABLE_SLOTS);
    assert_eq!(READABLE_SLOTS, 32);
    assert!(cache.contains(g, 0x1f_8000, 0x1f_800c));
    assert!(cache.contains(g, 0x30_0000 + 31 * 0x10_0000, 0x30_0000 + 31 * 0x10_0000 + 12));
}

/// The counting step alone, five threads, shared `fetch_add`s against the thread batch.
#[test]
#[ignore = "bench: cargo nextest run --release -p victory-gpu indirect_stats_bench --run-ignored all --no-capture"]
fn indirect_stats_bench() {
    for threads in [1u64, 5] {
        for batched in [false, true] {
            let t0 = Instant::now();
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    std::thread::spawn(move || {
                        for i in 0..2_000_000u64 {
                            let (bucket, nonzero, unread) = (((i + t) % 4) as usize, u32::from(i % 5 == 0), u32::from(i % 2 == 0));
                            if batched {
                                batch(bucket, nonzero, unread);
                            } else {
                                add(bucket, 1, u64::from(nonzero), u64::from(unread));
                            }
                        }
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
            let ns = t0.elapsed().as_nanos() as f64 / 2_000_000.0;
            println!("indirect_stats bench: {threads} thread(s), batched {batched}: {ns:.1} ns per call per thread");
        }
    }
}

#[test]
fn one_call_in_eight_is_read_and_the_counts_stay_whole() {
    let _serial = crate::test_serial::lock();
    let _every = Every::set(8);
    const N: u64 = 40_000;
    // The words of every fifth call are non-zero, in step with nothing the gap does.
    let args = [[4u32, 1, 1], [0; 3]];
    let (mut read, mut nonzero, mut stood) = (0u64, 0u64, 0u64);
    for i in 0..N {
        let due = sample::due(KIND_MESH);
        assert!(i >= u64::from(sample::WHOLE) || due == Some(1), "the first calls are all read");
        if let Some(n) = due {
            read += 1;
            stood += u64::from(n);
            nonzero += if classify_args(10, &args[usize::from(i % 5 != 0)], None).unwrap().1 { u64::from(n) } else { 0 };
        }
        assert!(stood <= i + 1, "a reading stands for calls already made");
    }
    assert!(N - stood < 16, "all but the open gap: {stood}");
    assert!((N / 9..N / 7).contains(&read), "{read}");
    assert!((N * 18 / 100..N * 22 / 100).contains(&nonzero), "{nonzero}");
    // Another kind has a gap of its own, and every call is counted whether it is read or not.
    let before = sums();
    (0..1000).for_each(|_| note(1, 0x1000, None));
    flush_here();
    let after = sums();
    assert_eq!((after.0 - before.0, after.1 - before.1), (1000, 0));
    assert!((985..=1000).contains(&(after.2 - before.2)));
}

/// `note` as the hook calls it: argument slots spread over more memory than the caches hold, as the card leaves them.
#[test]
#[ignore = "timing"]
fn bench_indirect_note() {
    let _serial = crate::test_serial::lock();
    const SLOTS: usize = 4_000;
    const STEP: usize = 16 << 10;
    let mem = vec![1u8; SLOTS * STEP];
    let base = mem.as_ptr() as u64;
    // Readable through the span cache alone, as a settled run finds it (no `/proc/self/maps` here).
    let gens = readable_gens_quiescent();
    for every in [1u32, 8, 1, 8] {
        let _every = Every::set(every);
        let mut at = 0usize;
        let mut ns = Vec::new();
        for _ in 0..30 {
            let t = Instant::now();
            for _ in 0..SLOTS {
                at = (at + 1009) % SLOTS;
                if let Some(g) = gens {
                    READABLE_CACHE.with(|c| c.borrow_mut().insert(g, base, base + (SLOTS * STEP) as u64));
                }
                note(10, base + (at * STEP) as u64, None);
            }
            ns.push(t.elapsed().as_nanos() as f64 / SLOTS as f64);
        }
        ns.sort_by(f64::total_cmp);
        println!("indirect note, 1 in {every} read: {:.1} ns/call (span cache {})", ns[ns.len() / 2], gens.is_some());
    }
}

#[test]
fn a_refused_span_samples_no_generations_and_an_accepted_one_samples_before_the_read() {
    let order = std::cell::RefCell::new(Vec::new());
    let gens = || {
        order.borrow_mut().push("gens");
        Some((2, 0, 0, 0))
    };
    let end = |a: u64| {
        order.borrow_mut().push("end");
        Some(a + 4096)
    };
    // A VRAM granule: `host_may_read` refuses, and nothing else is asked.
    assert!(!span_readable_with(0x7000_0000, 12, |_, _| false, gens, end));
    assert!(order.borrow().is_empty());
    // Accepted: sampled, read, and sampled again to see that nothing moved in between.
    assert!(span_readable_with(0x7100_0000, 12, |_, _| true, gens, end));
    assert_eq!(*order.borrow(), ["gens", "end", "gens"]);
}
