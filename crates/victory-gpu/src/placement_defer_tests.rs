use super::*;
use crate::placement::{Why, census};

type Work = Vec<(Vec<(u64, u64)>, Vec<(u64, u64)>, u64)>;

/// A classifier with every kind of answer, by address.
fn classify(a: u64, _n: u64) -> Class {
    match (a >> 12) % 5 {
        0 => Class::Tile,
        1 => Class::Pool,
        2 => Class::Host(Why::Cooling),
        3 => Class::Host(Why::NotPromoted),
        _ => Class::Host(Why::Mixed),
    }
}

/// `n` dispatches of `(writes, reads, weight)` over a small set of ranges.
fn workload(seed: u64, n: usize) -> Work {
    let s = std::cell::Cell::new(seed | 1);
    let next = || {
        let mut x = s.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.set(x);
        x
    };
    (0..n)
        .map(|_| {
            let range = |_: u64| {
                let i = next() % 60;
                (0x10_0000 + i * 0x7000, 256 + (i % 9) * 4096)
            };
            let w = (0..next() % 4).map(range).collect();
            let mut r: Vec<_> = (0..next() % 7).map(range).collect();
            r.push((0x8000, 64)); // a constant root: never counted
            r.push((0x20_0000, 0)); // an empty view: never counted
            (w, r, if next() % 8 == 0 { 8 } else { 1 })
        })
        .collect()
}

fn add(into: &mut Tally, t: Tally) {
    for a in 0..2 {
        for c in 0..into.bytes[a].len() {
            into.bytes[a][c] += t.bytes[a][c];
            into.views[a][c] += t.views[a][c];
        }
        for m in 0..into.mem[a].len() {
            into.mem[a][m][0] += t.mem[a][m][0];
            into.mem[a][m][1] += t.mem[a][m][1];
        }
    }
}

/// The hook's old answer: `census` of each dispatch, summed.
fn inline(work: &Work) -> Tally {
    let mut sum = Tally::default();
    for (w, r, weight) in work {
        add(&mut sum, census(w, r, *weight, &mut |a, n| classify(a, n)));
    }
    sum
}

fn drained(frames: BTreeMap<u64, Weights>) -> (Tally, usize) {
    let mut classified = 0;
    let t = process(
        frames,
        &mut |a, n| {
            classified += 1;
            classify(a, n)
        },
        &mut |_, _, _| {},
        &mut || {},
    );
    (t, classified)
}

#[test]
fn deferred_totals_are_the_totals_of_the_inline_census_from_any_number_of_threads() {
    let _serial = crate::test_serial::lock();
    let _ = take(true);
    let work = workload(7, 600);
    let want = inline(&work);
    // Three threads each record a share of the same frame.
    let shares: Vec<Work> = work.chunks(200).map(<[_]>::to_vec).collect();
    let handles: Vec<_> = shares
        .into_iter()
        .map(|share| {
            std::thread::spawn(move || {
                for (w, r, weight) in &share {
                    note_raw(100, w, r, *weight, 0);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let frames = take(true);
    assert_eq!(frames.len(), 1);
    let distinct = frames[&100].len();
    let (got, classified) = drained(frames);
    assert_eq!(got, want);
    assert_eq!(classified, distinct, "each distinct range is classified once, not once per dispatch or thread");
    assert!(classified < 600, "{classified} distinct ranges of the workload");
    assert!(want.views[0].iter().sum::<u64>() > 0 && want.views[1].iter().sum::<u64>() > 0);
}

#[test]
fn frames_stay_apart_and_a_frame_in_progress_waits_until_it_is_over() {
    let _serial = crate::test_serial::lock();
    let _ = take(true);
    let (a, b) = (workload(1, 50), workload(2, 50));
    for (w, r, weight) in &a {
        note_raw(200, w, r, *weight, 0);
    }
    for (w, r, weight) in &b {
        note_raw(201, w, r, *weight, 0);
    }
    // Frame 200 was left by frame 201's first note; 201 is the thread's current one (the title's counter is
    // 0 in a test, so it is not over).
    let frames = take(false);
    assert_eq!(frames.keys().copied().collect::<Vec<_>>(), vec![200]);
    let rest = take(true);
    assert_eq!(rest.keys().copied().collect::<Vec<_>>(), vec![201]);
    let mut sum = drained(frames).0;
    add(&mut sum, drained(rest).0);
    let mut want = inline(&a);
    add(&mut want, inline(&b));
    assert_eq!(sum, want);
    assert!(take(true).is_empty(), "taken once");
}

#[test]
fn a_thread_that_outruns_the_worker_keeps_its_last_frames_and_counts_the_rest_as_dropped() {
    let _serial = crate::test_serial::lock();
    let _ = take(true);
    let before = DROPPED.load(Relaxed);
    for frame in 300..300 + MAX_DONE as u64 + 3 {
        note_raw(frame, &[], &[(0x10_0000, 4096)], 1, 0);
    }
    let frames = take(true);
    // `MAX_DONE` finished frames and the one in progress; the older ones were dropped (counted).
    assert_eq!(frames.len(), MAX_DONE + 1);
    assert_eq!(DROPPED.load(Relaxed) - before, 2);
}

/// What a census frame costs a recording thread, in the hook (old) and deferred (new), five threads, with the
/// classifier behind a lock a "promoter" holds for 20 ms of every 40 (the tile registry's `REG`).
///
/// `cargo nextest run -p victory-gpu --release --run-ignored only bench_census_hook --no-capture`
#[test]
#[ignore = "timing: prints ns per census-frame dispatch and the worst one"]
fn bench_census_hook() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};
    let _serial = crate::test_serial::lock();
    static REG: Mutex<u64> = Mutex::new(0);
    let stop = Arc::new(AtomicBool::new(false));
    let promoter = {
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let mut g = REG.lock();
                let t = Instant::now();
                while t.elapsed() < Duration::from_millis(20) {
                    *g += 1;
                    std::hint::spin_loop();
                }
                drop(g);
                std::thread::sleep(Duration::from_millis(20));
            }
        })
    };
    // `placement::classify` for a host view: the registry lock, then a short scan.
    let locked_classify = |a: u64, n: u64| {
        let g = REG.lock();
        std::hint::black_box((*g, n));
        classify(a, n)
    };
    const FRAMES: u64 = 40;
    const DISPATCHES: usize = 560; // a census frame's share of one job thread (2,800 over five threads)
    for deferred in [false, true, false, true] {
        let _ = take(true);
        
        let handles: Vec<_> = (0..5u64)
            .map(|t| {
                std::thread::spawn(move || {
                    let work = workload(11 + t, DISPATCHES);
                    let (mut worst, mut total) = (Duration::ZERO, Duration::ZERO);
                    for frame in 0..FRAMES {
                        let mut memo: FxHashMap<(u64, u64), Class> = FxHashMap::default();
                        for (w, r, weight) in &work {
                            let one = Instant::now();
                            if deferred {
                                note_raw(1000 + frame, w, r, *weight, 0);
                            } else {
                                let t = census(w, r, *weight, &mut |a, n| *memo.entry((a, n)).or_insert_with(|| locked_classify(a, n)));
                                std::hint::black_box(t);
                            }
                            let d = one.elapsed();
                            worst = worst.max(d);
                            total += d;
                        }
                        // The rest of the 16 frames between two census frames.
                        std::thread::sleep(Duration::from_millis(7 + t));
                    }
                    let start = total;
                    (start.as_nanos() as f64 / (DISPATCHES * FRAMES as usize) as f64, worst)
                })
            })
            .collect();
        let r: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let mean = r.iter().map(|x| x.0).sum::<f64>() / r.len() as f64;
        let worst = r.iter().map(|x| x.1).max().unwrap();
        println!(
            "census frame, {:8}: {mean:9.0} ns per dispatch, worst dispatch {:6.2} ms",
            if deferred { "deferred" } else { "in hook" },
            worst.as_secs_f64() * 1e3
        );
    }
    stop.store(true, Ordering::Relaxed);
    promoter.join().unwrap();
}

#[test]
fn a_dropped_dispatch_is_counted_apart_from_pcie_traffic() {
    let _serial = crate::test_serial::lock();
    let _ = take(true);
    let frame = 16;
    note_raw(frame, &[], &[(0x20_2000, 100)], 1, 0); // host.cooling, runs
    note_raw(frame, &[(0x20_2000, 100)], &[(0x20_2000, 100)], 1, 2); // the same range, dropped
    let mut seen = Vec::new();
    let t = process(take(true), &mut |a, n| classify(a, n), &mut |_, _, w| seen.push(w), &mut || {});
    assert_eq!(t.host_bytes(Access::Read), 100);
    assert_eq!(t.host_bytes(Access::Write), 0);
    assert_eq!(t.bytes[2 + Access::Read as usize].iter().sum::<u64>(), 100);
    assert_eq!(t.bytes[2 + Access::Write as usize].iter().sum::<u64>(), 100);
    assert_eq!(seen, vec![[1, 0]], "the queue-state census sees only what runs");
}
