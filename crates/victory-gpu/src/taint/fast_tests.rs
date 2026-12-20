//! `VICTORY_TAINT_FAST`: the indexed `extra` lists and the cached labels answer exactly as the linear ones.

use super::*;
use parking_lot::Mutex;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A buffer extent of a title-like size mix: small views, 16 MiB root spans, a 174 MB instance buffer.
fn extent(r: &mut Rng, pool: u64) -> (u64, u64) {
    let slot = r.below(pool);
    let base = 0xf3_0000_0000u64 + slot * 0x1000_0000;
    let off = r.below(4) * 0x1000;
    let len = match r.below(8) {
        0 => 4,
        1 | 2 => 0x100 + r.below(0x4000),
        3 => 0x2_0000,
        4 | 5 => 1 + r.below(0x40_0000),
        6 => 16 << 20,
        _ => 174_000_000,
    };
    (base + off, len)
}

fn ranges(r: &mut Rng, pool: u64, n: u64) -> Vec<(u64, u64)> {
    (0..n).map(|_| extent(r, pool)).collect()
}

const HASHES: [&str; 5] = [
    "2506e7c55e535e91",
    "8961485a51d21f55",
    "fc788bafe4e1a25e",
    "0123456789abcdef",
    "5b5e531f00000000",
];

#[test]
fn indexed_extra_lists_answer_like_the_linear_ones() {
    let _serial = crate::test_serial::lock();
    let (mut hits, mut misses) = (0u32, 0u32);
    for seed in [1u64, 7, 99, 12345] {
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let (mut old, mut new) = (Book::with_fast(false), Book::with_fast(true));
        let mut frame = 10;
        for op in 0..6000u32 {
            if r.below(400) == 0 {
                frame += 1;
            }
            let pool = 6;
            match r.below(12) {
                0..=3 => {
                    let n = [0, 1, 3, 11, 40, 5000][r.below(6) as usize];
                    let v = ranges(&mut r, pool, n);
                    let (p, why) = match r.below(3) {
                        0 => ("a", Extra::RootInputs),
                        1 => ("b", Extra::Policy),
                        _ => ("c", Extra::Policy),
                    };
                    old.add_extra(frame, p, why, &v);
                    new.add_extra(frame, p, why, &v);
                    // Repeats of a call are the live shape: the same buffers again and again.
                    if r.below(3) == 0 {
                        old.add_extra(frame, "again", Extra::RootInputs, &v);
                        new.add_extra(frame, "again", Extra::RootInputs, &v);
                    }
                }
                4 => {
                    let v = ranges(&mut r, pool, 2);
                    old.add(frame, "t", &v);
                    new.add(frame, "t", &v);
                }
                5 => {
                    let v = ranges(&mut r, pool, 1);
                    assert_eq!(old.clear(frame, &v), new.clear(frame, &v), "clear, seed {seed} op {op}");
                }
                _ => {
                    let spans = [extent(&mut r, pool + 2), (0x7000_0000 + r.below(1 << 20) * 16, 4)];
                    let n = 1 + r.below(2) as usize;
                    let s = &spans[..n];
                    let e = old.extra_hit(frame, s);
                    if e.is_some() { hits += 1 } else { misses += 1 }
                    assert_eq!(e, new.extra_hit(frame, s), "extra_hit, seed {seed} op {op}");
                    assert_eq!(old.policy_hit(frame, s), new.policy_hit(frame, s), "policy_hit, seed {seed} op {op}");
                    assert_eq!(old.hit(frame, s), new.hit(frame, s), "hit, seed {seed} op {op}");
                    assert_eq!(old.any_for_draws(frame), new.any_for_draws(frame), "any_for_draws, seed {seed} op {op}");
                }
            }
        }
    }
    assert!(hits > 100 && misses > 100, "the mix must hit and miss: {hits} {misses}");
}

#[test]
fn cached_labels_and_drop_counts_match_the_formatted_ones() {
    let _serial = crate::test_serial::lock();
    let (mut old, mut new) = (Book::with_fast(false), Book::with_fast(true));
    let mut r = Rng(0xfeed_beef);
    for step in 0..2000u32 {
        let list = r.below(8) as usize;
        let h = HASHES[r.below(5) as usize];
        let bound = match r.below(4) {
            0 => Bound::Ready,
            1 => Bound::Pending,
            2 => Bound::Policy("binary shaders off"),
            _ => Bound::Policy("ray tracing off"),
        };
        old.set_pipeline(list, h, bound);
        new.set_pipeline(list, h, bound);
        let (a, b) = (old.dropped_info(list), new.dropped_info(list));
        assert_eq!(a.is_some(), b.is_some(), "step {step}");
        if let (Some(a), Some(b)) = (a, b) {
            assert_eq!((&a.label, a.args_producer, a.policy, &a.key), (&b.label, b.args_producer, b.policy, &b.key));
            old.count_dropped(&a);
            new.count_dropped(&b);
        }
    }
    assert_eq!(old.top_drops(100), new.top_drops(100));
}

/// The live shape of one frame on five job threads (taint counters of w198: 412k dropped dispatches
/// over ~430 frames = ~960 a frame, ~11 ranges each; ~3300 indirect calls a frame, 817 would-skips of 1.4M):
/// ns per frame of the book's work, all five threads on one lock.
///
/// `cargo nextest run -p victory-gpu --release --run-ignored only -E 'test(bench_taint_book)' --no-capture`
#[test]
#[ignore = "timing: prints ms per frame of book work, five threads"]
fn bench_taint_book() {
    let _serial = crate::test_serial::lock();
    const FRAMES: u64 = 40;
    const THREADS: u64 = 5;
    let pool: u64 = std::env::var("BENCH_POOL").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
    let run = |fast: bool| -> f64 {
        let book = Mutex::new(Book::with_fast(fast));
        for (i, h) in HASHES.iter().enumerate() {
            book.lock().set_pipeline(i, *h, Bound::Policy("binary shaders off"));
        }
        let start = std::sync::Barrier::new(THREADS as usize);
        let worst = std::thread::scope(|s| {
            let hs: Vec<_> = (0..THREADS)
                .map(|t| {
                    let (book, start) = (&book, &start);
                    s.spawn(move || {
                        let mut r = Rng(0x1234_5678 + t * 77);
                        let mut busy = std::time::Duration::ZERO;
                        for f in 0..FRAMES {
                            // One frame number for all threads, as the title's: the book rolls once per frame.
                            start.wait();
                            let t0 = std::time::Instant::now();
                            let frame = 100 + f;
                            for d in 0..192u64 {
                                let list = (d % 5) as usize;
                                let inputs = ranges(&mut r, pool, 4);
                                let outs = ranges(&mut r, pool, 7);
                                let info = book.lock().dropped_info(list);
                                let info = info.unwrap();
                                let mut b = book.lock();
                                b.count_dropped(&info);
                                b.add_extra(frame, &info.label, Extra::RootInputs, &inputs);
                                b.add_extra(frame, &info.label, Extra::Policy, &outs);
                                drop(b);
                                // ~3.4 indirect calls between dispatches: hit, wild, extra_hit.
                                for _ in 0..3 + (d % 2) {
                                    let args = [(0x7000_0000 + r.below(1 << 24) * 16, 20 * 64), (0x7100_0000 + r.below(1 << 20) * 4, 4)];
                                    let mut b = book.lock();
                                    let _ = std::hint::black_box((
                                        b.hit(frame, &args),
                                        b.wild_hit(frame, 10),
                                        b.extra_hit(frame, &args),
                                    ));
                                }
                            }
                            busy += t0.elapsed();
                        }
                        busy
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).max().unwrap()
        });
        worst.as_secs_f64() * 1e3 / FRAMES as f64
    };
    // Alternate, so a load swing hits both sides alike.
    let (mut off, mut on) = (vec![], vec![]);
    for _ in 0..6 {
        off.push(run(false));
        on.push(run(true));
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    println!("taint book, 5 threads, ms/frame of book work: old {:.3}  new {:.3}  (x{:.1})", med(&mut off), med(&mut on), med(&mut off.clone()) / med(&mut on.clone()));
    println!("runs old {off:.3?}\nruns new {on:.3?}");
}
