use super::book::{Book, Extra};
use super::quick::Quick;

/// xorshift: tests need no `rand`.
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

fn attached() -> (Book, &'static Quick) {
    let quick: &'static Quick = Box::leak(Box::new(Quick::new()));
    (Book::default().with_quick(quick), quick)
}

/// What the three book questions of `skip_indirect` and the draw question answer, without the summary.
fn book_says_something(b: &mut Book, frame: u64, kind: u32, spans: &[(u64, u64)]) -> bool {
    b.hit(frame, spans).is_some() || b.wild_hit(frame, kind).is_some() || b.extra_hit(frame, spans).is_some()
}

#[test]
fn an_empty_book_is_nothing_for_any_frame() {
    let (mut b, q) = attached();
    assert!(q.nothing(7, 10, &[(0x1000, 12)]));
    assert!(q.no_draws(7));
    b.add(7, "p", &[(0x10_0000, 0x100)]);
    assert!(!q.nothing(7, 10, &[(0x10_0040, 12)]), "an overlapping span is a maybe");
    assert!(q.nothing(7, 10, &[(0x2000_0000, 12)]), "a far one is nothing");
    assert!(!q.no_draws(7));
    assert!(q.nothing(8, 10, &[(0x10_0040, 12)]), "another frame holds nothing");
    assert!(q.no_draws(8));
}

#[test]
fn a_new_frame_forgets_the_last_one() {
    let (mut b, q) = attached();
    b.add(7, "p", &[(0x10_0000, 0x100)]);
    b.add_extra(7, "p", Extra::Policy, &[(0x20_0000, 0x100)]);
    b.add_wild(7, "w");
    assert!(!q.nothing(7, 2, &[(0x9000_0000, 4)]), "a wild frame is suspect for a dispatch");
    assert!(q.nothing(7, 0, &[(0x9000_0000, 4)]), "but not for a plain draw");
    // The book rolls with its first call of the next frame.
    assert!(b.hit(8, &[(0x10_0000, 4)]).is_none());
    assert!(q.nothing(8, 2, &[(0x10_0000, 4)]));
    assert!(q.no_draws(8));
    b.add(8, "q", &[(0x30_0000, 8)]);
    assert!(q.nothing(8, 10, &[(0x10_0000, 4)]), "last frame's range is gone");
    assert!(!q.nothing(8, 10, &[(0x30_0004, 4)]));
}

#[test]
fn huge_and_large_ranges_are_held_by_the_coarser_levels() {
    let (mut b, q) = attached();
    // 16 MiB: 256 pages of the 64 KiB level, so it sits in the 4 MiB level (4 pages).
    b.add_extra(3, "bvh", Extra::RootInputs, &[(0xf3_2d00_0000, 0x100_0000)]);
    assert!(!q.nothing(3, 10, &[(0xf3_2d50_4ea0, 32)]));
    assert!(q.nothing(3, 10, &[(0xf3_2e10_0000, 32)]));
    // 64 GiB: past the last level, every query is a maybe for the frame.
    b.add_extra(3, "all", Extra::RootInputs, &[(0, 64 << 30)]);
    assert!(!q.nothing(3, 10, &[(0x0a_1234_5670, 4)]));
    assert!(b.extra_hit(3, &[(0x0a_1234_5670, 4)]).is_some());
}

#[test]
fn the_summary_never_says_nothing_where_the_book_has_something() {
    let (mut b, q) = attached();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for round in 0..4000u64 {
        let frame = 1 + round / 100;
        match rng.below(6) {
            0 => {
                let n = 1 + rng.below(3) as usize;
                let r: Vec<(u64, u64)> = (0..n).map(|_| (rng.below(1 << 36), 1 + rng.below(1 << 14))).collect();
                b.add(frame, "t", &r);
            }
            1 => {
                let n = 1 + rng.below(8) as usize;
                let why = if rng.below(2) == 0 { Extra::RootInputs } else { Extra::Policy };
                let wide = rng.below(4) == 0;
                let r: Vec<(u64, u64)> =
                    (0..n).map(|_| (rng.below(1 << 36), if wide { 1 << (20 + rng.below(12)) } else { 1 + rng.below(1 << 18) })).collect();
                b.add_extra(frame, "e", why, &r);
            }
            2 if rng.below(40) == 0 => b.add_wild(frame, "w"),
            3 if rng.below(5) == 0 => {
                b.clear(frame, &[(rng.below(1 << 36), 1 << 20)]);
            }
            _ => {}
        }
        for _ in 0..3 {
            let kind = [0u32, 1, 2, 10, 105][rng.below(5) as usize];
            let spans: Vec<(u64, u64)> = (0..1 + rng.below(2) as usize).map(|_| (rng.below(1 << 36), 4 + rng.below(1 << 16))).collect();
            // Query a few frames behind and at the present one.
            let at = frame - rng.below(2).min(frame - 1);
            if q.nothing(at, kind, &spans) {
                assert!(!book_says_something(&mut b, at, kind, &spans), "round {round}: summary said nothing, the book has {spans:x?}");
            }
            if q.no_draws(at) {
                assert!(!b.any_for_draws(at), "round {round}: no draws said, the book holds some");
            }
        }
    }
}

#[test]
fn an_overlapping_taint_is_never_filtered_out_at_page_edges() {
    let (mut b, q) = attached();
    // A range ending exactly on a page boundary, and a span starting on the next page: no overlap, may be nothing.
    b.add(5, "t", &[(0x1_0000, 0x1_0000)]);
    assert!(!q.nothing(5, 10, &[(0x1_ffff, 1)]), "the last byte is inside");
    assert!(b.hit(5, &[(0x1_ffff, 1)]).is_some());
    assert!(q.nothing(5, 10, &[(0x3_0000, 4)]));
    // A zero-length span asks about one byte, as the book does.
    assert!(!q.nothing(5, 10, &[(0x1_8000, 0)]));
}

/// 5 threads asking the book what `skip_indirect` asks, with a frame's worth of extras, through the lock and through the summary.
#[test]
#[ignore = "bench: cargo nextest run -p victory-gpu quick_bench --run-ignored all --no-capture (release)"]
fn quick_bench() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let quick: &'static Quick = Box::leak(Box::new(Quick::new()));
    let book = Arc::new(parking_lot::Mutex::new(Book::default().with_quick(quick)));
    {
        let mut rng = Rng(42);
        let mut b = book.lock();
        for _ in 0..400 {
            let r: Vec<(u64, u64)> = (0..8).map(|_| (0xf0_0000_0000 + rng.below(1 << 32), 1 + rng.below(1 << 20))).collect();
            b.add_extra(9, "e", Extra::RootInputs, &r);
        }
        b.add(9, "t", &[(0xf0_0000_0000 + rng.below(1 << 32), 4096)]);
    }
    for threads in [1u64, 5] {
        for quick_on in [false, true] {
            let total = Arc::new(AtomicU64::new(0));
            let t0 = std::time::Instant::now();
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    let (book, total) = (book.clone(), total.clone());
                    std::thread::spawn(move || {
                        let mut rng = Rng(100 + t);
                        let mut hits = 0u64;
                        for _ in 0..400_000 {
                            let spans = [(0xf1_0000_0000 + rng.below(1 << 28) * 16, 48), (0xf1_8000_0000 + rng.below(1 << 20) * 16, 4)];
                            if quick_on && quick.nothing(9, 10, &spans) {
                                continue;
                            }
                            let mut b = book.lock();
                            hits += u64::from(book_says_something(&mut b, 9, 10, &spans));
                        }
                        total.fetch_add(hits, Relaxed);
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
            let ns = t0.elapsed().as_nanos() as f64 / (400_000.0);
            println!("quick bench: {threads} thread(s), summary {quick_on}: {ns:.0} ns per call per thread");
        }
    }
}
