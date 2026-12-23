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

#[test]
fn any_tracks_only_tainted_ranges_and_clears_when_empty() {
    let (mut b, q) = attached();
    assert!(!q.any(1));
    assert!(!b.any(1));

    // Policy writes and wild taint do not make Book::any(frame) true.
    b.add_extra(1, "pol", Extra::Policy, &[(0x20_0000, 0x100)]);
    b.add_extra(1, "in", Extra::RootInputs, &[(0x30_0000, 0x100)]);
    b.add_wild(1, "w");
    assert!(!b.any(1));
    assert!(!q.any(1));

    // Empty add leaves any false.
    b.add(1, "empty", &[]);
    assert!(!b.any(1));
    assert!(!q.any(1));

    // Real tainted range flips both to true.
    b.add(1, "p", &[(0x10_0000, 0x1000)]);
    assert!(b.any(1));
    assert!(q.any(1));
    assert!(!q.any(2), "another frame is clean");

    // Partial clear keeps any true.
    b.clear(1, &[(0x10_0000, 0x400)]);
    assert!(b.any(1));
    assert!(q.any(1));

    // Full clear returns both to false.
    b.clear(1, &[(0x10_0400, 0xc00)]);
    assert!(!b.any(1));
    assert!(!q.any(1));

    // Frame roll clears tainted state.
    b.add(1, "p", &[(0x10_0000, 0x1000)]);
    assert!(q.any(1));
    assert!(!b.any(2));
    assert!(!q.any(2));
    assert!(!q.any(1));
}

#[test]
fn ready_cache_tracks_transitions_collisions_and_book_attachment() {
    use super::book::Bound;
    let (mut b, q) = attached();
    assert!(!q.is_ready(0), "list 0 is never cached");
    assert!(!q.is_ready(0x1000), "unbound list is not ready");

    b.set_pipeline(0x1000, "h1", Bound::Ready);
    assert!(q.is_ready(0x1000));
    b.set_pipeline(0x1000, "h2", Bound::Pending);
    assert!(!q.is_ready(0x1000));
    b.set_pipeline(0x1000, "h3", Bound::Ready);
    assert!(q.is_ready(0x1000));
    b.set_pipeline(0x1000, "h4", Bound::Policy("ray tracing off"));
    assert!(!q.is_ready(0x1000));

    // Zero list stays uncached even if bound Ready.
    b.set_pipeline(0, "h0", Bound::Ready);
    assert!(!q.is_ready(0));

    // Pre-populated book attached via with_quick seeds Ready lists and drops stale ones.
    let mut b2 = Book::default();
    b2.set_pipeline(0x2000, "r", Bound::Ready);
    b2.set_pipeline(0x3000, "p", Bound::Pending);
    b.set_pipeline(0x4000, "old", Bound::Ready);
    let _b2 = b2.with_quick(q);
    assert!(q.is_ready(0x2000));
    assert!(!q.is_ready(0x3000));
    assert!(!q.is_ready(0x4000), "stale entry from previous book cleared");

    // Colliding lists never report a false positive for a Pending/Policy list.
    let mut b3 = Book::default().with_quick(q);
    let a = 0x5000usize;
    let mut collided = 0usize;
    for cand in (a + 1)..(a + 20_000) {
        b3.set_pipeline(a, "r", Bound::Ready);
        b3.set_pipeline(cand, "p", Bound::Pending);
        if q.is_ready(a) {
            // Either no collision (still ready) — wait until a Ready insert evicts `a`.
            b3.set_pipeline(cand, "r2", Bound::Ready);
            if !q.is_ready(a) {
                collided = cand;
                break;
            }
        }
    }
    assert_ne!(collided, 0, "expected a direct-mapped slot collision");
    assert!(q.is_ready(collided));
    b3.set_pipeline(a, "p", Bound::Pending);
    assert!(!q.is_ready(a), "pending list never reports ready");
    assert!(q.is_ready(collided), "evicting unrelated slot stays safe");
    b3.set_pipeline(collided, "pol", Bound::Policy("skip"));
    assert!(!q.is_ready(collided));
}

#[test]
fn quick_any_and_ready_stay_consistent_under_concurrent_threads() {
    use super::book::Bound;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    let quick: &'static Quick = Box::leak(Box::new(Quick::new()));
    let book = Arc::new(parking_lot::Mutex::new(Book::default().with_quick(quick)));
    let lists: Vec<usize> = (1..=32).map(|i| 0x80_0000 + i * 0x10).collect();
    let stop = Arc::new(AtomicBool::new(false));

    let mut handles = Vec::new();
    for t in 0..4u64 {
        let (book, lists, stop) = (Arc::clone(&book), lists.clone(), Arc::clone(&stop));
        handles.push(std::thread::spawn(move || {
            let mut rng = Rng(0xfeed_0000 + t);
            for round in 0..4000u64 {
                if stop.load(Relaxed) {
                    break;
                }
                let frame = 1 + round / 250;
                let list = lists[rng.below(lists.len() as u64) as usize];
                match rng.below(5) {
                    0 => {
                        let bound = match rng.below(3) {
                            0 => Bound::Ready,
                            1 => Bound::Pending,
                            _ => Bound::Policy("skip"),
                        };
                        book.lock().set_pipeline(list, "h", bound);
                    }
                    1 => {
                        book.lock().add(frame, "p", &[(0x10_0000 + rng.below(8) * 0x1000, 0x800)]);
                    }
                    2 => {
                        book.lock().clear(frame, &[(0x10_0000 + rng.below(8) * 0x1000, 0x1000)]);
                    }
                    _ => {
                        // Whenever the lock-free fast-path says (!any && is_ready), taking the lock right now
                        // can only disagree if another thread mutated concurrently. To assert zero stale state
                        // after synchronization, check under the lock!
                        let mut b = book.lock();
                        if !quick.any(frame) {
                            assert!(!b.any(frame), "quick.any returned false while book.any was true under lock");
                        }
                        if quick.is_ready(list) {
                            assert!(b.dropped(list).is_none(), "quick.is_ready returned true for a dropped list under lock");
                        }
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    stop.store(true, Relaxed);
}
