use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;

use super::super::pending::PendingBind;
use super::*;

const P: u64 = 65536;

fn random(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed >> 8
}

fn bind(page: u64, owner: u64, at: u64) -> PendingBind {
    PendingBind { off: page * P, len: P, owner, memory_offset: at * P, typed: true }
}

/// What the page table of the GPU holds: page -> (owner, memory page).
type Table = BTreeMap<u64, (u64, u64)>;

/// A window without a device.
#[derive(Default)]
struct Fake {
    queue: Mutex<()>,
    inner: Mutex<PendingQueue>,
    hint: AtomicBool,
    since: AtomicU32,
    table: Mutex<Table>,
}

impl Fake {
    fn gate(&self) -> Gate<'_> {
        Gate { queue: &self.queue, inner: &self.inner, hint: &self.hint, since: &self.since }
    }

    fn apply(&self, plan: &FlushPlan) {
        let mut table = self.table.lock();
        for r in plan.ordered_unbinds.iter().flat_map(|o| &o.ranges).chain(&plan.unbind_ranges) {
            (r.start / P..r.end / P).for_each(|p| { table.remove(&p); });
        }
        for b in &plan.binds {
            for i in 0..b.len / P {
                table.insert(b.off / P + i, (b.owner, b.memory_offset / P + i));
            }
        }
    }

    /// `look` sees the plan and the table before it is applied.
    fn flush(&self, take: Take, completed: Mark, issued: Mark, look: impl FnOnce(&FlushPlan, &Table)) -> Option<()> {
        let send = |plan: &FlushPlan| {
            look(plan, &self.table.lock());
            self.apply(plan);
            Ok::<_, ()>(Some(()))
        };
        self.gate().flush(take, Some(completed), Some(issued), send, |_| {}).unwrap()
    }

    fn queue(&self, push: impl FnOnce(&mut PendingQueue)) {
        push(&mut self.inner.lock());
        self.hint.store(true, Release);
    }
}

/// Random binds, demotions, remaps and retired chunks; the old route flushes at each submission, the new one has a worker
/// that passes at random moments.
#[test]
fn a_submission_finds_the_binds_the_old_route_gives_it() {
    let (mut sent_by_worker, mut left) = (0, 0);
    for seed in 1..=400u64 {
        let mut seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let (old, new) = (Fake::default(), Fake::default());
        // What each page shows since its last change: `None` = given up, may be shown until its unbind.
        let mut wanted: BTreeMap<u64, Option<(u64, u64)>> = BTreeMap::new();
        let (mut issued, mut completed): (Mark, Mark) = ([0; 2], [0; 2]);
        for step in 0..300u64 {
            let page = random(&mut seed) % 24;
            let owner = 1 + random(&mut seed) % 5;
            match random(&mut seed) % 12 {
                0..=3 => {
                    let b = bind(page, owner, step);
                    let _ = [&old, &new].map(|f| f.queue(|q| q.push_tile(b)));
                    wanted.insert(page, Some((owner, step)));
                }
                4 => {
                    let b = bind(page, 9, page);
                    let _ = [&old, &new].map(|f| f.queue(|q| q.push_import(b, true)));
                    if !matches!(wanted.get(&page), Some(Some((o, _))) if *o < 9) {
                        wanted.insert(page, Some((9, page)));
                    }
                }
                5 | 6 => {
                    // A tile goes home; an import below it comes back.
                    if let Some(Some((o, _))) = wanted.get(&page).copied()
                        && o < 9
                    {
                        let _ = [&old, &new].map(|f| f.queue(|q| q.end_tile(page * P, P, o, issued, true)));
                        let below = old.inner.lock().overlay.hosts.bindings(page * P..(page + 1) * P);
                        wanted.insert(page, below.first().map(|&(_, o, at)| (o, at / P)));
                    }
                }
                7 if random(&mut seed) % 4 == 0 => {
                    // Its chunk is retired: every page it holds, and binds of it not sent yet.
                    let _ = [&old, &new].map(|f| {
                        f.queue(|q| {
                            q.drop_binds_of(owner, Some(issued));
                            q.deferred_mem.push(owner, issued);
                        });
                    });
                    for (page, w) in &mut wanted {
                        if w.is_some_and(|(o, _)| o == owner) {
                            let _ = [&old, &new].map(|f| f.queue(|q| q.end_tile(page * P, P, owner, issued, false)));
                            *w = None;
                        }
                    }
                }
                8 => completed[0] = (completed[0] + 1 + random(&mut seed) % 3).min(issued[0]),
                9 | 10 => {
                    let replaced = std::cell::Cell::new(false);
                    new.gate().pass(|take| {
                        new.flush(take, completed, issued, |plan, table| {
                            assert!(!plan.hazard && plan.mark.is_none() && plan.ordered_unbinds.is_empty());
                            for b in &plan.binds {
                                let shown = (b.off / P..(b.off + b.len) / P).filter_map(|p| table.get(&p).map(|t| (p, *t)));
                                replaced.set(replaced.get() || shown.into_iter().any(|(p, t)| t != (b.owner, b.memory_offset / P + p - b.off / P)));
                            }
                            sent_by_worker += plan.binds.len();
                        })
                    });
                    assert!(!replaced.get(), "the worker replaced a page a submission may be reading");
                    left += usize::from(new.inner.lock().has_queued());
                }
                _ => {
                    let _queue = old.queue.lock();
                    old.flush(Take::All, completed, issued, |_, _| {});
                    drop(_queue);
                    let got = new.gate().before_submit(|take| new.flush(take, completed, issued, |plan, _| assert!(!plan.hazard || plan.mark == Some(issued))));
                    let _ = got;
                    let (old, new) = (old.table.lock(), new.table.lock());
                    for (page, want) in &wanted {
                        if let Some(want) = want {
                            assert_eq!(old.get(page), Some(want), "the old route, page {page}");
                            assert_eq!(new.get(page), Some(want), "the new route, page {page}");
                        }
                    }
                    issued[0] += 1;
                }
            }
        }
        // The GPU ends: nothing given up is shown any more, on either route.
        old.flush(Take::All, issued, issued, |_, _| {});
        let _ = new.gate().before_submit(|take| new.flush(take, issued, issued, |_, _| {}));
        new.gate().pass(|take| new.flush(take, issued, issued, |_, _| {}));
        assert_eq!(*old.table.lock(), *new.table.lock());
        assert!(new.inner.lock().is_idle() && !new.hint.load(SeqCst));
    }
    assert!(sent_by_worker > 1000 && left > 100, "{sent_by_worker} {left}");
}

#[test]
fn an_unbind_waits_for_its_mark_and_a_dead_worker_is_covered() {
    let f = Fake::default();
    f.queue(|q| q.push_tile(bind(3, 1, 0)));
    assert!(f.gate().before_submit(|take| f.flush(take, [0; 2], [1, 0], |_, _| {})).is_some());
    f.queue(|q| q.end_tile(3 * P, P, 1, [5, 0], false));
    f.gate().pass(|take| f.flush(take, [4, 0], [6, 0], |_, _| {}));
    assert_eq!(f.table.lock().len(), 1, "submission 5 may still read it");
    for n in 0..=OVERDUE {
        assert_eq!(f.table.lock().len(), 1, "{n}");
        let _ = f.gate().before_submit(|take| f.flush(take, [5, 0], [6, 0], |_, _| {}));
    }
    assert!(f.table.lock().is_empty(), "no pass came");
    assert!(f.gate().before_submit(|_| -> Option<()> { panic!("nothing is left") }).is_none());
}

/// Before 2026-12-26 tile 1 stayed in the window for good, also after its slot had gone to another page.
#[test]
fn a_tile_under_a_bind_that_never_left_is_unbound() {
    for whole_chunk in [false, true] {
        let f = Fake::default();
        f.queue(|q| q.push_tile(bind(3, 1, 0)));
        f.flush(Take::All, [0; 2], [0; 2], |_, _| {});
        f.queue(|q| q.end_tile(3 * P, P, 1, [1, 0], false));
        f.queue(|q| q.push_tile(bind(3, 2, 7)));
        f.queue(|q| if whole_chunk { q.drop_binds_of(2, Some([2, 0])) } else { q.end_tile(3 * P, P, 2, [2, 0], false) });
        f.flush(Take::All, [1, 0], [2, 0], |_, _| {});
        assert_eq!(f.table.lock().len(), 1);
        f.flush(Take::All, [2, 0], [2, 0], |_, _| {});
        assert!(f.table.lock().is_empty(), "{whole_chunk}");
    }
}

fn spin(us: u64) {
    let began = Instant::now();
    while began.elapsed() < Duration::from_micros(us) {
        std::hint::spin_loop();
    }
}

/// A tile told of as ready is bound when `before_submit` returns, wherever the worker is with it.
#[test]
fn what_was_queued_before_a_submission_is_bound_when_it_is_issued() {
    let f = Arc::new(Fake::default());
    let (ready, stop) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
    std::thread::scope(|s| {
        s.spawn(|| {
            for page in 0..20_000u64 {
                f.queue(|q| q.push_tile(bind(page, 1, page)));
                ready.store(page + 1, SeqCst);
                if page % 7 == 0 {
                    spin(5);
                }
            }
            stop.store(true, SeqCst);
        });
        let slow = |take| f.flush(take, [0; 2], [0; 2], |_, _| ()).inspect(|()| spin(3));
        s.spawn(|| {
            while !stop.load(SeqCst) {
                f.gate().pass(|take| {
                    let send = |plan: &FlushPlan| {
                        spin(10);
                        f.apply(plan);
                        Ok::<_, ()>(Some(()))
                    };
                    f.gate().flush(take, Some([0; 2]), Some([0; 2]), send, |_| {}).unwrap()
                });
            }
        });
        while !stop.load(SeqCst) {
            let upto = ready.load(SeqCst);
            let _ = f.gate().before_submit(slow);
            assert!(f.table.lock().len() as u64 >= upto, "tile {upto} was ready and is not bound");
        }
    });
}

/// The submitter's time with w379's rates: 40 submissions a 34 ms frame, 6.4 sends a frame of 8.7 binds and 2.6 unbinds
/// each, 197 us a driver call. The call is a spin, so this models the hand-over, not the driver.
#[test]
#[ignore = "a bench"]
fn submitter_cost() {
    const FRAMES: u64 = 60;
    for round in 0..3 {
        for ahead in [false, true] {
            let f = Fake::default();
            let (stop, done) = (AtomicBool::new(false), AtomicU64::new(0));
            let wake = Mutex::new(None::<std::thread::Thread>);
            let send = |plan: &FlushPlan| {
                spin(197);
                f.apply(plan);
                Ok::<_, ()>(Some(()))
            };
            let flush = |take| {
                let at = done.load(SeqCst);
                f.gate().flush(take, Some([at.saturating_sub(8), 0]), Some([at, 0]), send, |_| {}).unwrap()
            };
            let mut spent = Duration::ZERO;
            std::thread::scope(|s| {
                s.spawn(|| {
                    let mut seed = 77;
                    let mut page = 0u64;
                    while !stop.load(SeqCst) {
                        std::thread::sleep(Duration::from_micros(2000 + random(&mut seed) % 6600));
                        let mark = [done.load(SeqCst), 0];
                        f.queue(|q| {
                            for _ in 0..9 {
                                q.push_tile(bind(page * 2, 1 + page % 40, page));
                                page += 1;
                                if page > 4000 && page % 3 == 0 {
                                    q.end_tile((page - 4000) * 2 * P, P, 1 + (page - 4000) % 40, mark, false);
                                }
                            }
                        });
                        if let Some(t) = &*wake.lock() {
                            t.unpark();
                        }
                    }
                });
                if ahead {
                    s.spawn(|| {
                        *wake.lock() = Some(std::thread::current());
                        while !stop.load(SeqCst) {
                            f.gate().pass(flush);
                            std::thread::park_timeout(POLL);
                        }
                    });
                }
                for _ in 0..FRAMES * 40 {
                    std::thread::sleep(Duration::from_micros(700));
                    let began = Instant::now();
                    if ahead {
                        let _ = f.gate().before_submit(flush);
                    } else if f.hint.load(Acquire) {
                        let _queue = f.queue.lock();
                        let _ = flush(Take::All);
                    }
                    spent += began.elapsed();
                    done.fetch_add(1, SeqCst);
                }
                stop.store(true, SeqCst);
            });
            println!("round {round}: ahead {ahead:<5} {:>7.1} us a frame on the submitter", spent.as_secs_f64() * 1e6 / FRAMES as f64);
        }
    }
}

#[test]
fn fast_before_submit_skips_plain_unbinds_wakes_on_soft_overdue_and_covers_hard_overdue() {
    let f = Fake::default();
    f.queue(|q| q.push_tile(bind(3, 1, 0)));
    assert!(f.gate().before_submit_fast(|take| f.flush(take, [0; 2], [1, 0], |_, _| {}), || {}).is_some());
    // Queue a plain unbind (and a ready deferred unbind); fast path leaves both to sparse-ahead.
    f.queue(|q| q.end_tile(3 * P, P, 1, [5, 0], false));
    f.queue(|q| q.queued_unbinds.push((4 * P, P, 1)));
    let woke = AtomicU32::new(0);
    // Even if `queue` lock is held by `sparse-ahead` sending unbinds, fast submitter never blocks on it.
    let _worker_guard = f.queue.lock();
    for _ in 0..OVERDUE {
        let out = f.gate().before_submit_fast(|_| -> Option<()> { panic!("must not lock or flush unbinds") }, || {
            woke.fetch_add(1, SeqCst);
        });
        assert!(out.is_none());
    }
    assert!(woke.load(SeqCst) >= 1, "soft overdue must wake sparse-ahead");
    drop(_worker_guard);
    // At HARD_OVERDUE, fallback runs Take::All and covers a wedged worker.
    for _ in OVERDUE..=HARD_OVERDUE {
        let _ = f.gate().before_submit_fast(|take| f.flush(take, [5, 0], [6, 0], |_, _| {}), || {
            woke.fetch_add(1, SeqCst);
        });
    }
    assert!(f.table.lock().is_empty(), "hard overdue must drain unbinds");
}

#[test]
fn fast_binds_only_preserves_page_table_and_leaves_unbinds_for_worker() {
    let f = Fake::default();
    f.queue(|q| q.push_tile(bind(1, 1, 0)));
    assert!(f.gate().before_submit_fast(|take| f.flush(take, [0; 2], [1, 0], |_, _| {}), || {}).is_some());
    // Queue both a plain unbind of page 1 and a new bind of page 2.
    f.queue(|q| q.queued_unbinds.push((1 * P, P, 1)));
    f.queue(|q| q.push_tile(bind(2, 2, 7)));
    let sent = f.gate().before_submit_fast(|take| {
        assert_eq!(take, Take::BindsOnly);
        f.flush(take, [1, 0], [2, 0], |plan, _| {
            assert!(plan.unbind_ranges.is_empty(), "BindsOnly must not flush plain unbinds");
            assert_eq!(plan.binds.len(), 1);
            assert_eq!(plan.binds[0].off, 2 * P);
        })
    }, || {});
    assert!(sent.is_some());
    assert!(f.table.lock().contains_key(&2));
    assert!(f.table.lock().contains_key(&1), "unbind remains queued for worker");
    f.gate().pass(|take| f.flush(take, [2, 0], [2, 0], |_, _| {}));
    assert!(!f.table.lock().contains_key(&1));
    assert!(f.table.lock().contains_key(&2));
}

#[test]
fn fast_path_randomized_matches_old_route() {
    for seed in 1..=200u64 {
        let mut seed = seed.wrapping_mul(0x517c_c1b7_2722_0a95);
        let (old, new) = (Fake::default(), Fake::default());
        let mut wanted: BTreeMap<u64, Option<(u64, u64)>> = BTreeMap::new();
        let (mut issued, mut completed): (Mark, Mark) = ([0; 2], [0; 2]);
        for step in 0..200u64 {
            let page = random(&mut seed) % 16;
            let owner = 1 + random(&mut seed) % 4;
            match random(&mut seed) % 10 {
                0..=3 => {
                    let b = bind(page, owner, step);
                    let _ = [&old, &new].map(|f| f.queue(|q| q.push_tile(b)));
                    wanted.insert(page, Some((owner, step)));
                }
                4..=5 => {
                    if let Some(Some((o, _))) = wanted.get(&page).copied() {
                        let _ = [&old, &new].map(|f| f.queue(|q| q.end_tile(page * P, P, o, issued, false)));
                        wanted.insert(page, None);
                    }
                }
                6 => completed[0] = (completed[0] + 1 + random(&mut seed) % 3).min(issued[0]),
                7..=8 => {
                    new.gate().pass(|take| new.flush(take, completed, issued, |_, _| {}));
                }
                _ => {
                    let _queue = old.queue.lock();
                    old.flush(Take::All, completed, issued, |_, _| {});
                    drop(_queue);
                    let _ = new.gate().before_submit_fast(
                        |take| new.flush(take, completed, issued, |plan, _| assert!(!plan.hazard || plan.mark == Some(issued))),
                        || {},
                    );
                    let (ot, nt) = (old.table.lock(), new.table.lock());
                    for (page, want) in &wanted {
                        if let Some(want) = want {
                            assert_eq!(ot.get(page), Some(want));
                            assert_eq!(nt.get(page), Some(want));
                        }
                    }
                    issued[0] += 1;
                }
            }
        }
        old.flush(Take::All, issued, issued, |_, _| {});
        let _ = new.gate().before_submit_fast(|take| new.flush(take, issued, issued, |_, _| {}), || {});
        new.gate().pass(|take| new.flush(take, issued, issued, |_, _| {}));
        assert_eq!(*old.table.lock(), *new.table.lock());
    }
}

/// Measures submitter wall time and max latency when `sparse-ahead` submits plain unbinds
/// while the submitter issues 2400 submissions (`old` vs `VICTORY_XQUEUE_FAST=1`).
/// `cargo test --release -p victory-vulkan --lib bench_before_submit_fast_unbind_stall -- --ignored --nocapture`
#[test]
#[ignore = "a bench"]
fn bench_before_submit_fast_unbind_stall() {
    for fast in [false, true] {
        let f = Arc::new(Fake::default());
        let stop = Arc::new(AtomicBool::new(false));
        let mut lats = Vec::with_capacity(2400);
        std::thread::scope(|s| {
            let f_w = Arc::clone(&f);
            let stop_w = Arc::clone(&stop);
            s.spawn(move || {
                let mut page = 0u64;
                while !stop_w.load(SeqCst) {
                    f_w.queue(|q| {
                        q.queued_unbinds.push((page * P, P, 1));
                        page += 1;
                    });
                    let _q = f_w.queue.lock();
                    spin(400);
                    let _ = f_w.flush(Take::Ahead, [0; 2], [0; 2], |_, _| {});
                    drop(_q);
                    spin(200);
                }
            });
            for _ in 0..2400 {
                let t0 = Instant::now();
                let flush = |take| f.flush(take, [0; 2], [0; 2], |_, _| {});
                if fast {
                    let _ = f.gate().before_submit_fast(flush, || {});
                } else {
                    let _ = f.gate().before_submit(flush);
                }
                lats.push(t0.elapsed().as_micros() as u64);
                spin(50);
            }
            stop.store(true, SeqCst);
        });
        lats.sort_unstable();
        let sum: u64 = lats.iter().sum();
        let p99 = lats[lats.len() * 99 / 100];
        let max = *lats.last().unwrap();
        println!("SPARSE_BEFORE_SUBMIT fast={fast:<5} total={sum:>7} us  p99={p99:>5} us  max={max:>5} us");
    }
}
