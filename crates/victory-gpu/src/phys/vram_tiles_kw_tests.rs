use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{TileMap, TileRegistry};

use super::super::super::vram_ready::Ready;
use super::*;

const P: u64 = GRANULE;

#[test]
fn the_memo_answers_only_for_the_same_view_at_the_same_even_generation() {
    let (s, l) = (0x1000_0000u64, 0x40000u64);
    assert!(!memo_hit(s, l, 10), "nothing remembered yet");
    memo_put(s, l, 10);
    assert!(memo_hit(s, l, 10));
    assert!(!memo_hit(s, l, 12), "a publish retires every entry");
    assert!(!memo_hit(s, l + 1, 10), "another length is another view");
    assert!(!memo_hit(s + 64, l, 10), "another start is another view");
    memo_put(s, l, 11);
    assert!(!memo_hit(s, l, 11), "an odd generation (a publish running) is never remembered nor trusted");
    memo_put(s, 0, 10);
    assert!(!memo_hit(s, 0, 10), "an empty view is not remembered");
}

#[test]
fn a_memo_of_another_thread_is_not_seen() {
    memo_put(0x2000_0000, 0x1000, 20);
    assert!(memo_hit(0x2000_0000, 0x1000, 20));
    std::thread::spawn(|| assert!(!memo_hit(0x2000_0000, 0x1000, 20))).join().unwrap();
}

#[test]
fn exits_are_counted_in_the_thread_and_added_to_the_shared_row_in_batches() {
    let before = (CALLS.load(SeqCst), MEMO_HIT.load(SeqCst), FAST.load(SeqCst), SLOW.load(SeqCst));
    std::thread::spawn(|| {
        for i in 0..4096u32 {
            count_exit(match i % 3 {
                0 => Exit::Memo,
                1 => Exit::Fast,
                _ => Exit::Slow,
            });
        }
    })
    .join()
    .unwrap();
    let d = |now: u64, was: u64| now - was;
    assert_eq!(d(CALLS.load(SeqCst), before.0), 4096, "the batch flushed when it reached 4,096");
    assert_eq!(d(MEMO_HIT.load(SeqCst), before.1) + d(FAST.load(SeqCst), before.2) + d(SLOW.load(SeqCst), before.3), 4096);
    assert!(d(SLOW.load(SeqCst), before.3) >= 1365);
}

#[test]
fn only_the_promote_worker_is_paced_and_it_pays_after_its_batch() {
    let p = Duration::from_millis(8);
    // old: everyone sleeps in the upload.
    assert_eq!(decide(p, false, false, false), Pace::Now(p));
    assert_eq!(decide(p, true, false, false), Pace::Now(p));
    // NOPACE: a job thread (or any non-worker) never sleeps; the worker still does.
    assert_eq!(decide(p, false, true, false), Pace::Skip);
    assert_eq!(decide(p, true, true, false), Pace::Now(p));
    // AFTER: the worker owes the sleep instead; others are untouched unless NOPACE.
    assert_eq!(decide(p, true, true, true), Pace::Owe);
    assert_eq!(decide(p, true, false, true), Pace::Owe);
    assert_eq!(decide(p, false, false, true), Pace::Now(p), "AFTER alone leaves other threads on the old behaviour");
    assert_eq!(decide(p, false, true, true), Pace::Skip);
}

#[test]
fn a_paced_worker_owes_the_sleep_and_pays_the_sum_once() {
    std::thread::spawn(|| {
        mark_worker();
        let (a, b) = (Duration::from_millis(3), Duration::from_millis(5));
        // defaults: both switches on.
        assert_eq!(paced_sleep_now(a), Duration::ZERO);
        assert_eq!(paced_sleep_now(b), Duration::ZERO);
        let t = Instant::now();
        pay_pace(Duration::from_millis(2));
        assert!(t.elapsed() >= Duration::from_millis(6), "paid the 3 + 5 ms it owed, less the 2 ms the batch took");
        let t = Instant::now();
        pay_pace(Duration::ZERO);
        assert!(t.elapsed() < Duration::from_millis(3), "nothing owed twice");
    })
    .join()
    .unwrap();
    std::thread::spawn(|| {
        assert_eq!(paced_sleep_now(Duration::from_millis(9)), Duration::ZERO, "a job thread is not paced");
        let t = Instant::now();
        pay_pace(Duration::ZERO);
        assert!(t.elapsed() < Duration::from_millis(3));
    })
    .join()
    .unwrap();
}

/// `finish_batch` sets `ready` while it holds `REG` and publishes before it lets go. A waiter that settles (waits for `ready`, then
/// passes through `REG`) must read the published map: the rule `settle` exists for. The model has a finisher that sets the flag,
/// dawdles, publishes, and only then releases the lock.
#[test]
fn a_settled_waiter_reads_the_map_the_finisher_published() {
    for round in 0..20 {
        let reg = Arc::new(Mutex::new(()));
        let ready = Arc::new(Ready::pending());
        let published = Arc::new(AtomicBool::new(false));
        let finisher = {
            let (reg, ready, published) = (reg.clone(), ready.clone(), published.clone());
            std::thread::spawn(move || {
                let _g = reg.lock();
                ready.set(true);
                std::thread::sleep(Duration::from_millis(2 + round % 3));
                published.store(true, SeqCst);
            })
        };
        let waited = settle(&[&ready], || drop(reg.lock()));
        // Either the finisher had not even taken the lock (then `ready` was pending and we waited for it), or we passed it after.
        assert!(published.load(SeqCst), "round {round}: woke on ready and read the map before the publish");
        let _ = waited;
        finisher.join().unwrap();
    }
}

#[test]
fn settle_waits_for_every_tile_and_reports_whether_it_had_to() {
    let (a, b) = (Arc::new(Ready::pending()), Arc::new(Ready::pending()));
    let late = {
        let (a, b) = (a.clone(), b.clone());
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            a.set(true);
            std::thread::sleep(Duration::from_millis(10));
            b.set(false); // a failed upload also ends the wait
        })
    };
    let t = Instant::now();
    let mut synced = false;
    assert!(settle(&[&a, &b], || synced = true));
    assert!(synced && !b.is_ready() && a.is_ready());
    assert!(t.elapsed() >= Duration::from_millis(18));
    late.join().unwrap();
    // Everything ready already: no wait, still synced.
    let done = Ready::pending();
    done.set(true);
    assert!(!settle(&[&done], || {}));
}

#[test]
fn a_job_thread_pipelines_inside_keep_whole_only_and_gives_the_pipe_back() {
    std::thread::spawn(|| {
        assert!(begin_async().is_none(), "outside keep_whole nothing is pipelined");
        {
            let _site = reglock::scope(Site::KeepWhole);
            assert!(!super::super::pipe::active());
            let scope = begin_async().expect("a job thread under keep_whole");
            assert!(super::super::pipe::active(), "its uploads go through the tile pipe now");
            assert!(begin_async().is_none(), "no nesting");
            note_made(std::iter::empty());
            scope.finish();
            assert!(!super::super::pipe::active(), "the pipe is the worker's again");
        }
        // The promote worker itself: already pipelined, never scoped.
        std::thread::Builder::new()
            .name("vram-promote".into())
            .spawn(|| {
                super::super::pipe::enable_on_this_thread();
                let _site = reglock::scope(Site::KeepWhole);
                assert!(begin_async().is_none());
            })
            .unwrap()
            .join()
            .unwrap();
    })
    .join()
    .unwrap();
}

fn map_with(ready: &[(u64, u64)], pending: &[(u64, u64)]) -> TileMap {
    let mut reg: TileRegistry<u64> = TileRegistry::default();
    let mut key = 0u64;
    for &(va, n) in ready {
        for i in 0..n {
            key += 1;
            reg.insert_tile((1, key), key, &[va + i * P], false);
        }
    }
    for &(va, n) in pending {
        for i in 0..n {
            key += 1;
            reg.insert_tile((1, key), key, &[va + i * P], false);
            reg.set_pending((1, key), true);
        }
    }
    reg.snapshot_map(0x5e_0000_0000, 0, 1 << 47)
}

#[test]
fn a_view_is_mixed_only_when_a_tile_of_it_does_not_cover_it() {
    let (a, b) = (0x10_0000_0000u64, 0x20_0000_0000u64);
    let map = map_with(&[(a, 4)], &[(b, 2)]);
    assert!(!super::super::mixed(&map, 0x30_0000_0000, 4 * P), "no tile in it: whole on the host");
    assert!(!super::super::mixed(&map, a, 4 * P), "inside one ready span: whole in VRAM");
    assert!(super::super::mixed(&map, a, 6 * P), "a ready span with a host gap behind it");
    assert!(super::super::mixed(&map, a + 2 * P, 4 * P), "starting inside, ending outside");
    assert!(super::super::mixed(&map, b, 2 * P), "a pending tile is not served yet: the view waits for it");
    assert!(super::super::mixed(&map, b - 2 * P, 4 * P), "host pages then a pending tile");
}

/// The per-op fast path, in the shapes the job threads meet it: the old entry (scope: two clocks, a TLS cell and shared counters),
/// the new memo hit, the map test with no memo, and 6 threads at once (the shared-counter line).
///
/// `cargo nextest run -p victory-gpu --cargo-profile release --run-ignored only keep_whole_fast_path --no-capture`
#[test]
#[ignore = "bench: prints timings"]
fn keep_whole_fast_path_per_call() {
    let mut reg: TileRegistry<u64> = TileRegistry::default();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    // 12k tiles in runs of 1..8 pages scattered over 2 TiB of view addresses; a few pending.
    let mut key = 0u64;
    let mut va = 0x10_0000_0000u64;
    for _ in 0..3_000 {
        let n = 1 + rnd(8);
        for i in 0..n {
            key += 1;
            reg.insert_tile((1, key), key, &[va + i * P], false);
            if rnd(40) == 0 {
                reg.set_pending((1, key), true);
            }
        }
        va += (n + 1 + rnd(2_000)) * P;
    }
    let map = Arc::new(reg.snapshot_map(0x5e_0000_0000, 0, 1 << 47));
    // Views the title binds: mostly in untiled memory, some inside spans, some across.
    let views: Vec<(u64, u64)> = (0..4096)
        .map(|i| {
            let start = if i % 8 == 0 { 0x10_0000_0000 + rnd(1 << 28) * P / 16 } else { 0x80_0000_0000 + rnd(1 << 30) * P };
            (start & !0xff, (1 + rnd(64)) * 4096)
        })
        .collect();
    const CALLS_PER_THREAD: u64 = 2_000_000;
    let run = |threads: usize, body: Arc<dyn Fn(&[(u64, u64)], u64) + Send + Sync>| -> f64 {
        let views = Arc::new(views.clone());
        let t = Instant::now();
        let hs: Vec<_> = (0..threads)
            .map(|k| {
                let (views, body) = (views.clone(), body.clone());
                std::thread::spawn(move || body(&views[k * 7 % 64..], CALLS_PER_THREAD))
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        t.elapsed().as_nanos() as f64 / (CALLS_PER_THREAD as f64)
    };
    let old_entry: Arc<dyn Fn(&[(u64, u64)], u64) + Send + Sync> = Arc::new(|_v, n| {
        for _ in 0..n {
            let s = reglock::scope(Site::KeepWhole);
            std::hint::black_box(&s);
        }
    });
    // How many distinct views a thread cycles through: a frame binds a few dozen buffers again and again (64), or sweeps
    // thousands (4000: the memo's 256 ways thrash and every call goes to the map).
    for distinct in [64usize, 4000] {
        let map2 = map.clone();
        let map_only: Arc<dyn Fn(&[(u64, u64)], u64) + Send + Sync> = Arc::new(move |v, n| {
            for i in 0..n as usize {
                let (s, l) = v[i % distinct];
                std::hint::black_box(super::super::mixed(&map2, s, l));
            }
        });
        let map3 = map.clone();
        let memo: Arc<dyn Fn(&[(u64, u64)], u64) + Send + Sync> = Arc::new(move |v, n| {
            for i in 0..n as usize {
                let (s, l) = v[i % distinct];
                let g = 100;
                if memo_hit(s, l, g) {
                    count_exit(Exit::Memo);
                } else {
                    if !super::super::mixed(&map3, s, l) {
                        memo_put(s, l, g);
                    }
                    count_exit(Exit::Fast);
                }
            }
        });
        for threads in [1usize, 6] {
            let o = run(threads, old_entry.clone());
            let m = run(threads, map_only.clone());
            let n = run(threads, memo.clone());
            eprintln!("{distinct} distinct views, {threads} thread(s), ns per call: old entry (scope) {o:.1} | map test alone {m:.1} | memo + map + batched counters {n:.1}");
        }
    }
}
