//! `victory_core::heap_walk` on the allocator this binary really runs on.

use victory_core::heap_walk::{areas, held, ranges, split};

const MIB: u64 = 1 << 20;

#[test]
fn the_walk_tells_touched_blocks_from_untouched_ones_and_sees_a_purge() {
    let n = 96 * MIB as usize;
    // Zeroed memory fresh from the arena is not written by the allocator.
    let mut block = vec![0u8; n];
    let at = block.as_ptr() as u64;
    let r = ranges();
    let (res, _) = held(&r, at, n as u64);
    let s = split(&areas(), &r);
    assert!(s.live >= n as u64, "the block is on mimalloc's page list: {s:?}");
    assert!(res < 8 * MIB, "untouched, yet {res} bytes resident");
    assert!(s.live_untouched >= 80 * MIB, "{s:?}");

    for p in block.chunks_mut(4096) {
        p[0] = 1;
    }
    let r = ranges();
    let (res, swap) = held(&r, at, n as u64);
    assert_eq!(res + swap, n as u64);
    let touched = split(&areas(), &r);
    assert!(touched.live_untouched + 80 * MIB <= s.live_untouched, "{touched:?}");
    let sum = touched.live - touched.live_untouched + touched.free_in_pages + touched.outside_pages;
    assert_eq!(sum, touched.resident + touched.swapped, "every held byte has one owner");

    // Freed: outside every page until the purge, then gone, while mimalloc's own "rss" stays where it was.
    let commit = victory_core::heap_sample::mi_numbers().1;
    drop(block);
    unsafe extern "C" {
        fn mi_collect(force: bool);
    }
    // SAFETY: mimalloc is this binary's allocator.
    unsafe { mi_collect(true) };
    let (res, swap) = held(&ranges(), at, n as u64);
    assert!(res + swap < 8 * MIB, "purged, yet {res} bytes held");
    assert!(victory_core::heap_sample::mi_numbers().1 + 8 >= commit, "the counter does not fall");
}

#[test]
fn free_blocks_of_a_held_page_are_counted_as_free() {
    let mut v: Vec<Box<[u8; 1024]>> = (0..64 << 10).map(|_| Box::new([1u8; 1024])).collect();
    let before = split(&areas(), &ranges());
    let mut i = 0;
    // Every page keeps a quarter of its blocks, so none can be given back.
    v.retain(|_| {
        i += 1;
        i % 4 == 0
    });
    let after = split(&areas(), &ranges());
    assert!(after.free_in_pages >= before.free_in_pages + 40 * MIB, "{} -> {}", before.free_in_pages, after.free_in_pages);
    assert_eq!(v.len(), 16 << 10);
}

/// What mimalloc keeps after bursts on many threads that then sleep, and what the bursts cost. The options are read from
/// the environment at start, so run it once a side: `MIMALLOC_PAGE_FULL_RETAIN=0`, `MIMALLOC_PURGE_DELAY=100`, ...
/// `scripts/shell cargo nextest run -p victory --run-ignored only --no-capture bench_heap_options`
#[test]
#[ignore = "bench"]
fn bench_heap_options() {
    use parking_lot::Mutex;
    use std::sync::{Barrier, mpsc};
    const THREADS: usize = 64;
    let gate = Barrier::new(THREADS + 1);
    let us = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        // Every thread frees half of its neighbour's blocks, as the recording and submitting threads do.
        let (tx, rx): (Vec<_>, Vec<_>) = (0..THREADS).map(|_| mpsc::channel::<Vec<Vec<u8>>>()).unzip();
        for (w, rx) in rx.into_iter().enumerate() {
            let (gate, us, next) = (&gate, &us, tx[(w + 1) % THREADS].clone());
            s.spawn(move || {
                let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (w as u64) << 32;
                let mut live: Vec<Vec<u8>> = Vec::new();
                let mut spent = 0.0;
                for _ in 0..20 {
                    let t = std::time::Instant::now();
                    let mut away = Vec::new();
                    for i in 0..4000 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        // 32 bytes to 32 KiB, small ones far more often.
                        let n = 32usize << ((x % 11) * ((x >> 8) % 11) / 10);
                        let mut v = Vec::with_capacity(n);
                        v.resize(n, 1u8);
                        if i % 2 == 0 { away.push(v) } else { live.push(v) }
                    }
                    let mut k = 0;
                    live.retain(|_| {
                        k += 1;
                        k % 10 == 0
                    });
                    spent += t.elapsed().as_secs_f64();
                    let _ = next.send(away);
                    drop(rx.recv());
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                us.lock().push(spent * 1e9 / 80_000.0);
                gate.wait(); // all idle, heaps alive
                gate.wait();
                drop(live);
            });
        }
        gate.wait();
        std::thread::sleep(std::time::Duration::from_millis(2500));
        // Any allocation may run the purge that is due.
        (0..20_000).for_each(|i| drop(std::hint::black_box(vec![1u8; 100 + i])));
        let r = split(&areas(), &ranges());
        let mut v = us.lock().clone();
        v.sort_by(f64::total_cmp);
        let m = |b: u64| b as f64 / MIB as f64;
        println!(
            "{:.0} ns a block (median thread) | held {:.1} MiB: live {:.1}, free in pages {:.1}, outside {:.1} | {} pages, {} abandoned",
            v[THREADS / 2], m(r.resident + r.swapped), m(r.live), m(r.free_in_pages), m(r.outside_pages), r.pages, r.abandoned_pages
        );
        gate.wait();
    });
}
