use std::cell::Cell;

use super::*;

fn counter(name: &str) -> u64 {
    crate::counters::fields().into_iter().find(|(k, _)| k == name).map_or(0, |(_, v)| v)
}

fn setup() {
    // SAFETY: first thing in a single-threaded test process (nextest runs one test a process).
    unsafe { std::env::set_var("VICTORY_VRAM_TILES_GPU_WRITTEN", "1") };
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, std::sync::atomic::Ordering::Relaxed);
    crate::phys::vram_tiles::test_set_live(1);
}

#[test]
fn a_repeat_of_an_uncovered_range_skips_both_notes_and_a_covered_one_does_not() {
    let calls = Cell::new(0u32);
    let covered = Cell::new(false);
    let go = |s: u64, l: u64, active: bool| memoised(s, l, active, |_, _| calls.set(calls.get() + 1), |_, _| covered.get());
    go(0x10_0000, 64, true);
    go(0x10_0000, 64, true);
    go(0x10_0000, 64, true);
    assert_eq!(calls.get(), 1, "the repeats are skipped");
    go(0x10_0000, 65, true);
    go(0x10_0040, 64, true);
    assert_eq!(calls.get(), 3, "another length or start is another range");
    covered.set(true);
    go(0x10_0000, 64, true);
    go(0x10_0000, 64, true);
    assert_eq!(calls.get(), 5, "a tile under the range: both notes run every time");
    covered.set(false);
    go(0x10_0000, 64, true);
    assert_eq!(calls.get(), 5, "the tile is gone and the range was remembered");
    // Not active: never skipped, never remembered.
    go(0x20_0000, 8, false);
    go(0x20_0000, 8, false);
    assert_eq!(calls.get(), 7);
    go(0x20_0000, 8, true);
    assert_eq!(calls.get(), 8, "it was not remembered while inactive");
    go(0x20_0000, 8, true);
    assert_eq!(calls.get(), 8);
}

#[test]
fn fast_cache_skips_owns_until_generation_changes_and_ignores_odd_gen() {
    forget_here();
    let full_calls = Cell::new(0u32);
    let owns_calls = Cell::new(0u32);
    let covered = Cell::new(false);
    let tile_gen = Cell::new(2u64);
    let go = |s: u64, l: u64, active: bool| {
        memoised_gen(
            s,
            l,
            active,
            |_, _| full_calls.set(full_calls.get() + 1),
            |_, _| {
                owns_calls.set(owns_calls.get() + 1);
                covered.get()
            },
            || tile_gen.get(),
        )
    };

    // Cold call runs full + owns and populates the TLS slot at even gen 2.
    go(0x30_0000, 64, true);
    assert_eq!((full_calls.get(), owns_calls.get()), (1, 1));
    // Repeats at the same even gen skip BOTH full and owns.
    go(0x30_0000, 64, true);
    go(0x30_0000, 64, true);
    assert_eq!((full_calls.get(), owns_calls.get()), (1, 1));

    // Odd (in-flight) gen never hits the TLS slot; checks owns and keeps skipping full while uncovered.
    tile_gen.set(3);
    go(0x30_0000, 64, true);
    assert_eq!((full_calls.get(), owns_calls.get()), (1, 2));

    // Next even gen (4) invalidates gen-2 slot, re-checks owns, and populates gen 4 when uncovered.
    tile_gen.set(4);
    go(0x30_0000, 64, true);
    assert_eq!((full_calls.get(), owns_calls.get()), (1, 3));
    go(0x30_0000, 64, true);
    assert_eq!((full_calls.get(), owns_calls.get()), (1, 3));

    // When a publish bumps gen to 6 and covers the range, owns() runs and full() runs.
    tile_gen.set(6);
    covered.set(true);
    go(0x30_0000, 64, true);
    assert_eq!((full_calls.get(), owns_calls.get()), (2, 5));

    // A gen change mid-owns never populates the TLS slot.
    covered.set(false);
    let step = Cell::new(0u64);
    memoised_gen(
        0x40_0000,
        32,
        true,
        |_, _| full_calls.set(full_calls.get() + 1),
        |_, _| {
            owns_calls.set(owns_calls.get() + 1);
            false
        },
        || {
            let v = if step.get() == 0 { 8 } else { 10 };
            step.set(step.get() + 1);
            v
        },
    );
    let slot = fast_slot(0x40_0000, 32);
    assert_ne!(FAST_MISS.with(|c| c[slot].get()), (0x40_0000, 32, 8));

    // start == 0 never uses the fast-cache sentinel.
    tile_gen.set(12);
    let before = owns_calls.get();
    go(0, 64, true);
    go(0, 64, true);
    assert!(owns_calls.get() > before);

    // Widened 128-entry table stays in bounds and avoids thrashing across distinct slots.
    assert_eq!(FAST_SLOTS, 128);
    let mut distinct = std::collections::HashSet::new();
    for i in 0..64u64 {
        let slot = fast_slot(0x7f00_0000 + i * 0x40, 16);
        assert!(slot < FAST_SLOTS);
        distinct.insert(slot);
    }
    assert!(distinct.len() > 16, "128-slot hash spreads addresses well beyond old 16 slots");
}

/// 300 distinct argument slots, each noted 40 times: 12,000 calls.
fn sequence() -> impl Iterator<Item = (u64, u64, Option<u64>)> {
    (0..40u64).flat_map(|_| (0..300u64).map(|i| (0x7f00_0000 + i * 0x40, 16 + (i % 3) * 4, (i % 2 == 0).then_some(0x7f80_0000 + i * 4))))
}

#[test]
fn the_memo_notes_what_the_two_calls_note() {
    setup();
    for (a, b, c) in sequence() {
        note(a, b, c);
    }
    // 300 argument ranges + 150 counter words, each first seen once; repeats return before the notes counter in both modules.
    assert_eq!(counter("vram_tiles.args_host.notes"), 450);
    assert_eq!(counter("vram_tiles.args_host.pages"), 2, "one argument page, one counter page (64 KiB each)");
}

#[test]
fn the_two_calls_alone_note_the_same() {
    setup();
    for (a, b, c) in sequence() {
        both(a, b);
        if let Some(c) = c {
            both(c, 4);
        }
    }
    assert_eq!(counter("vram_tiles.args_host.notes"), 450);
    assert_eq!(counter("vram_tiles.args_host.pages"), 2);
}

/// What one indirect call's notes cost (argument range + count word) through the two calls and through the memo, 1 and 5 threads.
#[test]
#[ignore = "bench: cargo nextest run --release -p victory-gpu ei_notes_bench --run-ignored all --no-capture"]
fn ei_notes_bench() {
    setup();
    for threads in [1u64, 5] {
        for memo in [false, true] {
            let t0 = std::time::Instant::now();
            let hs: Vec<_> = (0..threads)
                .map(|_| {
                    std::thread::spawn(move || {
                        forget_here();
                        for (a, b, c) in (0..2_000_000 / 12_000 + 1).flat_map(|_| sequence()).take(2_000_000) {
                            if memo {
                                note(a, b, c);
                            } else {
                                both(a, b);
                                if let Some(c) = c {
                                    both(c, 4);
                                }
                            }
                        }
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
            println!("ei_notes bench: {threads} thread(s), memo {memo}: {:.1} ns per call per thread", t0.elapsed().as_nanos() as f64 / 2_000_000.0);
        }
    }
}
