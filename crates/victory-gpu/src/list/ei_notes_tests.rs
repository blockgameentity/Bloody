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
    assert_ne!(fast_get(slot), (0x40_0000, 32, 8));

    // start == 0 never uses the fast-cache sentinel.
    tile_gen.set(12);
    let before = owns_calls.get();
    go(0, 64, true);
    go(0, 64, true);
    assert!(owns_calls.get() > before);

    // Widened 1024-entry heap-boxed table stays in bounds and avoids thrashing across distinct slots.
    assert_eq!(FAST_SLOTS, 1024);
    let mut distinct = std::collections::HashSet::new();
    for i in 0..64u64 {
        let slot = fast_slot(0x7f00_0000 + i * 0x40, 16);
        assert!(slot < FAST_SLOTS);
        distinct.insert(slot);
    }
    assert!(distinct.len() > 32, "1024-slot hash spreads addresses across buckets");
}

/// 300 distinct argument slots, each noted 40 times: 12,000 calls.
fn sequence() -> impl Iterator<Item = (u64, u64, Option<u64>)> {
    (0..40u64).flat_map(|_| (0..300u64).map(|i| (0x7f00_0000 + i * 0x40, 16 + (i % 3) * 4, (i % 2 == 0).then_some(0x7f80_0000 + i * 4))))
}

#[test]
fn the_memo_notes_what_the_two_calls_note() {
    setup();
    let _serial = crate::test_serial::lock();
    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(2, std::sync::atomic::Ordering::Relaxed);
    forget_here();
    crate::phys::vram_tiles::written::args::clear_seen_here();
    for (a, b, c) in sequence() {
        note(a, b, c);
    }
    // 300 argument ranges + 150 counter words, each first seen once under byte-exact (=0) keys.
    assert_eq!(counter("vram_tiles.args_host.notes"), 450);
    assert_eq!(counter("vram_tiles.args_host.pages"), 2, "one argument page, one counter page (64 KiB each)");
    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn the_page_keyed_memo_collapses_same_page_offsets_and_keeps_same_pages() {
    setup();
    let _serial = crate::test_serial::lock();
    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(1, std::sync::atomic::Ordering::Relaxed);
    forget_here();
    crate::phys::vram_tiles::written::args::clear_seen_here();
    for (a, b, c) in sequence() {
        note(a, b, c);
    }
    assert_eq!(counter("vram_tiles.args_host.notes"), 2, "one note per 64 KiB page pair");
    assert_eq!(counter("vram_tiles.args_host.pages"), 2, "one argument page, one counter page (64 KiB each)");

    // Different offsets on the same page share a page key, yet a covering tile still triggers full().
    let full_calls = Cell::new(0u32);
    let covered = Cell::new(false);
    let k1 = memo_key(0x50_0000, 16);
    let k2 = memo_key(0x50_0040, 20);
    assert_eq!(k1, k2);
    assert_ne!(memo_key(0x50_fffc, 16), k1, "straddling a 64 KiB seam is a distinct page pair");
    forget_here();
    memoised_gen_key(0x50_0000, 16, k1, true, 2, |_, _| full_calls.set(full_calls.get() + 1), |_, _| covered.get(), || 2);
    memoised_gen_key(0x50_0040, 20, k2, true, 2, |_, _| full_calls.set(full_calls.get() + 1), |_, _| covered.get(), || 2);
    assert_eq!(full_calls.get(), 1);
    covered.set(true);
    memoised_gen_key(0x50_0040, 20, k2, true, 4, |_, _| full_calls.set(full_calls.get() + 1), |_, _| covered.get(), || 4);
    assert_eq!(full_calls.get(), 2, "covered page must still invoke full()");
    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn page_keyed_consumers_are_page_granular_including_cross_page_ranges() {
    use crate::phys::vram_tiles::written::{self, args};
    use victory_devmem::GRANULE;
    use victory_devmem::vram_tiles::HostViews;
    let _serial = crate::test_serial::lock();
    setup();

    let base = 0x60_0000u64;
    let cases = [
        (base, 16u64),                // page 0x60
        (base + 0x80, 20),            // same page 0x60
        (base, GRANULE),              // ends exactly on page 0x60 boundary
        (base, GRANULE + 1),          // crosses into page 0x61
        (base + GRANULE - 8, 16),     // straddles 0x60 -> 0x61 seam
        (base + 2 * GRANULE + 4, 8),  // page 0x62
    ];

    // Verify HostViews::any, host_viewed_in (used by hostview::written), and TileMap::owns_any
    // (used by vram_tiles::owns) are strictly 64 KiB page-granular for every case, including ranges
    // ending on another page than the first.
    static TEST_VIEWS: [HostViews; 4] = [const { HostViews::new() }; 4];
    for (idx, tile_page) in [base / GRANULE, base / GRANULE + 1, base / GRANULE + 2, base / GRANULE + 3].into_iter().enumerate() {
        let views: &'static HostViews = &TEST_VIEWS[idx];
        let mut reg = victory_devmem::vram_tiles::TileRegistry::<u32>::default();
        reg.attach_host_views(views);
        reg.insert_tile((1, tile_page), 0, &[tile_page * GRANULE], false);
        let key = std::collections::BTreeSet::from([(1, tile_page)]);
        assert_eq!(reg.grant_host_view(&key), Some(true));
        let map = reg.snapshot_map(0, 0, 1 << 40);
        for &(start, len) in &cases {
            let (lo, hi) = args::pages_of(start, len);
            let start_page = start / GRANULE;
            let end_page = start.saturating_add(len).div_ceil(GRANULE) - 1;
            assert_eq!((start_page, end_page), (lo, hi), "words() range must match pages_of for ({start:#x}, {len})");
            let expected = (lo..=hi).contains(&tile_page);
            assert_eq!(views.any(start, start.saturating_add(len)), expected, "HostViews::any tile={tile_page:#x} ({start:#x}, {len})");
            assert_eq!(!reg.host_viewed_in(start, start.saturating_add(len)).is_empty(), expected, "host_viewed_in tile={tile_page:#x} ({start:#x}, {len})");
            assert_eq!(map.owns_any(start, len), expected, "owns_any tile={tile_page:#x} ({start:#x}, {len})");
        }
        // Two different offsets sharing the same (lo, hi) page pair agree on every page-granular consumer.
        let end_page_a = base + GRANULE - 8;
        let end_page_b = base;
        assert_eq!(args::pages_of(end_page_a, 16), args::pages_of(end_page_b, GRANULE + 1));
        assert_eq!(views.any(end_page_a, end_page_a + 16), views.any(end_page_b, end_page_b + GRANULE + 1));
        assert_eq!(reg.host_viewed_in(end_page_a, end_page_a + 16), reg.host_viewed_in(end_page_b, end_page_b + GRANULE + 1));
        assert_eq!(map.owns_any(end_page_a, 16), map.owns_any(end_page_b, GRANULE + 1));
    }

    // Verify VICTORY_EI_NOTES_PAGE=0 (force=2) produces byte-exact memo keys and identical marked pages.
    args::PAGE_KEYED_FORCE.store(2, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(memo_key(base, 16), (base, 16));
    assert_eq!(memo_key(base + 0x80, 20), (base + 0x80, 20));
    forget_here();
    args::clear_seen_here();
    let _ = written::test_state(true);
    for &(s, l) in &cases {
        note(s, l, None);
    }
    let (pages_old, _) = written::test_state(false);
    // Repeat cross-page case to verify page-exact written::owns behavior.
    assert!(!crate::phys::vram_tiles::owns(base + GRANULE - 8, 16));

    // Now run the exact same relative sequence at a disjoint base under page-keyed mode (force=1)
    // so `written`'s per-thread `seen` cache starts cold for every range.
    let base_new = 0x70_0000u64;
    let cases_new = [
        (base_new, 16u64),                // page 0x70
        (base_new + 0x80, 20),            // same page 0x70
        (base_new, GRANULE),              // ends exactly on page 0x70 boundary
        (base_new, GRANULE + 1),          // crosses into page 0x71
        (base_new + GRANULE - 8, 16),     // straddles 0x70 -> 0x71 seam
        (base_new + 2 * GRANULE + 4, 8),  // page 0x72
    ];
    args::PAGE_KEYED_FORCE.store(1, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(memo_key(base_new, 16), memo_key(base_new + 0x80, 20));
    assert_eq!(memo_key(base_new, 16), memo_key(base_new, GRANULE));
    assert_ne!(memo_key(base_new, GRANULE), memo_key(base_new, GRANULE + 1));
    assert_eq!(memo_key(base_new, GRANULE + 1), memo_key(base_new + GRANULE - 8, 16));
    forget_here();
    args::clear_seen_here();
    let _ = written::test_state(true);
    for &(s, l) in &cases_new {
        note(s, l, None);
    }
    let (pages_new, _) = written::test_state(false);
    let norm = |ps: &[u64], b: u64| ps.iter().map(|&p| p - b / GRANULE).collect::<Vec<_>>();
    assert_eq!(norm(&pages_old, base), norm(&pages_new, base_new), "written::note must mark identical 64 KiB page offsets");
    assert_eq!(pages_old, vec![base / GRANULE, base / GRANULE + 1, base / GRANULE + 2]);
    assert_eq!(pages_new, vec![base_new / GRANULE, base_new / GRANULE + 1, base_new / GRANULE + 2]);
    // Both ranges sharing (0x70, 0x71) collapse in args::note, while (0x70, 0x70) and (0x72, 0x72) are distinct.
    assert!(args::contains(base_new) && args::contains(base_new + GRANULE) && args::contains(base_new + 2 * GRANULE));
    assert!(!args::contains(base_new + 3 * GRANULE));
    args::PAGE_KEYED_FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn the_two_calls_alone_note_the_same() {
    setup();
    let _serial = crate::test_serial::lock();
    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(2, std::sync::atomic::Ordering::Relaxed);
    crate::phys::vram_tiles::written::args::clear_seen_here();
    for (a, b, c) in sequence() {
        both(a, b);
        if let Some(c) = c {
            both(c, 4);
        }
    }
    assert_eq!(counter("vram_tiles.args_host.notes"), 450);
    assert_eq!(counter("vram_tiles.args_host.pages"), 2);
    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Alternating bench comparing old byte-exact (`PAGE_KEYED=0`) vs page-keyed (`PAGE_KEYED=1`) on rotating offsets within a page.
#[test]
#[ignore = "bench: cargo nextest run --release -p victory-gpu ei_notes_bench --run-ignored all --no-capture"]
fn ei_notes_bench() {
    setup();
    const CALLS: usize = 500_000;
    for round in 0..4u32 {
        let order: [u8; 2] = if round % 2 == 0 { [2, 1] } else { [1, 2] };
        for pk in order {
            crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(pk, std::sync::atomic::Ordering::Relaxed);
            forget_here();
            crate::phys::vram_tiles::written::args::clear_seen_here();
            let t0 = std::time::Instant::now();
            // Rotating 16-byte ring offsets across 4 pages (matches w252 arg ring behavior).
            for i in 0..CALLS as u64 {
                let page = i % 4;
                let off = ((i * 16) & 0xff00) as u64;
                let a = 0x7f00_0000 + page * 0x1_0000 + off;
                let c = (i % 2 == 0).then_some(0x7f80_0000 + ((i * 4) & 0xfffc));
                note(a, 16, c);
            }
            let ns = t0.elapsed().as_nanos() as f64 / CALLS as f64;
            println!("ei_notes round={round} page_keyed={}: {ns:.1} ns/call", pk == 1);
        }
    }
    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
}
