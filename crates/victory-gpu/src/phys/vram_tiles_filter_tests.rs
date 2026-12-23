use std::sync::atomic::Ordering::Release;

use super::super::{Books, Inflight, REG_SEQ, RemapIndex, begin_lock, reset_for_tests, try_skip_with};
use super::*;
use crate::phys::PhysRun;
use victory_devmem::vram_tiles::TileRegistry;

const G: u64 = GRANULE;

fn run(va: u64, backing: u64, page: u64) -> PhysRun {
    PhysRun { va, offset: page * G, len: G, backing, fd: -1, size: (page + 1) * G, keep: std::sync::Arc::new(()) }
}

fn with_empty_map(f: impl FnOnce()) {
    let _serial = crate::test_serial::lock();
    reset_for_tests();
    let saved = crate::phys::vram_tiles::PUBLISHED.load_full();
    crate::phys::vram_tiles::PUBLISHED.store(std::sync::Arc::default());
    f();
    crate::phys::vram_tiles::PUBLISHED.store(saved);
    reset_for_tests();
}

#[test]
fn a_backing_write_skips_only_when_no_page_it_touches_is_a_tile() {
    static F: LiveFilters = LiveFilters::new();
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    reg.attach_filters(&F);
    assert!(writes_no_tile(&F, 4, 0, 1 << 20));
    reg.insert_tile((4, 8), 0, &[0x73_0000_0000], false);
    // One byte before the tile, its first byte, its last byte, one byte after; a write across it; an empty one inside it.
    assert!(writes_no_tile(&F, 4, 8 * G - 1, 1));
    assert!(!writes_no_tile(&F, 4, 8 * G - 1, 2));
    assert!(!writes_no_tile(&F, 4, 8 * G, 1) && !writes_no_tile(&F, 4, 9 * G - 1, 1));
    assert!(writes_no_tile(&F, 4, 9 * G, 4 * G));
    assert!(!writes_no_tile(&F, 4, 0, 1 << 20));
    assert!(writes_no_tile(&F, 4, 8 * G + 5, 0));
    // Whatever `overlapping` (the locked path) finds is never skipped.
    for (at, n) in [(0, 9 * G), (8 * G + 100, 7), (7 * G, 3 * G), (9 * G, G), (3 * G, 5 * G)] {
        assert_eq!(writes_no_tile(&F, 4, at, n), reg.overlapping(4, at, n).is_empty(), "{at:#x}+{n:#x}");
    }
    reg.demote_page((4, 8), false, false);
    assert!(writes_no_tile(&F, 4, 0, 1 << 20));
}

/// On random books the filters let a remap skip exactly where the rebuilt index does, or where only the index's merged gaps said no.
#[test]
fn the_filters_prove_a_remap_harmless_wherever_the_index_does() {
    static F: LiveFilters = LiveFilters::new();
    with_empty_map(|| {
        let base = 0x30_0000_0000u64;
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        reg.attach_filters(&F);
        let mut x = 0x1234_5678_9abc_def1u64;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let (mut skipped, mut kept) = (0, 0);
        for _ in 0..4000 {
            let page = rnd(400);
            match rnd(5) {
                0 => drop(reg.insert_tile((1 + rnd(2), page), 0, &[0x50_0000_0000 + page * G], false)),
                1 => drop(reg.demote_page((1 + rnd(2), page), false, false)),
                2 => drop(reg.exclude_va_range(base + page * G, (1 + rnd(3)) * G)),
                3 => drop(reg.drop_views_in(base + page * G, base + (page + 1 + rnd(3)) * G)),
                _ => {}
            }
            let index = std::sync::Arc::new(RemapIndex { excluded_spans: reg.excluded_spans().into(), backing_ranges: reg.backing_ranges().into() });
            let (at, backing, page) = (base + rnd(400) * G, 1 + rnd(3), rnd(400));
            let runs = |va: u64| Some(run(va, backing, page + (va - at) / G));
            let slow = try_skip_with(at, at + 2 * G, runs, || Books::Index(arc_swap::ArcSwap::new(index.clone()).load()));
            let fast = try_skip_with(at, at + 2 * G, runs, || Books::Filter(&F));
            let truth = !(0..2).any(|i| reg.is_va_excluded(at + i * G) || reg.get((backing, page + i)).is_some());
            assert!(!slow || fast, "the index proved it and the filters did not");
            assert_eq!(fast, truth, "exact while nothing shares a counter");
            if fast { skipped += 1 } else { kept += 1 }
        }
        assert!(skipped > 200 && kept > 200, "{skipped} {kept}");
    });
}

#[test]
fn a_holder_that_may_insert_is_respected_with_the_filters_too() {
    static F: LiveFilters = LiveFilters::new();
    with_empty_map(|| {
        let base = 0x31_0000_0000u64;
        let skip = |va: u64, backing: u64| try_skip_with(va, va + G, |at| Some(run(at, backing, 3)), || Books::Filter(&F));
        assert!(skip(base, 5));
        for (scope, same_backing, other_backing) in [
            (Inflight::All, false, false),
            (Inflight::None, true, true),
            (Inflight::Range { va_lo: base + 8 * G, va_hi: base + 9 * G, backing: 5 }, false, true),
        ] {
            begin_lock(scope);
            assert_eq!((skip(base, 5), skip(base, 6)), (same_backing, other_backing), "{scope:?}");
            REG_SEQ.fetch_add(1, Release);
        }
    });
}

/// `REG` itself: an exclusion made twice skips the second time, a remap makes it needed again.
#[test]
fn a_repeated_exclusion_skips_until_a_remap_lifts_it() {
    let _serial = crate::test_serial::lock();
    let (lo, hi) = (0x32_0000_0000u64, 0x32_0000_0000u64 + 3 * G);
    assert!(!skip_exclude(lo, hi));
    crate::phys::vram_tiles::REG.lock().exclude_va_range(lo, hi - lo);
    assert!(skip_exclude(lo, hi) && skip_exclude(lo + G, hi));
    assert!(!skip_exclude(lo, hi + G), "one page more");
    assert!(!skip_exclude(lo, lo), "nothing asked");
    crate::phys::vram_tiles::REG.lock().drop_views_in(lo + G, lo + 2 * G);
    assert!(!skip_exclude(lo, hi) && skip_exclude(lo, lo + G));
    crate::phys::vram_tiles::REG.lock().drop_views_in(lo, hi);
}
