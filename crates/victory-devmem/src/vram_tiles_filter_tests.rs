use super::*;
use crate::vram_tiles::TileRegistry;

const G: u64 = GRANULE;

#[test]
fn a_range_covers_exactly_its_pages_across_word_borders() {
    let pages = |lo: u64, hi: u64| -> Vec<u64> {
        words(lo, hi).flat_map(|(w, m)| (0..64).filter(move |b| m >> b & 1 == 1).map(move |b| w as u64 * 64 + b)).collect()
    };
    assert_eq!(pages(0, G), [0]);
    assert_eq!(pages(G, 1), Vec::<u64>::new());
    assert_eq!(pages(63 * G, 65 * G), [63, 64]);
    assert_eq!(pages(5 * G + 1, 6 * G + 1), [5, 6], "a byte in a page is the page");
    for (lo, hi) in [(0, 64), (1, 64), (60, 200), (64, 128), (127, 129), (130, 131)] {
        assert_eq!(pages(lo * G, hi * G), (lo..hi).collect::<Vec<_>>(), "{lo}..{hi}");
    }
}

/// The registry keeps the filters in step through every way a tile or an exclusion comes and goes.
#[test]
fn the_filters_follow_the_registry() {
    static F: LiveFilters = LiveFilters::new();
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    reg.attach_filters(&F);
    let va = 0x73_0000_0000u64;
    assert!(!F.may_hold_tiles(7, 0, 100));
    reg.insert_tile((7, 10), 1, &[va], false);
    reg.insert_tile((7, 11), 1, &[va + G], true);
    // The same key again replaces its entry and is still one tile.
    reg.insert_tile((7, 10), 2, &[va], false);
    assert_eq!(F.tiles(), 2);
    assert!(F.may_hold_tiles(7, 10, 11) && F.may_hold_tiles(7, 0, 11) && F.may_hold_tiles(7, 11, 40));
    assert!(!F.may_hold_tiles(7, 0, 10) && !F.may_hold_tiles(7, 12, 40) && !F.may_hold_tiles(7, 10, 10));
    // A dropped view leaves the tile; every demotion takes it out.
    reg.drop_views_in(va, va + G);
    assert!(F.may_hold_tiles(7, 10, 11));
    assert!(reg.demote_page((7, 10), false, false).is_some());
    assert!(reg.demote_page((7, 10), false, false).is_none());
    assert!(reg.demote_page_cooldown((7, 11), 0, 30, 3, false).is_some());
    assert_eq!(F.tiles(), 0);
    assert!(!F.may_hold_tiles(7, 0, 100));

    assert!(!F.may_exclude(va, va + 100 * G) && !F.all_excluded(va, va + G));
    reg.exclude_va_range(va + 100, 3 * G);
    reg.exclude_va_range(va, G);
    assert!(F.all_excluded(va, va + 4 * G) && !F.all_excluded(va, va + 5 * G));
    assert!(F.may_exclude(va + 3 * G, va + 9 * G) && !F.may_exclude(va + 4 * G, va + 9 * G));
    // A remap of one page lifts its exclusion only.
    reg.drop_views_in(va + G, va + 2 * G);
    assert!(!F.all_excluded(va, va + 2 * G) && F.all_excluded(va + 2 * G, va + 4 * G));
    assert!(!F.may_exclude(va + G, va + 2 * G));
    // A host-bound page is excluded for as long as it is bound.
    assert!(reg.bind_host_va(va + 8 * G, (9, 1)));
    assert!(F.all_excluded(va + 8 * G, va + 9 * G));
    reg.take_host_bound_in(va + 8 * G, va + 9 * G);
    assert!(!F.may_exclude(va + 8 * G, va + 9 * G));
}

#[test]
fn addresses_above_the_bits_are_never_certain() {
    static F: LiveFilters = LiveFilters::new();
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    reg.attach_filters(&F);
    let far = 0x7cc0_0000_0000u64;
    assert!(!F.may_exclude(far, far + G));
    reg.exclude_va_range(far, 2 * G);
    reg.exclude_va_range(far, 2 * G);
    assert!(F.may_exclude(far, far + G) && F.may_exclude(far + 9 * G, far + 10 * G));
    assert!(!F.all_excluded(far, far + G));
    assert!(!F.may_exclude(0x73_0000_0000, 0x73_0000_0000 + G), "a low range does not ask about the high ones");
    reg.drop_views_in(far, far + 2 * G);
    assert!(!F.may_exclude(far, far + G));
}

/// The order `may_hold_tiles` promises: a writer that finds no tile has its bytes in the one a promotion fills afterwards.
#[test]
fn a_writer_or_the_promotion_sees_the_other() {
    use std::sync::Barrier;
    static F: LiveFilters = LiveFilters::new();
    let memory = AtomicU64::new(0);
    for round in 1..=2_000u64 {
        let gate = Barrier::new(2);
        let (missed, filled) = std::thread::scope(|s| {
            let writer = s.spawn(|| {
                gate.wait();
                memory.store(round, Relaxed);
                !F.may_hold_tiles(3, 5, 6)
            });
            gate.wait();
            F.add_tile((3, 5));
            let filled = memory.load(Relaxed);
            (writer.join().unwrap(), filled)
        });
        assert!(!missed || filled == round, "round {round}: the writer saw no tile and the tile has old bytes");
        F.remove_tile((3, 5));
    }
}

/// What one change costs under the registry lock, on a book the size of w238's (33k tiles; 20k excluded pages in short runs):
/// the snapshots the remap index was rebuilt from, against the filters. A measurement for the log.
#[test]
#[ignore = "timing probe: cargo nextest run --release -p victory-devmem filter_probe --run-ignored all --no-capture"]
fn filter_probe() {
    static F: LiveFilters = LiveFilters::new();
    let va = 0x73_0000_0000u64;
    let book = |filters: bool| {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        if filters {
            reg.attach_filters(&F);
        }
        (0..33_000u64).for_each(|i| drop(reg.insert_tile((i % 7, i / 7 * 3), 0, &[va + i * G], false)));
        (0..20_000u64).for_each(|i| drop(reg.exclude_va_range(va + (40_000 + i + i / 5) * G, G)));
        reg
    };
    let time = |reg: &mut TileRegistry<u32>, rebuild: bool| {
        let began = std::time::Instant::now();
        for i in 0..500u64 {
            reg.exclude_va_range(va + (90_000 + i) * G, G);
            reg.insert_tile((9, i), 0, &[va + (100_000 + i) * G], false);
            if rebuild {
                std::hint::black_box((reg.excluded_spans(), reg.backing_ranges()));
            }
        }
        began.elapsed() / 500
    };
    let (old, new) = (time(&mut book(false), true), time(&mut book(true), false));
    eprintln!("one exclusion + one tile under the lock: index rebuilt {old:?}, filters {new:?}");
}
