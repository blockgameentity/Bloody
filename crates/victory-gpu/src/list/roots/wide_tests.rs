//! `VICTORY_ROOT_RANGES_WIDE`: the words of a slice are those of the uncached lookups and those without the switch.

use super::tests::{RECORDING, WRITTEN};
use super::*;
use crate::resource::{hold_import, retire_imports, root_ranges::TEST_HITS};
use victory_core::ab::live::{Live, set};

/// 1,500 draws over 40 imports in turn, while imports move, go and come back smaller. The words of every slice.
fn draws(base: u64, wide: u8) -> (Vec<Vec<(u32, u64)>>, u64) {
    const N: u64 = 40;
    let list = 0x9101 as super::super::This;
    set(Live::RootRangesWide, Some(wide));
    let lo = |r: u64| base + (r << 17);
    for r in 0..N {
        hold_import(lo(r), 1 << 17, 40 + r, 0xd700_0000_0000 + (r << 32));
    }
    clear_list(list);
    TEST_HITS.with(|t| t.set(0));
    WRITTEN.with(|w| w.borrow_mut().clear());
    RECORDING.with(|r| r.set(true));
    let mut x = 7u64;
    for d in 0..1_500u64 {
        for slot in 0..8u32 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            // One in 64 lies past every import: its word is the address itself.
            let r = if x >> 58 == 0 { N } else { (x >> 33) % N };
            set_for(list, true, slot, lo(r) + ((x >> 20) & 0x1_ff00), false);
        }
        let _ = flush_if_dirty(list, true);
        let r = (x >> 40) % N;
        match d % 50 {
            10 => {
                // Moves: the same addresses, another device address.
                retire_imports(lo(r), lo(r + 1));
                hold_import(lo(r), 1 << 17, 100 + d, 0xe100_0000_0000 + (d << 32));
            }
            // Only the first half of the range is left.
            30 => {
                retire_imports(lo(r), lo(r + 1));
                hold_import(lo(r), 1 << 16, 100 + d, 0xe100_0000_0000 + (d << 32));
            }
            _ => {}
        }
    }
    RECORDING.with(|r| r.set(false));
    set(Live::RootRangesWide, None);
    let written = WRITTEN.with(|w| std::mem::take(&mut *w.borrow_mut()));
    assert_eq!(written.len(), 1_500);
    clear_list(list);
    retire_imports(base, lo(N));
    let words = written.into_iter().enumerate().map(|(i, (_, words, uncached))| {
        assert_eq!(words, uncached, "slice {i}, switch {wide}");
        words.to_vec()
    });
    (words.collect(), TEST_HITS.with(std::cell::Cell::get))
}

#[test]
fn wide_ranges_write_the_same_words() {
    let _serial = crate::test_serial::lock();
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
    let mem = vec![0u64; (6 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0x1_ffff) & !0x1_ffff;
    let (plain, none) = draws(base, 0);
    let (wide, hits) = draws(base, 1);
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(false));
    assert_eq!(none, 0, "off: never asked");
    assert!(hits > 6_000, "of 12,000 addresses {hits} came from the wide ranges");
    assert_eq!(plain, wide);
}
