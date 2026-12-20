use super::*;

const MIB: u64 = 1 << 20;

/// An import of 185 MiB at `base`, its owner keyed at `base`.
fn import(base: u64, len: u64) -> (Map, overlay::Keyed<u32>) {
    let mut all = Map::new();
    all.insert(base..base + len, (7, 0x5_0000_0000, 0));
    let mut held = overlay::Keyed::new();
    held.insert(base, 70);
    (all, held)
}

/// What `devmem_publish` does: capture, then the window goes in.
fn publish(all: &mut Map, held: &mut overlay::Keyed<u32>, lo: u64, hi: u64) -> Cut {
    let cut = capture_from(all, lo, hi, 4 * MIB).expect("a window in a big import is recorded");
    overlay::insert(all, Some(held), lo, hi, (99, 0x9_0000_0000, 0));
    cut
}

fn dev(all: &Map, at: u64) -> Option<(u64, u64)> {
    all.get_key_value(&at).map(|(r, &(b, d, _))| (b, d + (at - r.start)))
}

#[test]
fn a_window_that_goes_home_is_put_back_with_the_mapping_it_replaced() {
    let base = 0xf470_0000;
    let (mut all, mut held) = import(base, 185 * MIB);
    let (lo, hi) = (base + 100 * MIB + 0x480, base + 100 * MIB + 0x480 + 512 * 1024);
    let (lo, hi) = (lo & !4095, (hi + 4095) & !4095);
    let cut = publish(&mut all, &mut held, lo, hi);
    assert_eq!(dev(&all, lo + 0x1000).unwrap().0, 99, "the window is the shadow's");
    // The shadow goes home: the window leaves, a hole is what the old code left.
    overlay::remove(&mut all, lo, hi);
    assert!(dev(&all, lo + 0x1000).is_none());
    let (bytes, moved) = apply(&mut all, &mut held, &cut);
    assert_eq!(bytes, hi - lo);
    assert_eq!(moved, vec![(lo, hi, true)]);
    // One device range again: every byte of the 185 MiB is at the device address it had, in the one buffer.
    for at in [base, lo - 1, lo, lo + 0x1000, hi - 1, hi, base + 185 * MIB - 1] {
        assert_eq!(dev(&all, at), Some((7, 0x5_0000_0000 + (at - base))), "at {at:#x}");
    }
    assert!(held.contains_key(&lo), "the restored range's memory is keyed at its start (a retire frees it with the last range)");
}

#[test]
fn a_window_at_the_head_or_the_tail_is_restored_too() {
    let base = 0x1000_0000;
    for (lo, hi) in [(base, base + MIB), (base + 184 * MIB, base + 185 * MIB)] {
        let (mut all, mut held) = import(base, 185 * MIB);
        let cut = publish(&mut all, &mut held, lo, hi);
        overlay::remove(&mut all, lo, hi);
        let (bytes, _) = apply(&mut all, &mut held, &cut);
        assert_eq!(bytes, MIB, "{lo:#x}");
        assert_eq!(dev(&all, lo + 4096), Some((7, 0x5_0000_0000 + (lo + 4096 - base))));
    }
}

#[test]
fn a_window_that_swallowed_the_whole_import_restores_nothing() {
    let base = 0x2000_0000;
    let mut all = Map::new();
    all.insert(base..base + 8 * MIB, (7, 0x5_0000_0000, 0));
    let mut held = overlay::Keyed::new();
    held.insert(base, 70u32);
    let cut = publish(&mut all, &mut held, base, base + 8 * MIB);
    overlay::remove(&mut all, base, base + 8 * MIB);
    let (bytes, _) = apply(&mut all, &mut held, &cut);
    assert_eq!(bytes, 0, "no neighbour names the memory: it may be freed");
    assert!(all.is_empty());
}

#[test]
fn a_view_that_imported_over_the_hole_first_keeps_its_import() {
    let base = 0x3000_0000;
    let (mut all, mut held) = import(base, 64 * MIB);
    let (lo, hi) = (base + 8 * MIB, base + 9 * MIB);
    let cut = publish(&mut all, &mut held, lo, hi);
    overlay::remove(&mut all, lo, hi);
    all.insert(lo..hi, (555, 0xa_0000_0000, 0));
    let (bytes, moved) = apply(&mut all, &mut held, &cut);
    assert_eq!((bytes, moved.len()), (0, 0));
    assert_eq!(dev(&all, lo + 4096).unwrap().0, 555);
}

#[test]
fn a_neighbour_with_another_device_address_is_not_a_proof() {
    let base = 0x4000_0000;
    let (mut all, mut held) = import(base, 64 * MIB);
    let (lo, hi) = (base + 8 * MIB, base + 9 * MIB);
    let cut = publish(&mut all, &mut held, lo, hi);
    overlay::remove(&mut all, lo, hi);
    // The tail was re-imported elsewhere meanwhile, and the head is gone: only the tail is left, at a different address.
    all.remove(base..lo);
    all.insert(hi..base + 64 * MIB, (7, 0x6_0000_0000, 0));
    let (bytes, _) = apply(&mut all, &mut held, &cut);
    assert_eq!(bytes, 0);
}

#[test]
fn a_small_import_is_not_recorded() {
    let base = 0x5000_0000;
    let (all, _) = import(base, 2 * MIB);
    assert!(capture_from(&all, base + 4096, base + 8192, 4 * MIB).is_none());
}

#[test]
fn a_remap_over_the_window_drops_its_record() {
    let base = 0x6000_0000;
    let (mut all, mut held) = import(base, 64 * MIB);
    let (lo, hi) = (base + 8 * MIB, base + 9 * MIB);
    let cut = publish(&mut all, &mut held, lo, hi);
    {
        let mut cuts = CUTS.lock();
        cuts.retain(|c| c.lo != lo);
        cuts.push(cut);
        LEN.store(cuts.len(), Relaxed);
    }
    invalidate(base + 100 * MIB, base + 101 * MIB);
    assert!(CUTS.lock().iter().any(|c| c.lo == lo), "a remap elsewhere leaves it");
    invalidate(hi - 4096, hi + 4096);
    assert!(take(lo, hi).is_none(), "a remap over the window's last page makes the old mapping stale");
}
