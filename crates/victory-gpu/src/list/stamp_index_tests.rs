use super::*;

/// Fake title addresses far from anything a test maps (`note` never reads them).
const T: u64 = 0x7e00_0000_0000;
const S: u64 = 0x7f00_0000_0000;

#[test]
fn unlink_preserves_every_other_slot_and_removes_the_empty_bucket() {
    let mut shard = Shard::default();
    shard.by_target.insert(T, (0..256).collect());
    for slot in [0, 127, 255, 0] {
        shard.unlink(slot, T);
    }
    let slots = shard.by_target.get_mut(&T).unwrap();
    slots.sort_unstable();
    assert!(slots.iter().copied().eq((1..255).filter(|&s| s != 127)));
    for slot in 1..255 {
        shard.unlink(slot, T);
    }
    assert!(!shard.by_target.contains_key(&T));
}

fn reopened() -> u64 {
    REOPENED.load(Ordering::Relaxed)
}

#[test]
fn a_retire_takes_only_the_slots_stamped_from_its_range() {
    let _serial = crate::test_serial::lock();
    // Import A covers T..T+64K, import B the next 64K; three slots from A
    // (two from the same address), two from B.
    let a = [(S, T + 0x100), (S + 0x20, T + 0x100), (S + 0x40, T + 0xff00)];
    let b = [(S + 0x60, T + 0x1_0000), (S + 0x80, T + 0x1_8000)];
    let since = epoch();
    for &(slot, target) in a.iter().chain(&b) {
        note(slot, target, since);
    }
    let visited_before = visited();
    assert_eq!(retired(T, T + 0x1_0000), 3, "A's three slots, not B's");
    // One entry per (shard, address): S and S+0x20 are in two shards.
    assert_eq!(visited() - visited_before, 3, "the entries in range, nothing else");
    for &(slot, _) in &a {
        assert_eq!(target_of(slot), None, "taken out: a new stamp notes it again");
    }
    for &(slot, target) in &b {
        assert_eq!(target_of(slot), Some(target), "B's slots are untouched");
    }
    assert_eq!(retired(T, T + 0x1_0000), 0, "taken once");
    assert_eq!(retired(T + 0x1_0000, T + 0x2_0000), 2);
}

#[test]
fn a_restamp_moves_the_slot_and_a_slot_without_an_address_is_forgotten() {
    let _serial = crate::test_serial::lock();
    let since = epoch();
    let slot = S + 0x1000;
    note(slot, T + 0x10_0000, since);
    note(slot, T + 0x20_0000, since);
    assert_eq!(retired(T + 0x10_0000, T + 0x10_1000), 0, "the old address no longer names it");
    assert_eq!(target_of(slot), Some(T + 0x20_0000));
    note(slot, 0, since);
    assert_eq!(target_of(slot), None);
    assert_eq!(retired(T + 0x20_0000, T + 0x20_1000), 0);
}

#[test]
fn a_stamp_racing_a_retire_reopens_its_slot_and_its_table() {
    let _serial = crate::test_serial::lock();
    let table = S + 0x2000;
    let mut cache = crate::list::table_cache::TableStampCache::default();
    // The stamp read its epoch, then resolved the old import's address...
    let since = epoch();
    // ...the import is retired before the stamp notes the slot...
    assert_eq!(retired(T + 0x30_0000, T + 0x31_0000), 0, "nothing indexed yet");
    let g = crate::list::table_cache::generation();
    cache.insert(table, g);
    let raced = RACED.load(Ordering::Relaxed);
    // ...so the note itself reopens it.
    note(table + 0x40, T + 0x30_0040, since);
    assert_eq!(RACED.load(Ordering::Relaxed), raced + 1);
    assert!(!cache.contains(table, crate::list::table_cache::generation()), "the table is stamped again");
    // A note whose epoch is after the retire is not a race.
    note(table + 0x60, T + 0x30_0060, epoch());
    assert_eq!(RACED.load(Ordering::Relaxed), raced + 1);
    // And a retire of another range is not one either.
    let since = epoch();
    retired(T + 0x40_0000, T + 0x41_0000);
    note(table + 0x80, T + 0x30_0080, since);
    assert_eq!(RACED.load(Ordering::Relaxed), raced + 1);
    retired(T + 0x30_0000, T + 0x31_0000);
}

#[test]
fn a_retired_slot_makes_the_tables_over_it_stale_and_no_others() {
    let _serial = crate::test_serial::lock();
    let (near, far) = (S + 0x10_0000, S + 0x20_0000);
    note(near + 0x20, T + 0x50_0000, epoch());
    let mut cache = crate::list::table_cache::TableStampCache::default();
    let g = crate::list::table_cache::generation();
    cache.insert(near, g);
    cache.insert(far, g);
    assert_eq!(retired(T + 0x50_0000, T + 0x50_1000), 1);
    let g = crate::list::table_cache::generation();
    assert!(!cache.contains(near, g), "the table holding the slot");
    assert!(cache.contains(far, g), "a table elsewhere stays cached");
}

/// The cost bound: a retire looks at the index entries in its range and a
/// tree descent per shard, whatever the index holds (a full heap scan cost
/// 5-7 ms per publish and starved the title).
#[test]
fn a_retire_costs_its_own_slots_not_the_index() {
    let _serial = crate::test_serial::lock();
    let base = T + 0x100_0000_0000 / 0x100; // a region of its own
    let since = epoch();
    let many = 200_000u64;
    for i in 0..many {
        note(S + 0x100_0000 + i * 32, base + i * 0x100, since);
    }
    let visited_before = visited();
    let reopened_before = reopened();
    let began = std::time::Instant::now();
    // 16 addresses' worth in the middle.
    let lo = base + 100_000 * 0x100;
    assert_eq!(retired(lo, lo + 16 * 0x100), 16);
    let took = began.elapsed();
    assert_eq!(visited() - visited_before, 16, "only the entries in range");
    assert_eq!(reopened() - reopened_before, 16);
    eprintln!("retire of 16 slots among {many}: {took:?}");
    assert!(took < std::time::Duration::from_millis(50), "{took:?}");
    // Clean up for the other tests (one process shares the index).
    assert_eq!(retired(base, base + many * 0x100) as u64, many - 16);
}

#[test]
fn switched_off_it_indexes_and_reopens_nothing() {
    let _serial = crate::test_serial::lock();
    OFF_TEST.store(true, Ordering::Relaxed);
    note(S + 0x3000, T + 0x60_0000, epoch());
    assert_eq!(target_of(S + 0x3000), None);
    assert_eq!(retired(T + 0x60_0000, T + 0x61_0000), 0);
    OFF_TEST.store(false, Ordering::Relaxed);
}

#[test]
fn a_chunk_window_over_another_mapping_reopens_its_slots_and_an_identical_one_does_not() {
    let _serial = crate::test_serial::lock();
    use crate::resource::{hold_chunk, hold_import, retire_imports};
    const PAGE: u64 = 4096;
    let va = 0x7d00_4000_0000u64;
    hold_import(va, 8 * PAGE, 0xA0, 0x9000_0000);
    note(S + 0x4000, va + 2 * PAGE, epoch());
    note(S + 0x4020, va + 6 * PAGE, epoch());
    // The same device addresses again (a window re-entered unchanged): nothing moves.
    hold_chunk(&crate::phys::Place { va_lo: va, va_hi: va + 4 * PAGE, buffer: 0xA0, device: 0x9000_0000, into: 0 });
    assert_eq!(target_of(S + 0x4000), Some(va + 2 * PAGE));
    // A chunk window over the first four pages, at other device addresses.
    hold_chunk(&crate::phys::Place { va_lo: va, va_hi: va + 4 * PAGE, buffer: 0xB0, device: 0xC000_0000, into: 0 });
    assert_eq!(target_of(S + 0x4000), None, "its import's address changed");
    assert_eq!(target_of(S + 0x4020), Some(va + 6 * PAGE), "the rest of the import did not move");
    // Retiring the import takes the rest.
    retire_imports(va, va + 8 * PAGE);
    assert_eq!(target_of(S + 0x4020), None);
}

/// A stamp whose own `import_span` made the import that was then reported
/// (`register_import` reports a new import's range too) read the new address:
/// it is not reopened. One that read the old address is.
#[test]
fn a_racing_stamp_that_already_holds_the_live_address_is_not_reopened() {
    let _serial = crate::test_serial::lock();
    let target = T + 0x70_0040;
    let since = epoch();
    covered(T + 0x70_0000, T + 0x71_0000);
    let raced = RACED.load(Ordering::Relaxed);
    // No import covers `target` in this test: its live address is the pointer itself.
    note_dev(S + 0x5000, target, crate::resource::device_address_of(target), 0, since);
    assert_eq!(RACED.load(Ordering::Relaxed), raced, "the address it wrote is the live one");
    assert_eq!(target_of(S + 0x5000), Some(target), "still indexed for the next retire");
    note_dev(S + 0x5020, target, 0x1234_0000, 0, since);
    assert_eq!(RACED.load(Ordering::Relaxed), raced + 1, "an address the import no longer gives");
    retired(T + 0x70_0000, T + 0x71_0000);
}

#[test]
fn duplicate_notes_survive_cross_thread_reassignment_and_forget() {
    let _serial = crate::test_serial::lock();
    let slot = S + 0x8800;
    note(slot, T, epoch());
    note(slot, T, epoch());
    std::thread::spawn(move || note(slot, T + 32, epoch())).join().unwrap();
    note(slot, T, epoch());
    assert_eq!(target_of(slot), Some(T));
    forget_slots(slot, slot + 32);
    note(slot, T, epoch());
    assert_eq!(target_of(slot), Some(T));
    note(slot, 0, epoch());
    note(slot, T, epoch());
    assert_eq!(retired(T, T + 1), 1);
    note(slot, T, epoch());
    assert_eq!(target_of(slot), Some(T));
    forget_slots(slot, slot + 32);
}

#[test]
fn unindexed_root_table_race_invalidates_table_without_inserting_into_index() {
    let _serial = crate::test_serial::lock();
    let table = S + 0xa000;
    let slot = table + 0x40;
    let target = T + 0x90_0040;
    let mut cache = crate::list::table_cache::TableStampCache::default();
    let since = epoch();
    // A retire happens after `since`, before `note_unindexed_dev` runs.
    assert_eq!(retired(T + 0x90_0000, T + 0x91_0000), 0);
    let g = crate::list::table_cache::generation();
    let mg = crate::list::table_cache::meaning_generation();
    cache.insert(table, g);
    let raced = RACED.load(Ordering::Relaxed);

    // Same live address (no import covers `target`, so live == target) does not race.
    note_unindexed_dev(slot, target, crate::resource::device_address_of(target), 0, since);
    assert_eq!(RACED.load(Ordering::Relaxed), raced);
    assert_eq!(target_of(slot), None, "root-table slots never enter stamp_index");
    assert!(cache.contains(table, crate::list::table_cache::generation()));
    assert!(crate::list::table_cache::meaning_untouched(table, 256, mg));

    // Stale device address from before the retire triggers RACED and bumps table range.
    note_unindexed_dev(slot + 0x20, target, 0x1234_0000, 0, since);
    assert_eq!(RACED.load(Ordering::Relaxed), raced + 1);
    assert_eq!(target_of(slot + 0x20), None);
    assert!(!cache.contains(table, crate::list::table_cache::generation()));
    assert!(!crate::list::table_cache::meaning_untouched(table, 256, mg));

    // Clear UNINDEXED bit left by note_unindexed_dev.
    assert_eq!(retired(T + 0x90_0000, T + 0x91_0000), 0);
}
