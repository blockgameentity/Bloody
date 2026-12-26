use super::*;
#[cfg(target_os = "linux")]
use crate::descriptor::View;

/// A page of "title memory" below 2^40, where the title's tables live.
#[cfg(target_os = "linux")]
fn low_page(at: u64) -> u64 {
    // SAFETY: a fresh anonymous mapping at an address nothing else holds.
    let p = unsafe {
        libc::mmap(
            at as *mut libc::c_void,
            1 << 16,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    assert_eq!(p as u64, at, "a low test page");
    at
}

#[cfg(target_os = "linux")]
fn addr_of(slot: u64) -> u64 {
    // SAFETY: a 32-byte slot.
    unsafe { ((slot + 16) as *const u64).read() }
}

#[test]
#[cfg(target_os = "linux")]
fn a_noted_count_bounds_the_scan_until_it_goes_stale() {
    let _serial = crate::test_serial::lock();
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
    clear();
    let table = low_page(0x7c_0000_0000) + 0x1000;
    let filled = |n: u64| {
        for i in 0..8 {
            let slot = table + i * 32;
            crate::descriptor::test_record(slot, View::Constant(0x7c_0000_8000 + i * 0x100 + n, 0x40));
        }
    };
    let stamped = || (0..8).filter(|&i| addr_of(table + i * 32) != 0).count();
    // The title filled a table of 3: the 5 records after it are another table's.
    filled(0);
    note_count(table, 3);
    let max = super::super::table_cache::max_slots_at(table).unwrap();
    let scanned = super::super::table_cache::stamp_table(table, max);
    assert_eq!((scanned.len, stamped()), (3, 3), "only the table's own slots");
    assert_eq!(addr_of(table + 2 * 32), 0x7c_0000_8200, "the title's pointer (no import)");
    // A count from more than FRESH frames ago is not trusted: the whole scan again.
    for _ in 0..=FRESH {
        crate::frame::test_advance();
    }
    filled(4);
    let scanned = super::super::table_cache::stamp_table(table, max);
    assert!(scanned.len >= 8, "scanned {}", scanned.len);
    assert_eq!(stamped(), 8);
    // A fresh fill of the same address with another layout: its count, not the old one.
    note_count(table, 5);
    assert_eq!(count_at(table), Some(5));
    assert_eq!(count_at(table + 32), None, "another address");
    assert!(frame_at(table).is_some_and(|f| f + FRESH >= crate::frame::current() && f <= crate::frame::current()));
    assert_eq!(frame_at(table + 32), None);
}

#[test]
fn only_title_tables_are_noted() {
    let _serial = crate::test_serial::lock();
    clear();
    assert_eq!(pack(1 << 40, 3, 0), None, "above the title's 40 bits");
    assert_eq!(pack(0x1000 + 8, 3, 0), None, "not a slot boundary");
    assert_eq!(pack(0x1000, 1 << 11, 0), None, "more slots than a layout holds");
    note_count(1 << 40, 3);
    assert_eq!(count_at(1 << 40), None);
    let w = pack(0xff_ffff_ffe0, 0x7ff, 0x3_ffff).unwrap();
    assert_eq!((w & ((1 << 35) - 1), w >> 35 & 0x7ff, w >> 46), (0xff_ffff_ffe0 >> 5, 0x7ff, 0x3_ffff));
}

#[test]
fn adjacent_tiny_and_strided_tables_preserve_counts_and_reject_unaligned() {
    let _serial = crate::test_serial::lock();
    clear();

    // Adjacent 1..=4-slot tables packed contiguously across 4 distinct 2 MiB rings.
    let mut expected = Vec::new();
    for ring in 0..4u64 {
        let mut cursor = 0u64;
        for i in 0..256u64 {
            let count = (i % 4) + 1;
            let table = 0x7a_0000_0000 + ring * (2 << 20) + cursor * 32;
            note_count(table, count);
            expected.push((table, count));
            cursor += count;
        }
    }
    // Stride-256 tables (which previously clustered heavily under raw Fibonacci hashing).
    for i in 0..512u64 {
        let table = 0x7c_0000_0000 + i * 256;
        let count = (i % 8) + 1;
        note_count(table, count);
        expected.push((table, count));
    }

    for &(table, count) in &expected {
        assert_eq!(count_at(table), Some(count), "missing count for {table:#x}");
        let fg = fill_gen_at(table).expect("missing fill_gen");
        assert!(fg != 0 && fg <= GEN_MASK, "invalid fill_gen {fg:#x}");
        for off in [8u64, 16, 24] {
            assert_eq!(
                count_at(table + off),
                None,
                "unaligned count_at {:#x}",
                table + off
            );
            assert_eq!(
                fill_gen_at(table + off),
                None,
                "unaligned fill_gen_at {:#x}",
                table + off
            );
        }
    }
}

#[test]
fn republish_advances_fill_gen_and_preserves_full_packed_bounds() {
    let _serial = crate::test_serial::lock();
    clear();

    let table = 0x7a_0000_1000u64;
    note_count(table, 3);
    let fg1 = fill_gen_at(table).expect("initial fill_gen");
    assert_eq!(count_at(table), Some(3));

    // Same address, same count, same frame must still advance fill_gen to invalidate caches.
    note_count(table, 3);
    let fg2 = fill_gen_at(table).expect("republished fill_gen");
    assert_ne!(fg2, fg1);
    assert_eq!(count_at(table), Some(3));

    // Full 40-bit aligned address and full 11-bit slot length.
    let max_table = 0xff_ffff_ffe0u64;
    note_count(max_table, 0x7ff);
    assert_eq!(count_at(max_table), Some(0x7ff));
    let fg_max = fill_gen_at(max_table).expect("max table fill_gen");
    assert!(fg_max != 0 && fg_max <= GEN_MASK);
}

#[test]
fn four_way_set_absorbs_collisions_and_evicts_expired_before_live() {
    let _serial = crate::test_serial::lock();
    clear();

    let target_set = set_index(0x7b_0000_0000);
    let colliding: Vec<u64> = (0u64..)
        .map(|k| 0x7b_0000_0000 + k * 32)
        .filter(|&t| set_index(t) == target_set)
        .take(5)
        .collect();

    for (i, &t) in colliding[..4].iter().enumerate() {
        note_count(t, 10 + i as u64);
    }
    for (i, &t) in colliding[..4].iter().enumerate() {
        assert_eq!(count_at(t), Some(10 + i as u64));
        assert!(fill_gen_at(t).is_some());
    }

    // Age colliding[0] past FRESH while keeping colliding[1..4] fresh.
    for _ in 0..FRESH {
        crate::frame::test_advance();
    }
    for (i, &t) in colliding[1..4].iter().enumerate() {
        note_count(t, 20 + i as u64);
    }
    crate::frame::test_advance();
    assert_eq!(count_at(colliding[0]), None, "expired entry");

    // Inserting 5th colliding key must reclaim the expired slot, keeping 1..4 live.
    note_count(colliding[4], 50);
    assert_eq!(count_at(colliding[4]), Some(50));
    for (i, &t) in colliding[1..4].iter().enumerate() {
        assert_eq!(count_at(t), Some(20 + i as u64), "live entry {i} kept");
    }

    // With all 4 live in the same frame, a 5th evicts the oldest-gen entry (colliding[1]).
    note_count(colliding[0], 60);
    assert_eq!(count_at(colliding[1]), None, "oldest live entry evicted");
    assert_eq!(count_at(colliding[0]), Some(60));
    assert_eq!(count_at(colliding[2]), Some(21));
    assert_eq!(count_at(colliding[3]), Some(22));
    assert_eq!(count_at(colliding[4]), Some(50));
}

#[test]
fn a_refill_in_a_different_way_cannot_match_an_evicted_generation() {
    let _serial = crate::test_serial::lock();
    clear();
    let a = 0x7b_1234_0000;
    let set = set_index(a);
    let others: Vec<_> = (1..)
        .map(|k| a + k * 32)
        .filter(|&t| set_index(t) == set)
        .take(4)
        .collect();
    note_count(a, 2);
    note_count(a, 2);
    let before = fill_gen_at(a).unwrap();
    crate::frame::test_advance();
    for &table in &others {
        note_count(table, 3);
    }
    assert_eq!(fill_gen_at(a), None);
    note_count(a, 7);
    assert_eq!(count_at(a), Some(7));
    assert_ne!(fill_gen_at(a).unwrap(), before);
}

#[test]
fn next_even_gen_skips_zero_and_clears_lock_bit() {
    let at_29bit_wrap = (GEN_MASK << 1) | SET_LOCK;
    let next = next_even_gen(at_29bit_wrap);
    assert_eq!(next & SET_LOCK, 0);
    assert_eq!(next & 1, 0);
    assert_eq!((next >> 1) & GEN_MASK, 1, "skipped zero 29-bit generation");

    let near_lock = SET_LOCK - 2;
    let wrapped = next_even_gen(near_lock);
    assert_eq!(wrapped & SET_LOCK, 0);
    assert_eq!(wrapped & 1, 0);
    assert_ne!((wrapped >> 1) & GEN_MASK, 0);
}

#[test]
fn concurrent_notes_and_reads_never_tear_or_duplicate() {
    let _serial = crate::test_serial::lock();
    clear();

    let target_set = set_index(0x7e_0000_0000);
    let colliding: Vec<u64> = (0u64..)
        .map(|k| 0x7e_0000_0000 + k * 32)
        .filter(|&t| set_index(t) == target_set)
        .take(8)
        .collect();

    std::thread::scope(|s| {
        for tid in 0..4 {
            let colliding = &colliding;
            s.spawn(move || {
                for iter in 0..25_000usize {
                    let idx = (iter + tid) & 7;
                    note_count(colliding[idx], 100 + idx as u64);
                }
            });
        }
        for _ in 0..4 {
            let colliding = &colliding;
            s.spawn(move || {
                for iter in 0..25_000usize {
                    let idx = iter & 7;
                    let t = colliding[idx];
                    if let Some(c) = count_at(t) {
                        assert_eq!(c, 100 + idx as u64);
                    }
                    if let Some(fg) = fill_gen_at(t) {
                        assert!(fg != 0 && fg <= GEN_MASK);
                    }
                }
            });
        }
    });

    let set = &SETS_ARR[target_set];
    let mut tags = Vec::new();
    for slot in &set.slots {
        let word = slot.note.load(Relaxed);
        if word != 0 {
            let tag = word & TAG_MASK;
            assert!(!tags.contains(&tag), "duplicate tag in set");
            tags.push(tag);
        }
    }
}

#[test]
#[cfg(target_os = "linux")]
fn a_filled_table_inside_the_heap_needs_no_question_where_its_memory_ends() {
    let _serial = crate::test_serial::lock();
    clear();
    TEST_READABLE.with(|t| t.set(Some(true)));
    let page = low_page(0x7c_1000_0000);
    let (lo, hi) = (page + 0x1000, page + 0x2000);
    let _heap = super::super::heap_roots::tests::TestRangeGuard::new(lo, hi);
    note_count(lo + 0x100, 7);
    assert_eq!(filled_slots(lo + 0x100), Some(7));
    // A fill that would run past the heap, one outside it, a table nobody filled, an empty one.
    note_count(hi - 64, 3);
    note_count(hi - 128, 4);
    note_count(hi + 0x100, 4);
    note_count(lo + 0x400, 0);
    assert_eq!((filled_slots(hi - 64), filled_slots(hi - 128)), (None, Some(4)));
    assert_eq!((filled_slots(hi + 0x100), filled_slots(lo + 0x800), filled_slots(lo + 0x400)), (None, None, None));
    // A fill of too many frames ago says nothing about the table that is there now.
    for _ in 0..=FRESH {
        crate::frame::test_advance();
    }
    assert_eq!(filled_slots(lo + 0x100), None);
    note_count(lo + 0x100, 7);
    TEST_READABLE.with(|t| t.set(Some(false)));
    assert_eq!(filled_slots(lo + 0x100), None, "switched off");
    TEST_READABLE.with(|t| t.set(None));
}

#[test]
fn record_at_matches_fill_gen_and_count_and_rejects_stale_or_unaligned() {
    let _serial = crate::test_serial::lock();
    clear();
    let table = 0x7d_0000_2000u64;
    assert_eq!(record_at(table), None);
    assert_eq!(record_at(table + 8), None);
    assert_eq!(record_at(1u64 << 40), None);

    note_count(table, 17);
    let rec = record_at(table).expect("fresh record_at");
    assert_eq!(Some(rec.0), fill_gen_at(table));
    assert_eq!(Some(rec.1), count_at(table));
    assert_eq!(record_at(table + 8), None);
    assert_eq!(record_at(1u64 << 40), None);

    // Republishing advances fill_gen and updates count atomically.
    note_count(table, 9);
    let rec2 = record_at(table).expect("updated record_at");
    assert_ne!(rec2.0, rec.0);
    assert_eq!(rec2.1, 9);
    assert_eq!(Some(rec2.0), fill_gen_at(table));
    assert_eq!(Some(rec2.1), count_at(table));

    // Expire past FRESH.
    for _ in 0..=FRESH {
        crate::frame::test_advance();
    }
    assert_eq!(record_at(table), None);
    assert_eq!(fill_gen_at(table), None);
    assert_eq!(count_at(table), None);
}
