use super::*;
use crate::descriptor::View;

/// A page of "title memory" below 2^40, where the title's tables live.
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

fn addr_of(slot: u64) -> u64 {
    // SAFETY: a 32-byte slot.
    unsafe { ((slot + 16) as *const u64).read() }
}

#[test]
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
