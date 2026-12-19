//! A table the title fills again (`table_shared::refill_same`).

use super::*;
use crate::descriptor::View;

/// A page of zeros at a fixed address below 2^40 (the fill hook only knows those).
fn page(at: usize) -> u64 {
    // SAFETY: a fresh anonymous mapping at an address nothing else holds.
    let p = unsafe {
        libc::mmap(at as *mut libc::c_void, 1 << 16, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE, -1, 0)
    };
    assert_eq!(p as usize, at);
    at as u64
}

fn stat(a: &AtomicU64) -> u64 {
    a.load(Ordering::Relaxed)
}

fn fill(table: u64, count: u64) {
    super::super::table_fill::note_count(table, count);
}

#[test]
fn a_refill_that_leaves_the_stamped_bytes_keeps_the_entry_and_any_other_is_a_restamp() {
    let _serial = crate::test_serial::lock();
    TEST_REFILL.with(|t| t.set(Some(true)));
    super::super::table_fill::clear();
    super::super::table_store::clear();
    let table = page(0x7d_0100_0000) + 0x1000;
    for i in 0..4u64 {
        crate::descriptor::test_record(table + i * 32, View::Constant(0x100 * (i + 1), 0x40));
    }
    fill(table, 4);
    ensure(table);
    let word = |i: u64| unsafe { ((table + i * 32 + 12) as *const u32).read_unaligned() };
    assert_eq!(word(2), 0x40, "stamped with its size");

    // The title fills the table again and leaves the same bytes: the stamp holds, no scan.
    let (hits, content, same) = (stat(&HITS), stat(&MISS_CONTENT), stat(&REFILL_SAME));
    fill(table, 4);
    ensure(table);
    assert_eq!((stat(&HITS), stat(&MISS_CONTENT), stat(&REFILL_SAME)), (hits + 1, content, same + 1));
    // The new fill generation is the entry's now: the next ask is the O(1) hit again.
    let (fast, same) = (stat(&FILL_HITS), stat(&REFILL_SAME));
    ensure(table);
    assert_eq!((stat(&FILL_HITS), stat(&REFILL_SAME)), (fast + 1, same));

    // A record of it differs: stamped again.
    crate::descriptor::test_record(table + 64, View::Constant(0x900, 0x77));
    fill(table, 4);
    let (content, diff) = (stat(&MISS_CONTENT), stat(&REFILL_DIFF));
    ensure(table);
    assert_eq!((stat(&MISS_CONTENT), stat(&REFILL_DIFF)), (content + 1, diff + 1));
    assert_eq!(word(2), 0x77, "stamped again");

    // The same bytes with another count: the scan would end elsewhere.
    fill(table, 3);
    let content = stat(&MISS_CONTENT);
    ensure(table);
    assert_eq!(stat(&MISS_CONTENT), content + 1);

    // The same bytes and count, but an import under a slot retired since: what the stamp wrote is stale.
    fill(table, 3);
    let (hits, meaning) = (stat(&HITS), stat(&MISS_MEANING));
    ensure(table);
    assert_eq!(stat(&HITS), hits + 1, "the count 3 entry holds under a refill");
    super::super::table_cache::bump_meaning_range(table + 32, table + 64);
    fill(table, 3);
    let content = stat(&MISS_CONTENT);
    ensure(table);
    assert_eq!(stat(&MISS_CONTENT), content + 1, "a refill never outlives a meaning event");
    let _ = meaning;
}

#[test]
fn a_refill_is_a_restamp_when_the_switch_is_off() {
    let _serial = crate::test_serial::lock();
    super::super::table_fill::clear();
    super::super::table_store::clear();
    TEST_REFILL.with(|t| t.set(Some(false)));
    let table = page(0x7d_0200_0000) + 0x1000;
    for i in 0..4u64 {
        crate::descriptor::test_record(table + i * 32, View::Constant(0x100 * (i + 1), 0x40));
    }
    fill(table, 4);
    ensure(table);
    fill(table, 4);
    let (content, same) = (stat(&MISS_CONTENT), stat(&REFILL_SAME));
    ensure(table);
    assert_eq!((stat(&MISS_CONTENT), stat(&REFILL_SAME)), (content + 1, same));
}

#[test]
fn a_scan_that_stopped_at_foreign_data_is_kept_when_the_count_reaches_it_and_not_when_it_does_not() {
    let _serial = crate::test_serial::lock();
    TEST_REFILL.with(|t| t.set(Some(true)));
    super::super::table_fill::clear();
    super::super::table_store::clear();
    let table = page(0x7d_0300_0000) + 0x1000;
    for i in 0..3u64 {
        crate::descriptor::test_record(table + i * 32, View::Constant(0x100 * (i + 1), 0x40));
    }
    // Slot 3 holds the title's own data (a float), which ends the scan there.
    unsafe { (table as *mut u8).add(3 * 32).cast::<u32>().write_unaligned(0x3f80_0000) };
    fill(table, 8);
    ensure(table);
    let (same, content) = (stat(&REFILL_SAME), stat(&MISS_CONTENT));
    // A bigger count still ends at the same slot: kept.
    fill(table, 10);
    ensure(table);
    assert_eq!((stat(&REFILL_SAME), stat(&MISS_CONTENT)), (same + 1, content));
    // A count that stops short of the data: the scan would end elsewhere.
    fill(table, 2);
    ensure(table);
    assert_eq!((stat(&REFILL_SAME), stat(&MISS_CONTENT)), (same + 1, content + 1));
}
