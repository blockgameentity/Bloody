//! The fill-generation fast path of the shared table cache (`table_shared`): hits without hashing, and what invalidates it.

use super::*;
use crate::descriptor::View;

#[test]
fn fill_gen_fast_path_hits_without_wc_hash_and_invalidates_on_note_or_page_write() {
    let _serial = crate::test_serial::lock();
    // This test is about the fill generation alone; `refill_same_*` is about what a refill may keep.
    TEST_REFILL.with(|t| t.set(Some(false)));
    super::super::table_fill::clear();
    super::super::table_store::clear();
    // Low 40-bit aligned address matching table_fill::pack constraints.
    let p = unsafe {
        libc::mmap(
            0x7d_0000_0000usize as *mut libc::c_void,
            1 << 16,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    assert_eq!(p as u64, 0x7d_0000_0000);
    let table = 0x7d_0000_1000u64;
    for i in 0..4u64 {
        crate::descriptor::test_record(table + i * 32, View::Constant(0x100 * (i + 1), 0x40));
    }
    super::super::table_fill::note_count(table, 4);
    ensure(table);
    let (e, fg, _) = super::super::table_store::get_with_fill(table).expect("stored");
    assert_ne!(fg, 0, "fill_gen recorded");
    assert_ne!(e.hash, 0, "the bytes are hashed too, for a refill to compare with");

    let hits0 = FILL_HITS.load(Ordering::Relaxed);
    // Write on an unrelated page leaves the fast-path entry hitting.
    super::super::table_cache::bump_range(table + 0x8000, table + 0x8020);
    ensure(table);
    assert_eq!(FILL_HITS.load(Ordering::Relaxed), hits0 + 1);

    // A sibling table on the same page only invalidates coarse tracking.
    let hits = FILL_HITS.load(Ordering::Relaxed);
    let misses = MISS_CONTENT.load(Ordering::Relaxed);
    super::super::table_cache::bump_range(table + 0x200, table + 0x220);
    ensure(table);
    let fine = std::env::var_os("VICTORY_TABLE_WRITE_FINE").is_some_and(|v| v == "1");
    assert_eq!(FILL_HITS.load(Ordering::Relaxed), hits + u64::from(fine));
    assert_eq!(MISS_CONTENT.load(Ordering::Relaxed), misses + u64::from(!fine));

    // New fill_count note invalidates via fill_gen change.
    super::super::table_fill::note_count(table, 4);
    let miss0 = MISS_CONTENT.load(Ordering::Relaxed);
    ensure(table);
    assert_eq!(MISS_CONTENT.load(Ordering::Relaxed), miss0 + 1);

    // Descriptor write on table's page invalidates via write_gen_for change.
    super::super::table_cache::bump_range(table, table + 32);
    let miss1 = MISS_CONTENT.load(Ordering::Relaxed);
    ensure(table);
    assert_eq!(MISS_CONTENT.load(Ordering::Relaxed), miss1 + 1);
}
