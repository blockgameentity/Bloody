//! Slots a refill left alone (`table_slots`, `table_shared::partial`).

use super::*;
use crate::descriptor::View;
use crate::resource::{hold_import, retire_imports};

const CB: u64 = 0x6600_1000_0000;
const DEV: u64 = 0xd800_1000_0000;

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

fn dev_of(table: u64, i: u64) -> u64 {
    // SAFETY: a stamped 32-byte slot of the test's page.
    unsafe { ((table + i * 32 + 16) as *const u64).read_unaligned() }
}

fn setup(at: usize, n: u64) -> u64 {
    super::super::table_slots::TEST_ON.with(|t| t.set(Some(true)));
    let _ = TEST_REFILL.with(|t| t.set(Some(false)));
    super::super::table_fill::clear();
    super::super::table_store::clear();
    super::super::table_slots::clear();
    hold_import(CB, 1 << 20, 11, DEV);
    let table = page(at) + 0x1000;
    for i in 0..n {
        crate::descriptor::test_record(table + i * 32, View::Constant(CB + 0x100 * (i + 1), 0x100));
    }
    table
}

/// The 32 bytes of each of `n` slots.
fn bytes(table: u64, n: u64) -> Vec<u8> {
    // SAFETY: `n` slots of the test's page.
    unsafe { std::slice::from_raw_parts(table as *const u8, (n * 32) as usize) }.to_vec()
}

#[test]
fn a_refill_that_changes_one_slot_stamps_that_slot_and_leaves_the_others() {
    let _serial = crate::test_serial::lock();
    let table = setup(0x7d_0400_0000, 6);
    fill(table, 6);
    ensure(table);
    assert_eq!(dev_of(table, 3), DEV + 0x400, "stamped");
    let before = bytes(table, 6);

    // The per-draw constant buffer view of slot 2 is another one; the title fills the table again.
    crate::descriptor::test_record(table + 64, View::Constant(CB + 0x9000, 0x100));
    fill(table, 6);
    let (tables, skipped, stamped, content) = (stat(&super::super::table_slots::TABLES), stat(&super::super::table_slots::SKIPPED), stat(&super::super::table_slots::STAMPED), stat(&MISS_CONTENT));
    ensure(table);
    assert_eq!(stat(&MISS_CONTENT), content + 1, "still a content miss");
    assert_eq!(stat(&super::super::table_slots::TABLES), tables + 1);
    assert_eq!(stat(&super::super::table_slots::SKIPPED), skipped + 5, "five slots left alone");
    assert_eq!(stat(&super::super::table_slots::STAMPED), stamped + 1, "one stamped");
    assert_eq!(dev_of(table, 2), DEV + 0x9000, "the changed slot is stamped");
    let after = bytes(table, 6);
    assert_eq!(&after[..64], &before[..64]);
    assert_eq!(&after[96..], &before[96..], "the others are as the first stamp left them");

    // The new entry holds: the same bytes and the next fill generation is a hit, and a refill of one slot again
    // takes the new digests.
    let hits = stat(&HITS);
    ensure(table);
    assert_eq!(stat(&HITS), hits + 1);
    crate::descriptor::test_record(table + 160, View::Constant(CB + 0xa000, 0x100));
    fill(table, 6);
    let skipped = stat(&super::super::table_slots::SKIPPED);
    ensure(table);
    assert_eq!(stat(&super::super::table_slots::SKIPPED), skipped + 5);
    assert_eq!(dev_of(table, 5), DEV + 0xa000);
    retire_imports(CB, CB + (1 << 20));
}

#[test]
fn the_bytes_a_partial_stamp_leaves_are_those_of_a_whole_one() {
    let _serial = crate::test_serial::lock();
    let run = |at: usize, on: bool| {
        let table = setup(at, 8);
        super::super::table_slots::TEST_ON.with(|t| t.set(Some(on)));
        fill(table, 8);
        ensure(table);
        for (k, i) in [(1u64, 3u64), (2, 0), (3, 7), (4, 3)] {
            crate::descriptor::test_record(table + i * 32, View::Constant(CB + 0x100 * (20 + k + i), 0x100));
            fill(table, 8);
            ensure(table);
        }
        let out = bytes(table, 8);
        retire_imports(CB, CB + (1 << 20));
        out
    };
    let (skipped0, tables0) = (stat(&super::super::table_slots::SKIPPED), stat(&super::super::table_slots::TABLES));
    let on = run(0x7d_0500_0000, true);
    assert!(stat(&super::super::table_slots::SKIPPED) > skipped0 && stat(&super::super::table_slots::TABLES) > tables0, "slots were skipped");
    let (skipped1, tables1) = (stat(&super::super::table_slots::SKIPPED), stat(&super::super::table_slots::TABLES));
    let off = run(0x7d_0600_0000, false);
    assert_eq!((stat(&super::super::table_slots::SKIPPED), stat(&super::super::table_slots::TABLES)), (skipped1, tables1), "the switch off skips none");
    assert_eq!(on, off, "the same bytes as stamping every slot");
}

#[test]
fn a_meaning_event_under_the_table_stamps_every_slot_again() {
    let _serial = crate::test_serial::lock();
    let table = setup(0x7d_0700_0000, 6);
    fill(table, 6);
    ensure(table);
    // An import under slot 4 was retired since the stamp: what it wrote there is stale, and the others ride with it.
    super::super::table_cache::bump_meaning_range(table + 4 * 32, table + 5 * 32);
    crate::descriptor::test_record(table, View::Constant(CB + 0x9000, 0x100));
    fill(table, 6);
    let (tables, skipped) = (stat(&super::super::table_slots::TABLES), stat(&super::super::table_slots::SKIPPED));
    ensure(table);
    assert_eq!((stat(&super::super::table_slots::TABLES), stat(&super::super::table_slots::SKIPPED)), (tables, skipped), "no slot is left alone");
    retire_imports(CB, CB + (1 << 20));
}

#[test]
fn a_table_the_fill_hook_does_not_tell_of_leaves_no_digests() {
    let _serial = crate::test_serial::lock();
    let table = setup(0x7d_0800_0000, 4);
    ensure(table);
    assert!(super::super::table_slots::take(table, super::super::table_store::get_with_fill(table).map_or(0, |(e, ..)| e.hash), 4).is_none());
    retire_imports(CB, CB + (1 << 20));
}

/// Puts a texture on the stored entry of `table`, as a slot with a placed texture would have left it.
fn give_texture(table: u64, key: usize) {
    let (mut e, fill_gen, _) = super::super::table_store::get_with_fill(table).expect("stored");
    e.tex.push(Tex { key, epoch: key_epoch(key), volatile: false });
    super::super::table_store::put_with_fill(table, e, fill_gen);
}

#[test]
fn the_textures_of_the_slots_left_alone_stay_with_the_entry_and_a_retire_of_one_stamps_the_table_again() {
    let _serial = crate::test_serial::lock();
    let table = setup(0x7d_0900_0000, 6);
    fill(table, 6);
    ensure(table);
    give_texture(table, 0xabc_0000);

    // A refill of one slot: the texture of the five others is still the entry's.
    crate::descriptor::test_record(table + 64, View::Constant(CB + 0x9000, 0x100));
    fill(table, 6);
    let skipped = stat(&super::super::table_slots::SKIPPED);
    ensure(table);
    assert_eq!(stat(&super::super::table_slots::SKIPPED), skipped + 5);
    let (e, ..) = super::super::table_store::get_with_fill(table).expect("stored again");
    assert!(e.tex.iter().any(|t| t.key == 0xabc_0000), "carried");

    // Its image is retired: no slot is left alone, whatever its bytes.
    bump_key(0xabc_0000);
    crate::descriptor::test_record(table + 96, View::Constant(CB + 0xa000, 0x100));
    fill(table, 6);
    let (tables, skipped, texture) = (stat(&super::super::table_slots::TABLES), stat(&super::super::table_slots::SKIPPED), stat(&MISS_TEXTURE));
    ensure(table);
    assert_eq!((stat(&super::super::table_slots::TABLES), stat(&super::super::table_slots::SKIPPED)), (tables, skipped));
    assert_eq!(stat(&MISS_TEXTURE), texture, "a content miss: the entry was not asked about its textures a second time");
    assert_eq!(dev_of(table, 3), DEV + 0xa000);
    retire_imports(CB, CB + (1 << 20));
}
