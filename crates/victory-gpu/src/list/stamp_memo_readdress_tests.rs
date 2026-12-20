use super::*;
use crate::descriptor::View;
use crate::list::stamp::stamp_slot;
use crate::resource::{hold_import, retire_imports};

#[test]
fn unrelated_import_additions_do_not_cause_readdress_misses() {
    let _serial = crate::test_serial::lock();
    TEST_ON.with(|t| t.set(Some(true)));
    clear();
    let base = 0x6900_0000_0000u64;
    let other = 0x6a00_0000_0000u64;
    hold_import(base, 1 << 20, 3, 0xd900_0000_0000);
    let mut buf = [[0u64; 4]; 4];
    let sa = (buf.as_mut_ptr() as u64 + 31) & !31;
    let sb = sa + 32;
    crate::descriptor::test_record(sa, View::Constant(base + 0x100, 0x40));
    crate::descriptor::test_record(sb, View::Constant(base + 0x100, 0x40));
    assert_eq!(stamp_slot(sa), Stamp::Done);

    // Adding an unrelated import must NOT trigger a Readdress miss on subsequent memo hits.
    let before = totals();
    hold_import(other, 1 << 20, 4, 0xda00_0000_0000);
    assert_eq!(stamp_slot(sb), Stamp::Done);
    let after_add = totals();
    assert_eq!(after_add[C::Hit as usize] - before[C::Hit as usize], 1);
    assert_eq!(after_add[C::Readdress as usize] - before[C::Readdress as usize], 0);

    // Retiring base's import DOES trigger Readdress via note_import_retired().
    retire_imports(base, base + (1 << 20));
    hold_import(base, 1 << 20, 5, 0xdb00_0000_0000);
    assert_eq!(stamp_slot(sb), Stamp::Done);
    let after_retire = totals();
    assert_eq!(after_retire[C::Readdress as usize] - after_add[C::Readdress as usize], 1);
    let addr = unsafe { ((sb + 16) as *const u64).read() };
    assert_eq!(addr, 0xdb00_0000_0100);

    retire_imports(base, base + (1 << 20));
    retire_imports(other, other + (1 << 20));
    clear();
    TEST_ON.with(|t| t.set(None));
}

/// A fixed record whose import moved is resolved once for the move, not on every later hit
/// (w181: 4.38M readdresses on 7.83M hits), and a later move is followed again.
#[test]
fn a_moved_fixed_record_is_readdressed_once_and_kept() {
    let _serial = crate::test_serial::lock();
    TEST_ON.with(|t| t.set(Some(true)));
    clear();
    let base = 0x6b00_0000_0000u64;
    hold_import(base, 1 << 20, 3, 0xdc00_0000_0000);
    let mut buf = [[0u64; 4]; 5];
    let sa = (buf.as_mut_ptr() as u64 + 31) & !31;
    let (sb, sc, sd) = (sa + 32, sa + 64, sa + 96);
    for s in [sa, sb, sc, sd] {
        crate::descriptor::test_record(s, View::Constant(base + 0x100, 0x40));
    }
    assert_eq!(stamp_slot(sa), Stamp::Done);
    let word = |s: u64| unsafe { ((s + 16) as *const u64).read() };
    assert_eq!(word(sa), 0xdc00_0000_0100);

    // The import is replaced at another device address.
    retire_imports(base, base + (1 << 20));
    hold_import(base, 1 << 20, 4, 0xdd00_0000_0000);
    let t0 = totals();
    assert_eq!(stamp_slot(sb), Stamp::Done);
    let t1 = totals();
    assert_eq!(t1[C::Readdress as usize] - t0[C::Readdress as usize], 1);
    assert_eq!(word(sb), 0xdd00_0000_0100);

    // Every later hit reuses the moved address: no resolve, same words.
    assert_eq!(stamp_slot(sc), Stamp::Done);
    assert_eq!(stamp_slot(sd), Stamp::Done);
    assert_eq!(stamp_slot(sb), Stamp::Done);
    let t2 = totals();
    assert_eq!(t2[C::Readdress as usize] - t1[C::Readdress as usize], 0);
    assert_eq!(t2[C::Hit as usize] - t1[C::Hit as usize], 3);
    assert_eq!(word(sc), 0xdd00_0000_0100);
    assert_eq!(word(sd), 0xdd00_0000_0100);

    // A second move is followed (the generation is the one the new answer was made at), once.
    retire_imports(base, base + (1 << 20));
    hold_import(base, 1 << 20, 5, 0xde00_0000_0000);
    assert_eq!(stamp_slot(sc), Stamp::Done);
    assert_eq!(stamp_slot(sd), Stamp::Done);
    let t3 = totals();
    assert_eq!(t3[C::Readdress as usize] - t2[C::Readdress as usize], 1);
    assert_eq!(word(sd), 0xde00_0000_0100);

    retire_imports(base, base + (1 << 20));
    clear();
    TEST_ON.with(|t| t.set(None));
}

/// A record whose import is gone is not kept at an address no import covers: it is marked unfixed
/// and asked on every hit, as a record that was never fixed.
#[test]
fn a_record_that_lost_its_import_is_marked_unfixed() {
    let _serial = crate::test_serial::lock();
    TEST_ON.with(|t| t.set(Some(true)));
    clear();
    let base = 0x6c00_0000_0000u64;
    hold_import(base, 1 << 20, 3, 0xdf00_0000_0000);
    let mut buf = [[0u64; 4]; 4];
    let sa = (buf.as_mut_ptr() as u64 + 31) & !31;
    let (sb, sc) = (sa + 32, sa + 64);
    for s in [sa, sb, sc] {
        crate::descriptor::test_record(s, View::Constant(base + 0x100, 0x40));
    }
    assert_eq!(stamp_slot(sa), Stamp::Done);
    retire_imports(base, base + (1 << 20));
    let _ = stamp_slot(sb);
    let t0 = totals();
    let _ = stamp_slot(sc);
    let t1 = totals();
    assert_eq!(t1[C::Readdress as usize] - t0[C::Readdress as usize], 1);
    assert_eq!(t1[C::ReaddressUnfixed as usize] - t0[C::ReaddressUnfixed as usize], 1);
    clear();
    TEST_ON.with(|t| t.set(None));
}

#[test]
fn moving_through_a_short_import_keeps_the_requested_length() {
    let original = Memo { size: 1024, ..EMPTY };
    let short = moved(&original, 0x10000, 256, 1);
    assert_eq!((short.size, short.full), (256, 1024));
    let lost = moved(&short, 0, 0, u64::MAX);
    assert_eq!((lost.size, lost.full), (0, 1024));
}
