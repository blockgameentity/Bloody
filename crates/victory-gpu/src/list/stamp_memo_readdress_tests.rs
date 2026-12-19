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
    let mut buf = [[0u64; 4]; 3];
    let sa = ((buf.as_ptr() as u64 + 31) & !31);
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
