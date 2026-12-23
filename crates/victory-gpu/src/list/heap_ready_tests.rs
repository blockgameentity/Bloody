//! `flush_urgent_ready` over real records: what the tables can answer is stamped while recording, the rest is left owed.

use super::*;
use crate::descriptor::View;
use crate::resource::{hold_import, retire_imports};

#[test]
fn recording_stamps_the_slots_the_tables_answer_and_leaves_the_others_to_the_submit() {
    let _serial = crate::test_serial::lock();
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
    let mut mem = vec![[0u32; 8]; 4];
    let start = mem.as_mut_ptr() as u64;
    let (buf_a, buf_b) = (vec![0u8; 8192], vec![0u8; 8192]);
    let page = |v: &Vec<u8>| (v.as_ptr() as u64 + 4095) & !4095;
    let (a, b) = (page(&buf_a), page(&buf_b));
    hold_import(a, 4096, 0xA1, 0x1000_0000);
    hold_import(b, 4096, 0xB1, 0x2000_0000);
    crate::descriptor::test_record(start, View::Constant(a + 0x40, 256));
    crate::descriptor::test_record(start + 32, View::Constant(b + 0x80, 256));
    RANGE.0.store(start, Ordering::Relaxed);
    RANGE.1.store(start + 4 * 32, Ordering::Relaxed);
    RETRY.lock().clear();
    // SAFETY: slot `i` of `mem`, alive for the test; the stamp writes `+16` through `start`.
    let addr_at = |i: u64| unsafe { ((start + i * 32 + 16) as *const u64).read_unaligned() };
    retry_retired(&[start, start + 32]);
    assert!(urgent_pending());
    flush_urgent_ready();
    assert!(!urgent_pending(), "both are in the tables");
    assert_eq!((addr_at(0), addr_at(1)), (0x1000_0040, 0x2000_0080));

    // `a` has no import now: its stamp would have to make one.
    retire_imports(a, a + 4096);
    clear_urgent();
    retry_retired(&[start]);
    assert!(!restamp_is_ready(start) && restamp_is_ready(start + 32));
    flush_urgent_ready();
    assert!(urgent_pending(), "left to the publish worker and the submit");
    assert_eq!(addr_at(0), 0x1000_0040, "not touched");

    // Imported again meanwhile: the next draw, or at the latest the submit, stamps the new address.
    hold_import(a, 4096, 0xA2, 0x3000_0000);
    flush_urgent();
    assert!(!urgent_pending());
    assert_eq!(addr_at(0), 0x3000_0040);

    // A slot with no record at all holds nothing up.
    assert!(restamp_is_ready(start + 64));

    retire_imports(a, a + 4096);
    retire_imports(b, b + 4096);
    clear_urgent();
    RANGE.0.store(0, Ordering::Relaxed);
    RANGE.1.store(0, Ordering::Relaxed);
    RETRY.lock().clear();
}
