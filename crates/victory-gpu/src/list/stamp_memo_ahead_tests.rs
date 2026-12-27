//! The batch scan's prefetch asks for the right records, never reads past the table, and changes no answer.

use super::super::bench::Slots;
use super::super::{TEST_KIND0, TEST_ON, TEST_SHARED, blood, clear, prefetch};
use super::*;
use crate::descriptor::View;
use crate::list::table_cache::stamp_table;
use crate::list::{heap_roots, heap_transient, stamp_witness};
use crate::resource::{hold_import, retire_imports};

const KIND0: u32 = 0;
const CONSTANT: u32 = 1 << 30;
const PLACED: u32 = 2 << 30;
const OTHER: u32 = 3 << 30;

fn write(slot: u64, words: [u32; 3]) {
    // SAFETY: a 32-byte slot the test owns.
    unsafe {
        (slot as *mut [u32; 8]).write_unaligned([words[0], words[1], words[2], 0, 0, 0, 0, 0])
    };
}

fn pulled(at: u64, n: usize, kind0: bool) -> Vec<u32> {
    let mut seen = Vec::new();
    // SAFETY: every test passes slots it owns.
    unsafe { walk(at, n, kind0, None, |w| seen.push(w[1])) };
    seen
}

#[test]
fn asks_for_table_entries_and_placed_views_only() {
    let s = Slots::new(5);
    for (i, kind) in [KIND0, CONSTANT, PLACED, OTHER, KIND0]
        .into_iter()
        .enumerate()
    {
        write(s.at(i), [VIEW_TAG, 10 + i as u32, kind | 7]);
    }
    assert_eq!(pulled(s.at(0), 5, true), [10, 12, 14]);
    assert_eq!(
        pulled(s.at(0), 5, false),
        [12],
        "table entries are not memoised"
    );
    assert_eq!(
        pulled(s.at(0), MIN_SLOTS - 1, true),
        [0u32; 0],
        "too short to overlap anything"
    );
}

#[test]
fn passes_empty_slots_and_ends_at_foreign_data_as_the_scan_does() {
    let s = Slots::new(6);
    write(s.at(1), [VIEW_TAG, 1, PLACED]);
    write(s.at(3), [VIEW_TAG, 3, PLACED]);
    write(s.at(5), [VIEW_TAG, 5, PLACED]);
    assert_eq!(pulled(s.at(0), 6, true), [1, 3, 5]);
    for foreign in [[0xdead_beef, 0, 0], [0, 1, 0], [0, 0, 1]] {
        write(s.at(4), foreign);
        assert_eq!(pulled(s.at(0), 6, true), [1, 3], "{foreign:x?}");
    }
}

#[test]
fn stays_inside_the_table_and_the_bound() {
    const PAGE_SLOTS: usize = 4096 / 32;
    let s = Slots::low(2 * PAGE_SLOTS, 0x7d_4000_0000);
    // SAFETY: the second page of the test's own mapping.
    let rc =
        unsafe { libc::mprotect(s.at(PAGE_SLOTS) as *mut libc::c_void, 4096, libc::PROT_NONE) };
    assert_eq!(rc, 0);
    for i in 0..PAGE_SLOTS {
        write(s.at(i), [VIEW_TAG, i as u32, PLACED]);
    }
    // The table ends where readable memory does: one slot further is a fault.
    let first = PAGE_SLOTS - 5;
    assert_eq!(pulled(s.at(first), 5, true).len(), 5);
    assert_eq!(pulled(s.at(0), PAGE_SLOTS, true).len(), SLOTS);
}

struct Reset(u64);
impl Drop for Reset {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        TEST_KIND0.with(|t| t.set(None));
        TEST_SHARED.with(|t| t.set(None));
        blood::TEST_ON.with(|t| t.set(None));
        blood::TEST_BATCH.with(|t| t.set(None));
        prefetch::TEST_ON.with(|t| t.set(None));
        heap_transient::TEST_ON.with(|t| t.set(None));
        heap_roots::test_range(0, 0);
        heap_transient::reset();
        stamp_witness::clear();
        clear();
        retire_imports(self.0, self.0 + (16 << 20));
    }
}

/// Memo hits, records the memo has never met, an empty slot and foreign data: the scan answers the same, and the
/// table holds the same bytes, with the prefetch and without.
#[test]
fn the_batch_scan_answers_the_same_with_and_without() {
    let _serial = crate::test_serial::lock();
    let cb = 0x6940_0000_0000u64;
    let _reset = Reset(cb);
    hold_import(cb, 16 << 20, 28, 0xe900_0000_0000);
    let s = Slots::low(128, 0x7e_4000_0000);
    heap_transient::reset();
    heap_roots::test_range(s.at(0), s.at(128));
    heap_transient::TEST_ON.with(|t| t.set(Some(true)));
    heap_transient::mark(s.at(0), 17);
    TEST_ON.with(|t| t.set(Some(true)));
    TEST_KIND0.with(|t| t.set(Some(true)));
    TEST_SHARED.with(|t| t.set(Some(false)));
    blood::TEST_ON.with(|t| t.set(Some(true)));
    blood::TEST_BATCH.with(|t| t.set(Some(true)));
    stamp_witness::clear();
    clear();

    // This thread has no memo yet: nothing to ask for, and no panic.
    prefetch::TEST_ON.with(|t| t.set(Some(true)));
    // SAFETY: 128 slots the test owns.
    unsafe { table(s.at(0), 128) };

    for k in 0..12usize {
        crate::descriptor::test_record(s.at(k), View::Constant(cb + k as u64 * 256, 256));
    }
    write(s.at(12), [0xdead_beef, 0, 0]);
    stamp_table(s.at(0), 128);
    // Records no memo holds, of the kinds the prefetch asks for, then the end of the table.
    write(s.at(12), [VIEW_TAG, 0x3_fff0, 9]);
    write(s.at(13), [VIEW_TAG, 0x1234, PLACED | 9]);
    write(s.at(14), [0; 3]);
    write(s.at(15), [VIEW_TAG, 0x5678, PLACED | 9]);
    write(s.at(16), [0xdead_beef, 0, 0]);

    let scan = |on: bool| {
        prefetch::TEST_ON.with(|t| t.set(Some(on)));
        let mut slow = [0u32; 256];
        // SAFETY: 128 slots the test owns.
        let st = unsafe { blood::scan_table(s.at(0), 128, &mut slow) }.expect("a memo exists");
        // SAFETY: as above.
        let bytes: Vec<[u32; 8]> = (0..17)
            .map(|k| unsafe { (s.at(k) as *const [u32; 8]).read() })
            .collect();
        (
            (
                st.scanned_len,
                st.hits,
                st.kind0_hits,
                st.zeros,
                st.stopped_foreign,
            ),
            slow[..st.slow_count].to_vec(),
            bytes,
        )
    };
    let off = scan(false);
    let on = scan(true);
    assert_eq!(off.0, (17, 12, 0, 1, true));
    assert_eq!(off.1, [12, 13, 15]);
    assert_eq!(on, off);
}
