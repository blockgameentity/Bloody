use super::*;
use super::super::heap_roots;
use super::super::stamp_index;
use super::super::stamp_memo;
use super::super::stamp_witness;
use super::super::table_cache::{self, stamp_table};
use crate::descriptor::View;
use crate::resource::{hold_import, retire_imports};

/// 32-byte slots, 32-aligned, in one buffer.
struct Slots(Vec<[u64; 4]>);

impl Slots {
    fn new(n: usize) -> Self {
        Slots(vec![[0u64; 4]; n + 1])
    }
    fn at(&self, i: usize) -> u64 {
        ((self.0.as_ptr() as u64 + 31) & !31) + i as u64 * 32
    }
}

fn copy(from: u64, to: u64) {
    // SAFETY: two 32-byte slots.
    unsafe { std::ptr::copy(from as *const u8, to as *mut u8, 32) };
}

fn bytes(slot: u64) -> [u8; 32] {
    // SAFETY: a 32-byte slot.
    unsafe { (slot as *const [u8; 32]).read() }
}

/// The switch, the memo and the witnesses on for a test, the heap range and the marks cleared after it.
struct On;
impl On {
    fn new(transient: bool) -> Self {
        stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
        stamp_witness::TEST_ON.with(|t| t.set(Some(true)));
        TEST_ON.with(|t| t.set(Some(transient)));
        stamp_memo::clear();
        stamp_witness::clear();
        reset();
        On
    }
}
impl Drop for On {
    fn drop(&mut self) {
        stamp_memo::TEST_ON.with(|t| t.set(None));
        stamp_witness::TEST_ON.with(|t| t.set(None));
        TEST_ON.with(|t| t.set(None));
        stamp_memo::clear();
        stamp_witness::clear();
        reset();
        heap_roots::test_range(0, 0);
    }
}

const N: usize = 16;

/// A stamped heap of `N` constant views and a page of tables lying *inside* the heap range, as the title's do.
struct World {
    heap: Slots,
    page: Slots,
    base: u64,
}

impl World {
    fn new(base: u64) -> World {
        hold_import(base, 1 << 20, 3, 0xd300_0000_0000);
        let heap = Slots::new(N);
        for i in 0..N {
            crate::descriptor::test_record(heap.at(i), View::Constant(base + 0x100 * (i as u64 + 1), 0x40));
            super::super::stamp::stamp_slot(heap.at(i));
        }
        let page = Slots::new(N * 4);
        heap_roots::test_range(page.at(0), page.at(N * 4));
        World { heap, page, base }
    }

    /// The title fills table `t` (4 slots) with heap records `t..t + 4`; the hook tells the fill; the table is scanned.
    fn fill_and_scan(&self, t: usize) -> u64 {
        for k in 0..4 {
            copy(self.heap.at((t + k) % N), self.page.at(t * 4 + k));
        }
        let table = self.page.at(t * 4);
        mark(table, 4);
        assert!(stamp_table(table, 4).settled);
        table
    }
}

#[test]
fn a_fill_marks_exactly_its_slots_across_words() {
    let _serial = crate::test_serial::lock();
    let _on = On::new(true);
    let s = Slots::new(300);
    heap_roots::test_range(s.at(0), s.at(300));
    mark(s.at(60), 10);
    for i in 0..300 {
        assert_eq!(is(s.at(i)), (60..70).contains(&i), "slot {i}");
    }
    mark(s.at(60), 10);
    mark(s.at(128), 64);
    assert!(is(s.at(128)) && is(s.at(191)) && !is(s.at(192)) && !is(s.at(127)));
    assert!(indexed(s.at(5)) && !indexed(s.at(61)), "a heap slot is indexed unless a fill covered it");
    assert!(!indexed(s.at(300)) && !is(s.at(300)), "outside the heap range: neither");
    reset();
    assert!(!is(s.at(61)));
}

#[test]
fn the_switch_off_marks_nothing() {
    let _serial = crate::test_serial::lock();
    let _on = On::new(false);
    let s = Slots::new(16);
    heap_roots::test_range(s.at(0), s.at(16));
    mark(s.at(2), 4);
    assert!(!is(s.at(2)) && indexed(s.at(2)));
}

#[test]
fn transient_slots_are_not_entered_in_the_heap_indexes_and_the_others_are() {
    let _serial = crate::test_serial::lock();
    for transient in [false, true] {
        let _on = On::new(transient);
        let w = World::new(0x6500_0000_0000 + u64::from(transient) * 0x10_0000_0000);
        let table = w.fill_and_scan(1);
        for k in 0..4 {
            let held = stamp_index::target_of(table + k * 32).is_some();
            assert_eq!(held, !transient, "slot {k} in the index with transient={transient}");
        }
        retire_imports(w.base, w.base + (1 << 20));
    }
}

#[test]
fn the_bytes_of_a_scan_do_not_depend_on_the_switch() {
    let _serial = crate::test_serial::lock();
    let run = |transient: bool| {
        let _g = On::new(transient);
        let w = World::new(0x6520_0000_0000);
        for round in 0..3 {
            for t in 0..N {
                w.fill_and_scan((t * 5 + round) % N);
            }
            if round == 1 {
                retire_imports(w.base, w.base + (1 << 20));
                hold_import(w.base, 1 << 20, 6, 0xd600_0000_0000);
            }
        }
        let out: Vec<[u8; 32]> = (0..N * 4).map(|i| bytes(w.page.at(i))).collect();
        retire_imports(w.base, w.base + (1 << 20));
        out
    };
    assert_eq!(run(false), run(true), "the same slots hold the same stamps with and without the transient path");
}

#[test]
fn a_transient_slot_gets_a_witness_and_a_heap_slot_does_not() {
    let _serial = crate::test_serial::lock();
    // (transient, address-keyed witnesses for indexed slots, witnesses made): a heap slot gets one of its own address, or none.
    for (transient, indexed, records) in [(false, false, 0u64), (false, true, 4), (true, false, 4), (true, true, 4)] {
        let _on = On::new(transient);
        stamp_witness::TEST_INDEXED.with(|t| t.set(Some(indexed)));
        let w = World::new(0x6540_0000_0000);
        let t0 = stamp_witness::totals();
        w.fill_and_scan(0);
        w.fill_and_scan(0);
        let t1 = stamp_witness::totals();
        assert_eq!(t1[2] - t0[2], records, "witnesses made, transient={transient} indexed={indexed}");
        assert_eq!(t1[0] - t0[0], records, "slots left alone by them");
        stamp_witness::TEST_INDEXED.with(|t| t.set(None));
        retire_imports(w.base, w.base + (1 << 20));
    }
}

#[test]
fn a_retire_over_a_transient_slots_target_makes_every_table_stale_and_the_next_scan_follows() {
    let _serial = crate::test_serial::lock();
    let _on = On::new(true);
    let w = World::new(0x6560_0000_0000);
    let table = w.fill_and_scan(2);
    let g = table_cache::generation();
    // No index entry names the slots, so the retire hands the heap scan nothing...
    assert_eq!(stamp_index::retired(w.base, w.base + (1 << 20)), 0);
    // ...and bumps every table's meaning instead (the root-table path's rule).
    assert_ne!(table_cache::generation(), g, "a retire over a noted target must make cached tables stale");
    retire_imports(w.base, w.base + (1 << 20));
    hold_import(w.base, 1 << 20, 4, 0xd400_0000_0000);
    assert!(stamp_table(table, 4).settled);
    // SAFETY: a 32-byte slot.
    let dev = unsafe { ((table + 16) as *const u64).read() };
    assert_eq!(dev, 0xd400_0000_0000 + 0x100 * 3, "the next bind stamps the table with the new import's address");
    retire_imports(w.base, w.base + (1 << 20));
}

