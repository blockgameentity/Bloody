use super::*;
use super::super::stamp_memo;
use super::super::table_cache::stamp_table;
use crate::descriptor::View;
use crate::resource::{ResourceDesc, hold_import, retire_imports};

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

fn bytes(slot: u64) -> [u8; 32] {
    // SAFETY: a 32-byte slot.
    unsafe { (slot as *const [u8; 32]).read() }
}

fn copy(from: u64, to: u64) {
    // SAFETY: two 32-byte slots.
    unsafe { std::ptr::copy(from as *const u8, to as *mut u8, 32) };
}

struct On;
impl On {
    fn new() -> Self {
        stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
        TEST_ON.with(|t| t.set(Some(true)));
        stamp_memo::clear();
        clear();
        On
    }
}
impl Drop for On {
    fn drop(&mut self) {
        stamp_memo::TEST_ON.with(|t| t.set(None));
        TEST_ON.with(|t| t.set(None));
        stamp_memo::clear();
        clear();
    }
}

/// A heap of `n` stamped constant views (into one import) and a page of `tables` tables, each a copy of 4 of them.
struct World {
    heap: Slots,
    page: Slots,
    base: u64,
}

const N: usize = 16;

impl World {
    fn new(base: u64) -> World {
        hold_import(base, 1 << 20, 3, 0xd300_0000_0000);
        let heap = Slots::new(N);
        for i in 0..N {
            crate::descriptor::test_record(heap.at(i), View::Constant(base + 0x100 * (i as u64 + 1), 0x40));
            super::super::stamp::stamp_slot(heap.at(i));
        }
        World { heap, page: Slots::new(N * 4), base }
    }

    /// The title fills table `t` (4 slots) with heap records `t..t + 4`, then the table is scanned.
    fn fill_and_scan(&self, t: usize) -> u64 {
        for k in 0..4 {
            copy(self.heap.at((t + k) % N), self.page.at(t * 4 + k));
        }
        let table = self.page.at(t * 4);
        let scanned = stamp_table(table, 4);
        assert!(scanned.settled);
        table
    }

    fn page_bytes(&self) -> Vec<[u8; 32]> {
        (0..N * 4).map(|i| bytes(self.page.at(i))).collect()
    }
}

#[test]
fn a_copy_of_a_settled_buffer_slot_is_left_alone_in_any_frame() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let w = World::new(0x6400_0000_0000);
    let t0 = totals();
    w.fill_and_scan(0);
    let t1 = totals();
    assert_eq!(t1[2] - t0[2], 4, "the first scan makes four witnesses (one per distinct record)");
    assert_eq!(t1[0] - t0[0], 0);
    // The same records in another table of the same frame: all four left alone.
    w.fill_and_scan(0);
    let t2 = totals();
    assert_eq!(t2[0] - t1[0], 4, "four skips");
    // A new frame: a buffer view has no frame rule in the memo, so none here.
    crate::frame::test_advance();
    w.fill_and_scan(0);
    let t3 = totals();
    assert_eq!((t3[0] - t2[0], t3[2] - t2[2]), (4, 0));
    retire_imports(w.base, w.base + (1 << 20));
}

#[test]
fn a_moved_import_makes_every_witness_miss_and_the_slots_follow_it() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let w = World::new(0x6410_0000_0000);
    let table = w.fill_and_scan(1);
    w.fill_and_scan(1);
    retire_imports(w.base, w.base + (1 << 20));
    hold_import(w.base, 1 << 20, 4, 0xd400_0000_0000);
    let before = totals();
    w.fill_and_scan(1);
    let after = totals();
    assert_eq!(after[0] - before[0], 0, "no witness of the old generation answers");
    // The slot holds the new import's device address (`+16`).
    // SAFETY: a 32-byte slot.
    let dev = unsafe { ((table + 16) as *const u64).read() };
    assert_eq!(dev, 0xd400_0000_0000 + 0x100 * 2, "the first record of table 1 is heap slot 1");
    retire_imports(w.base, w.base + (1 << 20));
}

#[test]
fn a_rewritten_slot_and_a_retired_texture_are_not_left_alone() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let w = World::new(0x6420_0000_0000);
    w.fill_and_scan(2);
    // The title rewrites one slot of a copy: another record, not stamped yet.
    copy(w.heap.at(2), w.page.at(8));
    crate::descriptor::test_record(w.page.at(8), View::Constant(w.base + 0x9000, 0x80));
    let before = totals();
    let table = w.page.at(8);
    stamp_table(table, 4);
    let after = totals();
    assert_eq!(after[0] - before[0], 3, "three slots of the table are the stamped copies, the fourth is new");
    // SAFETY: a 32-byte slot.
    assert_eq!(unsafe { ((table + 16) as *const u64).read() }, 0xd300_0000_0000 + 0x9000, "and the new one is stamped");
    retire_imports(w.base, w.base + (1 << 20));
}

#[test]
fn a_texture_witness_follows_the_retire_count_of_its_key() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let desc = ResourceDesc::sampled(28, 512, 512);
    let addr = 0x70_0100_0000u64;
    hold_import(addr, 1 << 16, 5, 0xd500_0000_0000);
    let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 777;
    crate::pipeline::vulkan::test_seed_placed_slot(addr, &desc, 0, 28, slot_no);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    let mut view_words = [0u32; 16];
    (view_words[0], view_words[1]) = (28, 4);
    (view_words[10], view_words[11]) = (addr as u32, (addr >> 32) as u32);
    let s = Slots::new(8);
    for i in 0..4 {
        crate::descriptor::test_record(s.at(i), View::Placed(false, res_words, view_words));
    }
    stamp_table(s.at(0), 4);
    // Copies of the stamped slot elsewhere: left alone while the key holds.
    for i in 0..4 {
        copy(s.at(0), s.at(4 + i));
    }
    let before = totals();
    stamp_table(s.at(4), 4);
    let mid = totals();
    assert!(mid[0] - before[0] >= 3, "the copies of a settled texture slot are skipped ({} skips)", mid[0] - before[0]);
    super::super::table_shared::bump_key(addr as usize);
    stamp_table(s.at(4), 4);
    let after = totals();
    // The first slot of the table meets a witness of the old retire count: the memo's way (which stamps it again
    // and makes the witness again at the new count), after which its copies are left alone again.
    assert_eq!((after[1] - mid[1], after[2] - mid[2]), (1, 1), "a retired key: one slot goes the memo's way");
    assert_eq!(after[0] - mid[0], 3, "and the copies follow it");
    super::super::tex_lazy::retire_range(s.at(0), s.at(8));
    retire_imports(addr, addr + (1 << 16));
}

#[test]
fn a_scan_with_witnesses_leaves_the_bytes_of_a_scan_without() {
    let _serial = crate::test_serial::lock();
    let run = |on: bool| {
        let _g = On::new();
        TEST_ON.with(|t| t.set(Some(on)));
        let w = World::new(0x6430_0000_0000);
        for frame in 0..3 {
            for round in 0..2 {
                for t in 0..N {
                    w.fill_and_scan((t * 5 + round) % N);
                }
            }
            if frame == 1 {
                // A retire in the middle of the run.
                retire_imports(w.base, w.base + (1 << 20));
                hold_import(w.base, 1 << 20, 6, 0xd600_0000_0000);
            }
            crate::frame::test_advance();
        }
        let bytes = w.page_bytes();
        retire_imports(w.base, w.base + (1 << 20));
        bytes
    };
    let off = run(false);
    let on = run(true);
    assert!(off == on, "witnesses are an answer the memo would give: the page holds the same bytes");
}
