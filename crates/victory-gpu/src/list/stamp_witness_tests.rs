use super::*;
use super::super::stamp_memo;
use super::super::table_cache::stamp_table;
use crate::descriptor::View;
use crate::resource::{ResourceDesc, hold_import, retire_imports};

/// 32-byte slots, 32-aligned, in one buffer.
pub(super) struct Slots(Vec<[u64; 4]>);

impl Slots {
    pub(super) fn new(n: usize) -> Self {
        Slots(vec![[0u64; 4]; n + 1])
    }
    pub(super) fn at(&self, i: usize) -> u64 {
        ((self.0.as_ptr() as u64 + 31) & !31) + i as u64 * 32
    }
}

pub(super) fn bytes(slot: u64) -> [u8; 32] {
    // SAFETY: a 32-byte slot.
    unsafe { (slot as *const [u8; 32]).read() }
}

pub(super) fn copy(from: u64, to: u64) {
    // SAFETY: two 32-byte slots.
    unsafe { std::ptr::copy(from as *const u8, to as *mut u8, 32) };
}

pub(super) struct On;
impl On {
    pub(super) fn new() -> Self {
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
        TEST_INDEXED.with(|t| t.set(None));
        TEST_WITNESS_REFRESH.with(|t| t.set(None));
        stamp_memo::clear();
        clear();
    }
}

/// A heap of `n` stamped constant views (into one import) and a page of `tables` tables, each a copy of 4 of them.
pub(super) struct World {
    pub(super) heap: Slots,
    pub(super) page: Slots,
    pub(super) base: u64,
}

pub(super) const N: usize = 16;

impl World {
    pub(super) fn new(base: u64) -> World {
        hold_import(base, 1 << 20, 3, 0xd300_0000_0000);
        let heap = Slots::new(N);
        for i in 0..N {
            crate::descriptor::test_record(heap.at(i), View::Constant(base + 0x100 * (i as u64 + 1), 0x40));
            super::super::stamp::stamp_slot(heap.at(i));
        }
        World { heap, page: Slots::new(N * 4), base }
    }

    /// The title fills table `t` (4 slots) with heap records `t..t + 4`, then the table is scanned.
    pub(super) fn fill_and_scan(&self, t: usize) -> u64 {
        for k in 0..4 {
            copy(self.heap.at((t + k) % N), self.page.at(t * 4 + k));
        }
        let table = self.page.at(t * 4);
        let scanned = stamp_table(table, 4);
        assert!(scanned.settled);
        table
    }

    pub(super) fn page_bytes(&self) -> Vec<[u8; 32]> {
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

/// This thread's switches for a scan (thread-locals: a spawned thread starts with none of them).
fn here(witness: bool, shared: bool) {
    stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    TEST_ON.with(|t| t.set(Some(witness)));
    TEST_SHARED.with(|t| t.set(Some(shared)));
}

/// Runs `f` on a thread of its own with `here(witness, shared)` set; its result and the counters it saw.
fn on_thread<R: Send>(witness: bool, shared: bool, f: impl FnOnce() -> R + Send) -> (R, [u64; 8]) {
    std::thread::scope(|s| {
        s.spawn(|| {
            here(witness, shared);
            let before = totals();
            let r = f();
            let after = totals();
            let mut d = [0; 8];
            for i in 0..8 {
                d[i] = after[i] - before[i];
            }
            (r, d)
        })
        .join()
        .unwrap()
    })
}

#[test]
fn a_second_thread_leaves_alone_what_the_first_made_witnesses_for() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    TEST_SHARED.with(|t| t.set(Some(true)));
    let w = World::new(0x6440_0000_0000);
    // Thread A scans tables 0..4: its witnesses go to the shared table too.
    let (_, a) = on_thread(true, true, || {
        for t in 0..4 {
            w.fill_and_scan(t);
        }
    });
    assert_eq!(a[C_SHARED_PUT], 7, "records 0..7 of the heap are the union of tables 0..4: seven distinct, one put each");
    // Thread B has no witness of its own: tables 0..4 again, every slot answered by the shared level.
    let (_, b) = on_thread(true, true, || {
        for t in 0..4 {
            w.fill_and_scan(t);
        }
    });
    assert_eq!(b[C_MISS], 0, "no slot goes the memo's way");
    assert_eq!(b[C_SKIP], 16);
    assert_eq!(b[C_SHARED_HIT], 7, "one shared read per distinct record, the thread's own table has it after that");
    // The same without the shared level: every distinct record is a miss on a thread that never saw it.
    let (_, c) = on_thread(true, false, || {
        for t in 0..4 {
            w.fill_and_scan(t);
        }
    });
    assert_eq!(c[C_SHARED_HIT], 0);
    assert_eq!(c[C_MISS], 7, "a first sight of each record on the thread");
    retire_imports(w.base, w.base + (1 << 20));
    TEST_SHARED.with(|t| t.set(None));
}

#[test]
fn a_shared_witness_of_an_old_generation_is_not_used() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    TEST_SHARED.with(|t| t.set(Some(true)));
    let w = World::new(0x6450_0000_0000);
    let (_, _) = on_thread(true, true, || {
        w.fill_and_scan(3);
    });
    // The import moves: its device address changes, so does the generation.
    retire_imports(w.base, w.base + (1 << 20));
    hold_import(w.base, 1 << 20, 7, 0xd700_0000_0000);
    let (_, b) = on_thread(true, true, || {
        w.fill_and_scan(3);
    });
    assert_eq!((b[C_SKIP], b[C_SHARED_HIT]), (0, 0), "no witness of the old generation answers, on any thread");
    // The slot holds the new device address.
    // SAFETY: a 32-byte slot.
    assert_eq!(unsafe { ((w.page.at(12) + 16) as *const u64).read() }, 0xd700_0000_0000 + 0x100 * 4);
    retire_imports(w.base, w.base + (1 << 20));
    TEST_SHARED.with(|t| t.set(None));
}

#[test]
fn threads_with_the_shared_level_leave_the_bytes_of_threads_without_it() {
    let _serial = crate::test_serial::lock();
    let run = |witness: bool, shared: bool| {
        let _g = On::new();
        TEST_SHARED.with(|t| t.set(Some(shared)));
        let w = World::new(0x6460_0000_0000);
        for frame in 0..3 {
            for thread in 0..3 {
                on_thread(witness, shared, || {
                    for t in 0..N {
                        w.fill_and_scan((t * 5 + thread) % N);
                    }
                });
            }
            if frame == 1 {
                retire_imports(w.base, w.base + (1 << 20));
                hold_import(w.base, 1 << 20, 8, 0xd800_0000_0000);
            }
            crate::frame::test_advance();
        }
        let bytes = w.page_bytes();
        retire_imports(w.base, w.base + (1 << 20));
        TEST_SHARED.with(|t| t.set(None));
        bytes
    };
    let off = run(false, false);
    let own = run(true, false);
    let shared = run(true, true);
    assert!(off == own, "per-thread witnesses: same bytes");
    assert!(off == shared, "shared witnesses: same bytes");
}

#[test]
fn the_shared_table_stores_and_returns_a_witness_whole() {
    let _serial = crate::test_serial::lock();
    TEST_SHARED.with(|t| t.set(Some(true)));
    shared::clear();
    let w = W { digest: 0x1234_5678_9abc_def1, world: 7, frame: 9, keys: [0x10, 0], epochs: [3, 0], frees: 5, entry: 11, flags: VOLATILE | KIND0 };
    assert!(shared::get(w.digest).is_none());
    assert!(shared::put(&w, 9));
    assert!(!shared::put(&w, 9), "the same witness of the same frame writes nothing");
    let g = shared::get(w.digest).expect("stored");
    assert_eq!((g.world, g.frame, g.keys, g.epochs, g.frees, g.entry, g.flags), (7, 9, [0x10, 0], [3, 0], 5, 11, VOLATILE | KIND0));
    let w2 = W { frame: 10, ..w };
    assert!(shared::put(&w2, 10), "a newer frame replaces it");
    assert_eq!(shared::get(w.digest).unwrap().frame, 10);
    shared::clear();
    TEST_SHARED.with(|t| t.set(None));
}

#[test]
fn a_prefetched_witness_cannot_skip_a_replaced_slot() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let w = World::new(0x64e0_0000_0000);
    let slot = w.fill_and_scan(0);
    let scan = Scan::begin();
    let hint = scan.stage_a(slot);
    copy(w.heap.at(9), slot);
    assert!(scan.stage_b(hint), "the old hint still hits");
    assert!(!scan.skip(slot), "the replacement needs a fresh stamp");
    retire_imports(w.base, w.base + (1 << 20));
}

/// Heap range, transient marks and switch of `heap_transient` reset after a test.
pub(super) struct HeapRange;
impl HeapRange {
    pub(super) fn new(page: &Slots, n: usize) -> Self {
        super::super::heap_transient::TEST_ON.with(|t| t.set(Some(true)));
        super::super::heap_transient::reset();
        super::super::heap_roots::test_range(page.at(0), page.at(n));
        HeapRange
    }
}
impl Drop for HeapRange {
    fn drop(&mut self) {
        super::super::heap_roots::test_range(0, 0);
        super::super::heap_transient::reset();
        super::super::heap_transient::TEST_ON.with(|t| t.set(None));
    }
}

/// The lookup is by bytes: a witness made at a table outside the heap must not leave alone an indexed heap slot
/// holding the same record (its `stamp_index` note is owed), while a transient slot of the heap may be left alone.
#[test]
fn a_witness_of_a_copy_does_not_skip_an_indexed_heap_slot() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    TEST_INDEXED.with(|t| t.set(Some(false)));
    let w = World::new(0x6500_0000_0000);
    w.fill_and_scan(0); // four witnesses, made at slots outside the heap
    let hp = Slots::new(8);
    let _range = HeapRange::new(&hp, 8);
    for k in 0..4 {
        copy(w.heap.at(k), hp.at(k));
    }
    let t0 = totals();
    assert!(stamp_table(hp.at(0), 4).settled);
    let t1 = totals();
    assert_eq!(t1[0] - t0[0], 0, "no skip of an indexed heap slot");
    assert_eq!(t1[2] - t0[2], 0, "and no witness made there");
    for k in 0..4 {
        assert!(
            super::super::stamp_index::target_of(hp.at(k)).is_some(),
            "slot {k}: its stamp ran and noted the slot in the heap index"
        );
        assert!(!super::super::heap_transient::is(hp.at(k)));
    }
    // The same bytes in a slot a table fill marked transient: left alone, as before.
    for k in 0..4 {
        copy(w.heap.at(k), hp.at(4 + k));
    }
    super::super::heap_transient::mark(hp.at(4), 4);
    let t2 = totals();
    assert!(stamp_table(hp.at(4), 4).settled);
    let t3 = totals();
    assert_eq!(t3[0] - t2[0], 4, "transient slots are still left alone by the witnesses");
    for k in 0..4 {
        assert!(super::super::stamp_index::target_of(hp.at(4 + k)).is_none());
    }
    retire_imports(w.base, w.base + (1 << 20));
}

/// The direct check on `skip`: the same bytes at an indexed slot are refused, at a plain slot they hold.
#[test]
fn skip_refuses_indexed_slots_only() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    TEST_INDEXED.with(|t| t.set(Some(false)));
    let w = World::new(0x6510_0000_0000);
    let plain = w.fill_and_scan(0);
    let hp = Slots::new(2);
    let _range = HeapRange::new(&hp, 2);
    copy(plain, hp.at(0));
    copy(plain, hp.at(1));
    super::super::heap_transient::mark(hp.at(1), 1);
    let scan = Scan::begin();
    assert!(scan.skip(plain), "outside the heap: left alone");
    assert!(!scan.skip(hp.at(0)), "indexed heap slot: stamped");
    assert!(scan.skip(hp.at(1)), "transient heap slot: left alone");
    retire_imports(w.base, w.base + (1 << 20));
}
