//! Address-keyed witnesses of indexed heap slots, the frame refresh of texture witnesses, and the cause counters.

use super::tests::{HeapRange, N, On, Slots, World, bytes, copy};
use super::*;
use super::super::stamp_index;
use super::super::stamp_memo;
use super::super::table_cache::stamp_table;
use crate::descriptor::View;
use crate::resource::{ResourceDesc, hold_import, retire_imports};

/// Four indexed heap slots (no table fill marked them) holding copies of the world's records 0..4.
fn persistent(w: &World, hp: &Slots) {
    for k in 0..4 {
        copy(w.heap.at(k), hp.at(k));
    }
}

#[test]
fn an_indexed_heap_slot_is_left_alone_by_its_own_witness_and_keeps_its_note() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    TEST_INDEXED.with(|t| t.set(Some(true)));
    let w = World::new(0x6600_0000_0000);
    let hp = Slots::new(8);
    let _range = HeapRange::new(&hp, 8);
    persistent(&w, &hp);
    let t0 = totals_all();
    assert!(stamp_table(hp.at(0), 4).settled);
    let t1 = totals_all();
    assert_eq!(t1[C_SKIP] - t0[C_SKIP], 0);
    assert_eq!((t1[C_RECORD] - t0[C_RECORD], t1[C_ADDR_RECORD] - t0[C_ADDR_RECORD]), (4, 4), "a witness of each slot, by address");
    let noted: Vec<_> = (0..4).map(|k| stamp_index::target_of(hp.at(k))).collect();
    assert!(noted.iter().all(Option::is_some), "the stamp noted each slot in the heap index");
    // The next bind of the same table, and one in the next frame: every slot left alone, notes as they were.
    for _ in 0..2 {
        assert!(stamp_table(hp.at(0), 4).settled);
        crate::frame::test_advance();
    }
    let t2 = totals_all();
    assert_eq!((t2[C_SKIP] - t1[C_SKIP], t2[C_ADDR_SKIP] - t1[C_ADDR_SKIP]), (8, 8));
    assert_eq!(t2[C_MISS] - t1[C_MISS], 0);
    let after: Vec<_> = (0..4).map(|k| stamp_index::target_of(hp.at(k))).collect();
    assert_eq!(noted, after);
    retire_imports(w.base, w.base + (1 << 20));
}

#[test]
fn an_indexed_witness_answers_only_its_own_address_bytes_and_heap() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    TEST_INDEXED.with(|t| t.set(Some(true)));
    let w = World::new(0x6610_0000_0000);
    let hp = Slots::new(16);
    let _range = HeapRange::new(&hp, 16);
    persistent(&w, &hp);
    stamp_table(hp.at(0), 4);
    let scan = Scan::begin();
    assert!(scan.skip(hp.at(0)));
    // The same bytes at another indexed slot: its notes are owed, no skip, and a witness of its own after.
    copy(hp.at(0), hp.at(8));
    assert!(!scan.skip(hp.at(8)), "another address");
    assert!(stamp_table(hp.at(8), 1).settled);
    assert!(stamp_index::target_of(hp.at(8)).is_some(), "the stamp of the copy noted it");
    assert!(Scan::begin().skip(hp.at(8)));
    // The same bytes at a plain slot: a bytes-keyed witness of its own, not the address-keyed one.
    let plain = Slots::new(2);
    copy(hp.at(0), plain.at(0));
    assert!(!Scan::begin().skip(plain.at(0)), "an address-keyed witness does not answer a plain slot");
    // The slot rewritten with another record.
    copy(w.heap.at(9), hp.at(1));
    assert!(!Scan::begin().skip(hp.at(1)));
    // The heap replaced (same range, new epoch): nothing of the old heap answers.
    super::super::heap_transient::reset();
    let t0 = totals_all();
    assert!(!Scan::begin().skip(hp.at(0)));
    assert_eq!(totals_all()[C_MISS_WORLD] - t0[C_MISS_WORLD], 1);
    retire_imports(w.base, w.base + (1 << 20));
}

#[test]
fn a_moved_import_makes_indexed_witnesses_miss_and_the_slots_and_notes_follow_it() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    TEST_INDEXED.with(|t| t.set(Some(true)));
    let w = World::new(0x6620_0000_0000);
    let hp = Slots::new(8);
    let _range = HeapRange::new(&hp, 8);
    persistent(&w, &hp);
    stamp_table(hp.at(0), 4);
    stamp_table(hp.at(0), 4);
    retire_imports(w.base, w.base + (1 << 20));
    hold_import(w.base, 1 << 20, 4, 0xd900_0000_0000);
    let t0 = totals_all();
    assert!(stamp_table(hp.at(0), 4).settled);
    let t1 = totals_all();
    assert_eq!(t1[C_SKIP] - t0[C_SKIP], 0, "no witness of the old generation answers");
    assert_eq!(t1[C_MISS_WORLD] - t0[C_MISS_WORLD], 4);
    // SAFETY: a 32-byte slot.
    let dev = unsafe { ((hp.at(0) + 16) as *const u64).read() };
    assert_eq!(dev, 0xd900_0000_0000 + 0x100, "the slot holds the new import's address");
    assert!(stamp_index::target_of(hp.at(0)).is_some());
    // And the witnesses of the new generation answer again.
    stamp_table(hp.at(0), 4);
    assert_eq!(totals_all()[C_SKIP] - t1[C_SKIP], 4);
    retire_imports(w.base, w.base + (1 << 20));
}

#[test]
fn indexed_witnesses_off_restores_the_refusal() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    TEST_INDEXED.with(|t| t.set(Some(false)));
    let w = World::new(0x6630_0000_0000);
    let hp = Slots::new(8);
    let _range = HeapRange::new(&hp, 8);
    persistent(&w, &hp);
    let t0 = totals_all();
    stamp_table(hp.at(0), 4);
    stamp_table(hp.at(0), 4);
    let t1 = totals_all();
    assert_eq!((t1[C_SKIP] - t0[C_SKIP], t1[C_RECORD] - t0[C_RECORD]), (0, 0));
    assert_eq!(t1[C_INDEXED] - t0[C_INDEXED], 16, "four slots, twice, each refused at the lookup and at the record");
    retire_imports(w.base, w.base + (1 << 20));
}

/// A run of scans over persistent (indexed) tables, transient ones and heap churn; what it leaves in the slots and in the
/// heap index.
/// The slots and heap-index notes after each frame, and the counters of the run.
type Snap = (Vec<[u8; 32]>, Vec<Option<u64>>);

fn churn(witness: bool, indexed: bool, base: u64) -> (Vec<Snap>, [u64; N_COUNTERS]) {
    let _g = On::new();
    TEST_ON.with(|t| t.set(Some(witness)));
    TEST_INDEXED.with(|t| t.set(Some(indexed)));
    let w = World::new(base);
    let hp = Slots::new(64);
    let _range = HeapRange::new(&hp, 64);
    for i in 0..32 {
        copy(w.heap.at(i % N), hp.at(i));
    }
    super::super::heap_transient::mark(hp.at(32), 32);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let before = totals_all();
    let mut snaps = Vec::new();
    for frame in 0..6 {
        for _ in 0..5 {
            for _ in 0..8 {
                let t = next(8);
                stamp_table(hp.at(t * 4), 4);
            }
            for t in 0..8 {
                for k in 0..4 {
                    copy(w.heap.at(next(N)), hp.at(32 + t * 4 + k));
                }
                stamp_table(hp.at(32 + t * 4), 4);
            }
        }
        match frame {
            1 => {
                retire_imports(w.base, w.base + (1 << 20));
                hold_import(w.base, 1 << 20, 9, 0xda00_0000_0000);
            }
            2 => {
                // The title rewrites two persistent descriptors.
                crate::descriptor::test_record(hp.at(3), View::Constant(w.base + 0x7000, 0x80));
                copy(w.heap.at(5), hp.at(10));
            }
            3 => super::super::heap_transient::reset(),
            _ => {}
        }
        // After the frame's scans and the title's event, one more bind of each persistent table: what the next frame starts from.
        for t in 0..8 {
            stamp_table(hp.at(t * 4), 4);
        }
        snaps.push(((0..64).map(|i| bytes(hp.at(i))).collect(), (0..64).map(|i| stamp_index::target_of(hp.at(i))).collect()));
        crate::frame::test_advance();
    }
    let after = totals_all();
    let out = (snaps, std::array::from_fn(|i| after[i] - before[i]));
    retire_imports(w.base, w.base + (1 << 20));
    out
}

const N_COUNTERS: usize = counts::N;

#[test]
fn scans_with_indexed_witnesses_leave_the_bytes_and_notes_of_scans_without() {
    let _serial = crate::test_serial::lock();
    let (s0, _) = churn(false, false, 0x6640_0000_0000);
    let (s1, c1) = churn(true, false, 0x6640_0000_0000);
    let (s2, c2) = churn(true, true, 0x6640_0000_0000);
    for f in 0..s0.len() {
        assert!(s0[f] == s1[f], "frame {f}: witnesses on, indexed refused: the slots and notes of no witnesses");
        assert!(s0[f].0 == s2[f].0, "frame {f}: indexed witnesses: the slots of no witnesses");
        assert!(s0[f].1 == s2[f].1, "frame {f}: indexed witnesses: the heap index of no witnesses");
    }
    assert!(c1[C_ADDR_SKIP] == 0 && c1[C_SKIP] > 0);
    assert!(c2[C_ADDR_SKIP] > 100, "the persistent tables are left alone ({} skips)", c2[C_ADDR_SKIP]);
    assert!(c2[C_SKIP] > c1[C_SKIP], "and more slots in all");
}

/// A placed texture's slot stamped in a frame, and `n` more tables of copies of it.
struct Tex {
    s: Slots,
    addr: u64,
}

impl Tex {
    fn new(addr: u64, dev: u64) -> Tex {
        let desc = ResourceDesc::sampled(28, 512, 512);
        hold_import(addr, 1 << 16, 5, dev);
        let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 777;
        crate::pipeline::vulkan::test_seed_placed_slot(addr, &desc, 0, 28, slot_no);
        // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
        let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
        let mut view_words = [0u32; 16];
        (view_words[0], view_words[1]) = (28, 4);
        (view_words[10], view_words[11]) = (addr as u32, (addr >> 32) as u32);
        let s = Slots::new(16);
        for i in 0..4 {
            crate::descriptor::test_record(s.at(i), View::Placed(false, res_words, view_words));
        }
        stamp_table(s.at(0), 4);
        for i in 0..8 {
            copy(s.at(0), s.at(4 + i));
        }
        Tex { s, addr }
    }
}

impl Drop for Tex {
    fn drop(&mut self) {
        super::super::tex_lazy::retire_range(self.s.at(0), self.s.at(16));
        retire_imports(self.addr, self.addr + (1 << 16));
        stamp_memo::TEST_TOUCH.with(|t| t.set(None));
    }
}

#[test]
fn a_texture_witness_of_an_earlier_frame_is_answered_by_touching_the_texture() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    stamp_memo::TEST_TOUCH.with(|t| t.set(Some(true)));
    let t = Tex::new(0x70_0200_0000, 0xd500_0000_0000);
    crate::frame::test_advance();
    let (touched0, c0) = (stamp_memo::TOUCHED.with(Cell::get), totals_all());
    assert!(stamp_table(t.s.at(4), 4).settled);
    let c1 = totals_all();
    assert_eq!(c1[C_SKIP] - c0[C_SKIP], 4, "all four copies are left alone");
    assert_eq!((c1[C_REFRESHED] - c0[C_REFRESHED], c1[C_MISS] - c0[C_MISS]), (1, 0), "one touch, the witness is then of this frame");
    assert!(stamp_memo::TOUCHED.with(Cell::get) > touched0, "the texture was touched");
    // The same frame again: of this frame, no more touches.
    let touched1 = stamp_memo::TOUCHED.with(Cell::get);
    stamp_table(t.s.at(8), 4);
    assert_eq!(stamp_memo::TOUCHED.with(Cell::get), touched1);
    assert_eq!(totals_all()[C_REFRESHED], c1[C_REFRESHED]);
}

#[test]
fn a_texture_witness_of_an_earlier_frame_misses_when_refresh_is_off_volatile_dirty_or_retired() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    stamp_memo::TEST_TOUCH.with(|t| t.set(Some(true)));
    let t = Tex::new(0x70_0300_0000, 0xd510_0000_0000);
    // Off: the first slot of a table of copies goes the memo's way (which touches), the rest follow its new witness.
    crate::frame::test_advance();
    TEST_WITNESS_REFRESH.with(|c| c.set(Some(false)));
    let c0 = totals_all();
    stamp_table(t.s.at(4), 4);
    let c1 = totals_all();
    assert_eq!((c1[C_MISS_FRAME] - c0[C_MISS_FRAME], c1[C_REFRESHED] - c0[C_REFRESHED]), (1, 0));
    assert_eq!(c1[C_SKIP] - c0[C_SKIP], 3);
    TEST_WITNESS_REFRESH.with(|c| c.set(None));
    // A volatile witness (the CPU may rewrite the texture in place) is never refreshed: the whole stamp's check.
    let d = digest(t.s.at(4));
    let mut volatile = TABLE.with(|tb| tb.borrow().as_ref().unwrap()[set_of(d)].iter().find(|w| w.digest == d).copied()).unwrap();
    volatile.flags |= VOLATILE;
    crate::frame::test_advance();
    Scan::begin().promote(W { frame: crate::frame::current() - 1, ..volatile });
    let c2 = totals_all();
    assert!(!Scan::begin().skip(t.s.at(4)));
    assert_eq!(totals_all()[C_MISS_FRAME] - c2[C_MISS_FRAME], 1);
    // A retired key (its epoch moved) is a miss for another reason, in any frame.
    stamp_table(t.s.at(4), 4);
    super::super::table_shared::bump_key(t.addr as usize);
    let c3 = totals_all();
    assert!(!Scan::begin().skip(t.s.at(4)));
    assert_eq!(totals_all()[C_MISS_HOLDS] - c3[C_MISS_HOLDS], 1);
}

#[test]
fn the_causes_of_a_refusal_are_told_apart() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let w = World::new(0x6650_0000_0000);
    let rec = |k: usize| {
        // SAFETY: a 32-byte slot.
        unsafe { (w.heap.at(k) as *const [u32; 3]).read_unaligned() }
    };
    let slot = w.page.at(0);
    // Stamped, memo entry there: a witness.
    copy(w.heap.at(1), slot);
    let c0 = totals_all();
    Scan::begin().record(slot, rec(1));
    assert_eq!(totals_all()[C_RECORD] - c0[C_RECORD], 1);
    // The slot lost its stamp words: the stamp is not what the memo says.
    let bare = w.page.at(1);
    // SAFETY: a 32-byte slot.
    unsafe { (bare as *mut [u32; 3]).write_unaligned(rec(2)) };
    // SAFETY: a 32-byte slot.
    unsafe { ((bare + 12) as *mut [u32; 5]).write_unaligned([0; 5]) };
    let c1 = totals_all();
    Scan::begin().record(bare, rec(2));
    assert_eq!((totals_all()[C_REFUSED_CAS] - c1[C_REFUSED_CAS], totals_all()[C_REFUSED] - c1[C_REFUSED]), (1, 1));
    // No memo entry on this thread: a constant view the run stamped, or an evicted one.
    stamp_memo::clear();
    let c2 = totals_all();
    Scan::begin().record(slot, rec(1));
    assert_eq!(totals_all()[C_NOMEMO_CONST] - c2[C_NOMEMO_CONST], 1);
    // A memo entry of an older generation (the import moved after it was made): stale.
    stamp_table(w.page.at(4), 1);
    let scan = Scan::begin();
    retire_imports(w.base, w.base + (1 << 20));
    hold_import(w.base, 1 << 20, 6, 0xdb00_0000_0000);
    let c3 = totals_all();
    scan.record(w.page.at(4), rec(1));
    let d = |i: usize| totals_all()[i] - c3[i];
    assert_eq!(d(C_RECORD), 0, "no witness over a memo entry of an older generation");
    assert_eq!(d(C_REFUSED), 1);
    assert_eq!(d(C_REFUSED_STALE) + d(C_NOMEMO_ENTRY) + d(C_NOMEMO_CONST) + d(C_NOMEMO_PLACED), 1, "one cause is named");
    retire_imports(w.base, w.base + (1 << 20));
}
