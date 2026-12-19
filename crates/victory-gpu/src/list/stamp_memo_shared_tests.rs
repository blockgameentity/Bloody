//! The shared level of the stamp memo and the frame refresh (`stamp_memo_shared`).

use super::*;
use crate::descriptor::View;
use crate::list::stamp::stamp_slot;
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

fn word(slot: u64, i: u64) -> u32 {
    // SAFETY: a 32-byte slot.
    unsafe { ((slot + 4 * i) as *const u32).read() }
}

fn addr_of(slot: u64) -> u64 {
    // SAFETY: a 32-byte slot.
    unsafe { ((slot + 16) as *const u64).read() }
}

struct Reset;
impl Reset {
    fn new() -> Self {
        TEST_ON.with(|t| t.set(Some(true)));
        TEST_SHARED.with(|t| t.set(None));
        TEST_REFRESH.with(|t| t.set(None));
        TEST_TOUCH.with(|t| t.set(None));
        clear();
        Reset
    }
}
impl Drop for Reset {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        TEST_SHARED.with(|t| t.set(None));
        TEST_REFRESH.with(|t| t.set(None));
        TEST_TOUCH.with(|t| t.set(None));
        clear();
    }
}

fn delta(before: [u64; N], after: [u64; N], c: C) -> u64 {
    after[c as usize] - before[c as usize]
}

#[test]
fn another_threads_whole_stamp_answers_this_threads_first_lookup() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    let base = 0x6b00_0000_0000u64;
    hold_import(base, 1 << 20, 3, 0xd600_0000_0000);
    let s = Slots::new(3);
    let (sa, sb, sc) = (s.at(0), s.at(1), s.at(2));
    for slot in [sa, sb, sc] {
        crate::descriptor::test_record(slot, View::Constant(base + 0x100, 0x40));
    }
    // `sa` by another thread, the whole way (a heap scan thread, in a run).
    std::thread::scope(|t| {
        t.spawn(|| assert_eq!(stamp_slot(sa), Stamp::Done)).join().unwrap();
    });
    assert_eq!(addr_of(sa), 0xd600_0000_0100);
    let before = totals();
    assert_eq!(stamp_slot(sb), Stamp::Done);
    let after = totals();
    assert_eq!((addr_of(sb), word(sb, 3)), (0xd600_0000_0100, 0x40));
    assert_eq!(delta(before, after, C::Shared), 1, "taken from the shared level");
    assert_eq!(delta(before, after, C::Hit), 1);
    assert_eq!(delta(before, after, C::MissAbsent), 0);
    assert_eq!(delta(before, after, C::Fill), 0, "no whole stamp");
    // Now in this thread's own level: no second trip to the shared one.
    assert_eq!(stamp_slot(sc), Stamp::Done);
    let again = totals();
    assert_eq!(delta(after, again, C::Shared), 0);
    assert_eq!(delta(after, again, C::Hit), 1);
    retire_imports(base, base + (1 << 20));
}

#[test]
fn without_the_shared_level_each_thread_stamps_the_whole_way_once() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    TEST_SHARED.with(|t| t.set(Some(false)));
    let base = 0x6c00_0000_0000u64;
    hold_import(base, 1 << 20, 3, 0xd700_0000_0000);
    let s = Slots::new(2);
    let (sa, sb) = (s.at(0), s.at(1));
    for slot in [sa, sb] {
        crate::descriptor::test_record(slot, View::Constant(base + 0x100, 0x40));
    }
    std::thread::scope(|t| {
        // The other thread's override is its own: off there too.
        t.spawn(|| {
            TEST_SHARED.with(|t| t.set(Some(false)));
            assert_eq!(stamp_slot(sa), Stamp::Done);
        })
        .join()
        .unwrap();
    });
    let before = totals();
    assert_eq!(stamp_slot(sb), Stamp::Done);
    let after = totals();
    assert_eq!(delta(before, after, C::Shared), 0);
    assert_eq!(delta(before, after, C::MissAbsent), 1);
    assert_eq!(delta(before, after, C::Fill), 1, "stamped the whole way");
    retire_imports(base, base + (1 << 20));
}

/// A placed texture's record in two slots, its image slot seeded.
fn placed(addr: u64, slot_no: u32) -> (Slots, u64, u64) {
    let desc = ResourceDesc::sampled(28, 512, 512);
    hold_import(addr, 1 << 16, 5, 0xd800_0000_0000);
    crate::pipeline::vulkan::test_seed_placed_slot(addr, &desc, 0, 28, slot_no);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    let mut view_words = [0u32; 16];
    (view_words[0], view_words[1]) = (28, 4);
    (view_words[10], view_words[11]) = (addr as u32, (addr >> 32) as u32);
    let s = Slots::new(2);
    let (sa, sb) = (s.at(0), s.at(1));
    crate::descriptor::test_record(sa, View::Placed(false, res_words, view_words));
    crate::descriptor::test_record(sb, View::Placed(false, res_words, view_words));
    (s, sa, sb)
}

#[test]
fn a_texture_record_of_an_earlier_frame_is_touched_not_stamped_again() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    let addr = 0x71_0000_0000u64;
    let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 777;
    let (_s, sa, sb) = placed(addr, slot_no);
    assert_eq!(stamp_slot(sa), Stamp::Done);
    let stamped = word(sa, 6);
    // The image's slot is forgotten without a retire: any lookup would owe the image, a memo answer
    // keeps the words.
    crate::pipeline::vulkan::forget_texture_slots(addr as usize);
    crate::frame::test_advance();
    TEST_TOUCH.with(|t| t.set(Some(true)));
    let before = totals();
    assert_eq!(stamp_slot(sb), Stamp::Done, "next frame, refreshed");
    assert_eq!(word(sb, 6), stamped);
    let after = totals();
    assert_eq!(delta(before, after, C::Refreshed), 1);
    assert_eq!(delta(before, after, C::MissFrame), 0);
    assert!(TOUCHED.with(Cell::get) >= 1, "the residency touch happened");
    // The frame is remembered: a second lookup of it needs no touch.
    let touched = TOUCHED.with(Cell::get);
    assert_eq!(stamp_slot(sb), Stamp::Done);
    assert_eq!(TOUCHED.with(Cell::get), touched);
    assert_eq!(delta(after, totals(), C::Refreshed), 0);
    // An image gone from the residency table (touch says no): the whole stamp looks it up again.
    crate::frame::test_advance();
    TEST_TOUCH.with(|t| t.set(Some(false)));
    assert_eq!(stamp_slot(sb), Stamp::Owed, "next frame, image gone: looked up");
    super::super::tex_lazy::retire_range(sb, sb + 32);
    retire_imports(addr, addr + (1 << 16));
}

#[test]
fn the_frame_refresh_switch_and_a_retire_leave_the_whole_stamp() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    let addr = 0x72_0000_0000u64;
    let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 778;
    let (_s, sa, sb) = placed(addr, slot_no);
    assert_eq!(stamp_slot(sa), Stamp::Done);
    crate::pipeline::vulkan::forget_texture_slots(addr as usize);
    // `=0`: the next frame is a whole stamp, as before.
    crate::frame::test_advance();
    TEST_TOUCH.with(|t| t.set(Some(true)));
    TEST_REFRESH.with(|t| t.set(Some(false)));
    let before = totals();
    assert_eq!(stamp_slot(sb), Stamp::Owed);
    assert_eq!(delta(before, totals(), C::MissFrame), 1);
    assert_eq!(delta(before, totals(), C::Refreshed), 0);
    super::super::tex_lazy::retire_range(sb, sb + 32);
    // A retired key is a miss before any refresh is considered.
    TEST_REFRESH.with(|t| t.set(None));
    crate::pipeline::vulkan::test_seed_placed_slot(addr, &ResourceDesc::sampled(28, 512, 512), 0, 28, slot_no);
    assert_eq!(stamp_slot(sa), Stamp::Done);
    crate::frame::test_advance();
    crate::pipeline::vulkan::forget_texture_slots(addr as usize);
    super::super::table_shared::bump_key(addr as usize);
    let before = totals();
    assert_ne!(stamp_slot(sb), Stamp::Done, "the retire is a whole stamp");
    assert_eq!(delta(before, totals(), C::Refreshed), 0);
    super::super::tex_lazy::retire_range(sb, sb + 32);
    retire_imports(addr, addr + (1 << 16));
}

#[test]
fn a_heap_stamp_of_a_remembered_record_is_a_hit_with_the_bytes_of_a_whole_stamp() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    TEST_HEAP.with(|t| t.set(Some(true)));
    let base = 0x6d00_0000_0000u64;
    hold_import(base, 1 << 20, 3, 0xd900_0000_0000);
    let s = Slots::new(3);
    let (s0, s1, s2) = (s.at(0), s.at(1), s.at(2));
    for slot in [s0, s1, s2] {
        crate::descriptor::test_record(slot, View::Constant(base + 0x100, 0x40));
    }
    let _heap = super::super::heap_roots::tests::TestRangeGuard::new(s0, s2 + 32);
    let words = crate::descriptor::record_at(s0).expect("a record");
    // The heap scan stamps `s0` the whole way (on a thread of its own, as in a run).
    std::thread::scope(|t| {
        t.spawn(|| {
            assert_eq!(super::super::stamp::stamp_heap(s0, words, 1), Stamp::Done);
        })
        .join()
        .unwrap();
    });
    // `s1`: the same record in another heap slot, a hit; `s2`: the whole stamp, memo off.
    let before = totals();
    assert_eq!(super::super::stamp::stamp_heap(s1, words, 2), Stamp::Done);
    let after = totals();
    assert_eq!(delta(before, after, C::HeapHit), 1);
    assert_eq!(delta(before, after, C::Shared), 1);
    TEST_ON.with(|t| t.set(Some(false)));
    assert_eq!(super::super::stamp::stamp_heap(s2, words, 3), Stamp::Done);
    TEST_ON.with(|t| t.set(Some(true)));
    // SAFETY: two 32-byte slots.
    let (b1, b2) = unsafe { ((s1 as *const [u8; 32]).read(), (s2 as *const [u8; 32]).read()) };
    assert_eq!(b1, b2, "a hit leaves the bytes a whole stamp does");
    assert_eq!(addr_of(s1), 0xd900_0000_0100);
    // Off (the default): the heap scan stamps the whole way and the memo is not asked.
    TEST_HEAP.with(|t| t.set(Some(false)));
    let before = totals();
    assert_eq!(super::super::stamp::stamp_heap(s1, words, 2), Stamp::Done);
    assert_eq!(delta(before, totals(), C::HeapHit), 0);
    retire_imports(base, base + (1 << 20));
    TEST_HEAP.with(|t| t.set(None));
}
