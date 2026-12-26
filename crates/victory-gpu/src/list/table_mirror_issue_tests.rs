use std::cell::RefCell;

use super::*;

const DEV: u64 = 0x6000_0000_0000;

const TEXTURE: u32 = 0x7e87;

/// A piece of the title's heap: plain memory on 32 bytes, with the fill counts the hook would tell.
struct Heap {
    mem: Vec<u8>,
    at: usize,
    counts: RefCell<Vec<(u64, u64)>>,
    /// Ranges a GPU command writes.
    written: Vec<(u64, u64)>,
    /// The same as the live books say it.
    writes: Window,
    /// Ranges whose newest bytes are in video memory.
    away: Vec<(u64, u64)>,
}

impl Heap {
    fn new(bytes: usize) -> Heap {
        let mem = vec![0x3cu8; bytes + 32];
        let at = mem.as_ptr() as usize;
        Heap { at: at.next_multiple_of(32) - at, mem, counts: RefCell::default(), written: Vec::new(), writes: Window::default(), away: Vec::new() }
    }
    fn addr(&self, off: usize) -> u64 {
        (self.mem.as_ptr() as usize + self.at + off) as u64
    }
    fn bytes(&mut self, off: usize, n: usize) -> &mut [u8] {
        &mut self.mem[self.at + off..][..n]
    }
    fn table(&self, off: usize, slots: u64) {
        let at = self.addr(off);
        self.counts.borrow_mut().retain(|c| c.0 != at);
        self.counts.borrow_mut().push((at, slots));
    }
    /// A stamped constant view of `size` bytes at `from`.
    fn cbv(&mut self, off: usize, from: u64, size: u32) {
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[from as u32, (from >> 32) as u32, size, 0], self.addr(off));
        self.bytes(off + 12, 4).copy_from_slice(&size.to_le_bytes());
        self.bytes(off + 16, 8).copy_from_slice(&(from + 0x1000_0000).to_le_bytes());
    }
}

impl Source for Heap {
    fn in_heap(&self, addr: u64, len: u32) -> bool {
        self.holds(addr, len)
    }
    fn gpu_writes(&self, addr: u64, len: u32, table: bool) -> Hit {
        if self.written.iter().any(|w| w.0 < addr + u64::from(len) && addr < w.1) {
            return Hit::Any;
        }
        self.writes.recorded(addr, u64::from(len), table.then_some(1))
    }
    fn elsewhere(&self, addr: u64, len: u32) -> bool {
        self.away.iter().any(|w| w.0 < addr + u64::from(len) && addr < w.1)
    }
    /// Here a texture's record is one whose second word says so.
    fn is_texture(&self, words: [u32; 3]) -> bool {
        words[1] == TEXTURE
    }
    fn holds(&self, addr: u64, len: u32) -> bool {
        addr >= self.addr(0) && addr + u64::from(len) <= self.mem.as_ptr() as u64 + self.mem.len() as u64
    }
    fn count(&self, table: u64) -> Option<u64> {
        self.counts.borrow().iter().find(|c| c.0 == table).map(|c| c.1)
    }
    fn device(&self, table: u64) -> u64 {
        table + 0x1000_0000
    }
}

fn area(bytes: u32, slices: usize) -> (Vec<u8>, Area) {
    let mut buf = vec![0xEEu8; slices * bytes as usize];
    // SAFETY: the tests name only the first `slices` slices.
    let a = unsafe { Area::new(buf.as_mut_ptr() as usize, DEV, bytes) };
    (buf, a)
}

type Words = Vec<(u32, u64)>;

/// A submission of its own.
fn issue(a: &Area, recs: &Recs, h: &Heap, slices: &[(u32, u64)]) -> Vec<(u32, Words)> {
    static SERIAL: AtomicU64 = AtomicU64::new(1);
    pass(a, recs, h, slices, SERIAL.fetch_add(1, Relaxed), false, &|| true)
}

fn pass(a: &Area, recs: &Recs, h: &Heap, slices: &[(u32, u64)], serial: u64, again: bool, budget: &dyn Fn() -> bool) -> Vec<(u32, Words)> {
    let out = RefCell::new(Vec::new());
    copy_with(a, recs, slices, h, &Run { serial, again, budget }, |i, w| {
        out.borrow_mut().push((i, w.to_vec()));
        true
    });
    out.into_inner()
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

#[test]
fn a_table_and_its_constants_are_copied_as_they_are_at_the_issue() {
    let _serial = crate::test_serial::lock();
    let (buf, a) = area(1024, 4);
    let recs = Recs::new(4);
    let mut h = Heap::new(1024);
    let k = h.addr(256);
    h.cbv(0, k, 40);
    h.table(0, 2);
    note(1024, &recs, (1, 7), &[(0, h.addr(0))], false, &h);
    assert!(buf.iter().all(|&b| b == 0xEE), "a publish copies nothing");
    // Raw writes after the publish, which no hook sees.
    h.bytes(256, 40).fill(0x77);
    h.bytes(32, 32).fill(0x11);
    let words = issue(&a, &recs, &h, &[(0, 7), (1, 7)]);
    assert_eq!(words, [(1, vec![(0, DEV + 1024)])], "only the slice with a table is patched");
    let own = &buf[1024..2048];
    assert_eq!(u64_at(own, 16), DEV + 1024 + 128, "the record names the copied constants");
    assert_eq!(&own[..16], &h.bytes(0, 16)[..], "tag, view and size stay");
    assert!(own[32..64].iter().all(|&b| b == 0x11) && own[64..128].iter().all(|&b| b == 0), "slot 1, then the zero pad");
    assert!(own[128..168].iter().all(|&b| b == 0x77) && own[168..176].iter().all(|&b| b == 0), "the constants, filled to a row");
    assert!(own[176..].iter().all(|&b| b == 0xEE) && buf[..1024].iter().all(|&b| b == 0xEE));
}

#[test]
fn what_cannot_be_copied_whole_keeps_its_address() {
    let _serial = crate::test_serial::lock();
    let (buf, a) = area(256, 4);
    let recs = Recs::new(4);
    let mut h = Heap::new(4096);
    h.table(0, 7);
    note(256, &recs, (0, 1), &[(0, h.addr(0)), (1, h.addr(512)), (2, 0)], false, &h);
    assert!(issue(&a, &recs, &h, &[(0, 1)]).is_empty(), "7 slots and the pad pass 256 bytes; 512 has no count");
    assert!(buf.iter().all(|&b| b == 0xEE));
    // Constants outside the heap, too large, off a row, without room, and a record the stamp refused.
    let inside = h.addr(1024);
    for (from, size, stamp) in [(0x5000, 32, true), (inside, 528, true), (inside + 8, 32, true), (inside, 144, true), (inside, 32, false)] {
        h.cbv(64, from, size);
        if !stamp {
            h.bytes(64 + 12, 12).fill(0);
        }
        h.table(64, 1);
        note(256, &recs, (2, 1), &[(3, h.addr(64))], false, &h);
        assert_eq!(issue(&a, &recs, &h, &[(2, 1)]), [(2, vec![(3, DEV + 512)])]);
        assert_eq!(&buf[512..544], &h.bytes(64, 32)[..], "{from:#x}+{size}: the record is copied unchanged");
    }
}

#[test]
fn a_table_that_grew_or_whose_fill_is_forgotten_is_never_copied() {
    let _serial = crate::test_serial::lock();
    let (buf, a) = area(256, 2);
    let recs = Recs::new(2);
    let h = Heap::new(512);
    let t = h.addr(0);
    h.table(0, 1);
    note(256, &recs, (0, 5), &[(0, t)], false, &h);
    assert!(issue(&a, &recs, &h, &[(0, 6), (9, 5)]).is_empty(), "another lap's slice, and one outside the ring");
    h.table(0, 3);
    assert!(issue(&a, &recs, &h, &[(0, 5)]).is_empty());
    note(256, &recs, (1, 5), &[(0, t)], false, &h);
    h.counts.borrow_mut().clear();
    assert!(issue(&a, &recs, &h, &[(1, 5)]).is_empty());
    assert!(buf.iter().all(|&b| b == 0xEE));
}

#[test]
fn a_list_run_again_gets_its_own_table_back_and_the_copy_is_not_touched() {
    let _serial = crate::test_serial::lock();
    let (buf, a) = area(256, 1);
    let recs = Recs::new(1);
    let mut h = Heap::new(512);
    let t = h.addr(0);
    h.table(0, 1);
    note(256, &recs, (0, 5), &[(0, t)], false, &h);
    // Twice in one submission: one copy.
    assert_eq!(issue(&a, &recs, &h, &[(0, 5), (0, 5)]), [(0, vec![(0, DEV)])]);
    let first = buf.clone();
    h.bytes(0, 32).fill(0x99);
    assert_eq!(issue(&a, &recs, &h, &[(0, 5)]), [(0, vec![(0, t + 0x1000_0000)])]);
    assert_eq!(buf, first, "the first submission may still read it");
    assert!(issue(&a, &recs, &h, &[(0, 5)]).is_empty(), "and it stays there");
}

#[test]
fn a_second_pass_of_the_same_submission_copies_what_the_first_one_moved() {
    let _serial = crate::test_serial::lock();
    let (buf, a) = area(256, 3);
    let recs = Recs::new(3);
    let mut h = Heap::new(512);
    for (i, off) in [(0u32, 0usize), (1, 128), (2, 0)] {
        h.table(off, 1);
        note(256, &recs, (i, 1), &[(0, h.addr(off))], true, &h);
    }
    let all = [(0, 1), (1, 1), (2, 1)];
    let left = std::cell::Cell::new(1);
    let one = || left.replace(0) != 0;
    assert_eq!(pass(&a, &recs, &h, &all, 9, false, &one), [(0, vec![(0, DEV)])], "the budget holds one draw");
    h.bytes(0, 32).fill(0x55);
    assert_eq!(pass(&a, &recs, &h, &all, 9, true, &one), [(0, vec![(0, DEV)])], "no budget is asked for it again");
    assert!(buf[..32].iter().all(|&b| b == 0x55), "the renewed stamp is in the copy");
    // What may not be copied by now goes back.
    h.table(0, 2);
    assert_eq!(pass(&a, &recs, &h, &all, 9, true, &one), [(0, vec![(0, h.addr(0) + 0x1000_0000)])]);
}

#[test]
fn slices_of_one_submission_share_a_copy() {
    let _serial = crate::test_serial::lock();
    let (buf, a) = area(256, 4);
    let recs = Recs::new(4);
    let h = Heap::new(1024);
    h.table(0, 1);
    h.table(128, 1);
    note(256, &recs, (0, 1), &[(0, h.addr(0))], true, &h);
    note(256, &recs, (1, 1), &[(2, h.addr(0)), (3, h.addr(128))], true, &h);
    note(256, &recs, (2, 1), &[(0, h.addr(0))], false, &h);
    assert_eq!(
        issue(&a, &recs, &h, &[(0, 1), (1, 1)]),
        [(0, vec![(0, DEV)]), (1, vec![(2, DEV), (3, DEV + 256)])],
        "the second slice's area holds only what is new"
    );
    assert!(buf[256 + 128..].iter().all(|&b| b == 0xEE));
    assert_eq!(issue(&a, &recs, &h, &[(2, 1)]), [(2, vec![(0, DEV + 512)])], "another submission makes its own");
}

#[test]
fn what_the_gpu_may_write_stays_in_place() {
    let _serial = crate::test_serial::lock();
    let (buf, a) = area(256, 2);
    let recs = Recs::new(2);
    let mut h = Heap::new(1024);
    let k = h.addr(512);
    h.cbv(0, k, 32);
    h.table(0, 1);
    note(256, &recs, (0, 1), &[(0, h.addr(0))], false, &h);
    note(256, &recs, (1, 1), &[(0, h.addr(0))], false, &h);
    h.written = vec![(k + 31, k + 32)];
    assert_eq!(issue(&a, &recs, &h, &[(0, 1)]), [(0, vec![(0, DEV)])]);
    assert_eq!(u64_at(&buf, 16), k + 0x1000_0000, "the copied record names the title's constants");
    h.written = vec![(h.addr(0), h.addr(1))];
    assert!(issue(&a, &recs, &h, &[(1, 1)]).is_empty());
}

/// w353: the title's tables, constants and indirect arguments lie side by side in one pool, and one view covers it all.
#[test]
fn tables_beside_arguments_the_gpu_writes_are_copied_and_the_arguments_are_not() {
    use crate::gpu_writes::{program::How, uses::window};
    let _serial = crate::test_serial::lock();
    let (buf, a) = area(256, 4);
    let recs = Recs::new(4);
    let mut h = Heap::new(4096);
    // Slice 0: a table of plain constants. Slice 1: a table whose record names the arguments. Slice 2: a "table" that is the arguments.
    let (args, plain) = (h.addr(2048), h.addr(1024));
    h.cbv(0, plain, 32);
    h.table(0, 1);
    h.cbv(64, args, 32);
    h.table(64, 1);
    h.table(2048, 1);
    // Each step is a new lap of the ring: a slice sent twice is not copied again.
    let step = |h: &Heap, lap: u64| {
        for (i, at) in [0, 64, 2048].into_iter().enumerate() {
            note(256, &recs, (i as u32, lap), &[(0, h.addr(at))], false, h);
        }
        issue(&a, &recs, h, &[(0, lap), (1, lap), (2, lap)])
    };
    // The range the program writes is known: only what overlaps it stays.
    h.writes = window(&[(args, 64, How::Any)], false);
    assert_eq!(step(&h, 1), [(0, vec![(0, DEV)]), (1, vec![(0, DEV + 256)])]);
    assert_eq!(u64_at(&buf, 16), DEV + 128, "constants no command writes are copied too");
    assert_eq!(u64_at(&buf, 256 + 16), args + 0x1000_0000, "the arguments are read where the GPU writes them");
    // The view of the whole pool, with single dwords at offsets nobody knows: nothing by default.
    let pool = [(h.addr(0), 4096, How::Dwords)];
    h.writes = window(&pool, false);
    assert!(step(&h, 2).is_empty());
    // With the switch tables are copied, and no constants.
    h.writes = window(&pool, true);
    assert_eq!(step(&h, 3), [(0, vec![(0, DEV)]), (1, vec![(0, DEV + 256)]), (2, vec![(0, DEV + 512)])]);
    assert_eq!((u64_at(&buf, 16), u64_at(&buf, 256 + 16)), (plain + 0x1000_0000, args + 0x1000_0000));
    // A program that may store whole records there leaves all in place.
    h.writes = window(&[(h.addr(0), 4096, How::Any)], true);
    assert!(step(&h, 4).is_empty());
}

#[test]
fn what_lives_in_video_memory_stays_in_place() {
    let _serial = crate::test_serial::lock();
    let (buf, a) = area(256, 2);
    let recs = Recs::new(2);
    let mut h = Heap::new(1024);
    let k = h.addr(512);
    h.cbv(0, k, 32);
    h.table(0, 1);
    note(256, &recs, (0, 1), &[(0, h.addr(0))], false, &h);
    note(256, &recs, (1, 1), &[(0, h.addr(0))], false, &h);
    h.away = vec![(k, k + 1)];
    assert_eq!(issue(&a, &recs, &h, &[(0, 1)]), [(0, vec![(0, DEV)])]);
    assert_eq!(u64_at(&buf, 16), k + 0x1000_0000);
    h.away = vec![(h.addr(0), h.addr(1))];
    assert!(issue(&a, &recs, &h, &[(1, 1)]).is_empty());
}

#[test]
fn a_table_with_a_texture_still_owed_stays_in_place() {
    let _serial = crate::test_serial::lock();
    let (_buf, a) = area(256, 2);
    let recs = Recs::new(2);
    let mut h = Heap::new(512);
    h.table(0, 2);
    h.bytes(32 + 4, 4).copy_from_slice(&TEXTURE.to_le_bytes());
    h.bytes(32 + 24, 4).fill(0);
    note(256, &recs, (0, 1), &[(0, h.addr(0))], false, &h);
    note(256, &recs, (1, 1), &[(0, h.addr(0))], false, &h);
    assert!(issue(&a, &recs, &h, &[(0, 1)]).is_empty());
    h.bytes(32 + 24, 4).fill(1);
    assert_eq!(issue(&a, &recs, &h, &[(1, 1)]).len(), 1, "made: copied");
}

#[test]
fn a_slice_noted_with_the_switch_off_is_never_patched() {
    use victory_core::ab::live::{Live as Switch, latch, set};
    let _serial = crate::test_serial::lock();
    let (buf, a) = area(256, 1);
    let recs = Recs::new(1);
    let h = Heap::new(512);
    h.table(0, 1);
    let tables = [(0, h.addr(0))];
    let flip = |on| {
        set(Switch::TableMirror, on);
        latch();
    };
    // Its place holds a table of the same lap already: that must go too.
    note(256, &recs, (0, 1), wanted(&tables), true, &h);
    flip(Some(0));
    note(256, &recs, (0, 1), wanted(&tables), true, &h);
    flip(None);
    assert!(issue(&a, &recs, &h, &[(0, 1)]).is_empty(), "though the switch is back on at the issue");
    assert!(pass(&a, &recs, &h, &[(0, 1)], 1 << 40, true, &|| true).is_empty());
    assert!(buf.iter().all(|&b| b == 0xEE));
    note(256, &recs, (0, 2), wanted(&tables), true, &h);
    assert_eq!(issue(&a, &recs, &h, &[(0, 2)]).len(), 1, "the base arm copies");
}

#[test]
fn the_budget_counts_a_frame() {
    let b = Budget(AtomicU64::new(0));
    assert!(b.take(7, 2) && b.take(7, 2) && !b.take(7, 2));
    assert!(b.take(8, 2) && !b.take(9, 0));
}

#[test]
fn two_tables_take_the_area_before_any_constants() {
    let _serial = crate::test_serial::lock();
    let (buf, a) = area(256, 1);
    let recs = Recs::new(1);
    let mut h = Heap::new(1024);
    let k = h.addr(512);
    h.cbv(0, k, 64);
    h.table(0, 1);
    h.table(128, 1);
    note(256, &recs, (0, 1), &[(0, h.addr(0)), (1, h.addr(128))], false, &h);
    assert_eq!(issue(&a, &recs, &h, &[(0, 1)]), [(0, vec![(0, DEV), (1, DEV + 128)])]);
    assert_eq!(u64_at(&buf, 16), k + 0x1000_0000, "no room is left: the record keeps the title's constants");
}

#[test]
fn draws_are_noted_by_issue_all_only() {
    let on = |mode, compute| super::super::takes_in(Some(mode), compute);
    assert!(on(vk::Mode::Issue, true) && !on(vk::Mode::Issue, false));
    for mode in [vk::Mode::IssueAll, vk::Mode::Publish] {
        assert!(on(mode, true) && on(mode, false));
    }
}
