use std::cell::RefCell;

use super::*;

const DEV: u64 = 0x6000_0000_0000;

/// A piece of the title's heap: plain memory on 32 bytes, with the fill counts the hook would tell.
struct Heap {
    mem: Vec<u8>,
    at: usize,
    counts: RefCell<Vec<(u64, u64)>>,
}

impl Heap {
    fn new(bytes: usize) -> Heap {
        let mem = vec![0x3cu8; bytes + 32];
        let at = mem.as_ptr() as usize;
        Heap { at: at.next_multiple_of(32) - at, mem, counts: RefCell::default() }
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

fn issue(a: &Area, recs: &Recs, h: &Heap, slices: &[(u32, u64)]) -> Vec<(u32, Words)> {
    let out = RefCell::new(Vec::new());
    copy_with(a, recs, slices, h, |i, w| {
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
    note(1024, &recs, (1, 7), &[(0, h.addr(0))], &h);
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
    note(256, &recs, (0, 1), &[(0, h.addr(0)), (1, h.addr(512)), (2, 0)], &h);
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
        note(256, &recs, (2, 1), &[(3, h.addr(64))], &h);
        assert_eq!(issue(&a, &recs, &h, &[(2, 1)]), [(2, vec![(3, DEV + 512)])]);
        assert_eq!(&buf[512..544], &h.bytes(64, 32)[..], "{from:#x}+{size}: the record is copied unchanged");
    }
}

#[test]
fn a_table_that_grew_is_given_back_and_another_lap_is_left_alone() {
    let _serial = crate::test_serial::lock();
    let (_buf, a) = area(256, 2);
    let recs = Recs::new(2);
    let h = Heap::new(512);
    let t = h.addr(0);
    h.table(0, 1);
    note(256, &recs, (0, 5), &[(0, t)], &h);
    assert!(issue(&a, &recs, &h, &[(0, 6), (9, 5)]).is_empty(), "another lap's slice, and one outside the ring");
    assert_eq!(issue(&a, &recs, &h, &[(0, 5)]), [(0, vec![(0, DEV)])]);
    h.table(0, 3);
    assert_eq!(issue(&a, &recs, &h, &[(0, 5)]), [(0, vec![(0, t + 0x1000_0000)])], "a list run again: the root names the title's table");
    assert!(issue(&a, &recs, &h, &[(0, 5)]).is_empty(), "and stays there");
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
    note(256, &recs, (0, 1), &[(0, h.addr(0)), (1, h.addr(128))], &h);
    assert_eq!(issue(&a, &recs, &h, &[(0, 1)]), [(0, vec![(0, DEV), (1, DEV + 128)])]);
    assert_eq!(u64_at(&buf, 16), k + 0x1000_0000, "no room is left: the record keeps the title's constants");
}

#[test]
fn only_compute_slices_are_noted_in_this_mode() {
    let on = |mode, compute| super::super::takes_in(Some(mode), compute);
    assert!(on(vk::Mode::Issue, true) && !on(vk::Mode::Issue, false));
    assert!(on(vk::Mode::Publish, true) && on(vk::Mode::Publish, false), "the older mode serves both");
}
