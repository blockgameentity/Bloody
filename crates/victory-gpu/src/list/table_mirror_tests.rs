use std::cell::Cell;

use super::*;

const TAG: [u8; 4] = VIEW_TAG.to_le_bytes();

/// A table of 32-byte slots in 32-byte-aligned memory: `Some(n)` = a record whose bytes carry `n`, `None` = zeros,
/// `Err` slot = foreign bytes (a float where a record would be).
struct Table {
    mem: Vec<u8>,
    at: usize,
}

impl Table {
    fn new(slots: &[Result<Option<u8>, ()>]) -> Table {
        let mem = vec![0u8; slots.len() * 32 + 64];
        let at = mem.as_ptr() as usize;
        let at = at.next_multiple_of(32) - at;
        let mut t = Table { mem, at };
        for (i, s) in slots.iter().enumerate() {
            let b = &mut t.mem[at + i * 32..at + i * 32 + 32];
            match s {
                Ok(Some(n)) => {
                    b[..4].copy_from_slice(&TAG);
                    b[4..].fill(*n);
                    b[16..24].copy_from_slice(&(0x5000_0000_0000u64 + u64::from(*n) * 0x1000).to_le_bytes());
                }
                Ok(None) => {}
                Err(()) => b[..12].copy_from_slice(&[0x3f, 0x80, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8]),
            }
        }
        t
    }
    fn addr(&self) -> u64 {
        self.mem.as_ptr() as u64 + self.at as u64
    }
    fn write(&mut self, slot: usize, b: u8) {
        let at = self.at + slot * 32;
        self.mem[at..at + 32].fill(b);
    }
}

fn kind_of(t: &Table) -> impl Fn(u64) -> Slot + '_ {
    let base = t.addr();
    move |j| slot_at(base + j * 32)
}

const R: Result<Option<u8>, ()> = Ok(Some(1));
const Z: Result<Option<u8>, ()> = Ok(None);
const F: Result<Option<u8>, ()> = Err(());

#[test]
fn a_table_extends_to_its_last_record_and_stops_at_foreign_data() {
    let t = Table::new(&[R, R, Z, R, Z, Z, F, R]);
    assert_eq!(extent(kind_of(&t), None, 8), Some(4), "zeros inside are kept, trailing zeros are not, the float stops the scan");
    let t = Table::new(&[R, R, R, R, R, R]);
    assert_eq!(extent(kind_of(&t), None, 6), Some(6));
    assert_eq!(extent(kind_of(&t), None, 3), Some(3), "capped by the readable slots");
    assert_eq!(extent(kind_of(&t), Some(2), 6), Some(2), "the title's own fill count says how many");
    assert_eq!(extent(kind_of(&t), Some(0), 6), None);
    assert_eq!(extent(kind_of(&t), Some(99), 6), Some(6), "a count cannot reach past what is readable");
}

#[test]
fn memory_with_no_record_in_its_first_four_slots_is_not_a_table() {
    let t = Table::new(&[F, F, Z, Z, R, R]);
    assert_eq!(extent(kind_of(&t), None, 6), None, "the stamp's own probe: a record in the first four, or nothing");
    let t = Table::new(&[Z, Z, Z, R, R]);
    assert_eq!(extent(kind_of(&t), None, 5), Some(5), "a record in slot 3 is enough");
    let t = Table::new(&[F, R, R]);
    assert_eq!(extent(kind_of(&t), None, 3), None, "foreign data first: the scan ends before any record");
}

fn area(bytes: u32, slices: usize) -> (Vec<u8>, Area) {
    let mut buf = vec![0xEEu8; slices * bytes as usize];
    let a = unsafe { Area::new(buf.as_mut_ptr() as usize, 0x6000_0000_0000, bytes) };
    (buf, a)
}

fn items(tables: &[&Table], lens: &[u32]) -> Vec<(u32, u64, u32)> {
    tables.iter().zip(lens).enumerate().map(|(i, (t, &l))| (i as u32, t.addr(), l)).collect()
}

#[test]
fn a_publish_copies_each_table_beside_its_slice_and_names_the_copies_in_root_order() {
    let (buf, a) = area(1024, 8);
    let recs = Recs::new(8);
    let (t0, t1) = (Table::new(&[R, R, R]), Table::new(&[R, R]));
    let words = publish_into(&a, &recs, (2, 7), &items(&[&t0, &t1], &[96, 64]), |_, _| 1);
    assert_eq!(words.as_slice(), &[(0, 0x6000_0000_0000 + 2 * 1024), (1, 0x6000_0000_0000 + 2 * 1024 + 192)]);
    let at = 2 * 1024;
    assert_eq!(&buf[at..at + 96], &t0.mem[t0.at..t0.at + 96], "slot words, stamped address included, are copied as they are");
    assert!(buf[at + 96..at + 160].iter().all(|&b| b == 0));
    assert_eq!(&buf[at + 192..at + 256], &t1.mem[t1.at..t1.at + 64]);
    assert!(buf[..at].iter().all(|&b| b == 0xEE) && buf[at + 320..].iter().all(|&b| b == 0xEE), "only this slice's area is written");
}

#[test]
fn a_table_that_does_not_fit_keeps_its_host_address() {
    let (_buf, a) = area(640, 4);
    let recs = Recs::new(4);
    let (big, small) = (Table::new(&[R; 12]), Table::new(&[R]));
    let words = publish_into(&a, &recs, (0, 1), &items(&[&big, &small], &[384, 32]), |_, _| 1);
    assert_eq!(words.as_slice(), &[(0, 0x6000_0000_0000), (1, 0x6000_0000_0000 + 448)]);
    let words = publish_into(&a, &recs, (1, 1), &items(&[&big, &big], &[384, 384]), |_, _| 1);
    assert_eq!(words.len(), 1, "the second 384-byte table has no room: its root word is left alone");
}

#[test]
fn a_changed_source_is_copied_again_when_the_submission_that_carries_the_slice_is_issued() {
    let (buf, a) = area(1024, 4);
    let recs = Recs::new(4);
    let stamp_gen = Cell::new(10u64);
    let mut t = Table::new(&[R, R]);
    let src = t.addr();
    publish_into(&a, &recs, (1, 3), &items(&[&t], &[64]), |s, _| if s == src { stamp_gen.get() } else { 0 });
    let copy = |buf: &Vec<u8>| buf[1024..1024 + 64].to_vec();
    assert_eq!(copy(&buf), t.mem[t.at..t.at + 64]);
    // the title writes slot 1 and the descriptor-write generation moves
    t.write(1, 0x77);
    stamp_gen.set(11);
    revalidate_with(&a, &recs, &[(1, 3)], |s, _| if s == src { stamp_gen.get() } else { 0 }, |_, _| true);
    assert_eq!(copy(&buf), t.mem[t.at..t.at + 64], "the mirror follows the title's write");
    // unchanged digest: not copied again, even if bytes moved (what a digest cannot see)
    t.write(0, 0x55);
    revalidate_with(&a, &recs, &[(1, 3)], |s, _| if s == src { stamp_gen.get() } else { 0 }, |_, _| true);
    assert_ne!(copy(&buf), t.mem[t.at..t.at + 64]);
    stamp_gen.set(12);
    revalidate_with(&a, &recs, &[(1, 3)], |s, _| if s == src { stamp_gen.get() } else { 0 }, |_, _| true);
    assert_eq!(copy(&buf), t.mem[t.at..t.at + 64]);
}

#[test]
fn a_slice_of_another_lap_or_an_unreadable_source_is_left_alone() {
    let (buf, a) = area(1024, 4);
    let recs = Recs::new(4);
    let stamp_gen = Cell::new(1u64);
    let mut t = Table::new(&[R, R]);
    let src = t.addr();
    publish_into(&a, &recs, (0, 5), &items(&[&t], &[64]), |_, _| stamp_gen.get());
    let old = buf[..64].to_vec();
    t.write(0, 0x33);
    stamp_gen.set(2);
    revalidate_with(&a, &recs, &[(0, 6)], |_, _| stamp_gen.get(), |_, _| true);
    assert_eq!(&buf[..64], old.as_slice(), "lap 6 is not the lap the record was made in");
    revalidate_with(&a, &recs, &[(0, 5)], |_, _| stamp_gen.get(), |s, _| s != src);
    assert_eq!(&buf[..64], old.as_slice(), "a source that is no longer readable is not read");
    revalidate_with(&a, &recs, &[(0, 5), (3, 5), (9, 5)], |_, _| stamp_gen.get(), |_, _| true);
    assert_eq!(&buf[..64], &t.mem[t.at..t.at + 64], "slices with no record and indices outside the ring are skipped");
}

#[test]
fn a_new_lap_forgets_the_copies_of_the_old_one() {
    let (buf, a) = area(1024, 2);
    let recs = Recs::new(2);
    let t = Table::new(&[R, R]);
    publish_into(&a, &recs, (0, 1), &items(&[&t], &[64]), |_, _| 1);
    publish_into(&a, &recs, (0, 2), &[], |_, _| 1);
    let before = buf[..64].to_vec();
    let mut t2 = Table::new(&[R, R]);
    t2.write(0, 9);
    revalidate_with(&a, &recs, &[(0, 1), (0, 2)], |_, _| 99, |_, _| true);
    assert_eq!(&buf[..64], before.as_slice(), "lap 2 has no copies; lap 1's record is gone");
}

#[test]
fn only_heap_tables_with_records_are_chosen_and_capped_by_the_area() {
    let heap = Table::new(&[R; 70]);
    let other = Table::new(&[R, R]);
    let foreign = Table::new(&[F, F, F, F]);
    let (h, o, f) = (heap.addr(), other.addr(), foreign.addr());
    let tables = [(0u32, h), (1, o), (2, f), (3, 0x20)];
    let picked = items_of(
        2048,
        &tables,
        |a| a == h || a == f,
        |a| Some(if a == h { 70 } else { 4 }),
        |_| None,
    );
    assert_eq!(picked.as_slice(), &[(0, h, 62 * 32)], "the 70-slot table is cut to the 62 an area holds ((2048 - 64) / 32); the table outside the heap, the non-table and a null root are not copied");
    let small = items_of(512, &tables[..1], |_| true, |_| Some(70), |_| None);
    assert_eq!(small.as_slice(), &[(0, h, 14 * 32)], "a 512-byte area keeps room for the zero pad: (512 - 64) / 32 slots");
    let counted = items_of(2048, &tables[..1], |_| true, |_| Some(70), |_| Some(5));
    assert_eq!(counted.as_slice(), &[(0, h, 5 * 32)]);
}
