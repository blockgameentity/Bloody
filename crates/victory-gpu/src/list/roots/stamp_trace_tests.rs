//! A small range may move into VRAM only while every table slot stamped with its old address is in the trace.
use super::trace_pending::{Dropped, SAMPLES_MOST, SLICES_MOST, Samples, add, remember};
use super::*;
use crate::phys::vram_shadow::counters;

/// Longer than `counters::LOOK_MS`.
const LOOKED: std::time::Duration = std::time::Duration::from_millis(1_050);
const RANGE: (u64, u64) = (0x6000_0000, 256);

fn sample(at: u64, (host, len): (u64, u64)) -> Sample {
    Sample { at, host, len, stamped: 0x1234_0000, record: [0; 3], root: false }
}

/// `ranges` watched for long enough: they may move.
fn watched(ranges: &[(u64, u64)]) {
    for &(start, len) in ranges {
        counters::sighted(start, len, 3_600_000);
    }
    std::thread::sleep(LOOKED);
    for &(start, len) in ranges {
        assert!(counters::may_move(start, len));
    }
}

#[test]
fn a_full_trace_stops_every_move_until_new_lists_were_looked_at() {
    let _serial = crate::test_serial::lock();
    watched(&[RANGE]);
    // More slices than the ring has: past any limit of the trace.
    for i in 0..=65_536u32 {
        remember((i, 1), &[sample(0x1000, RANGE)]);
    }
    let whole = PENDING.lock().len() == 65_537;
    assert!(whole || !counters::may_move(RANGE.0, RANGE.1), "samples were dropped and the range may still move");
    std::thread::sleep(LOOKED);
    assert!(counters::may_move(RANGE.0, RANGE.1), "delayed, not refused for good");
}

#[test]
fn a_full_slice_stops_the_moves_of_the_ranges_it_dropped() {
    let _serial = crate::test_serial::lock();
    let other = (0x6100_0000, 64);
    watched(&[RANGE, other]);
    let n = 1_000;
    for i in 0..n {
        remember((7, 1), &[sample(0x1000 + i * 32, RANGE)]);
    }
    let whole = PENDING.lock()[&(7, 1)].len() as u64 == n;
    assert!(whole || !counters::may_move(RANGE.0, RANGE.1), "samples were dropped and the range may still move");
    assert!(counters::may_move(other.0, other.1), "nothing of this one was dropped");
}

#[test]
fn nothing_is_dropped_while_a_move_is_held() {
    let mut p = Samples::default();
    for i in 0..SLICES_MOST as u32 {
        assert_eq!(add(&mut p, (i, 1), vec![sample(1, RANGE)], false), Dropped::Nothing);
    }
    assert_eq!(add(&mut p, (0, 2), vec![sample(1, RANGE)], true), Dropped::Nothing);
    assert_eq!(p.len(), SLICES_MOST + 1);
    for i in 0..=SAMPLES_MOST as u64 {
        assert_eq!(add(&mut p, (0, 2), vec![sample(1 + i, RANGE)], true), Dropped::Nothing);
    }
    assert_eq!(p[&(0, 2)].len(), SAMPLES_MOST + 1);
    assert_eq!(add(&mut p, (0, 2), vec![sample(0, RANGE)], false), Dropped::From(0));
    // Stamped again: the last stamp counts.
    assert_eq!(add(&mut p, (0, 2), vec![Sample { stamped: 9, ..sample(1, RANGE) }], false), Dropped::Nothing);
    assert_eq!(p[&(0, 2)][0].stamped, 9);
    assert_eq!(add(&mut p, (0, 3), vec![sample(1, RANGE)], false), Dropped::All);
    assert_eq!(p.len(), 1);
}

#[repr(C, align(64))]
struct Table([[u32; 8]; 8]);

/// `list` with a one-view table over [`RANGE`], stamped with `size` bytes at the old address, flushed for a draw or a
/// dispatch. Returns the slot's address.
fn flush_table(list: usize, compute: bool, size: u32) -> u64 {
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
    let list = list as crate::object::This;
    super::super::clear_list(list);
    let table: &'static mut Table = Box::leak(Box::new(Table([[0; 8]; 8])));
    let at = table.0.as_mut_ptr() as u64;
    crate::descriptor::test_record(at, crate::descriptor::View::Constant(RANGE.0, RANGE.1 as u32));
    super::super::set_for(list, compute, 1, at, true);
    // `set_for` stamps the table, or for a dispatch the first flush does (`owed`).
    super::super::flush_if_dirty(list, compute);
    // What a stamp over an import leaves (a test has no device).
    // SAFETY: the leaked table is this test's alone.
    unsafe { (at as *mut u32).add(3).cast::<[u32; 3]>().write([size, 0x1234_0000, 0]) };
    super::super::flush_if_dirty(list, compute);
    at
}

fn traced(at: u64) -> bool {
    PENDING.lock().values().flatten().any(|s| s.at == at && s.stamped == 0x1234_0000)
}

#[test]
fn a_draws_table_is_in_the_trace_as_a_dispatchs_is() {
    let _serial = crate::test_serial::lock();
    counters::sighted(RANGE.0, RANGE.1, 3_600_000);
    assert!(traced(flush_table(0x5a10, true, RANGE.1 as u32)), "compute");
    assert!(traced(flush_table(0x5a20, false, RANGE.1 as u32)), "graphics");
}

#[test]
fn a_cut_stamp_cannot_be_repaired_and_stops_the_move() {
    let _serial = crate::test_serial::lock();
    watched(&[RANGE]);
    let at = flush_table(0x5a30, true, 128);
    assert!(!traced(at));
    assert!(!counters::may_move(RANGE.0, RANGE.1));
}

#[test]
fn an_armed_trace_waits_for_tables_stamped_late() {
    use crate::list::stamp_late;
    let _serial = crate::test_serial::lock();
    crate::list::table_shared::TEST_ON.with(|t| t.set(true));
    stamp_late::TEST_ON.with(|t| t.set(Some(true)));
    stamp_late::queue::HOLD.store(true, std::sync::atomic::Ordering::SeqCst);
    counters::sighted(RANGE.0, RANGE.1, 3_600_000);
    for (list, compute) in [(0x5a40, true), (0x5a50, false)] {
        let (queued, waits) = (stamp_late::counter("queued"), stamp_late::counter("wait.trace"));
        assert!(traced(flush_table(list, compute, RANGE.1 as u32)), "compute {compute}");
        assert!(stamp_late::counter("queued") > queued);
        assert!(stamp_late::counter("wait.trace") > waits, "compute {compute}");
        assert!(!stamp_late::waiting());
    }
    stamp_late::queue::HOLD.store(false, std::sync::atomic::Ordering::SeqCst);
    stamp_late::TEST_ON.with(|t| t.set(None));
    crate::list::table_shared::TEST_ON.with(|t| t.set(false));
}

/// A large range of real memory: the first flush of a process logs what its roots hold.
fn real_range() -> (u64, u64) {
    let all: &'static mut [u8] = Box::leak(vec![0; (1 << 20) + 0x1_0000].into_boxed_slice());
    ((all.as_ptr() as u64).next_multiple_of(0x1_0000), 1 << 20)
}

/// A list recorded before a large range moves, issued after it: whole way from the flush to the submission, without a device.
/// Its table's view, a root pointer into the range and a copy onto it are read back as the GPU would find them.
fn late_list(list: usize, range: (u64, u64), off: bool) -> (u64, Vec<(u32, (u32, u64))>, (u64, u64)) {
    use crate::phys::vram_shadow::{args, large_move};
    use victory_vulkan::stream::{Command, Stream, handles};
    const HOST: u64 = 0x1234_0000;
    let _off = large_move::tests::Off::new(off);
    large_move::tests::begin_look(range.0, range.1);

    // Recording.
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
    let this = list as crate::object::This;
    super::super::clear_list(this);
    let table: &'static mut Table = Box::leak(Box::new(Table([[0; 8]; 8])));
    let at = table.0.as_mut_ptr() as u64;
    crate::resource::hold_import_at(at, 256, 3, 0x7700_0000, 0);
    crate::descriptor::test_record(at, crate::descriptor::View::Constant(range.0, range.1 as u32));
    super::super::set_for(this, true, 1, at, true);
    super::super::set_for(this, true, 2, range.0 + 0x100, false);
    super::super::flush_if_dirty(this, true);
    // SAFETY: the leaked table is this test's alone.
    unsafe { (at as *mut u32).add(3).cast::<[u32; 3]>().write([range.1 as u32, HOST as u32, 0]) };
    super::super::flush_if_dirty(this, true);
    let slices: Vec<Slice> = PENDING.lock().iter().filter(|(_, v)| v.iter().any(|s| s.at == at || s.root && s.host == range.0 + 0x100)).map(|(k, _)| *k).collect();
    let roots: Vec<(Slice, Sample)> = slices.iter().flat_map(|k| PENDING.lock()[k].clone().into_iter().map(move |s| (*k, s))).filter(|(_, s)| s.root).collect();
    let mut streams = vec![Stream::from_commands(vec![Command::CopyBuffer {
        src: handles::buffer(9),
        src_offset: 0,
        dst: handles::buffer(5),
        dst_offset: 0x40,
        size: 4096,
    }])];
    args::note_place((5, 0x40), range.0 + 0x40, 4096);

    large_move::tests::finish_move(range.0, range.1, 8, 0x9900_0000);

    // Issue.
    let named = args::named(&streams);
    let issuing = before_submit(&slices, |s, e| named.touches(s, e));
    named.repair(&mut streams);
    drop(issuing);
    let words = root_words(&roots).collect();
    *large_move::stand_in::SHADOW.lock() = None;
    // SAFETY: as above.
    let stamped = unsafe { ((at + 16) as *const u64).read() };
    let Command::CopyBuffer { dst, dst_offset, .. } = &streams[0].commands()[0] else { panic!() };
    (stamped, words, (handles::buffer_raw(*dst), *dst_offset))
}

#[test]
fn a_list_recorded_before_a_large_move_writes_the_shadow() {
    let _serial = crate::test_serial::lock();
    let (slot, roots, copy) = late_list(0x5a60, real_range(), false);
    assert_eq!(slot, 0x9900_0000, "the table's view");
    assert!(!roots.is_empty() && roots.iter().all(|(_, w)| *w == (2, 0x9900_0100)), "the root pointer: {roots:x?}");
    assert_eq!(copy, (8, 0x40), "the copy");
}

#[test]
fn without_the_repair_it_writes_the_host_copy() {
    let _serial = crate::test_serial::lock();
    let (slot, roots, copy) = late_list(0x5a70, real_range(), true);
    assert_eq!((slot, roots.len(), copy), (0x1234_0000, 0, (5, 0x40)));
}
