use super::*;
use std::sync::Arc;

const PAGE: u64 = 64 << 10;
const CHUNK: u64 = 256 << 20;

fn run(va: u64, backing: u64, offset: u64, len: u64) -> PhysRun {
    PhysRun { va, offset, len, backing, fd: -1, size: 8 * CHUNK, keep: Arc::new(()) }
}

fn lookup(runs: Vec<PhysRun>) -> impl Fn(u64) -> Option<PhysRun> {
    move |a| runs.iter().find(|r| a >= r.va && a < r.va + r.len).cloned()
}

#[test]
fn a_view_inside_one_run_and_chunk_is_whole() {
    let l = lookup(vec![run(0x1000_0000, 1, 3 * CHUNK + PAGE, 64 << 20)]);
    let segs = segs_in(&l, 0x1000_0000 + 8 * PAGE, 50 << 20).unwrap();
    assert_eq!(segs.len(), 1);
    assert_eq!(verdict(&segs, CHUNK), Verdict::Whole);
}

/// The b15/b17 `CS_MaterialTiles` shape: 50 MiB in title VA over backing pages that jump.
#[test]
fn a_view_over_scattered_backing_pages_is_a_seam_naming_every_chunk() {
    let va = 0xf0_92e0_0000u64;
    let l = lookup(vec![
        run(va, 1, 0x35_0000, 0x35_0000),
        run(va + 0x35_0000, 1, 5 * CHUNK + PAGE, 0x300_0000 - 0x35_0000),
        run(va + 0x300_0000, 2, 0, 0x200_0000),
    ]);
    let segs = segs_in(&l, va, 0x320_0000).unwrap();
    assert_eq!(segs.len(), 3);
    assert_eq!(verdict(&segs, CHUNK), Verdict::Seamed(vec![(1, 0), (1, 5 * CHUNK), (2, 0)]));
}

/// Backing-contiguous but across a chunk edge: two chunk buffers, two device addresses.
#[test]
fn a_contiguous_view_across_a_chunk_edge_is_a_seam() {
    let l = lookup(vec![run(0x2000_0000, 7, CHUNK - 4 * PAGE, 8 * PAGE)]);
    let segs = segs_in(&l, 0x2000_0000, 8 * PAGE).unwrap();
    assert_eq!(verdict(&segs, CHUNK), Verdict::Seamed(vec![(7, 0), (7, CHUNK)]));
    // Ending exactly at the edge is still one chunk.
    let segs = segs_in(&l, 0x2000_0000, 4 * PAGE).unwrap();
    assert_eq!(verdict(&segs, CHUNK), Verdict::Whole);
}

#[test]
fn two_runs_that_continue_in_the_backing_are_whole_and_a_hole_ends_the_walk() {
    let l = lookup(vec![run(0x3000_0000, 4, 0, 2 * PAGE), run(0x3000_0000 + 2 * PAGE, 4, 2 * PAGE, 2 * PAGE)]);
    assert_eq!(verdict(&segs_in(&l, 0x3000_0000, 4 * PAGE).unwrap(), CHUNK), Verdict::Whole);
    // Past the last run nothing shows pages: the walk stops, the part found decides.
    assert_eq!(segs_in(&l, 0x3000_0000, 64 * PAGE).unwrap().len(), 2);
    assert!(segs_in(&l, 0x9000_0000, PAGE).unwrap().is_empty());
    assert_eq!(verdict(&[], CHUNK), Verdict::Whole);
}

#[test]
fn more_runs_than_the_cap_is_refused_not_walked_forever() {
    let runs: Vec<PhysRun> = (0..5000).map(|i| run(0x4000_0000 + i * PAGE, 1, i * 2 * PAGE, PAGE)).collect();
    let l = lookup(runs);
    assert!(segs_in(&l, 0x4000_0000, 5000 * PAGE).is_none());
}

/// The model of the fix: the seamed view's chunks are host for the run, so the placement is one
/// host span import and the view keeps its whole length (the cut at the window jump is gone).
#[test]
fn a_seamed_view_gets_full_room_once_its_chunks_are_host() {
    let _serial = crate::test_serial::lock();
    let (va, dev) = (0x6700_0000_0000u64, 0xd800_0000_0000u64);
    let w = PAGE;
    // Before: two windows of two chunk buffers whose device addresses jump = cut at the first.
    crate::resource::hold_import_at(va, w, 5, dev, 0);
    crate::resource::hold_import_at(va + w, w, 6, dev + 0x4000_0000, 0);
    assert_eq!(crate::resource::device_room(va), Some(w));
    assert_eq!(crate::list::stamp_room::stamped_len(Some(va), dev, (2 * w) as u32), w as u32);
    crate::resource::retire_imports(va, va + 2 * w);
    // The verdict names both chunks; they are marked host (nothing is made there again) ...
    let l = lookup(vec![run(va, 1, CHUNK - w, w), run(va + w, 1, CHUNK + 3 * PAGE, w)]);
    let Verdict::Seamed(keys) = verdict(&segs_in(&l, va, 2 * w).unwrap(), CHUNK) else { panic!("seam expected") };
    assert_eq!(keys, vec![(1, 0), (1, CHUNK)]);
    let mut book = victory_devmem::vram::Book::<()>::default();
    for &(b, s) in &keys {
        book.mark_host(b, s, CHUNK);
    }
    assert!(book.is_host(1, 0, CHUNK) && book.is_host(1, CHUNK, 1));
    assert!(!book.is_host(1, 2 * CHUNK, CHUNK) && !book.is_host(2, 0, CHUNK));
    // ... and the host path holds the span as one import: full room.
    crate::resource::hold_import_at(va, 2 * w, 9, dev + 0x8000_0000, 0);
    assert_eq!(crate::resource::device_room(va), Some(2 * w));
    assert_eq!(crate::list::stamp_room::stamped_len(Some(va), dev + 0x8000_0000, (2 * w) as u32), (2 * w) as u32);
    crate::resource::retire_imports(va, va + 2 * w);
}

#[test]
fn marking_enters_the_shared_book_once_and_demote_without_a_chunk_is_a_noop() {
    let _serial = crate::test_serial::lock();
    assert_eq!(act(&[(41, 0), (41, CHUNK)], CHUNK, Mode::Mark), (2, 0));
    assert_eq!(act(&[(41, 0)], CHUNK, Mode::Mark), (0, 0), "already host");
    assert_eq!(act(&[(42, 0)], CHUNK, Mode::Demote), (1, 0), "marked, no chunk to bring home");
    assert!(super::super::vram::BOOK.lock().is_host(42, 0, 1));
}
