//! Windows halves that need no executor: GetWriteWatch as the dirty source, the Backing's release,
//! and the park through WaitOnAddress.
#![cfg(windows)]

use std::collections::BTreeSet;

use victory_devmem::GRANULE;
use victory_devmem::dirty::Dirty;
use victory_devmem::winmem::{self, Backing};

#[test]
fn getwritewatch_marks_the_written_granules_and_a_rescan_is_clean() {
    let len = 4 * GRANULE;
    let a = winmem::alloc_write_watch(len).unwrap();
    // SAFETY: our allocation.
    unsafe { std::ptr::write_bytes(a as *mut u8, 1, len as usize) };
    let mut d = Dirty::new().unwrap();
    let views = [(a, len)];
    let (first, failed) = d.written(a, &views);
    assert_eq!((first.len(), failed), (0, 0), "arming makes everything clean, however dirty it was");
    // SAFETY: inside the allocation.
    unsafe {
        *(a as *mut u8).add(GRANULE as usize + 5) = 9; // granule 1
        *(a as *mut u8).add(3 * GRANULE as usize + 4096) = 9; // granule 3, second page
    }
    let (got, failed) = d.written(a, &views);
    let n = a / GRANULE;
    assert_eq!((got, failed), (BTreeSet::from([n + 1, n + 3]), 0));
    assert!(d.written(a, &views).0.is_empty(), "the scan re-armed the pages");
    // A burst larger than the scan buffer (4096 pages) is not cut short.
    let big = winmem::alloc_write_watch(32 << 20).unwrap();
    let bv = [(big, 32 << 20)];
    d.written(big, &bv);
    for p in (0..(32u64 << 20)).step_by(4096) {
        // SAFETY: inside the allocation.
        unsafe { *((big + p) as *mut u8) = 1 };
    }
    assert_eq!(d.written(big, &bv).0.len(), 32 << 20 >> 16, "all 8192 pages (512 granules) seen across two buffer fills");
    winmem::free(a);
    winmem::free(big);
}

#[test]
fn memory_that_is_not_write_watch_is_reported_failed_not_clean() {
    let b = Backing::new(2, 1).unwrap(); // section views have no write-watch bit
    let mut d = Dirty::new().unwrap();
    let (got, failed) = d.written(b.view(0), &[(b.view(0), 2 * GRANULE)]);
    assert!(got.is_empty());
    assert_eq!(failed, 1, "silence must not be trusted here");
}

#[test]
fn release_frees_the_granule_in_every_view_and_restore_gives_fresh_zero_pages() {
    let b = Backing::new(8, 3).unwrap();
    let (t, alias, side) = (b.view(0), b.view(1), b.view(2));
    // SAFETY: resident views.
    unsafe { std::ptr::write_bytes((t + 2 * GRANULE) as *mut u8, 0xEE, GRANULE as usize) };
    // the alias shows the same pages
    assert_eq!(unsafe { *((alias + 2 * GRANULE + 7) as *const u8) }, 0xEE);
    assert_eq!(winmem::committed_bytes(t, 8 * GRANULE), 8 * GRANULE);
    b.release(2).unwrap();
    b.release(2).unwrap(); // idempotent
    assert_eq!(b.resident_granules(), 7);
    for v in [t, alias, side] {
        assert_eq!(winmem::committed_bytes(v, 8 * GRANULE), 7 * GRANULE, "released in every view");
        assert!(winmem::is_guarded(v + 2 * GRANULE));
        assert!(!winmem::is_guarded(v + GRANULE));
    }
    b.restore(2, true).unwrap();
    assert!(winmem::is_guarded(t + 2 * GRANULE) && winmem::is_guarded(alias + 2 * GRANULE), "title views come back guarded");
    assert!(!winmem::is_guarded(side + 2 * GRANULE));
    // The old bytes are gone with the pages: a fresh section is zero.
    assert!(unsafe { std::slice::from_raw_parts((side + 2 * GRANULE) as *const u8, GRANULE as usize) }.iter().all(|&x| x == 0));
    winmem::unprotect(&[(t + 2 * GRANULE, GRANULE), (alias + 2 * GRANULE, GRANULE)]).unwrap();
    unsafe { *(side as *mut u8).add(2 * GRANULE as usize) = 3 };
    assert_eq!(unsafe { *((alias + 2 * GRANULE) as *const u8) }, 3, "one section behind all views again");
    assert_eq!(winmem::committed_bytes(t, 8 * GRANULE), 8 * GRANULE);
}
