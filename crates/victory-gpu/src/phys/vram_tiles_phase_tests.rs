use super::*;

const P: u64 = victory_devmem::GRANULE;

fn pages(first: u64, n: u64) -> Vec<u64> {
    (0..n).map(|i| (first + i) * P).collect()
}

fn covered(ranges: &[(u64, u64)]) -> Vec<u64> {
    ranges.iter().flat_map(|&(a, l)| (0..l / P).map(move |i| a + i * P)).collect()
}

#[test]
fn a_run_of_tiles_with_contiguous_aliases_is_one_protect() {
    // 128 tiles, each shown at two places: a contiguous window and a second one 1 GiB away.
    let owned: Vec<Vec<u64>> = (0..128u64).map(|i| vec![(0x100 + i) * P, (0x40000 + i) * P]).collect();
    let tiles: Vec<(&[u64], bool)> = owned.iter().map(|a| (a.as_slice(), false)).collect();
    let (none, read) = plan_protect(&tiles);
    assert!(none.is_empty());
    assert_eq!(read, vec![(0x100 * P, 128 * P), (0x40000 * P, 128 * P)]);
}

#[test]
fn the_plan_covers_exactly_the_aliases_split_by_protection() {
    let a = pages(10, 3);
    let b = pages(13, 2); // continues a's window, other protection: stays apart
    let c = pages(100, 1);
    let tiles: Vec<(&[u64], bool)> = vec![(&a, true), (&b, false), (&c, true), (&a[..1], true)];
    let (none, read) = plan_protect(&tiles);
    let mut want_none: Vec<u64> = a.iter().chain(&c).copied().collect();
    want_none.sort_unstable();
    want_none.dedup();
    assert_eq!(covered(&none), want_none);
    assert_eq!(covered(&read), b);
    assert_eq!(none, vec![(10 * P, 3 * P), (100 * P, P)]);
}

/// Wall time of 128 per-tile `mprotect`s against one for the merged run, on anonymous memory beside
/// a few busy threads (the TLB shootdown part). A measurement for the log, not an assertion.
#[test]
#[ignore = "timing probe: cargo nextest run -p victory-gpu mprotect_probe --run-ignored all --no-capture"]
fn mprotect_probe() {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let tiles = 128usize;
    let len = tiles * P as usize;
    // SAFETY: a private anonymous mapping of our own.
    let base = unsafe {
        libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
    };
    assert_ne!(base, libc::MAP_FAILED);
    let stop = Arc::new(AtomicBool::new(false));
    let spinners: Vec<_> = (0..8)
        .map(|_| {
            let stop = stop.clone();
            let addr = base as usize;
            std::thread::spawn(move || {
                let mut x = 0u8;
                while !stop.load(Relaxed) {
                    // SAFETY: reads of the mapping, which stays readable in both modes below.
                    x = x.wrapping_add(unsafe { *((addr + 4096) as *const u8) });
                }
                x
            })
        })
        .collect();
    let time = |f: &dyn Fn()| {
        let t = std::time::Instant::now();
        for _ in 0..50 { f(); }
        t.elapsed() / 50
    };
    let per_tile = time(&|| {
        for i in 0..tiles {
            // SAFETY: inside the mapping.
            unsafe { libc::mprotect((base as usize + i * P as usize) as *mut _, P as usize, libc::PROT_READ) };
        }
        // SAFETY: restores the mapping.
        unsafe { libc::mprotect(base, len, libc::PROT_READ | libc::PROT_WRITE) };
    });
    let merged = time(&|| {
        // SAFETY: the whole mapping.
        unsafe { libc::mprotect(base, len, libc::PROT_READ) };
        // SAFETY: restores the mapping.
        unsafe { libc::mprotect(base, len, libc::PROT_READ | libc::PROT_WRITE) };
    });
    stop.store(true, Relaxed);
    for s in spinners { let _ = s.join(); }
    eprintln!("mprotect probe: {tiles} per-tile {per_tile:?} (+1 restore) vs merged {merged:?} (+1 restore)");
    // SAFETY: unmapping our own mapping.
    unsafe { libc::munmap(base, len) };
}

/// w215: 9,912 batches made 40,959 tiles (4.1 a batch) and 25,284 `mprotect`s (2.55 a batch), because one walk
/// of a range is cut into batches at every run of the title's scattered backing pages. The aliases of the
/// batches of one walk touch (a view is contiguous in title address space), so a protect over the whole walk would be as
/// many calls as ONE batch makes. `protect_adjacent` counts the batches that touch the one before.
#[test]
fn the_batches_of_one_walk_touch_and_would_merge_into_one_protect_per_view() {
    // Two views of one buffer: a window at 0x100 and its second showing at 0x40000, 4 tiles a batch, 14 batches.
    let batch = |k: u64| -> Vec<Vec<u64>> { (0..4u64).map(|i| vec![(0x100 + 4 * k + i) * P, (0x40000 + 4 * k + i) * P]).collect() };
    let (mut per_batch_calls, mut all) = (0usize, Vec::new());
    for k in 0..14u64 {
        let owned = batch(k);
        let tiles: Vec<(&[u64], bool)> = owned.iter().map(|a| (a.as_slice(), false)).collect();
        let (none, read) = plan_protect(&tiles);
        per_batch_calls += none.len() + read.len();
        let ranges: Vec<(u64, u64)> = none.iter().chain(&read).copied().collect();
        note_protect(&ranges);
        all.extend(owned);
    }
    let tiles: Vec<(&[u64], bool)> = all.iter().map(|a| (a.as_slice(), false)).collect();
    let (none, read) = plan_protect(&tiles);
    assert_eq!(per_batch_calls, 28, "two views, one call each, in every batch");
    assert_eq!(none.len() + read.len(), 2, "the walk's protect: one call a view");
    assert_eq!(PROTECT_BATCHES.load(Relaxed), 14);
    assert_eq!(PROTECT_PAGES.load(Relaxed), 14 * 2 * 4 * (P / 4096));
    // The first batch has no predecessor; each of the 13 after it has both its ranges touching the one before.
    assert_eq!(PROTECT_ADJACENT.load(Relaxed), 26, "26 of the 28 calls would have been merged into the previous batch's");
}

#[test]
fn sorted_touching_matches_naive_and_scratch_reuse_is_clean() {
    let prev = [(1 * P, 2 * P), (5 * P, 1 * P), (10 * P, 3 * P)];
    let cur = [(3 * P, 1 * P), (4 * P, 1 * P), (8 * P, 1 * P), (9 * P, 1 * P), (13 * P, 2 * P)];
    let naive = cur
        .iter()
        .filter(|&&(a, l)| prev.iter().any(|&(b, m)| a == b + m || a + l == b))
        .count() as u64;
    assert_eq!(count_touching_sorted(&cur, &prev), naive);
    assert_eq!(count_touching_sorted(&[], &prev), 0);
    assert_eq!(count_touching_sorted(&cur, &[]), 0);

    let a = [(1 * P, P), (5 * P, 2 * P)];
    let b = [(3 * P, P), (10 * P, P)];
    let mut merged = Vec::new();
    merge_sorted_pair(&a, &b, &mut merged);
    assert_eq!(merged, vec![(1 * P, P), (3 * P, P), (5 * P, 2 * P), (10 * P, P)]);

    let mut s = ProtectScratch::default();
    let t1_vas = [2 * P, 3 * P, 10 * P];
    let t2_vas = [4 * P];
    plan_protect_into(&[(&t1_vas, true), (&t2_vas, false)], &mut s);
    assert_eq!((s.none.clone(), s.read.clone()), plan_protect(&[(&t1_vas, true), (&t2_vas, false)]));
    // Reuse scratch with disjoint smaller input to verify full clear.
    let t3_vas = [20 * P];
    plan_protect_into(&[(&t3_vas, false)], &mut s);
    assert!(s.none.is_empty());
    assert_eq!(s.read, vec![(20 * P, P)]);
}

#[test]
fn protect_releases_registry_but_serializes_overlapping_remaps() {
    use super::super::{MAKE, REG};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    let _maker = MAKE.lock();
    let a = 0x7a00_0000;
    for _ in 0..32 {
        let reservation = Protection::begin(vec![a + 3 * P, a]);
        let (started, waiting) = channel();
        let (done, completed) = channel();
        std::thread::scope(|scope| {
            reservation.publish_then(REG.lock(), false, Held::now(), || {
                // Exactly the callback that performs merged and fallback protects.
                assert!(REG.try_lock().is_some());
                drop(remapping(a + P, 2 * P));
                scope.spawn(move || {
                    started.send(()).unwrap();
                    let _remap = remapping(a + 3 * P - 1, 2);
                    done.send(()).unwrap();
                });
                waiting.recv().unwrap();
                assert!(completed.recv_timeout(Duration::from_millis(1)).is_err());
            });
            completed.recv_timeout(Duration::from_secs(2)).unwrap();
        });
    }
}

#[test]
fn existing_remap_finishes_before_producer_can_validate_views() {
    use super::super::{MAKE, REG};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    let _maker = MAKE.lock();
    let remap = remapping(11 * P + 1, 1);
    let (done, completed) = channel();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let _reservation = Protection::begin(vec![11 * P]);
            done.send(()).unwrap();
        });
        let start = Instant::now();
        while ACTIVE.lock().pages.is_empty() {
            assert!(start.elapsed() < Duration::from_secs(2));
            std::thread::yield_now();
        }
        assert!(REG.try_lock().is_some());
        assert!(completed.try_recv().is_err());
        drop(remap);
        completed.recv_timeout(Duration::from_secs(2)).unwrap();
    });
}

#[cfg(unix)]
#[test]
fn failed_protection_wakes_pending_fault_and_exclusion_without_a_live_slot() {
    use super::super::{MAKE, REG, TileState, sync};
    use crate::phys::{PhysRun, vram_ready::Ready};
    use std::os::fd::AsRawFd;
    use std::time::Duration;
    use victory_vulkan::sparse_window::slabs::TileSlot;

    let _maker = MAKE.lock();
    let file = std::fs::File::open("/dev/null").unwrap();
    let va = 0x7b00_0000;
    let key = (0x1234, 0);
    let run = PhysRun {
        va, offset: 0, len: P, backing: key.0, fd: file.as_raw_fd(), size: P, keep: Arc::new(()),
    };
    let tile = Arc::new(TileState {
        slot: TileSlot {
            slab_id: 0, slot_idx: 0, memory: Default::default(), memory_type: 0,
            memory_offset: 0, buffer: Default::default(),
        },
        keep: Arc::downgrade(&run.keep),
        fd: crate::devmem::backing::Held::of(&run).unwrap(),
        ready: Ready::pending(), dead: false.into(), gpu_writable: true.into(), wrote: false.into(),
        upload_failed: false.into(), punched: false.into(), gate: parking_lot::Mutex::new(()),
        snapshot_started: false.into(), guest_snapshots: 0.into(), born: [0; 2], born_frame: 0,
    });
    let protection = Protection::begin(vec![va]);
    let mut reg = REG.lock();
    reg.insert_tile(key, tile.clone(), &[va], true);
    reg.set_pending(key, true);
    std::thread::scope(|scope| {
        protection.publish_then(reg, true, Held::now(), || {
            scope.spawn(move || sync::exclude_host_range(va, P));
            scope.spawn(move || assert_eq!(sync::on_fault(va, false, Default::default()), Some(true)));
            let start = Instant::now();
            // The registry and this thread hold two refs. Both contenders
            // must have obtained the pending tile before we inject failure.
            while Arc::strong_count(&tile) < 4 && start.elapsed() < Duration::from_secs(3) {
                std::thread::yield_now();
            }
            let mut reg = REG.lock();
            let waiting = Arc::strong_count(&tile) >= 4 && reg.is_va_excluded(va) && tile.ready.is_pending();
            fail_tile(&mut reg, key, &tile, 0, true);
            super::super::publish_prot(&reg);
            assert!(waiting);
        });
    });
    assert!(!tile.ready.wait());
    assert!(tile.dead.load(Relaxed));
    let mut reg = REG.lock();
    assert!(reg.owner(va).is_none());
    reg.drop_views_in(va, va + P);
}

#[test]
fn live_alias_edit_defers_rearm_without_blocking_registry_readers() {
    use super::super::{MAKE, REG};

    let _maker = MAKE.lock();
    let protection = Protection::reserve(Vec::new(), true);
    protection.publish_then(REG.lock(), false, Held::now(), || {
        assert!(REG.try_lock().is_none(), "snapshot rearm must retry");
        drop(REG.lock_for(super::super::remap_fast::Inflight::None));
    });
    assert!(REG.try_lock().is_some());
}
