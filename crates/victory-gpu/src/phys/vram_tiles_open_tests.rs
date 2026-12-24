use super::super::{Protection, remapping};
use super::*;
use crate::phys::vram_tiles::demote::{DemotePolicy, demote_key, demote_keys_batch};
use crate::phys::vram_tiles::{MAKE, PUBLISHED, REG, TileState, WIN_INFO, publish_prot, sync};
use crate::phys::{PhysRun, vram_ready::Ready};
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::channel;
use std::time::Duration;
use victory_devmem::GRANULE as P;
use victory_devmem::vram_tiles::PageKey;

const SHORT: Duration = Duration::from_millis(20);
const LONG: Duration = Duration::from_secs(10);

/// A ready tile that is a clean copy of host memory (nothing to read back), as the promoter leaves a read-only page.
fn tile() -> Arc<TileState> {
    let file = std::fs::File::open("/dev/null").unwrap();
    let run = PhysRun { va: 0, offset: 0, len: P, backing: 1, fd: file.as_raw_fd(), size: P, keep: Arc::new(()) };
    let ready = Ready::pending();
    ready.set(true);
    Arc::new(TileState {
        slot: victory_vulkan::sparse_window::slabs::TileSlot {
            slab_id: 0, slot_idx: 0, memory: Default::default(), memory_type: 0, memory_offset: 0, buffer: Default::default(),
        },
        keep: Arc::downgrade(&run.keep),
        fd: crate::devmem::backing::Held::of(&run).unwrap(),
        ready, dead: false.into(), gpu_writable: false.into(), wrote: false.into(), upload_failed: false.into(), punched: false.into(),
        gate: parking_lot::Mutex::new(()), snapshot_started: false.into(), guest_snapshots: 0.into(), born: [0; 2], born_frame: 0,
    })
}

/// `pages` pages of our own, granule-aligned.
struct Pages {
    base: *mut libc::c_void,
    len: usize,
    va: u64,
}

impl Pages {
    fn new(pages: u64) -> Self {
        let len = ((pages + 1) * P) as usize;
        // SAFETY: a fresh anonymous mapping.
        let base = unsafe {
            libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
        };
        assert_ne!(base, libc::MAP_FAILED);
        Self { base, len, va: (base as u64).next_multiple_of(P) }
    }

    fn close(&self, page: u64) {
        // SAFETY: a page of our own mapping.
        assert_eq!(unsafe { libc::mprotect((self.va + page * P) as *mut _, P as usize, libc::PROT_READ) }, 0);
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: our own mapping, whole.
        unsafe { libc::munmap(self.base, self.len) };
    }
}

/// Whether the CPU can write `va` now. The kernel does the write, so a closed page is an error and not a signal.
fn writable(zero: &std::fs::File, va: u64) -> bool {
    // SAFETY: one byte into a page of the test's own mapping.
    unsafe { libc::read(zero.as_raw_fd(), va as *mut _, 1) == 1 }
}

/// Without a device there is no window and the map is never published: gives the process one (nextest runs each test in its own).
fn window() {
    let geom = victory_vulkan::sparse_window::Geometry { origin: 0, size: 1 << 47, page: P };
    WIN_INFO.get_or_init(|| Some((1 << 40, geom, 0)));
}

fn insert(key: PageKey, t: &Arc<TileState>, vas: &[u64]) {
    let mut reg = REG.lock();
    reg.insert_tile(key, t.clone(), vas, false);
    publish_prot(&reg);
}

#[test]
fn the_registry_is_free_while_the_pages_open_and_held_again_after() {
    let _serial = MAKE.lock();
    let ranges = [(0x7c00_0000, P)];
    let opening = try_open(&ranges).unwrap();
    let mut opened = false;
    let reg = opening.run(
        REG.lock(),
        || {
            assert!(REG.try_lock().is_some(), "the syscall runs with REG free");
            opened = true;
        },
        || REG.lock(),
    );
    assert!(opened && REG.try_lock().is_none(), "the finishing scope is under REG");
    drop(reg);
}

#[test]
fn a_remap_of_a_view_waits_for_the_whole_demotion_and_another_does_not() {
    let _serial = MAKE.lock();
    let a = 0x7c10_0000;
    // Two views of one booking: both are covered, the page between them is not.
    let opening = try_open(&[(a, P), (a + 2 * P, P)]).unwrap();
    drop(remapping(a + P, P));
    std::thread::scope(|s| {
        let (tx, rx) = channel();
        for start in [a + 1, a + 3 * P - 1] {
            let tx = tx.clone();
            s.spawn(move || {
                drop(remapping(start, 1));
                tx.send(()).unwrap();
            });
        }
        assert!(rx.recv_timeout(SHORT).is_err(), "both remaps wait");
        drop(opening);
        rx.recv_timeout(LONG).unwrap();
        rx.recv_timeout(LONG).unwrap();
    });
}

#[test]
fn a_booking_is_refused_not_waited_for_while_a_remap_runs() {
    let _serial = MAKE.lock();
    let a = 0x7c20_0000;
    let remap = remapping(a + P, P);
    let reg = REG.lock(); // `try_open` runs under REG: it must answer at once.
    assert!(try_open(&[(a, P), (a + P, P)]).is_none(), "all or none");
    drop(try_open(&[(a, P)]).expect("a disjoint view is free, and the refused booking left nothing behind"));
    drop(reg);
    std::thread::scope(|s| {
        let (tx, rx) = channel();
        s.spawn(move || {
            wait_remaps(&[(a, 2 * P)]);
            assert!(try_open(&[(a, 2 * P)]).is_some());
            tx.send(()).unwrap();
        });
        assert!(rx.recv_timeout(SHORT).is_err());
        assert!(REG.try_lock().is_some(), "the wait does not hold REG");
        drop(remap);
        rx.recv_timeout(LONG).unwrap();
    });
}

#[test]
fn bookings_and_the_promoters_pages_do_not_wait_for_each_other() {
    let _serial = MAKE.lock();
    let a = 0x7c30_0000;
    // The promoter skips a page that still has an owner, so neither side needs the other's reservation (and none can deadlock).
    let opening = try_open(&[(a, P)]).unwrap();
    drop(Protection::begin(vec![a]));
    let promoter = Protection::begin(vec![a + P]);
    drop(try_open(&[(a + P, P)]).unwrap());
    drop(promoter);
    drop(opening);
}

/// Step 2 of a demotion, stopped in the middle: the tile is dead, registered and published, `REG` is free.
#[test]
fn until_its_pages_are_open_a_dead_tile_keeps_its_owner_and_every_other_demoter_waits() {
    let _serial = MAKE.lock();
    window();
    let (key, va) = ((0x9001, 0), 0x7c40_0000);
    let t = tile();
    insert(key, &t, &[va]);
    let gate = t.gate.lock();
    let opening = try_open(&[(va, P)]).unwrap();
    let reg = REG.lock();
    t.dead.store(true, SeqCst);
    std::thread::scope(|s| {
        let (tx, rx) = channel();
        let mut reg = opening.run(
            reg,
            || {
                let (a, b, c) = (tx.clone(), tx.clone(), tx.clone());
                s.spawn(move || a.send(demote_key(key, DemotePolicy::NoBan)).unwrap());
                s.spawn(move || b.send(demote_keys_batch(&[key, (0x9001, 7)], DemotePolicy::NoBan) == 2).unwrap());
                let write = victory_devmem::park::Fault { write: true, ..Default::default() };
                s.spawn(move || c.send(sync::on_fault(va, false, write) == Some(true)).unwrap());
                assert!(rx.recv_timeout(SHORT).is_err(), "nobody is told the page is open yet");
                assert_eq!(REG.lock().owner(va), Some(key), "a promoter finds an owner and leaves the page alone");
                assert!(PUBLISHED.load().owns_any(va, 1), "and the map still says closed");
            },
            || REG.lock(),
        );
        reg.demote_page(key, false, false).unwrap();
        publish_prot(&reg);
        drop(reg);
        drop(opening);
        drop(gate);
        for _ in 0..3 {
            assert!(rx.recv_timeout(LONG).unwrap(), "gone counts as demoted");
        }
    });
    assert!(!PUBLISHED.load().owns_any(va, 1));
}

#[test]
fn a_rearm_leaves_a_dying_tile_open() {
    let _serial = MAKE.lock();
    let pages = Pages::new(1);
    let zero = std::fs::File::open("/dev/zero").unwrap();
    let key = (0x9002, 0);
    let t = tile();
    t.snapshot_started.store(true, SeqCst);
    t.gpu_writable.store(true, SeqCst);
    t.dead.store(true, SeqCst);
    insert(key, &t, &[pages.va]);
    REG.lock().mark_exposed(key);
    crate::phys::vram_tiles::snapshots::note();
    crate::phys::vram_tiles::snapshots::rearm();
    assert!(writable(&zero, pages.va), "a submission in the middle of a demotion must not trap the opened page");
    let mut reg = REG.lock();
    assert!(!reg.get(key).unwrap().prot_none);
    reg.demote_page(key, false, false);
    publish_prot(&reg);
}

/// The real paths on real pages: single demotions, batches and write faults race over the same tiles while remaps come and go over
/// them. Whoever is told "demoted" must find the page writable at once; at the end nothing is owned, booked or published.
#[test]
fn whoever_is_told_a_tile_is_gone_can_write_its_page() {
    let _serial = MAKE.lock();
    window();
    const N: u64 = 8;
    let pages = Pages::new(2 * N);
    let zero = std::fs::File::open("/dev/zero").unwrap();
    let va = pages.va;
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut i = 0;
            while !stop.load(SeqCst) {
                drop(remapping(va + (i % (2 * N)) * P, 3 * P));
                i += 5;
                std::thread::yield_now();
            }
        });
        for round in 0..400u64 {
            let keys: Vec<PageKey> = (0..N).map(|i| (0x9100 + round, i)).collect();
            // Two views a tile, N pages apart.
            for (i, &key) in keys.iter().enumerate() {
                let i = i as u64;
                pages.close(i);
                pages.close(i + N);
                insert(key, &tile(), &[va + i * P, va + (i + N) * P]);
            }
            let (keys, zero) = (&keys, &zero);
            std::thread::scope(|r| {
                r.spawn(move || {
                    for (i, &key) in keys.iter().enumerate() {
                        assert!(demote_key(key, DemotePolicy::MixedHold(9)));
                        assert!(writable(zero, va + i as u64 * P), "round {round} tile {i}: single");
                    }
                });
                r.spawn(move || {
                    assert_eq!(demote_keys_batch(keys, DemotePolicy::MixedHold(9)), N as usize);
                    assert!((0..2 * N).all(|i| writable(zero, va + i * P)), "round {round}: batch");
                });
                r.spawn(move || {
                    let write = victory_devmem::park::Fault { write: true, ..Default::default() };
                    for i in (0..2 * N).rev() {
                        assert_eq!(sync::on_fault(va + i * P, false, write), Some(true));
                        assert!(writable(zero, va + i * P), "round {round} page {i}: fault");
                    }
                });
            });
            let reg = REG.lock();
            assert!(keys.iter().all(|&k| reg.get(k).is_none()));
        }
        stop.store(true, SeqCst);
    });
    assert!(!PUBLISHED.load().owns_any(va, 2 * N * P));
    assert!(ACTIVE.lock().opens.is_empty());
}

/// A thread writing its way over `N` clean tiles: every page it is told about is writable, each contiguous stretch opens in one
/// call, and what a scan never takes along (a page the GPU may have written, one under another thread's gate) stays a tile.
#[test]
fn a_write_scan_opens_the_tiles_ahead_together_and_leaves_the_ones_it_must_not_take() {
    use super::super::super::fault::{WRITE_AHEAD_CALLS, WRITE_AHEAD_TILES};
    use std::sync::atomic::Ordering::Relaxed;
    let _serial = MAKE.lock();
    window();
    const N: u64 = 40;
    let pages = Pages::new(N);
    let zero = std::fs::File::open("/dev/zero").unwrap();
    let at = |i: u64| pages.va + i * P;
    let tiles: Vec<_> = (0..N).map(|_| tile()).collect();
    for i in 0..N {
        pages.close(i);
        insert((0x9200, i), &tiles[i as usize], &[at(i)]);
    }
    tiles[35].gpu_writable.store(true, SeqCst);
    let busy = tiles[36].gate.lock();
    let write = victory_devmem::park::Fault { write: true, tid: 77, ..Default::default() };
    let calls = OPENS.load(Relaxed);
    let mut faults = 0;
    for i in 0..35 {
        if !writable(&zero, at(i)) {
            faults += 1;
            assert_eq!(sync::on_fault(at(i), false, write), Some(true));
            assert!(writable(&zero, at(i)), "page {i}");
        }
    }
    // Page 0 alone, 1 with 4 more, 6 with 8, 15 with 16, 32 with the rest it may take: 5 faults for 35 pages, not 35.
    assert_eq!((faults, WRITE_AHEAD_CALLS.load(Relaxed)), (5, 4));
    assert_eq!(OPENS.load(Relaxed) - calls, 9, "one opening a fault and one a stretch ahead");
    assert_eq!(WRITE_AHEAD_TILES.load(Relaxed), 4 + 8 + 16 + 2 + 3);
    let now = crate::frame::current();
    {
        let reg = REG.lock();
        assert!(reg.owner(at(35)).is_some() && reg.owner(at(36)).is_some(), "GPU-written and busy tiles are left alone");
        assert!((37..40).all(|i| reg.owner(at(i)).is_none()));
        // The page that faulted is the CPU's; one taken along only cools.
        assert!(reg.is_struck_at((0x9200, 1), now) && !reg.is_struck_at((0x9200, 2), now));
        assert!(reg.is_host_or_cooling((0x9200, 2), now) && !reg.is_host((0x9200, 2)));
    }
    assert!(!writable(&zero, at(35)) && !writable(&zero, at(36)));
    drop(busy);
    let mut reg = REG.lock();
    for i in [35, 36] {
        reg.demote_page((0x9200, i), false, false);
    }
    publish_prot(&reg);
}

/// `demote` opens what it is given in as few calls as there are contiguous stretches: neighbours merge, a page named twice is
/// opened once, and a gap is not touched.
#[test]
fn contiguous_pages_open_in_one_range_and_a_gap_stays_closed() {
    let ranges = |v: &[u64]| crate::phys::vram_tiles::fast::coalesce_page_ranges(v.iter().map(|p| p * P).collect());
    assert_eq!(ranges(&[7, 5, 6, 5]), [(5 * P, 3 * P)]);
    assert_eq!(ranges(&[1, 2, 4, 5, 9]), [(P, 2 * P), (4 * P, 2 * P), (9 * P, P)]);
    assert!(ranges(&[]).is_empty());
}
