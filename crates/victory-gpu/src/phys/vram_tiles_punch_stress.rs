//! The punch protocol under load, on a real memfd: what `punch_tiles` does to a run of tiles (writers' lock, gates, [`punch`]) against CPU
//! reads and writes that fault pages back with the real [`write_back`], host I/O into the backing, the promoter and a GPU that goes on writing.
//! VRAM is a buffer per tile, the copy queue a `memcpy`; the GPU waits, the registry and the alias test are not part of it.

use super::*;
use crate::phys::vram_host::{is_hole, open_pages};
use crate::phys::vram_tiles::readback::write_back;
use crate::phys::{PhysRun, backing_io, vram_ready::Ready};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64};

const TILES: u64 = 24;
const G: usize = GRANULE as usize;

struct Page {
    tile: Arc<TileState>,
    /// The tile's VRAM; `Some` = promoted: the only copy the GPU uses, and its views are closed.
    vram: Mutex<Option<Vec<u8>>>,
    /// What the page must read as (a version of [`fill`]); held by whoever changes or checks the bytes.
    truth: Mutex<u64>,
}

struct World {
    base: u64,
    fd: i32,
    pages: Vec<Page>,
    faults: AtomicU64,
    punched: AtomicU64,
    io: AtomicU64,
}

/// Bytes of tile `t` at version `v`: every fourth version is all zero, the next has a zero half (blocks a readback may leave as holes).
fn fill(t: u64, v: u64) -> Vec<u8> {
    let mut b: Vec<u8> = (0..G as u64).map(|i| (i / 7 + t * 31 + v * 13) as u8 | 1).collect();
    match v % 4 {
        0 => b.fill(0),
        1 => b[G / 2..].fill(0),
        _ => {}
    }
    b
}

impl World {
    fn new() -> Self {
        // SAFETY: our own memfd and one aligned shared mapping of it, for the life of the test process.
        let (base, fd) = unsafe {
            let fd = libc::memfd_create(c"punch-stress".as_ptr(), libc::MFD_CLOEXEC);
            let len = TILES * GRANULE;
            assert!(fd >= 0 && libc::ftruncate(fd, len as i64) == 0);
            let r = libc::mmap(std::ptr::null_mut(), (len + GRANULE) as usize, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            let base = (r as u64).next_multiple_of(GRANULE);
            let rw = libc::PROT_READ | libc::PROT_WRITE;
            assert_eq!(libc::mmap(base as *mut _, len as usize, rw, libc::MAP_SHARED | libc::MAP_FIXED, fd, 0) as u64, base);
            (base, fd)
        };
        let run = PhysRun { va: base, offset: 0, len: TILES * GRANULE, backing: 1, fd, size: TILES * GRANULE, keep: Arc::new(()) };
        let pages = (0..TILES)
            .map(|_| {
                let ready = Ready::pending();
                ready.set(true);
                Page {
                    tile: Arc::new(TileState {
                        slot: victory_vulkan::sparse_window::slabs::TileSlot {
                            slab_id: 0, slot_idx: 0, memory: Default::default(), memory_type: 0, memory_offset: 0, buffer: Default::default(),
                        },
                        keep: Arc::downgrade(&run.keep),
                        fd: crate::devmem::backing::Held::of(&run).unwrap(),
                        ready, dead: false.into(), gpu_writable: true.into(), wrote: false.into(), upload_failed: false.into(), punched: false.into(),
                        gate: Mutex::new(()), snapshot_started: false.into(), guest_snapshots: 0.into(), born: [0; 2], born_frame: 0,
                    }),
                    vram: Mutex::new(None),
                    truth: Mutex::new(0),
                }
            })
            .collect();
        World { base, fd, pages, faults: AtomicU64::new(0), punched: AtomicU64::new(0), io: AtomicU64::new(0) }
    }

    fn va(&self, t: u64) -> u64 {
        self.base + t * GRANULE
    }

    /// One attempt of the CPU to read or write the page through its view; `false` = it faulted. The kernel copies between the view and `side`,
    /// a file of the caller, and checks the view at each access, as a load or a store does. (`process_vm_writev` pins the pages first, so its
    /// bytes may land after the promoter closed and copied the page: that is kernel I/O, which needs the writers' lock, not a CPU.)
    fn cpu(&self, side: i32, t: u64, buf: &mut [u8], write: bool) -> bool {
        let (va, b) = (self.va(t) as *mut libc::c_void, buf.as_mut_ptr().cast());
        // SAFETY: our own buffer, file and mapping; a closed page ends the copy early or answers `EFAULT`.
        unsafe {
            if write {
                assert_eq!(libc::pwrite(side, b, G, 0), G as isize);
                libc::pread(side, va, G, 0) == G as isize
            } else {
                libc::pwrite(side, va, G, 0) == G as isize && libc::pread(side, b, G, 0) == G as isize
            }
        }
    }

    /// The fault service: under the gate the bytes go home, then the views open.
    fn fault(&self, t: u64) {
        let p = &self.pages[t as usize];
        let _gate = p.tile.gate.lock();
        let mut vram = p.vram.lock();
        if let Some(bytes) = vram.take() {
            write_back((1, t), &p.tile, &bytes).unwrap();
            open_pages(&[(self.va(t), GRANULE)]).unwrap();
            p.tile.punched.store(false, SeqCst);
            self.faults.fetch_add(1, Relaxed);
        }
    }

    fn access(&self, side: i32, t: u64, buf: &mut [u8], write: bool) {
        while !self.cpu(side, t, buf, write) {
            self.fault(t);
        }
    }

    fn check(&self, side: i32, t: u64, buf: &mut [u8]) {
        let truth = self.pages[t as usize].truth.lock();
        self.access(side, t, buf, false);
        assert!(buf == fill(t, *truth), "tile {t} version {}: first bad byte {:?}", *truth, buf.iter().zip(fill(t, *truth)).position(|(a, b)| *a != b));
    }

    /// Views closed first, then the bytes copied: no CPU write can fall between.
    fn promote(&self, t: u64) {
        let p = &self.pages[t as usize];
        let Some(_gate) = p.tile.gate.try_lock() else { return };
        let mut vram = p.vram.lock();
        if vram.is_none() {
            crate::devmem::backing::protect(&[(self.va(t), GRANULE)], true).unwrap();
            *vram = backing_io::read_with(self.fd, t * GRANULE, GRANULE, |b| b.to_vec());
            assert!(vram.is_some());
        }
    }

    /// `punch_tiles` for the run of promoted tiles from `t` on.
    fn punch(&self, t: u64) {
        let Some(_writers) = vram_punch::try_write_lock() else { return };
        let (mut gates, mut run) = (Vec::new(), Vec::new());
        for (i, p) in self.pages.iter().enumerate().skip(t as usize).take(8) {
            let gate = p.tile.gate.try_lock().filter(|_| p.vram.lock().is_some() && !p.tile.punched.load(Relaxed));
            let Some(gate) = gate else { break };
            gates.push(gate);
            run.push(((1, i as u64), p.tile.clone()));
        }
        punch(&run);
        self.punched.fetch_add(run.len() as u64, Relaxed);
    }
}

/// A file for one thread's copies.
fn side() -> i32 {
    // SAFETY: a fresh memfd; it lives as long as the test process.
    let fd = unsafe { libc::memfd_create(c"side".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(fd >= 0);
    fd
}

#[test]
fn a_punched_tile_reads_back_byte_exact_under_faults_promotion_host_io_and_gpu_writes() {
    let w = World::new();
    let stop = AtomicBool::new(false);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(4);
    std::thread::scope(|s| {
        let spawn = |seed: u64, f: Box<dyn Fn(&World, i32, u64, &mut [u8]) + Send>| {
            let (w, stop) = (&w, &stop);
            s.spawn(move || {
                // A failed check must stop the others too, or the scope never ends.
                struct Stop<'a>(&'a AtomicBool);
                impl Drop for Stop<'_> {
                    fn drop(&mut self) {
                        self.0.store(true, SeqCst);
                    }
                }
                let _stop = Stop(stop);
                let (mut x, mut buf) = (seed, vec![0u8; G]);
                let side = side();
                while !stop.load(Relaxed) && std::time::Instant::now() < until {
                    x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    f(w, side, (x >> 33) % TILES, &mut buf);
                }
            });
        };
        for seed in 1..=2 {
            spawn(seed, Box::new(|w, side, t, buf| w.check(side, t, buf)));
        }
        // The CPU writes through its view.
        spawn(3, Box::new(|w, side, t, _| {
            let mut v = w.pages[t as usize].truth.lock();
            w.access(side, t, &mut fill(t, *v + 1), true);
            *v += 1;
        }));
        // Host I/O into the backing: under the writers' lock the page goes home first, then takes the bytes.
        spawn(4, Box::new(|w, _, t, _| {
            let mut v = w.pages[t as usize].truth.lock();
            let _w = vram_punch::WRITERS.read();
            let p = &w.pages[t as usize];
            loop {
                w.fault(t);
                let vram = p.vram.lock(); // a promotion since then has the old bytes: again
                if vram.is_none() {
                    assert!(backing_io::write(w.fd, t * GRANULE, &fill(t, *v + 1)));
                    break;
                }
            }
            *v += 1;
            w.io.fetch_add(1, Relaxed);
        }));
        // The GPU writes and reads tiles in VRAM, punched or not.
        spawn(5, Box::new(|w, _, t, _| {
            let mut v = w.pages[t as usize].truth.lock();
            if let Some(vram) = w.pages[t as usize].vram.lock().as_mut() {
                assert!(*vram == fill(t, *v), "tile {t} in VRAM");
                *vram = fill(t, *v + 1);
                *v += 1;
            }
        }));
        for seed in 6..=8 {
            spawn(seed, Box::new(|w, _, t, _| w.promote(t)));
        }
        for seed in 9..=10 {
            spawn(seed, Box::new(|w, _, t, _| w.punch(t)));
        }
    });
    let mut buf = vec![0u8; G];
    (0..TILES).for_each(|t| w.check(side(), t, &mut buf));
    let [f, p, io] = [&w.faults, &w.punched, &w.io].map(|c| c.load(Relaxed));
    eprintln!("punch stress: {p} tiles punched, {f} faulted back, {io} host writes");
    assert!(p > 100 && f > 100 && io > 10, "the steps met");
}

#[test]
fn a_punch_frees_the_pages_and_only_tiles_with_bytes_take_pages_again() {
    let w = World::new();
    let mut buf = vec![0u8; G];
    for (t, v) in [(3, 5), (4, 4)] {
        assert!(w.cpu(side(), t, &mut fill(t, v), true));
        *w.pages[t as usize].truth.lock() = v;
        w.promote(t);
        assert!(!is_hole(w.fd, t * GRANULE, GRANULE));
    }
    w.punch(3);
    assert!(is_hole(w.fd, 3 * GRANULE, 2 * GRANULE), "one run");
    // Straight from the fault, before anything reads the page back in.
    w.fault(3);
    w.fault(4);
    assert!(!is_hole(w.fd, 3 * GRANULE, GRANULE) && is_hole(w.fd, 4 * GRANULE, GRANULE), "an all-zero tile stays a hole");
    w.check(side(), 3, &mut buf);
    w.check(side(), 4, &mut buf);
}

#[test]
fn a_punch_between_a_snapshots_readback_and_its_views_opening_is_seen() {
    let w = World::new();
    assert!(w.cpu(side(), 2, &mut fill(2, 5), true));
    w.promote(2);
    let p = &w.pages[2];
    {
        // The readback, as `read_tiles_batched` does it: under the gate, which it lets go before the views open.
        let _gate = p.tile.gate.lock();
        write_back((1, 2), &p.tile, &fill(2, 6)).unwrap();
        p.tile.punched.store(false, SeqCst);
    }
    assert!(may_expose(&p.tile));
    w.punch(2);
    assert!(is_hole(w.fd, 2 * GRANULE, GRANULE), "the bytes read back are gone");
    assert!(!may_expose(&p.tile), "so the views must stay closed");
}
