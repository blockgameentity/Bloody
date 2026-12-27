use std::os::fd::AsRawFd;
use std::sync::atomic::Ordering::SeqCst;

use super::*;
use crate::phys::{PhysRun, vram_ready::Ready};
use crate::phys::vram_tiles::{TEST_ENABLED, WIN_BASE, WIN_INFO, WIN_SIZE, promote, publish_prot, sync, whole, written};
use crate::resource;
use victory_devmem::GRANULE as P;

const HOST_DEV: u64 = 0xd500_0000_0000;

/// `n` real pages below 2^40 (a demotion opens them), imported as one host range.
struct World {
    va: u64,
    n: u64,
}

impl World {
    fn new(n: u64) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0x50_0000_0000);
        let len = n * P;
        let va = (0..64)
            .map(|_| NEXT.fetch_add(len + 16 * P, SeqCst))
            .find(|&at| {
                // SAFETY: a fresh anonymous mapping that replaces none.
                let got = unsafe {
                    libc::mmap(
                        at as *mut _,
                        len as usize,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE,
                        -1,
                        0,
                    )
                };
                got as u64 == at
            })
            .expect("no free range below 2^40");
        let geom = victory_vulkan::sparse_window::Geometry { origin: 0, size: 1 << 40, page: P };
        // The engine as a run has it (w242), but for the device: nextest gives each test its own process.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            // SAFETY: before anything here reads the environment, under the tests' serial lock.
            unsafe {
                std::env::set_var("VICTORY_VRAM_TILES", "1");
                std::env::set_var("VICTORY_VRAM_TILES_GPU_WRITTEN", "1");
            }
            WIN_INFO.get_or_init(|| Some((1 << 44, geom, 0)));
            WIN_BASE.store(1 << 44, SeqCst);
            WIN_SIZE.store(1 << 40, SeqCst);
            TEST_ENABLED.store(true, SeqCst);
        });
        assert!(crate::phys::vram_tiles::enabled() && written::allowed(), "the switches were read before");
        FORCE.store(Mode::On as u8, SeqCst);
        resource::hold_import(va, len, 77, HOST_DEV + va);
        Self { va, n }
    }

    fn at(&self, page: u64) -> u64 {
        self.va + page * P
    }

    fn key(&self, page: u64) -> PageKey {
        (self.va, page)
    }

    /// Makes `pages` ready tiles, read-only on the CPU as the promoter leaves them.
    fn promote(&self, pages: impl IntoIterator<Item = u64>) {
        for p in pages {
            // SAFETY: a page of our own mapping.
            assert_eq!(unsafe { libc::mprotect(self.at(p) as *mut _, P as usize, libc::PROT_READ) }, 0);
            let mut reg = REG.lock();
            reg.insert_tile(self.key(p), tile(), &[self.at(p)], false);
            publish_prot(&reg);
        }
    }

    fn state(&self, page: u64) -> Arc<TileState> {
        REG.lock().get(self.key(page)).unwrap().tile.clone()
    }

    fn is_tile(&self, page: u64) -> bool {
        REG.lock().get(self.key(page)).is_some()
    }

    fn granted(&self, page: u64) -> bool {
        REG.lock().host_viewed(self.key(page))
    }
}

impl Drop for World {
    fn drop(&mut self) {
        FORCE.store(0, SeqCst);
        {
            let mut reg = REG.lock();
            for p in 0..self.n {
                reg.demote_page(self.key(p), false, false);
            }
            publish_prot(&reg);
        }
        resource::retire_imports(self.va, self.va + self.n * P);
        // SAFETY: our own mapping, whole.
        unsafe { libc::munmap(self.va as *mut _, (self.n * P) as usize) };
    }
}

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

#[test]
fn it_is_on_unless_told_otherwise() {
    let of = |v: Option<&str>| mode_of(v.map(std::ffi::OsStr::new));
    assert!(of(None) == Mode::On && of(Some("1")) == Mode::On && of(Some("")) == Mode::On);
    assert!(of(Some("0")) == Mode::Off && of(Some("2")) == Mode::Marks);
}

#[test]
fn a_clean_mixed_view_is_read_from_the_host_and_its_tiles_stay() {
    let _serial = crate::test_serial::lock();
    let w = World::new(8);
    w.promote([2, 3, 5]);
    let (start, len) = (w.at(1) + 12, 6 * P);
    let host = HOST_DEV + start;
    assert!(!host_view_ok(start, len) && !whole::mixed(&PUBLISHED.load(), w.at(2), 2 * P));
    assert_eq!(resource::device_room_for(start, host), Some(P - 12), "cut at the first tile");
    let before = stamp::generation();
    assert_eq!(try_grant(start, len), Ok(()));
    let after = stamp::generation();
    assert!(after > before && after & 1 == 0, "what was cached is asked again");
    assert!(host_view_ok(start, len) && covered(start, len));
    assert_eq!(resource::device_room_for(start, host), Some(7 * P - 12), "the whole import now");
    assert!([2, 3, 5].iter().all(|&p| w.is_tile(p) && w.granted(p)));
    // The same view again changes nothing; one with a tile that has no grant is refused until it is asked for.
    assert_eq!(try_grant(start, len), Ok(()));
    assert_eq!(stamp::generation(), after);
    w.promote([6]);
    assert!(!host_view_ok(start, len) && host_view_ok(start, 5 * P - 12), "a new tile has no grant");
    assert_eq!(resource::device_room_for(start, host), Some(5 * P - 12));
    // A view inside tiles only is a tile view still: the tile room does not depend on the grant.
    assert_eq!(PUBLISHED.load().device_room(w.at(2)), Some(2 * P));
}

#[test]
fn a_tile_whose_host_page_may_be_older_is_refused() {
    let _serial = crate::test_serial::lock();
    let w = World::new(16);
    w.promote(1..12);
    let ask = |p: u64| try_grant(w.at(p), 100);
    for (p, why) in [(1, Why::Punched), (2, Why::GpuWritable), (3, Why::Written), (4, Why::Moving), (5, Why::Moving), (6, Why::GpuWritable), (7, Why::Seam)] {
        let t = w.state(p);
        match p {
            1 => t.punched.store(true, SeqCst),
            2 => t.gpu_writable.store(true, SeqCst),
            3 => t.wrote.store(true, SeqCst),
            4 => t.dead.store(true, SeqCst),
            5 => drop(REG.lock().set_pending(w.key(5), true)),
            6 => drop(REG.lock().set_prot_none(w.key(6), true)),
            _ => drop(REG.lock().mark_seam(w.key(7))),
        }
        assert_eq!(ask(p), Err(why), "page {p}");
        assert!(!host_view_ok(w.at(p), 100));
    }
    // GPU-writable pool memory by its address, and a mark: of its own page only.
    crate::devmem::pool::note_anon_memfd(w.at(8), P);
    assert_eq!(ask(8), Err(Why::GpuWritable));
    crate::devmem::pool::forget_anon_memfd(w.at(8));
    assert_eq!(ask(8), Ok(()));
    written::note(&[(w.at(9) + P - 4, 4)]);
    assert_eq!(ask(9), Err(Why::Written));
    assert_eq!(ask(10), Ok(()));
    // One bad tile refuses the view, and grants none of the others.
    assert_eq!(try_grant(w.at(9), 3 * P), Err(Why::Written));
    assert!(!w.granted(11));
    // `=2` believes the marks: GPU-writable is no reason, a mark is.
    FORCE.store(Mode::Marks as u8, SeqCst);
    assert_eq!((ask(2), ask(6), ask(9), ask(1)), (Ok(()), Ok(()), Err(Why::Written), Err(Why::Punched)));
    FORCE.store(Mode::Off as u8, SeqCst);
    assert!(!grant(w.at(11), 100));
    REG.lock().unmark_seam(w.key(7));
}

/// `=2` on GPU-writable memory: no view is granted over a tile a write was *declared* for, in any order of writes, promotions and grants.
#[test]
fn trusting_marks_serves_no_declared_write_over_gpu_writable_tiles() {
    let _serial = crate::test_serial::lock();
    const N: u64 = 64;
    let w = World::new(N);
    w.promote(0..N);
    FORCE.store(Mode::Marks as u8, SeqCst);
    for p in 0..N {
        w.state(p).gpu_writable.store(true, SeqCst);
    }
    let mut marked = [false; N as usize];
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let (mut granted, mut refused) = (0, 0);
    for _ in 0..4000 {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let p = (x >> 33) % N;
        if (x >> 20) % 64 == 0 {
            written::note(&[(w.at(p) + 8, 16)]);
            marked[p as usize] = true;
            if !w.is_tile(p) {
                w.promote([p]);
                w.state(p).gpu_writable.store(true, SeqCst);
            }
        }
        let n = 1 + (x >> 8) % 4;
        let pages = p..(p + n).min(N);
        let dirty = pages.clone().any(|q| marked[q as usize] && w.is_tile(q));
        let len = (pages.end - p) * P;
        assert_eq!(try_grant(w.at(p), len).is_ok(), !dirty, "{pages:?}");
        assert!(!dirty || !host_view_ok(w.at(p), len));
        if dirty { refused += 1 } else { granted += 1 }
    }
    assert!(granted > 0 && refused > 0, "{granted} granted, {refused} refused");
}

/// Why `=2` is not the default: a store through a pointer no record declares (a shader that builds its own address, a root UAV past the
/// 16 MiB its mark reaches) leaves a GPU-writable tile looking clean, and the view reads the older host page. The strict mode refuses it.
#[test]
fn a_write_nobody_declared_is_invisible_to_marks_and_only_the_strict_mode_is_safe() {
    let _serial = crate::test_serial::lock();
    let w = World::new(4);
    w.promote(0..4);
    w.state(1).gpu_writable.store(true, SeqCst);
    // The GPU writes page 1 here, and tells nobody.
    assert_eq!(try_grant(w.at(1), P), Err(Why::GpuWritable));
    FORCE.store(Mode::Marks as u8, SeqCst);
    assert_eq!(try_grant(w.at(1), P), Ok(()), "stale: served from the host");
}

#[test]
fn a_view_with_no_single_host_range_is_refused() {
    let _serial = crate::test_serial::lock();
    let w = World::new(8);
    w.promote([2]);
    resource::hold_import(w.at(4), P, 78, 0x1234_0000_0000);
    assert_eq!(try_grant(w.at(1), 2 * P), Ok(()));
    w.promote([3]);
    assert_eq!(try_grant(w.at(1), 4 * P), Err(Why::Scattered));
    assert!(!w.granted(3), "nothing is granted for a view that is not served");
    resource::retire_imports(w.at(3), w.at(4));
    assert_eq!(try_grant(w.at(1), 3 * P), Err(Why::NoImport), "no device here to import it with");
    assert_eq!(try_grant(w.at(1), MOST + 1), Err(Why::TooBig));
}

/// Clean -> written with the view stamped and cached: the tile goes home before the writer has an address.
#[test]
fn a_gpu_write_sends_the_granted_tile_home_first() {
    let _serial = crate::test_serial::lock();
    let w = World::new(8);
    w.promote([2, 3, 5]);
    let (start, len) = (w.at(1), 4 * P);
    let host = HOST_DEV + start;
    assert_eq!(try_grant(start, len), Ok(()));
    assert_eq!(resource::device_room_for(start, host), Some(4 * P), "a cached room: page 5 has no grant yet");
    assert_eq!(try_grant(start, len + P), Ok(()));
    let generation = stamp::generation();
    let write = (w.at(3) + 256, 64);
    assert_eq!(written::note(&[write]), 1, "the callers stamp their roots again");
    assert!(!w.is_tile(3) && w.is_tile(2) && w.is_tile(5), "only the page that is written");
    assert!(stamp::generation() > generation);
    assert_eq!(resource::device_address_of(write.0), HOST_DEV + write.0, "the writer names the page the readers read");
    assert!(host_view_ok(start, len + P), "which stay right");
    assert_eq!(written::note(&[write]), 0);
    // SAFETY: a page of our own mapping: it is open to the CPU again.
    unsafe { (w.at(3) as *mut u8).write_volatile(1) };
    // Promoted again it is a written tile: no host view of it, ever; the room ends there.
    w.promote([3]);
    assert!(!host_view_ok(start, len) && !w.granted(3));
    assert_eq!(try_grant(start, len), Err(Why::Written));
    assert_eq!(resource::device_room_for(start, host), Some(2 * P));
}

#[test]
fn a_write_through_any_alias_counts() {
    let _serial = crate::test_serial::lock();
    let w = World::new(12);
    // Page 2 is shown at 8 too, page 3 at 9.
    w.promote([2, 3]);
    assert!(REG.lock().add_alias(w.key(2), w.at(8)));
    assert!(REG.lock().add_alias(w.key(3), w.at(9)));
    written::note(&[(w.at(9), 4)]);
    assert_eq!(try_grant(w.at(3), P), Err(Why::Written), "marked at the other address");
    assert_eq!(try_grant(w.at(2), P), Ok(()));
    assert_eq!(written::note(&[(w.at(8) + 4, 4)]), 1);
    assert!(!w.is_tile(2));
    // The mark's address goes away: the bytes stay written.
    {
        let mut reg = REG.lock();
        dropping(&reg, w.at(9), w.key(3));
        dropping(&reg, w.at(3), w.key(3));
        reg.drop_views_in(w.at(9), w.at(10));
    }
    assert_eq!(try_grant(w.at(3), P), Err(Why::Written));
}

#[test]
fn a_granted_tile_takes_no_alias_a_command_writes() {
    let _serial = crate::test_serial::lock();
    let w = World::new(12);
    w.promote([2, 3]);
    written::note(&[(w.at(8), 4)]);
    assert!(!alias_refused(&REG.lock(), w.key(2), w.at(8)), "no grant: as before");
    assert_eq!(try_grant(w.at(2), 2 * P), Ok(()));
    assert!(alias_refused(&REG.lock(), w.key(2), w.at(8)));
    assert!(alias_refused(&REG.lock(), w.key(2), 1 << 41), "past the bitmap: a writer there would not be seen");
    assert!(!alias_refused(&REG.lock(), w.key(3), w.at(9)));
    assert!(REG.lock().add_alias(w.key(3), w.at(9)));
    alias_demotes(&[w.key(2)]);
    assert!(!w.is_tile(2));
    assert_eq!(written::note(&[(w.at(9), 4)]), 1, "the new alias carries the grant");
    assert!(!w.is_tile(3));
}

/// The whole path of a stamp and of an index bind, on and off (`VICTORY_MIXED_HOST_VIEW=0`): what the view costs the tiles.
#[test]
fn keep_whole_leaves_clean_tiles_and_demotes_them_with_the_switch_off() {
    let _serial = crate::test_serial::lock();
    let w = World::new(8);
    let (start, len) = (w.at(1) + 64, 5 * P);
    let fallbacks = || crate::phys::vram_tiles::kw::FALLBACK_DEMOTE.load(Relaxed);
    let tiles = |w: &World| (0..8).filter(|&p| w.is_tile(p)).collect::<Vec<_>>();
    w.promote([2, 3, 4]);
    let before = fallbacks();
    assert_eq!(resource::import_span(start, len), Some(77));
    assert_eq!(resource::device_address_for(start, len), HOST_DEV + start, "what the descriptor gets");
    assert_eq!(resource::device_room_for(start, HOST_DEV + start), Some(7 * P - 64), "and how much of it");
    assert_eq!(resource::device_place_for(start, len), Some((77, P + 64)), "what an index bind gets");
    assert_eq!((tiles(&w), fallbacks() - before), (vec![2, 3, 4], 0));
    // A view inside the tiles still reads VRAM.
    assert_eq!(resource::device_address_for(w.at(2), 3 * P), (1 << 44) + w.at(2));
    // The CPU opens a page (as its fault does): the view is what it was.
    demote_keys_batch(&[w.key(3)], DemotePolicy::FaultCooldown);
    assert_eq!(resource::device_place_for(start, len), Some((77, P + 64)));
    // A view that will be written: marked first, so its tiles go home, once, and nothing else does.
    let write = (w.at(1), 2 * P);
    written::note_range(write.0, write.1);
    assert_eq!(resource::import_span(write.0, write.1), Some(77));
    assert_eq!(resource::device_address_for(write.0, write.1), HOST_DEV + write.0);
    assert_eq!((tiles(&w), fallbacks() - before), (vec![4], 0));
    // Off: the fallback sends every tile under the view home.
    w.promote([2, 3]);
    FORCE.store(Mode::Off as u8, SeqCst);
    let start = w.at(2) + 64;
    whole::keep_whole(start, 5 * P);
    assert_eq!((tiles(&w), fallbacks() - before), (vec![], 1));
}

/// A range too long to mark page by page is remembered whole.
#[test]
fn a_huge_written_range_leaves_no_grant_in_it() {
    let _serial = crate::test_serial::lock();
    let w = World::new(5 << 12); // 1.25 GiB of address space, not touched
    let (far, before) = ((5 << 12) - 2, 0);
    w.promote([before, 9, far, far + 1]);
    assert_eq!(try_grant(w.at(far), P), Ok(()));
    let n = written::note(&[(w.at(1), (far) * P)]);
    assert!(n >= 1 && !w.is_tile(far), "past the 256 MiB that are marked by page");
    assert_eq!(try_grant(w.at(9), P), Err(Why::Written));
    assert_eq!(try_grant(w.at(far + 1), P), Ok(()), "behind it");
    assert_eq!(try_grant(w.at(before), P), Ok(()), "before it");
    w.promote([far]);
    assert_eq!(try_grant(w.at(far), P), Err(Why::Written));
}

/// The first grant and the first write of a page at the same moment, on threads that each resolve right after: when the writer goes on,
/// the page is no granted tile, whoever was first.
#[test]
fn a_grant_racing_a_write_never_outlives_it() {
    let _serial = crate::test_serial::lock();
    const N: u64 = 600;
    let w = World::new(N);
    w.promote(0..N);
    let (w, line) = (&w, std::sync::Barrier::new(3));
    let (mut home, mut refused) = (0, 0);
    std::thread::scope(|s| {
        let granter = s.spawn(|| {
            (0..N).map(|p| { line.wait(); u64::from(try_grant(w.at(p), P).is_ok()) }).sum::<u64>()
        });
        for second in [false, true] {
            let line = &line;
            s.spawn(move || {
                for p in 0..N {
                    line.wait();
                    for _ in 0..(p % 7) * 40 * u64::from(!second) {
                        std::hint::spin_loop();
                    }
                    // Two writers of one page: the second must also wait for a demotion the first began.
                    written::note(&[(w.at(p) + 64 * u64::from(second), 16)]);
                    assert!(!w.granted(p), "page {p}");
                    let dev = resource::device_address_of(w.at(p));
                    if !w.is_tile(p) {
                        assert_eq!(dev, HOST_DEV + w.at(p), "page {p}: the map without the tile");
                    }
                }
            });
        }
        let ok = granter.join().unwrap();
        home += ok;
        refused += N - ok;
    });
    for p in 0..N {
        assert!(!w.granted(p) && try_grant(w.at(p), 8).is_err() == w.is_tile(p));
    }
    eprintln!("host view race: {home} grants went home, {refused} refused");
}

/// Readers that find a host view while tiles are granted, written, sent home and promoted again: what they found under one even generation is
/// never a page whose tile a command had been recorded writing.
#[test]
fn a_reader_never_finds_a_written_tile_served() {
    let _serial = crate::test_serial::lock();
    const N: u64 = 64;
    let w = World::new(N);
    w.promote(0..N);
    // Set by the writer once `note` returned: from then on the host view must be refused while the page is a tile.
    let wrote: Vec<AtomicBool> = (0..N).map(|_| AtomicBool::new(false)).collect();
    let stop = AtomicBool::new(false);
    let served = AtomicU64::new(0);
    std::thread::scope(|s| {
        for seed in 1..3u64 {
            let (w, wrote, stop, served) = (&w, &wrote, &stop, &served);
            s.spawn(move || {
                let mut x = seed * 0x9E37_79B9;
                while !stop.load(SeqCst) {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let p = (x >> 33) % (N - 4);
                    let written = (p..p + 4).any(|q| wrote[q as usize].load(SeqCst));
                    let g = stamp::generation();
                    let ok = host_view_ok(w.at(p), 4 * P);
                    let tiles = PUBLISHED.load().owns_any(w.at(p), 4 * P);
                    if ok && tiles && g & 1 == 0 && stamp::generation() == g {
                        served.fetch_add(1, Relaxed);
                        // A written page may only be in it as a host page.
                        if written {
                            let map = PUBLISHED.load();
                            let bad = (p..p + 4).find(|&q| wrote[q as usize].load(SeqCst) && map.owns_any(w.at(q), 1));
                            assert!(bad.is_none() || stamp::generation() != g, "page {bad:?} is a written tile");
                        }
                    }
                    let _ = try_grant(w.at(p), 4 * P);
                }
            });
        }
        for p in (0..N).step_by(5) {
            std::thread::sleep(std::time::Duration::from_millis(3));
            written::note(&[(w.at(p), 32)]);
            wrote[p as usize].store(true, SeqCst);
            if !w.is_tile(p) {
                w.promote([p]);
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        stop.store(true, SeqCst);
    });
    assert!(served.load(Relaxed) > 0);
}

/// The room of a host address, cached and from the tables, over random grants, writes, promotions and demotions.
#[test]
fn the_cached_host_room_is_the_tables() {
    let _serial = crate::test_serial::lock();
    const N: u64 = 40;
    let w = World::new(N);
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    for step in 0..1500 {
        let p = rnd(N);
        match rnd(6) {
            0 | 1 if !w.is_tile(p) => w.promote([p]),
            2 => drop(try_grant(w.at(p), (1 + rnd(8)).min(N - p) * P)),
            3 if step % 40 == 0 => drop(written::note(&[(w.at(p), 4)])),
            4 => drop(demote_keys_batch(&[w.key(p)], DemotePolicy::NoBan)),
            _ => {}
        }
        for _ in 0..6 {
            let a = w.at(rnd(N)) + rnd(P);
            let host = HOST_DEV + a;
            // The model: host pages and granted tiles up to the first tile without a grant.
            let first = (a - w.va) / P;
            let end = (first..N).find(|&q| w.is_tile(q) && !w.granted(q)).unwrap_or(N);
            let got = resource::device_room_for(a, host);
            if end > first {
                assert_eq!(got, Some(w.at(end) - a), "step {step} {a:#x}");
                assert!(host_view_ok(a, w.at(end) - a));
            } else {
                assert!(!host_view_ok(a, 1));
            }
        }
    }
}

/// A remap through the engine's own path: the marked view is dropped, its tile stays written.
#[test]
fn a_remap_keeps_what_was_written() {
    let _serial = crate::test_serial::lock();
    let w = World::new(8);
    w.promote([2]);
    assert!(REG.lock().add_alias(w.key(2), w.at(5)));
    written::note(&[(w.at(5), 4)]);
    {
        let reg = REG.lock();
        for (va, key) in reg.views_in(w.at(5), w.at(6)) {
            dropping(&reg, va, key);
        }
    }
    assert!(w.state(2).wrote.load(SeqCst));
    // The engine calls the same under its own switch (`enabled`), which is off here: it must not panic or lock twice.
    sync::on_remapped(w.at(5), P);
}

/// w416-cap: with the engine off (a capture run) a memo hit still asked for promotions, the worker closed the pages, and
/// the fault hook did not ask the tiles whose they were: the title's first write to one was an access violation.
#[test]
fn an_engine_that_is_off_is_asked_for_no_promotion() {
    let _serial = crate::test_serial::lock();
    let w = World::new(4);
    TEST_ENABLED.store(false, SeqCst);
    assert!(!crate::phys::vram_tiles::enabled(), "no device: off");
    let before = promote::REQUESTED.load(SeqCst);
    stamp::maybe_request_promote(w.at(1), P);
    let asked = promote::REQUESTED.load(SeqCst) - before;
    TEST_ENABLED.store(true, SeqCst);
    assert_eq!(asked, 0, "the worker would close the page");
    stamp::maybe_request_promote(w.at(2), P);
    assert_eq!(promote::REQUESTED.load(SeqCst) - before, 1, "on: asked as before");
}

/// Whoever closed a page answers its fault, whatever the switch says by then.
#[test]
fn a_tile_answers_its_fault_with_the_engine_off() {
    let _serial = crate::test_serial::lock();
    let w = World::new(4);
    w.promote([1]);
    TEST_ENABLED.store(false, SeqCst);
    let read = victory_devmem::park::Fault { write: false, ..Default::default() };
    let said = crate::phys::vram::on_fault(w.at(1) + 0x8a0, false, read);
    TEST_ENABLED.store(true, SeqCst);
    assert_eq!(said, Some(true), "None goes on to the title as an access violation");
}
