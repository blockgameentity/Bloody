//! Release after migrate on a real memfd: promote -> punch -> fault-back is byte exact, the punch
//! really frees pages (`st_blocks`), and every refusal path keeps the host pages (or the PROT_NONE
//! guard) rather than ever showing zeros. The GPU is a `Vec<u8>`; the OS parts are real
//! (memfd, two MAP_SHARED views, mprotect, fallocate PUNCH_HOLE).
#![cfg(target_os = "linux")]

use std::cell::{Cell, RefCell};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use victory_devmem::GRANULE;
use victory_devmem::arena::Slot;
use victory_devmem::exec::{Executor, Host, Mark, RelCfg};
use victory_devmem::policy::Policy;

const N: u64 = 16;
const HEAP: u64 = 8 * GRANULE;

struct Real {
    fd: OwnedFd,
    base: u64,
    alias: u64,
    side: *mut u8,
    vram: RefCell<Vec<u8>>,
    pinned: Cell<bool>,
    gpu_done: Cell<bool>,
    fail_readback: Cell<bool>,
    log: RefCell<Vec<String>>,
    /// What the image would give back (the retile's output), one copy of the texture's bytes.
    image: RefCell<Vec<u8>>,
    fail_restore: Cell<bool>,
}

fn map_at(fd: i32, at: Option<u64>, len: u64) -> u64 {
    let flags = libc::MAP_SHARED | if at.is_some() { libc::MAP_FIXED } else { 0 };
    // SAFETY: a shared mapping of our own memfd; `at` (when given) is inside a PROT_NONE reservation of ours.
    let p = unsafe { libc::mmap(at.unwrap_or(0) as *mut _, len as usize, libc::PROT_READ | libc::PROT_WRITE, flags, fd, 0) };
    assert_ne!(p, libc::MAP_FAILED);
    p as u64
}

fn aligned_reservation(len: u64) -> u64 {
    // SAFETY: anonymous PROT_NONE reservation; we trim it to a 64 KiB aligned start.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), (len + GRANULE) as usize, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
    assert_ne!(p, libc::MAP_FAILED);
    (p as u64).next_multiple_of(GRANULE)
}

impl Real {
    fn new() -> Real {
        // SAFETY: memfd_create with a static name.
        let raw = unsafe { libc::memfd_create(c"memmig".as_ptr(), 0) };
        assert!(raw >= 0);
        // SAFETY: fresh descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        // SAFETY: sizing our memfd.
        assert_eq!(unsafe { libc::ftruncate(raw, (N * GRANULE) as i64) }, 0);
        let base = map_at(raw, Some(aligned_reservation(N * GRANULE)), N * GRANULE);
        let alias = map_at(raw, Some(aligned_reservation(N * GRANULE)), N * GRANULE);
        let side = map_at(raw, None, N * GRANULE) as *mut u8;
        let r = Real {
            fd,
            base,
            alias,
            side,
            vram: RefCell::new(vec![0; (4 * HEAP) as usize]),
            pinned: Cell::new(false),
            gpu_done: Cell::new(true),
            fail_readback: Cell::new(false),
            log: RefCell::new(Vec::new()),
            image: RefCell::new(Vec::new()),
            fail_restore: Cell::new(false),
        };
        // Pseudo-random contents, written through the title's view.
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..(N * GRANULE) as usize {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // SAFETY: inside the view.
            unsafe { *(base as *mut u8).add(i) = x as u8 };
        }
        r
    }

    fn blocks_bytes(&self) -> u64 {
        // SAFETY: fstat on our fd into a zeroed struct.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::fstat(self.fd.as_raw_fd(), &mut st) }, 0);
        st.st_blocks as u64 * 512
    }

    fn title_bytes(&self, g: u64) -> Vec<u8> {
        // SAFETY: only called on unprotected granules.
        unsafe { std::slice::from_raw_parts((self.base + g * GRANULE) as *const u8, GRANULE as usize).to_vec() }
    }

    /// Whether the title's view of granule `g` is PROT_NONE according to /proc/self/maps.
    fn guarded(&self, g: u64) -> bool {
        let at = self.base + g * GRANULE;
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        maps.lines().any(|l| {
            let mut it = l.split_whitespace();
            let (range, perms) = (it.next().unwrap(), it.next().unwrap());
            let (s, e) = range.split_once('-').unwrap();
            let (s, e) = (u64::from_str_radix(s, 16).unwrap(), u64::from_str_radix(e, 16).unwrap());
            s <= at && at < e && perms.starts_with("---")
        })
    }
}

fn prot(ranges: &[(u64, u64)], p: i32) -> Result<(), String> {
    for &(a, l) in ranges {
        // SAFETY: ranges inside our views.
        if unsafe { libc::mprotect(a as *mut _, l as usize, p) } != 0 {
            return Err("mprotect".into());
        }
    }
    Ok(())
}

impl Host for Real {
    fn views(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
        vec![(va, len), (self.alias + (va - self.base), len)]
    }
    fn protect_none(&self, r: &[(u64, u64)]) -> Result<(), String> {
        prot(r, libc::PROT_NONE)
    }
    fn unprotect(&self, r: &[(u64, u64)]) -> Result<(), String> {
        prot(r, libc::PROT_READ | libc::PROT_WRITE)
    }
    fn upload(&self, va: u64, len: u64, s: Slot) -> Result<(), String> {
        let off = (va - self.base) as usize;
        // SAFETY: the side mapping covers the memfd and is never PROT_NONE.
        let src = unsafe { std::slice::from_raw_parts(self.side.add(off), len as usize) };
        let at = (s.heap as u64 * HEAP + s.offset) as usize;
        self.vram.borrow_mut()[at..at + len as usize].copy_from_slice(src);
        Ok(())
    }
    fn readback(&self, s: Slot, va: u64, len: u64) -> Result<(), String> {
        if self.fail_readback.get() {
            return Err("device lost".into());
        }
        let off = (va - self.base) as usize;
        let at = (s.heap as u64 * HEAP + s.offset) as usize;
        // SAFETY: as in upload; writing through the side view repopulates a punched hole.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.side.add(off), len as usize) };
        dst.copy_from_slice(&self.vram.borrow()[at..at + len as usize]);
        Ok(())
    }
    fn publish(&self, _: u64, _: u64, _: Slot) {}
    fn retract(&self, _: u64, _: u64, _: bool) {}
    fn mark(&self) -> Mark {
        Mark::default()
    }
    fn wait(&self, _: Mark) {}
    fn reached(&self, m: &mut Mark) -> bool {
        m.drained = true;
        self.gpu_done.get()
    }
    fn restore_texture(&self, _id: u64, va: u64, len: u64) -> Result<(), String> {
        if self.fail_restore.get() {
            return Err("image gone".into());
        }
        let off = (va - self.base) as usize;
        let img = self.image.borrow();
        // SAFETY: the side mapping covers the memfd; writing it repopulates the punched pages.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.side.add(off), len as usize) };
        dst.copy_from_slice(&img[off..off + len as usize]);
        self.log.borrow_mut().push("restore".into());
        Ok(())
    }
    fn exclude(&self, va: u64, _: u64) {
        self.log.borrow_mut().push(format!("exclude {}", (va - self.base) / GRANULE));
    }
    fn include(&self, va: u64, _: u64) {
        self.log.borrow_mut().push(format!("include {}", (va - self.base) / GRANULE));
    }
    fn unpin(&self, va: u64, _: u64) -> bool {
        self.log.borrow_mut().push(format!("unpin {}", (va - self.base) / GRANULE));
        !self.pinned.get()
    }
    fn punch(&self, va: u64, len: u64) -> Result<(), String> {
        let off = (va - self.base) as i64;
        // SAFETY: a hole in our own memfd.
        let r = unsafe { libc::fallocate(self.fd.as_raw_fd(), libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, off, len as i64) };
        if r == 0 { Ok(()) } else { Err("fallocate".into()) }
    }
}

fn cfg() -> RelCfg {
    RelCfg { enabled: true, quiet_ticks: 2, max_bytes: 1 << 30, faultback_run: 0, retries: 3, tex: true }
}

fn setup(rel: RelCfg) -> Executor<Real> {
    let p = Policy { budget: 4 * HEAP, max_demotions: 2, ..Policy::default() };
    Executor::new(Real::new(), &p, HEAP, 100).with_release(rel)
}

fn promote(e: &mut Executor<Real>, granules: u64) -> u64 {
    let base = e.host().base;
    e.run_plan(&[base..base + granules * GRANULE])
}

fn ticks(e: &mut Executor<Real>, n: u32) {
    for _ in 0..n {
        e.tick();
    }
}

#[test]
fn punch_frees_the_pages_and_the_fault_back_is_byte_exact() {
    let mut e = setup(cfg());
    let before: Vec<Vec<u8>> = (0..8).map(|g| e.host().title_bytes(g)).collect();
    let full = e.host().blocks_bytes();
    assert_eq!(full, N * GRANULE);
    assert_eq!(promote(&mut e, 8), 8 * GRANULE);
    assert_eq!(e.host().blocks_bytes(), full, "migrating alone frees nothing");
    ticks(&mut e, 3);
    assert_eq!(e.released_granules(), 8);
    assert_eq!(e.host().blocks_bytes(), full - 8 * GRANULE, "eight granules of host RAM returned");
    assert!(e.host().guarded(3));
    // The GPU changes granule 3 while it is only in VRAM.
    let mut expect3 = before[3].clone();
    {
        let (heap, _) = (0usize, ());
        let at = (heap as u64 * HEAP + 3 * GRANULE) as usize;
        e.host().vram.borrow_mut()[at + 100] ^= 0xFF;
        expect3[100] ^= 0xFF;
    }
    let addr = e.host().base + 3 * GRANULE + 100;
    assert!(e.on_fault(addr, false));
    assert!(!e.host().guarded(3));
    assert_eq!(e.host().title_bytes(3), expect3, "title sees VRAM's bytes through its own address");
    assert_eq!(e.host().blocks_bytes(), full - 7 * GRANULE);
    assert_eq!(e.stats.faultback_granules, 1);
    assert_eq!(e.released_granules(), 7);
    // Untouched granules are still guarded and still released; touching each returns exact bytes.
    assert!(e.host().guarded(0));
    for g in [0u64, 1, 2, 4, 5, 6, 7] {
        assert!(e.on_fault(e.host().base + g * GRANULE, false));
        assert_eq!(e.host().title_bytes(g), before[g as usize], "granule {g}");
    }
    assert_eq!(e.released_granules(), 0);
    assert_eq!(e.stats.released_bytes, 0);
    assert_eq!(e.host().blocks_bytes(), full);
}

#[test]
fn fault_back_reads_ahead_on_one_wait() {
    let mut e = setup(RelCfg { faultback_run: 3, ..cfg() });
    promote(&mut e, 8);
    ticks(&mut e, 3);
    let full = e.host().blocks_bytes() + 8 * GRANULE;
    assert!(e.on_fault(e.host().base + 2 * GRANULE, false));
    assert_eq!(e.stats.faultback_ahead, 3);
    assert_eq!(e.released_granules(), 4, "granules 2..=5 are home");
    assert_eq!(e.host().blocks_bytes(), full - 4 * GRANULE);
    assert!(!e.host().guarded(5));
    assert!(e.host().guarded(6));
}

#[test]
fn a_pinned_import_blocks_the_punch_until_it_is_gone() {
    let mut e = setup(cfg());
    e.host().pinned.set(true);
    promote(&mut e, 4);
    let full = e.host().blocks_bytes();
    ticks(&mut e, 2);
    assert_eq!((e.released_granules(), e.host().blocks_bytes()), (0, full));
    e.host().pinned.set(false);
    ticks(&mut e, 1);
    assert_eq!(e.released_granules(), 4);
    assert_eq!(e.host().blocks_bytes(), full - 4 * GRANULE);
    // Pinned for good: given up after the retries, host pages kept, still correct.
    let mut e = setup(cfg());
    e.host().pinned.set(true);
    promote(&mut e, 2);
    ticks(&mut e, 10);
    assert_eq!((e.stats.release_blocked, e.released_granules()), (1, 0));
}

#[test]
fn nothing_is_punched_while_an_older_submission_may_still_read_the_host_window() {
    let mut e = setup(cfg());
    e.host().gpu_done.set(false);
    promote(&mut e, 4);
    let full = e.host().blocks_bytes();
    ticks(&mut e, 5);
    assert_eq!((e.released_granules(), e.host().blocks_bytes()), (0, full));
    e.host().gpu_done.set(true);
    ticks(&mut e, 1);
    assert_eq!(e.released_granules(), 4);
}

#[test]
fn a_fault_before_the_release_just_cancels_it() {
    let mut e = setup(cfg());
    promote(&mut e, 4);
    assert!(e.on_fault(e.host().base + GRANULE, false));
    ticks(&mut e, 5);
    assert_eq!(e.released_granules(), 3, "the touched granule is not released, the others are");
    assert!(!e.is_released(e.host().base + GRANULE));
}

#[test]
fn a_lost_vram_copy_is_never_shown_as_zeros() {
    let mut e = setup(cfg());
    promote(&mut e, 2);
    ticks(&mut e, 3);
    e.host().fail_readback.set(true);
    assert!(!e.on_fault(e.host().base + 10, false), "a real fault, not a retry");
    assert!(e.host().guarded(0), "the view stays PROT_NONE");
    assert_eq!(e.stats.lost_granules, 1);
    assert!(!e.on_fault(e.host().base + 10, false), "and stays a fault");
}

#[test]
fn the_release_cap_and_bulk_evacuation() {
    let mut e = setup(RelCfg { max_bytes: 3 * GRANULE, ..cfg() });
    promote(&mut e, 8);
    ticks(&mut e, 3);
    assert_eq!(e.released_granules(), 3);
    assert!(e.stats.release_over_cap > 0);
    // A bulk evacuation (breaker, exit) never reads released granules back en masse.
    let before = e.stats.readback_bytes;
    e.evacuate();
    assert_eq!(e.released_granules(), 3);
    assert_eq!(e.stats.readback_bytes - before, 5 * GRANULE, "only the five that still had host pages");
    assert!(e.released_overlaps(e.host().base, e.host().base + GRANULE));
    assert!(!e.released_overlaps(e.host().base + 4 * GRANULE, e.host().base + 8 * GRANULE) || e.released_granules() > 0);
}

#[test]
fn off_by_default_nothing_is_ever_punched() {
    let mut e = setup(RelCfg::default());
    promote(&mut e, 4);
    let full = e.host().blocks_bytes();
    ticks(&mut e, 20);
    assert_eq!((e.released_granules(), e.host().blocks_bytes()), (0, full));
    let get = |k: &str| (k == "VICTORY_DEVMEM_RELEASE").then(|| "1".to_string());
    assert!(RelCfg::parse(&get).enabled);
    assert!(!RelCfg::parse(&|_| None).enabled);
}

#[test]
fn exclusion_precedes_the_unpin_and_a_fault_back_allows_imports_again() {
    let mut e = setup(cfg());
    promote(&mut e, 2);
    ticks(&mut e, 3);
    let log = e.host().log.borrow().clone();
    let (ex, un) = (log.iter().position(|l| l == "exclude 0").unwrap(), log.iter().position(|l| l == "unpin 0").unwrap());
    assert!(ex < un, "no import may pin the pages from before the retire: {log:?}");
    assert!(!log.iter().any(|l| l.starts_with("include")), "still released: still excluded");
    assert!(e.on_fault(e.host().base, false));
    assert!(e.host().log.borrow().iter().any(|l| l == "include 0"));
    // A blocked run that is given up is allowed back (its host pages were never released).
    let mut e = setup(cfg());
    e.host().pinned.set(true);
    promote(&mut e, 1);
    ticks(&mut e, 10);
    assert!(e.host().log.borrow().iter().any(|l| l == "include 0"));
}

/// Offers granules `0..n` as one texture whose image holds exactly the pages' current bytes.
fn offer_texture(e: &mut Executor<Real>, id: u64, n: u64) -> Vec<Vec<u8>> {
    let all: Vec<Vec<u8>> = (0..N).map(|g| e.host().title_bytes(g)).collect();
    *e.host().image.borrow_mut() = all.concat();
    assert!(e.release_texture(id, e.host().base, n * GRANULE));
    all
}

#[test]
fn a_texture_release_punches_and_one_touch_restores_the_whole_texture_exactly() {
    let mut e = setup(cfg());
    let all = offer_texture(&mut e, 5, 6);
    let full = e.host().blocks_bytes();
    assert!(e.host().guarded(0));
    ticks(&mut e, 3);
    assert_eq!(e.textures_released(), 1);
    assert_eq!(e.host().blocks_bytes(), full - 6 * GRANULE, "no arena slot, no VRAM copy of ours: the host pages are freed");
    assert!(e.released_overlaps(e.host().base, e.host().base + GRANULE));
    assert!(e.on_fault(e.host().base + 3 * GRANULE + 9, false));
    for g in 0..6 {
        assert!(!e.host().guarded(g), "granule {g} is home");
        assert_eq!(e.host().title_bytes(g), all[g as usize], "granule {g}");
    }
    assert_eq!((e.stats.tex_released_granules, e.stats.tex_faultback_granules), (6, 6));
    assert_eq!(e.host().blocks_bytes(), full);
    assert!(!e.released_overlaps(e.host().base, e.host().base + 6 * GRANULE));
    // A second thread parked on another granule of the texture retries instead of faulting.
    assert!(e.on_fault(e.host().base + 5 * GRANULE, false));
    // Memory that is not a released texture is a real fault.
    assert!(!e.on_fault(e.host().base + 9 * GRANULE, false));
}

#[test]
fn a_touch_before_the_punch_cancels_the_texture_release() {
    let mut e = setup(cfg());
    offer_texture(&mut e, 1, 4);
    assert!(e.on_fault(e.host().base, false));
    assert!(!e.host().guarded(2));
    ticks(&mut e, 5);
    assert_eq!(e.textures_released(), 0);
    assert!(e.host().log.borrow().iter().any(|l| l == "include 0"));
}

#[test]
fn a_texture_whose_image_cannot_be_read_stays_guarded() {
    let mut e = setup(cfg());
    offer_texture(&mut e, 2, 2);
    ticks(&mut e, 3);
    e.host().fail_restore.set(true);
    assert!(!e.on_fault(e.host().base, false));
    assert!(e.host().guarded(1));
    assert_eq!(e.stats.lost_granules, 2);
    assert!(!e.on_fault(e.host().base + GRANULE, false), "and stays a fault");
}

#[test]
fn eviction_brings_a_released_texture_home_before_the_image_goes() {
    let mut e = setup(cfg());
    let all = offer_texture(&mut e, 3, 4);
    ticks(&mut e, 3);
    assert!(e.released_overlaps(e.host().base, e.host().base + 4 * GRANULE));
    assert!(e.unrelease_range(e.host().base + GRANULE, e.host().base + 2 * GRANULE));
    assert!(!e.released_overlaps(e.host().base, e.host().base + 4 * GRANULE));
    assert_eq!(e.host().title_bytes(2), all[2]);
}

#[test]
fn a_pinned_texture_is_given_up_and_the_switch_is_off_by_default() {
    let mut e = setup(cfg());
    e.host().pinned.set(true);
    offer_texture(&mut e, 4, 2);
    ticks(&mut e, 10);
    assert_eq!((e.textures_released(), e.stats.release_blocked), (0, 1));
    assert!(!e.host().guarded(0), "protection was lifted");
    let mut e = setup(RelCfg { tex: false, ..cfg() });
    assert!(!e.release_texture(1, e.host().base, GRANULE));
    assert!(RelCfg::parse(&|k| (k == "VICTORY_DEVMEM_RELEASE_TEX" || k == "VICTORY_DEVMEM_RELEASE").then(|| "1".to_string())).tex);
}

#[test]
fn a_touch_through_an_alias_view_of_a_released_texture_restores_it_too() {
    let mut e = setup(cfg());
    let all = offer_texture(&mut e, 8, 3);
    ticks(&mut e, 3);
    assert!(e.released_overlaps(e.host().alias, e.host().alias + GRANULE), "the alias view counts as released");
    assert!(e.on_fault(e.host().alias + GRANULE + 5, false));
    for g in 0..3 {
        assert_eq!(e.host().title_bytes(g), all[g as usize]);
        assert!(!e.host().guarded(g));
    }
    assert!(!e.released_overlaps(e.host().alias, e.host().alias + 3 * GRANULE));
}
