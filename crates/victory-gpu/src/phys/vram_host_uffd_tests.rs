//! Tests for `userfaultfd` write-protect (`VICTORY_VRAM_TILES_UFFD_WP=1`):
//! interval bookkeeping, zero VMA splits, multi-threaded real CPU write interception (zero missed
//! writes), `MAP_FIXED` hole `ENOENT` recovery, randomized state transitions including
//! `WP <-> MADV_GUARD`, and a standalone convoy benchmark (`#[ignore]`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::*;
use crate::phys::vram_host::{open_pages, rearm, reprotect_read};
use victory_devmem::GRANULE as P;

const RW: (bool, bool) = (true, true);
const RO: (bool, bool) = (true, false);
const NONE: (bool, bool) = (false, false);

struct Mem {
    base: u64,
    len: u64,
    fd: i32,
}

impl Mem {
    fn new(n: u64) -> Self {
        let len = n * P;
        // SAFETY: our own memfd and 64 KiB-aligned shared mapping.
        unsafe {
            let fd = libc::memfd_create(c"uffd-wp-test".as_ptr(), libc::MFD_CLOEXEC);
            assert!(fd >= 0 && libc::ftruncate(fd, len as i64) == 0);
            let r = libc::mmap(
                std::ptr::null_mut(),
                (len + P) as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            let base = (r as u64).next_multiple_of(P);
            let m = libc::mmap(
                base as *mut _,
                len as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                0,
            );
            assert_eq!(m as u64, base);
            for g in 0..n {
                std::ptr::write_bytes((base + g * P) as *mut u8, (g % 200) as u8 + 1, P as usize);
            }
            Mem { base, len, fd }
        }
    }

    fn at(&self, g: u64) -> u64 {
        self.base + g * P
    }

    fn access(&self, va: u64) -> (bool, bool) {
        self.access_off(va, va - self.base)
    }

    fn access_off(&self, va: u64, fd_off: u64) -> (bool, bool) {
        let mut b = 0u8;
        // SAFETY: one-byte probe via `process_vm_{readv,writev}` on our own page.
        unsafe {
            assert_eq!(libc::pread(self.fd, (&raw mut b).cast(), 1, fd_off as i64), 1);
            let mut c = b;
            let l = libc::iovec { iov_base: (&raw mut c).cast(), iov_len: 1 };
            let r = libc::iovec { iov_base: va as *mut _, iov_len: 1 };
            let read = libc::process_vm_readv(libc::getpid(), &l, 1, &r, 1, 0) == 1;
            assert!(!read || c == b);
            (read, libc::process_vm_writev(libc::getpid(), &l, 1, &r, 1, 0) == 1)
        }
    }

    fn vma_count(&self) -> usize {
        let text = std::fs::read_to_string("/proc/self/maps").unwrap();
        let (lo, hi) = (self.base, self.base + self.len);
        text.lines()
            .filter_map(|line| {
                let mut it = line.split_whitespace().next()?.split('-');
                let s = u64::from_str_radix(it.next()?, 16).ok()?;
                let e = u64::from_str_radix(it.next()?, 16).ok()?;
                Some((s, e))
            })
            .filter(|&(s, e)| e > lo && s < hi)
            .count()
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        // SAFETY: owned mapping and descriptor.
        unsafe {
            libc::munmap(self.base as *mut _, self.len as usize);
            libc::close(self.fd);
        }
    }
}

fn enable_uffd() -> bool {
    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::set_var("VICTORY_VRAM_TILES_UFFD_WP", "1") };
    if !on() {
        eprintln!("skipped: userfaultfd write-protect unavailable on this kernel");
        return false;
    }
    true
}

#[test]
fn interval_insert_and_subtract() {
    let mut m = BTreeMap::new();
    insert_interval(&mut m, 0x1000, 0x3000);
    insert_interval(&mut m, 0x3000, 0x5000);
    insert_interval(&mut m, 0x8000, 0xA000);
    assert_eq!(m.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), vec![(0x1000, 0x5000), (0x8000, 0xA000)]);
    subtract_interval(&mut m, 0x2000, 0x4000);
    assert_eq!(
        m.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(),
        vec![(0x1000, 0x2000), (0x4000, 0x5000), (0x8000, 0xA000)]
    );
    insert_interval(&mut m, 0x1800, 0x9000);
    assert_eq!(m.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), vec![(0x1000, 0xA000)]);
}

#[test]
fn wp_allows_reads_blocks_writes_and_keeps_one_vma() {
    if !enable_uffd() {
        return;
    }
    let m = Mem::new(16);
    assert_eq!(m.vma_count(), 1);
    let ranges: Vec<(u64, u64)> = (0..16).step_by(2).map(|g| (m.at(g), P)).collect();
    reprotect_read(&ranges).unwrap();
    for g in 0..16 {
        let want = if g % 2 == 0 { RO } else { RW };
        assert_eq!(m.access(m.at(g)), want, "granule {g}");
    }
    assert_eq!(m.vma_count(), 1, "alternating WP granules must not split the VMA");
    open_pages(&ranges).unwrap();
    for g in 0..16 {
        assert_eq!(m.access(m.at(g)), RW, "granule {g} after open");
    }
    assert_eq!(m.vma_count(), 1);
}

#[test]
fn no_write_to_a_protected_page_is_missed() {
    if !enable_uffd() {
        return;
    }
    const N: usize = 16;
    static SEEN_BASE: AtomicU64 = AtomicU64::new(0);
    static SEEN_FD: AtomicU64 = AtomicU64::new(0);
    static SEEN_MASK: AtomicU64 = AtomicU64::new(0);
    static FAULT_COUNT: AtomicU64 = AtomicU64::new(0);
    static PREWRITE_OK: AtomicBool = AtomicBool::new(true);

    fn hook(addr: u64) -> Option<bool> {
        let base = SEEN_BASE.load(Ordering::Acquire);
        let fd = SEEN_FD.load(Ordering::Acquire) as i32;
        if addr < base || addr >= base + (N as u64) * P {
            return None;
        }
        let g = (addr - base) / P;
        let mut b = 0u8;
        // SAFETY: reading our test memfd byte before clearing WP.
        let got = unsafe { libc::pread(fd, (&raw mut b).cast(), 1, (g * P) as i64) };
        let sentinel = (g % 200) as u8 + 1;
        if got != 1 || b != sentinel {
            PREWRITE_OK.store(false, Ordering::Release);
        }
        SEEN_MASK.fetch_or(1u64 << g, Ordering::Release);
        FAULT_COUNT.fetch_add(1, Ordering::Release);
        let _ = open_pages(&[(base + g * P, P)]);
        Some(true)
    }

    let m = Mem::new(N as u64);
    SEEN_BASE.store(m.base, Ordering::Release);
    SEEN_FD.store(m.fd as u64, Ordering::Release);
    SEEN_MASK.store(0, Ordering::Release);
    FAULT_COUNT.store(0, Ordering::Release);
    PREWRITE_OK.store(true, Ordering::Release);
    *TEST_HOOK.lock() = Some(hook);

    let all: Vec<(u64, u64)> = (0..N as u64).map(|g| (m.at(g), P)).collect();
    reprotect_read(&all).unwrap();
    assert_eq!(m.vma_count(), 1);

    // 4 threads concurrently perform real CPU reads (must not fault) and real CPU writes (must fault).
    std::thread::scope(|s| {
        for t in 0..4u64 {
            let base = m.base;
            s.spawn(move || {
                for g in (t..N as u64).step_by(4) {
                    let p = (base + g * P) as *mut u8;
                    // SAFETY: valid mapped granule of `m`.
                    unsafe {
                        assert_eq!(p.read_volatile(), (g % 200) as u8 + 1, "read must see original byte");
                        let mark = 0xE0u8.wrapping_add(g as u8);
                        p.write_volatile(mark);
                        assert_eq!(p.read_volatile(), mark, "write must complete after fault handler");
                    }
                }
            });
        }
    });

    *TEST_HOOK.lock() = None;
    assert!(PREWRITE_OK.load(Ordering::Acquire), "handler must fire BEFORE the store alters the memfd byte");
    assert_eq!(SEEN_MASK.load(Ordering::Acquire), (1u64 << N) - 1, "every WP granule must deliver a fault");
    assert_eq!(FAULT_COUNT.load(Ordering::Acquire), N as u64);
    assert_eq!(m.vma_count(), 1);
}

#[test]
fn remap_hole_triggers_enoent_retry_and_recovers() {
    if !enable_uffd() {
        return;
    }
    let m = Mem::new(8);
    reprotect_read(&[(m.at(0), P)]).unwrap();
    assert_eq!(m.access(m.at(0)), RO);
    let before = RETRY_ENOENT.load(Relaxed);

    // Replace granule 4 with a fresh MAP_SHARED mapping (unregistered hole inside the 8-granule range).
    // SAFETY: replacing our own granule 4 with an offset from our own memfd.
    let p = unsafe {
        libc::mmap(
            m.at(4) as *mut _,
            P as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            m.fd,
            0,
        )
    };
    assert_eq!(p as u64, m.at(4));
    reprotect_read(&[(m.at(4), P)]).unwrap();
    assert!(RETRY_ENOENT.load(Relaxed) > before, "expected ENOENT retry after MAP_FIXED remap");
    assert_eq!(m.access_off(m.at(4), 0), RO);
    open_pages(&[(m.at(0), P), (m.at(4), P)]).unwrap();
    assert_eq!(m.access(m.at(0)), RW);
    assert_eq!(m.access_off(m.at(4), 0), RW);
}

#[test]
fn randomized_state_machine_matches_mprotect_and_avoids_guard_hang() {
    if !enable_uffd() {
        return;
    }
    const N: usize = 8;
    let m = Mem::new(N as u64);
    let mut state = [RW; N];
    let mut rng = 0x5EED_CAFE_1234_5678u64;
    let mut next = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };

    for step in 0..200 {
        let g = (next() as usize) % N;
        let op = (next() % 4) as u8;
        let range = [(m.at(g as u64), P)];
        match op {
            0 => {
                // -> RW
                open_pages(&range).unwrap();
                state[g] = RW;
            }
            1 => {
                // -> RO (includes GUARD -> RO and RW -> RO)
                reprotect_read(&range).unwrap();
                state[g] = RO;
            }
            2 => {
                // -> NONE (includes WP -> NONE which must NOT call MADV_GUARD_INSTALL)
                rearm(&range).unwrap();
                state[g] = NONE;
            }
            _ => {
                // Mixed 2-granule batch when g + 1 < N
                if g + 1 < N {
                    let two = [(m.at(g as u64), 2 * P)];
                    if step % 2 == 0 {
                        reprotect_read(&two).unwrap();
                        state[g] = RO;
                        state[g + 1] = RO;
                    } else {
                        rearm(&two).unwrap();
                        state[g] = NONE;
                        state[g + 1] = NONE;
                    }
                }
            }
        }
        assert_eq!(m.access(m.at(g as u64)), state[g], "step {step} granule {g} op {op}");
    }
    let all = [(m.base, m.len)];
    open_pages(&all).unwrap();
    for g in 0..N {
        assert_eq!(m.access(m.at(g as u64)), RW);
    }
}

/// Standalone CPU convoy stress test reproducing `w258`:
/// - `mmap` thread: alternating `MAP_SHARED` / `MAP_ANONYMOUS` `MAP_FIXED` (like `xmem.map`/`xmem.zero`)
/// - `protect` thread: alternating 64 KiB read-only tile protects & opens (like `vram-promote` / `demote_open`)
/// - `populate` thread: `MADV_POPULATE_WRITE` over fresh 64 MiB memfd mappings in sliced chunks (like `import.prefault`)
/// - `fault` thread: touches fresh anonymous pages (exercises per-VMA-lock vs `mmap_lock`)
#[test]
#[ignore]
fn bench_mmap_lock_convoy() {
    if !enable_uffd() {
        return;
    }
    let run_case = |label: &str, use_uffd: bool, slice_bytes: usize, adaptive: bool| {
        const ARENA_TILES: usize = 1024; // 64 MiB
        const ARENA_LEN: usize = ARENA_TILES * P as usize;
        const POP_LEN: usize = 64 << 20;
        const XMEM_LEN: usize = 16 << 20;

        let fd = unsafe { libc::memfd_create(c"convoy".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0 && unsafe { libc::ftruncate(fd, POP_LEN as i64) } == 0);
        let arena = unsafe {
            let r = libc::mmap(std::ptr::null_mut(), ARENA_LEN + P as usize, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            let base = (r as u64).next_multiple_of(P);
            assert_eq!(libc::mmap(base as *mut _, ARENA_LEN, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, fd, 0) as u64, base);
            base
        };
        if use_uffd {
            uffd_wp::register(arena, ARENA_LEN as u64).unwrap();
        }
        let xmem = unsafe {
            let p = libc::mmap(std::ptr::null_mut(), XMEM_LEN, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            assert_ne!(p, libc::MAP_FAILED);
            p as usize
        };

        let stop = AtomicBool::new(false);
        let dur = Duration::from_secs(2);
        let mut mmap_us = Vec::new();
        let mut prot_us = Vec::new();
        let mut pop_slices = 0u64;
        let mut pop_max_us = 0u64;
        let mut fault_pages = 0u64;
        let mut fault_max_us = 0u64;
        let vmas_peak = AtomicU64::new(0);

        std::thread::scope(|s| {
            let h_mmap = s.spawn(|| {
                let mut lat = Vec::with_capacity(65536);
                let mut i = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    let off = (i % 64) * 65536;
                    let addr = xmem + (i % 128) * 65536;
                    let t = Instant::now();
                    unsafe {
                        if i % 4 == 0 {
                            libc::mmap(addr as *mut _, 65536, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED, -1, 0);
                        } else {
                            libc::mmap(addr as *mut _, 65536, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, fd, off as i64);
                        }
                    }
                    lat.push(t.elapsed().as_micros() as u64);
                    i += 1;
                }
                lat
            });
            let h_prot = s.spawn(|| {
                let mut lat = Vec::with_capacity(65536);
                let mut round = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    let on_wp = round % 2 == 0;
                    for t_idx in (0..ARENA_TILES).step_by(2) {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let va = arena + (t_idx as u64) * P;
                        let t = Instant::now();
                        if use_uffd {
                            if on_wp {
                                let _ = uffd_wp::protect(va, P);
                            } else {
                                uffd_wp::clear(va, P);
                            }
                        } else {
                            let p = if on_wp { libc::PROT_READ } else { libc::PROT_READ | libc::PROT_WRITE };
                            unsafe { libc::mprotect(va as *mut _, P as usize, p) };
                        }
                        lat.push(t.elapsed().as_micros() as u64);
                    }
                    if round == 0 {
                        let text = std::fs::read_to_string("/proc/self/maps").unwrap();
                        let c = text.lines().filter(|l| {
                            let mut it = l.split_whitespace().next().unwrap_or("").split('-');
                            let s = u64::from_str_radix(it.next().unwrap_or("0"), 16).unwrap_or(0);
                            let e = u64::from_str_radix(it.next().unwrap_or("0"), 16).unwrap_or(0);
                            e > arena && s < arena + ARENA_LEN as u64
                        }).count() as u64;
                        vmas_peak.fetch_max(c, Ordering::Relaxed);
                    }
                    round += 1;
                }
                lat
            });
            let h_pop = s.spawn(|| {
                let mut slices = 0u64;
                let mut max_us = 0u64;
                let mut cur = slice_bytes as u64;
                while !stop.load(Ordering::Relaxed) {
                    let p = unsafe { libc::mmap(std::ptr::null_mut(), POP_LEN, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
                    if p == libc::MAP_FAILED {
                        break;
                    }
                    let mut at = 0usize;
                    while at < POP_LEN && !stop.load(Ordering::Relaxed) {
                        let n = (cur as usize).min(POP_LEN - at);
                        let t = Instant::now();
                        unsafe { libc::madvise((p as usize + at) as *mut _, n, libc::MADV_POPULATE_WRITE) };
                        let us = t.elapsed().as_micros() as u64;
                        max_us = max_us.max(us);
                        slices += 1;
                        at += n;
                        if adaptive {
                            cur = crate::prefault::next_slice_coop(cur, us, slice_bytes as u64);
                        }
                    }
                    unsafe { libc::munmap(p, POP_LEN) };
                }
                (slices, max_us)
            });
            let h_fault = s.spawn(|| {
                let mut pages = 0u64;
                let mut max_us = 0u64;
                let len = 16 << 20;
                while !stop.load(Ordering::Relaxed) {
                    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
                    if p == libc::MAP_FAILED {
                        break;
                    }
                    let mut off = 0usize;
                    while off < len && !stop.load(Ordering::Relaxed) {
                        let t = Instant::now();
                        unsafe { ((p as usize + off) as *mut u8).write_volatile(1) };
                        max_us = max_us.max(t.elapsed().as_micros() as u64);
                        pages += 1;
                        off += 4096;
                    }
                    unsafe { libc::munmap(p, len) };
                }
                (pages, max_us)
            });
            std::thread::sleep(dur);
            stop.store(true, Ordering::Relaxed);
            mmap_us = h_mmap.join().unwrap();
            prot_us = h_prot.join().unwrap();
            let p = h_pop.join().unwrap();
            pop_slices = p.0;
            pop_max_us = p.1;
            let f = h_fault.join().unwrap();
            fault_pages = f.0;
            fault_max_us = f.1;
        });

        let stats = |v: &mut Vec<u64>| -> (u64, f64, u64, u64) {
            if v.is_empty() {
                return (0, 0.0, 0, 0);
            }
            v.sort_unstable();
            let sum: u64 = v.iter().sum();
            let p95 = v[v.len() * 95 / 100];
            let max = *v.last().unwrap();
            (v.len() as u64, sum as f64 / v.len() as f64, p95, max)
        };
        let (mn, mavg, mp95, mmax) = stats(&mut mmap_us);
        let (pn, pavg, pp95, pmax) = stats(&mut prot_us);
        eprintln!(
            "{label:28} | vmas={:4} | mmap n={mn:6} avg={mavg:6.1} p95={mp95:5} max={mmax:6} us | prot n={pn:6} avg={pavg:6.1} p95={pp95:5} max={pmax:6} us | pop slices={pop_slices:5} max={pop_max_us:5} us | fault n={fault_pages:6} max={fault_max_us:5} us",
            vmas_peak.load(Ordering::Relaxed)
        );
        unsafe {
            libc::munmap(xmem as *mut _, XMEM_LEN);
            libc::munmap(arena as *mut _, ARENA_LEN);
            libc::close(fd);
        }
    };

    eprintln!("=== mmap_lock convoy stress test (2 s each, Linux 7.3.9) ===");
    run_case("mprotect + 2MiB fixed", false, 2 << 20, false);
    run_case("mprotect + 2MiB adapt", false, 2 << 20, true);
    run_case("mprotect + 256KiB adapt", false, 256 << 10, true);
    run_case("uffd_wp  + 2MiB fixed", true, 2 << 20, false);
    run_case("uffd_wp  + 2MiB adapt", true, 2 << 20, true);
    run_case("uffd_wp  + 512KiB adapt", true, 512 << 10, true);
    run_case("uffd_wp  + 256KiB adapt", true, 256 << 10, true);
}
