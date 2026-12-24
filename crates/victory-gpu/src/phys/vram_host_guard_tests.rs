//! Guards on real memfd views. Whether the CPU could read or write a page is asked with `process_vm_readv`/`writev` on ourselves: the same
//! page tables and the same answer, `EFAULT` in place of a signal.

use super::*;
use crate::phys::vram_host::{open_pages, rearm, reprotect_read};
use victory_devmem::GRANULE as P;

/// What granule `g` is filled with.
fn byte(g: u64) -> u8 {
    (g % 251) as u8 + 1
}

struct Mem {
    base: u64,
    len: u64,
    fd: i32,
}

impl Mem {
    /// `n` granules of a fresh memfd, each filled with its number + 1; mapped 64 KiB aligned.
    fn new(n: u64) -> Self {
        let len = n * P;
        // SAFETY: our own memfd and mapping; the reservation leaves room to align.
        unsafe {
            let fd = libc::memfd_create(c"guard-test".as_ptr(), libc::MFD_CLOEXEC);
            assert!(fd >= 0 && libc::ftruncate(fd, len as i64) == 0);
            let r = libc::mmap(std::ptr::null_mut(), (len + P) as usize, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            let base = (r as u64).next_multiple_of(P);
            let rw = libc::PROT_READ | libc::PROT_WRITE;
            let m = libc::mmap(base as *mut _, len as usize, rw, libc::MAP_SHARED | libc::MAP_FIXED, fd, 0);
            assert_eq!(m as u64, base);
            for g in 0..n {
                std::ptr::write_bytes((base + g * P) as *mut u8, byte(g), P as usize);
            }
            Mem { base, len, fd }
        }
    }

    fn at(&self, g: u64) -> u64 {
        self.base + g * P
    }

    /// `(readable, writable)` at `va`; writes back the byte it finds in the memfd.
    fn access(&self, va: u64) -> (bool, bool) {
        let mut b = 0u8;
        // SAFETY: one byte of our own memory each way; a page that is closed answers `EFAULT`.
        unsafe {
            assert_eq!(libc::pread(self.fd, (&raw mut b).cast(), 1, (va - self.base) as i64), 1);
            let mut c = b;
            let (l, r) = (libc::iovec { iov_base: (&raw mut c).cast(), iov_len: 1 }, libc::iovec { iov_base: va as *mut _, iov_len: 1 });
            let read = libc::process_vm_readv(libc::getpid(), &l, 1, &r, 1, 0) == 1;
            assert!(!read || c == b);
            (read, libc::process_vm_writev(libc::getpid(), &l, 1, &r, 1, 0) == 1)
        }
    }

    fn intact(&self) {
        let mut buf = vec![0u8; self.len as usize];
        // SAFETY: into our own buffer.
        assert_eq!(unsafe { libc::pread(self.fd, buf.as_mut_ptr().cast(), buf.len(), 0) }, buf.len() as isize);
        assert!(buf.chunks(P as usize).enumerate().all(|(g, c)| c.iter().all(|&b| b == byte(g as u64))));
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        // SAFETY: ours, unused from here.
        unsafe {
            libc::munmap(self.base as *mut _, self.len as usize);
            libc::close(self.fd);
        }
    }
}

const RW: (bool, bool) = (true, true);
const RO: (bool, bool) = (true, false);
const NONE: (bool, bool) = (false, false);

/// Switches guards on for this process (nextest runs a test per process). `false`: a kernel without them, nothing to test.
fn guards() -> bool {
    // SAFETY: before any other thread of the test exists.
    unsafe { std::env::set_var("VICTORY_VRAM_TILES_GUARD", "1") };
    let on = on();
    if !on {
        eprintln!("skipped: no guard markers on this kernel");
    }
    on
}

#[test]
fn a_page_closes_opens_and_becomes_readable_and_keeps_its_bytes() {
    if !guards() {
        return;
    }
    let m = Mem::new(4);
    let (mid, last) = ([(m.at(1), 2 * P)], m.at(3));
    close(&mid, false).unwrap();
    assert_eq!([m.access(m.at(0)), m.access(m.at(1)), m.access(m.at(3) - 1), m.access(last)], [RW, NONE, NONE, RW]);
    // A snapshot, its re-arm, another snapshot.
    for _ in 0..2 {
        reprotect_read(&[(m.at(1), P)]).unwrap();
        assert_eq!([m.access(m.at(1)), m.access(m.at(2))], [RO, NONE]);
        rearm(&[(m.at(1), P)]).unwrap();
        assert_eq!(m.access(m.at(1)), NONE);
    }
    let saved = MPROTECT_SAVED.load(Relaxed);
    open_pages(&[(m.at(2), P)]).unwrap();
    assert_eq!(MPROTECT_SAVED.load(Relaxed), saved + 1, "its mapping was never touched");
    open_pages(&[(m.at(1), P)]).unwrap();
    assert_eq!(MPROTECT_SAVED.load(Relaxed), saved + 1, "this one is PROT_READ underneath");
    assert_eq!([m.access(m.at(1)), m.access(m.at(2))], [RW, RW]);
    m.intact();
}

#[test]
fn a_page_opened_in_part_or_forgotten_is_opened_for_good_later() {
    if !guards() {
        return;
    }
    let m = Mem::new(2);
    let (a, half) = (m.at(0), P / 2);
    // Half PROT_READ, half open, then all of it closed: opening must undo both.
    reprotect_read(&[(a, P)]).unwrap();
    open_pages(&[(a, half)]).unwrap();
    assert_eq!([m.access(a), m.access(a + half)], [RW, RO]);
    close(&[(a, half)], false).unwrap();
    open_pages(&[(a, P)]).unwrap();
    assert_eq!([m.access(a), m.access(a + half)], [RW, RW]);
    // Forgotten while guarded (a remap): `reopen_mapped` finds nothing in the book and still opens it.
    close(&[(m.at(1), P)], false).unwrap();
    forget(&[(m.at(1), P)]);
    open_pages(&[(m.at(1), P)]).unwrap();
    assert_eq!(m.access(m.at(1)), RW);
}

#[test]
fn a_hole_is_reported_and_leaves_nothing_closed() {
    if !guards() {
        return;
    }
    let m = Mem::new(4);
    // SAFETY: a granule of our own mapping; `Mem` unmaps the rest.
    assert_eq!(unsafe { libc::munmap(m.at(1) as *mut _, P as usize) }, 0);
    let all = [(m.at(0), 4 * P)];
    assert!(close(&all, false).is_err(), "as `mprotect` does");
    let _ = open_pages(&all);
    assert_eq!([m.access(m.at(0)), m.access(m.at(2)), m.access(m.at(3))], [RW; 3]);
}

/// Threads that own 16 granules each take them through every order of steps the tiles take while others map and fault.
#[test]
fn random_steps_on_many_threads_match_the_plain_protections() {
    if !guards() {
        return;
    }
    const THREADS: u64 = 6;
    const OWN: u64 = 16;
    let m = Mem::new(THREADS * OWN);
    std::thread::scope(|s| {
        for t in 0..THREADS {
            let m = &m;
            s.spawn(move || {
                let mut x = 0x9E37_79B9 + t;
                let mut state = [RW; OWN as usize];
                for step in 0..3000 {
                    x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    let i = (x >> 40) % OWN;
                    let n = (1 + (x >> 50) % 4).min(OWN - i);
                    let run = i as usize..(i + n) as usize;
                    let range = [(m.at(t * OWN + i), n * P)];
                    let same = |w| state[run.clone()].iter().all(|&s| s == w);
                    let to = match (x >> 33) % 4 {
                        0 if same(RW) => close(&range, false).map(|()| NONE),
                        1 if same(NONE) => reprotect_read(&range).map(|()| RO),
                        2 if same(RO) => rearm(&range).map(|()| NONE),
                        3 => open_pages(&range).map(|()| RW),
                        _ => continue,
                    };
                    state[run].fill(to.unwrap());
                    if step % 16 == 0 {
                        for (g, want) in state.iter().enumerate() {
                            assert_eq!(m.access(m.at(t * OWN + g as u64) + (x >> 20) % P), *want, "thread {t} step {step} page {g}");
                        }
                    }
                }
                open_pages(&[(m.at(t * OWN), OWN * P)]).unwrap();
            });
        }
    });
    m.intact();
    assert!((0..THREADS * OWN).all(|g| m.access(m.at(g)) == RW));
}

/// Prints the cost of closing and opening one granule under a load of faults and maps, both ways. No threshold: the machine is shared.
#[test]
fn bench_guard_against_mprotect() {
    if !guards() {
        return;
    }
    let m = Mem::new(512);
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                while !stop.load(Relaxed) {
                    // SAFETY: a private mapping made, touched and dropped here.
                    unsafe {
                        let n = 1 << 20;
                        let p = libc::mmap(std::ptr::null_mut(), n, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
                        (0..n).step_by(4096).for_each(|o| p.cast::<u8>().add(o).write_volatile(1));
                        libc::munmap(p, n);
                    }
                }
            });
        }
        for guard in [false, true, false, true] {
            let mut us: Vec<f64> = Vec::new();
            for i in 0..4000u64 {
                let r = [(m.at(i * 7 % 512), P)];
                let t = std::time::Instant::now();
                if guard {
                    close(&r, false).unwrap();
                    open(&r).unwrap();
                } else {
                    crate::devmem::backing::protect(&r, true).unwrap();
                    crate::devmem::backing::protect(&r, false).unwrap();
                }
                us.push(t.elapsed().as_secs_f64() * 1e6);
            }
            us.sort_by(f64::total_cmp);
            let mean = us.iter().sum::<f64>() / us.len() as f64;
            eprintln!(
                "close + open 64 KiB, 8 threads faulting, {:<8} mean {mean:6.1} us  p50 {:6.1}  p99 {:7.1}  max {:8.1}",
                if guard { "guard" } else { "mprotect" }, us[2000], us[3960], us[3999]
            );
        }
        stop.store(true, Relaxed);
    });
    m.intact();
}
