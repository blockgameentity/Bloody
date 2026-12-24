//! `bench_copy_against_import` (ignored; `--run-ignored all --no-capture`). One texture source in private memory, three
//! ways, while another thread maps pages over a reservation as `XMemMapPhysicalPages` does:
//!
//! - `prefault`: populated as an import prefaults it (`prefault::populate_sliced`); no pin, so a lower bound;
//! - `import`: that, then a real long-term pin of the range (`pin_user_pages`, through an io_uring fixed buffer: what
//!   a host-pointer import makes the driver do, without a GPU). The unpin is left out of the time;
//! - `copy`: `rep movsb` into a resident staging buffer (the new path).
//!
//! `written` = every page already written (what a texture about to be detiled is), `fresh` = never touched. Printed:
//! the time per source and what the mapper waited. The staging buffer here is ordinary cached memory.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

const ARENA: usize = 256 << 20;
const PAGE: usize = 4096;
const REGISTER: libc::c_long = 0;
const UNREGISTER: libc::c_long = 1;

fn reserve(len: usize) -> *mut u8 {
    // SAFETY: a new private mapping.
    let p = unsafe {
        libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0)
    };
    assert_ne!(p, libc::MAP_FAILED);
    p.cast()
}

/// An io_uring used only to pin ranges.
struct Pinner(libc::c_int);

impl Pinner {
    fn new() -> Option<Pinner> {
        // `struct io_uring_params`, all zero.
        let mut params = [0u32; 30];
        // SAFETY: the kernel writes inside the 120 bytes.
        let fd = unsafe { libc::syscall(libc::SYS_io_uring_setup, 2u32, params.as_mut_ptr()) };
        (fd >= 0).then_some(Pinner(fd as libc::c_int))
    }

    fn pin(&self, at: *mut u8, len: usize) -> bool {
        let iov = libc::iovec { iov_base: at.cast(), iov_len: len };
        // SAFETY: one iovec over a live mapping of the caller's.
        unsafe { libc::syscall(libc::SYS_io_uring_register, self.0, REGISTER, &raw const iov, 1u32) == 0 }
    }

    fn unpin(&self) {
        // SAFETY: drops what `pin` registered.
        unsafe { libc::syscall(libc::SYS_io_uring_register, self.0, UNREGISTER, 0usize, 0u32) };
    }
}

impl Drop for Pinner {
    fn drop(&mut self) {
        // SAFETY: our descriptor.
        unsafe { libc::close(self.0) };
    }
}

/// Maps 64 KiB over a reservation again and again, timing each call.
fn mapper(stop: Arc<AtomicBool>) -> std::thread::JoinHandle<Vec<u64>> {
    std::thread::spawn(move || {
        let base = reserve(256 << 20) as usize;
        let mut ns = Vec::new();
        let mut i = 0usize;
        while !stop.load(Relaxed) {
            let at = (base + (i % 2048) * (128 << 10)) as *mut libc::c_void;
            let t = Instant::now();
            // SAFETY: inside the reservation above, which only this thread uses.
            unsafe {
                libc::mmap(at, 64 << 10, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED, -1, 0)
            };
            ns.push(t.elapsed().as_nanos() as u64);
            i += 1;
            std::thread::sleep(Duration::from_micros(100));
        }
        ns
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Side {
    Prefault,
    Import,
    Copy,
}

fn q(v: &[u64], p: f64) -> f64 {
    v[((v.len() - 1) as f64 * p) as usize] as f64 / 1000.0
}

fn rep_movsb(dst: *mut u8, src: *const u8, len: usize) {
    // SAFETY: the caller's two ranges are `len` long and apart.
    unsafe { std::arch::asm!("rep movsb", inout("rdi") dst => _, inout("rsi") src => _, inout("rcx") len => _, options(nostack, preserves_flags)) };
}

/// One run: every `size`-byte source of a fresh arena, once. Returns (us per source, mapper latencies sorted).
fn run(side: Side, size: usize, written: bool, staging: &mut [u8], pinner: &Pinner) -> (f64, Vec<u64>) {
    let arena = reserve(ARENA);
    if written {
        // SAFETY: the arena of this run.
        unsafe { std::ptr::write_bytes(arena, 7, ARENA) };
    }
    let stop = Arc::new(AtomicBool::new(false));
    let m = mapper(stop.clone());
    std::thread::sleep(Duration::from_millis(20));
    let n = ARENA / size;
    let mut spent = Duration::ZERO;
    for i in 0..n {
        // SAFETY: inside the arena.
        let source = unsafe { arena.add(i * size) };
        let t = Instant::now();
        match side {
            Side::Prefault => {
                crate::prefault::populate_sliced(source as usize, size as u64, 2 << 20);
            }
            Side::Import => {
                crate::prefault::populate_sliced(source as usize, size as u64, 2 << 20);
                assert!(pinner.pin(source, size), "pin of {size} bytes: {}", std::io::Error::last_os_error());
            }
            Side::Copy => {
                rep_movsb(staging.as_mut_ptr(), source, size);
                std::hint::black_box(&staging[size - 1]);
            }
        }
        spent += t.elapsed();
        if side == Side::Import {
            pinner.unpin();
        }
    }
    let per = spent.as_secs_f64() * 1e6 / n as f64;
    stop.store(true, Relaxed);
    let mut ns = m.join().unwrap();
    ns.sort_unstable();
    // SAFETY: the arena of this run.
    unsafe { libc::munmap(arena.cast(), ARENA) };
    (per, ns)
}

#[test]
#[ignore = "a benchmark: prints numbers"]
fn bench_copy_against_import() {
    let _serial = crate::test_serial::lock();
    let Some(pinner) = Pinner::new() else {
        eprintln!("no io_uring: {}", std::io::Error::last_os_error());
        return;
    };
    for (size, written) in [64 << 10, 256 << 10, 1 << 20, 4 << 20].into_iter().flat_map(|s| [(s, true), (s, false)]) {
        let mut staging = vec![1u8; size];
        staging.iter_mut().step_by(PAGE).for_each(|b| *b = 2);
        for round in 0..5 {
            for (side, name) in [(Side::Prefault, "prefault"), (Side::Import, "import"), (Side::Copy, "copy")] {
                let (per, ns) = run(side, size, written, &mut staging, &pinner);
                let slow: Vec<u64> = ns.iter().copied().filter(|&v| v > 50_000).collect();
                eprintln!(
                    "{:5} KiB {} {name:8} r{round}: {per:8.1} us/source | mapper p50 {:6.1} p99 {:8.1} max {:8.1} us, {} calls, {:.1} ms in {} calls over 50 us",
                    size >> 10,
                    if written { "written" } else { "fresh  " },
                    q(&ns, 0.5),
                    q(&ns, 0.99),
                    q(&ns, 1.0),
                    ns.len(),
                    slow.iter().sum::<u64>() as f64 / 1e6,
                    slow.len()
                );
            }
        }
    }
}
