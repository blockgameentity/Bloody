//! `bench_label_read_under_mmap_writers` (ignored; run with `--run-ignored all --no-capture`): what a
//! label read costs while another thread takes the address-space lock for writing, as w212's submit
//! thread saw it (`docs/status/mmap-lock-2026-12-20.md`).
//!
//! Three threads share a process with a 2 GiB resident mapping cut into ~4000 VMAs: a writer flips
//! the protection of single pages (`mprotect`, a write of `mmap_lock` like the VRAM tiles' protects
//! and the title's `mmap`), a long reader walks `/proc/self/smaps_rollup` (a read of `mmap_lock` for
//! the whole walk, like a host-memory import pinning pages), and the measured thread reads an
//! 8-byte word 20,000 times either with `process_vm_readv` (what `ValueWait::current` did) or with
//! a plain load (what it does now). The numbers are the mean, p99 and max of one read.

#![cfg(all(test, target_os = "linux"))]

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

const PAGE: usize = 4096;
const VMAS: usize = 4000;

/// A resident, writable mapping of `pages` pages whose odd pages alternate `r` / `rw`, so it is
/// `VMAS`-ish separate VMAs; the base. Leaked on purpose (the test process ends).
fn striped(pages: usize) -> *mut u8 {
    // SAFETY: an anonymous private mapping, touched page by page, then single-page `mprotect`s inside it.
    unsafe {
        let base = libc::mmap(std::ptr::null_mut(), pages * PAGE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
        assert_ne!(base, libc::MAP_FAILED);
        let base = base.cast::<u8>();
        for i in 0..pages {
            base.add(i * PAGE).write(1);
        }
        for i in (1..VMAS).step_by(2) {
            assert_eq!(libc::mprotect(base.add(i * PAGE * 64).cast(), PAGE, libc::PROT_READ), 0);
        }
        base
    }
}

fn percentile(sorted: &[u64], p: f64) -> u64 {
    sorted[((sorted.len() - 1) as f64 * p) as usize]
}

fn measure(word: *const u64, direct: bool, reads: usize) -> (f64, u64, u64) {
    let mut ns = Vec::with_capacity(reads);
    for _ in 0..reads {
        let t = Instant::now();
        let v = if direct {
            // SAFETY: a resident readable page of the test's mapping.
            unsafe { std::ptr::read_volatile(word) }
        } else {
            let mut b = [0u8; 8];
            assert!(crate::host_os::read_own_memory(word as u64, &mut b));
            u64::from_le_bytes(b)
        };
        std::hint::black_box(v);
        ns.push(t.elapsed().as_nanos() as u64);
        std::thread::sleep(Duration::from_micros(50));
    }
    ns.sort_unstable();
    (ns.iter().sum::<u64>() as f64 / ns.len() as f64, percentile(&ns, 0.99), *ns.last().unwrap())
}

#[test]
#[ignore = "a benchmark: prints numbers"]
fn bench_label_read_under_mmap_writers() {
    let _serial = crate::test_serial::lock();
    let base = striped(VMAS * 64 + 64);
    let word = base as usize + 2 * PAGE * 64; // a writable page between the flipped ones
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let writer = {
        let stop = stop.clone();
        let base = base as usize;
        std::thread::spawn(move || {
            let mut i = 1usize;
            while !stop.load(Relaxed) {
                let at = (base + i * PAGE * 64) as *mut libc::c_void;
                // SAFETY: flips a page of the test's own mapping between read-only and read-write.
                unsafe { libc::mprotect(at, PAGE, if i % 4 == 1 { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ }) };
                i = (i + 2) % VMAS;
                i |= 1;
            }
        })
    };
    let walker = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            while !stop.load(Relaxed) {
                let _ = std::fs::read_to_string("/proc/self/smaps_rollup");
            }
        })
    };
    std::thread::sleep(Duration::from_millis(100));
    let word = word as *const u64;
    let (kernel, direct) = (measure(word, false, 20_000), measure(word, true, 20_000));
    stop.store(true, Relaxed);
    writer.join().unwrap();
    walker.join().unwrap();
    eprintln!("label read under an mprotect writer + a smaps walker, ns: mean / p99 / max");
    eprintln!("  process_vm_readv: {:9.0} / {:9} / {:11}", kernel.0, kernel.1, kernel.2);
    eprintln!("  plain load:       {:9.0} / {:9} / {:11}", direct.0, direct.1, direct.2);
}
