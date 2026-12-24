use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::copy_fault_safe;

const PAGE: usize = 4096;

fn map(len: usize) -> *mut u8 {
    // SAFETY: a fresh private anonymous mapping.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
    assert_ne!(p, libc::MAP_FAILED);
    p.cast()
}

#[test]
fn a_copy_refuses_a_page_it_cannot_read_and_does_not_fault() {
    crate::linux::signals::install();
    let src = map(3 * PAGE);
    let mut dst = vec![0u8; 3 * PAGE];
    // SAFETY: inside the mapping above; the destination is `dst`, at least as long as each copy.
    unsafe {
        std::ptr::write_bytes(src, 7, 3 * PAGE);
        assert!(copy_fault_safe(dst.as_mut_ptr(), src as u64 + 3, 3 * PAGE - 3));
        assert!(dst[..3 * PAGE - 3].iter().all(|&b| b == 7));
        assert_eq!(libc::mprotect(src.add(PAGE).cast(), PAGE, libc::PROT_NONE), 0);
        assert!(!copy_fault_safe(dst.as_mut_ptr(), src as u64, 3 * PAGE), "PROT_NONE in the middle");
        assert_eq!(libc::mprotect(src.add(PAGE).cast(), PAGE, libc::PROT_READ), 0);
        assert!(copy_fault_safe(dst.as_mut_ptr(), src as u64, 3 * PAGE), "read-only is readable");
        assert_eq!(libc::munmap(src.add(2 * PAGE).cast(), PAGE), 0);
        assert!(!copy_fault_safe(dst.as_mut_ptr(), src as u64, 3 * PAGE), "unmapped tail");
        assert!(!copy_fault_safe(dst.as_mut_ptr(), 8, 8), "page zero");
        libc::munmap(src.cast(), 2 * PAGE);
    }
}

#[test]
fn a_source_remapped_and_reprotected_while_copying_never_faults_the_process() {
    crate::linux::signals::install();
    const LEN: usize = 1 << 20;
    let base = map(LEN) as usize;
    let stop = Arc::new(AtomicBool::new(false));
    let churn = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            while !stop.load(Relaxed) {
                // SAFETY: only this mapping, which this thread alone changes.
                unsafe {
                    libc::mprotect((base + LEN / 2) as *mut _, PAGE, libc::PROT_NONE);
                    libc::mmap((base + LEN / 4) as *mut _, 4 * PAGE, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED, -1, 0);
                }
                std::thread::yield_now();
                // SAFETY: as above.
                unsafe {
                    libc::mmap(base as *mut _, LEN, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED, -1, 0);
                }
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        })
    };
    let mut dst = vec![0u8; LEN];
    let (mut ok, mut refused) = (0u32, 0u32);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while (ok < 100 || refused < 100) && std::time::Instant::now() < until {
        // SAFETY: `dst` is `LEN` long; the source is what the probe is for.
        if unsafe { copy_fault_safe(dst.as_mut_ptr(), base as u64, LEN) } { ok += 1 } else { refused += 1 }
    }
    stop.store(true, Relaxed);
    churn.join().unwrap();
    eprintln!("copies {ok}, refused {refused}");
    assert!(ok > 0 && refused > 0, "both ways must have happened: {ok} {refused}");
    // SAFETY: the mapping made above.
    unsafe { libc::munmap(base as *mut _, LEN) };
}
