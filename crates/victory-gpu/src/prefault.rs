//! Fault the pages of a host-pointer import in small slices *before* the driver pins them.
//!
//! `vkAllocateMemory` with `VK_EXT_external_memory_host` pins the whole range
//! (`get_user_pages`, long-term). For a 64 MiB window of title memory that has never been
//! touched (or a 256 MiB chunk whose PTEs are not made yet) the pin faults every page in while
//! it holds the process's `mmap_lock` for reading, for as long as the whole range takes
//! (`t.import_vulkan` max 0.7-2.9 s in b15). One writer of that lock (an `mmap`, `munmap`,
//! `mprotect`, the VRAM pool's protect/unprotect, `XMemMapPhysicalPages`) queued behind the
//! reader blocks every *new* reader, so every other thread's page fault stalls too: the
//! "1-1.9 s on every thread at once" of b14.
//!
//! `MADV_POPULATE_WRITE` (Linux 5.14) over [`SLICE`]-sized pieces takes and releases the lock
//! per piece, so a writer gets in between; the pin that follows finds the pages present and is
//! short. Same pages end up resident as the pin would have made. `VICTORY_IMPORT_PREFAULT=0`
//! turns it off (the old single long pin); `=<MiB>` sets the slice (default 2).

use std::sync::OnceLock;

/// Slice length in bytes; 0 = off.
fn slice() -> u64 {
    static S: OnceLock<u64> = OnceLock::new();
    *S.get_or_init(|| match std::env::var("VICTORY_IMPORT_PREFAULT").ok().as_deref() {
        Some("0") => 0,
        Some(v) => v.parse::<u64>().map_or(2 << 20, |m| m.max(1) << 20),
        None => 2 << 20,
    })
}

/// Populates `[ptr, ptr + len)` in slices of `slice` bytes. Returns the number of slices that
/// were populated; stops at the first slice the kernel refuses (a `PROT_NONE` hole, no
/// `MADV_POPULATE_*`): the import that follows then behaves as before.
#[cfg(target_os = "linux")]
pub(crate) fn populate_sliced(ptr: usize, len: u64, slice: u64) -> u64 {
    let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::Prefault);
    const PAGE: u64 = 4096;
    if slice == 0 || len == 0 {
        return 0;
    }
    let slice = slice.max(PAGE) & !(PAGE - 1);
    let start = ptr as u64 & !(PAGE - 1);
    let end = (ptr as u64 + len + PAGE - 1) & !(PAGE - 1);
    let mut at = start;
    let mut done = 0;
    let mut advice = libc::MADV_POPULATE_WRITE;
    while at < end {
        let n = slice.min(end - at);
        // SAFETY: `madvise` over the caller's mapping; populate never changes contents.
        let r = unsafe { libc::madvise(at as *mut libc::c_void, n as usize, advice) };
        if r != 0 {
            // A read-only mapping refuses the write form: try the read form once.
            if advice == libc::MADV_POPULATE_WRITE
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::EFAULT)
                && unsafe { libc::madvise(at as *mut libc::c_void, n as usize, libc::MADV_POPULATE_READ) } == 0
            {
                advice = libc::MADV_POPULATE_READ;
            } else {
                break;
            }
        }
        done += 1;
        at += n;
    }
    done
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn populate_sliced(_ptr: usize, _len: u64, _slice: u64) -> u64 {
    0
}

/// Called right before `mirror::import` of `[ptr, ptr + len)`.
pub(crate) fn before_import(ptr: usize, len: u64) {
    let s = slice();
    if s == 0 {
        return;
    }
    let n = populate_sliced(ptr, len, s);
    if n > 0 {
        crate::counters::prefault(n);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    fn map(len: usize) -> usize {
        // SAFETY: anonymous private mapping.
        let p = unsafe {
            libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0)
        };
        assert_ne!(p, libc::MAP_FAILED);
        p as usize
    }

    fn resident(p: usize, len: usize) -> usize {
        let pages = len / 4096;
        let mut v = vec![0u8; pages];
        // SAFETY: vector is `pages` long.
        unsafe { libc::mincore(p as *mut _, len, v.as_mut_ptr()) };
        v.iter().filter(|b| **b & 1 == 1).count()
    }

    #[test]
    fn populates_every_page_in_slices() {
        let len = 8 << 20;
        let p = map(len);
        assert_eq!(resident(p, len), 0);
        assert_eq!(populate_sliced(p + 100, len as u64 - 200, 1 << 20), 8);
        assert_eq!(resident(p, len), len / 4096);
        assert_eq!(populate_sliced(p, len as u64, 0), 0);
    }

    #[test]
    fn a_hole_stops_it_without_harm() {
        let len = 4 << 20;
        let p = map(len);
        // SAFETY: protecting our own mapping.
        unsafe { libc::mprotect((p + (2 << 20)) as *mut _, 2 << 20, libc::PROT_NONE) };
        let n = populate_sliced(p, len as u64, 1 << 20);
        assert_eq!(n, 2);
    }

    /// Worst page-fault / mprotect latency a bystander sees while one thread populates 512 MiB
    /// in one call vs in slices (proxy for the driver's pin). Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "bench: needs 512 MiB and ~1 s"]
    fn bench_bystander_stall() {
        let big = 512usize << 20;
        let mut res = Vec::new();
        for (name, slice) in [("one call", big as u64), ("2 MiB slices", 2 << 20)] {
            let p = map(big);
            let stop = AtomicBool::new(false);
            let worst = std::thread::scope(|s| {
                let w = s.spawn(|| {
                    // Writer + faulting bystander: mprotect a private page (needs the lock for
                    // writing) then fault a fresh one.
                    let q = map(64 << 20);
                    let mut worst = 0u128;
                    let mut i = 0usize;
                    while !stop.load(Ordering::Relaxed) {
                        let t = Instant::now();
                        // SAFETY: own mapping.
                        unsafe {
                            libc::mprotect((q + (i % 8192) * 4096) as *mut _, 4096, libc::PROT_READ);
                            std::ptr::write_volatile((q + 8192 * 4096 + (i % 8000) * 4096) as *mut u8, 1);
                        }
                        worst = worst.max(t.elapsed().as_micros());
                        i += 1;
                    }
                    worst
                });
                std::thread::sleep(std::time::Duration::from_millis(50));
                let t = Instant::now();
                populate_sliced(p, big as u64, slice);
                let took = t.elapsed();
                stop.store(true, Ordering::Relaxed);
                (w.join().unwrap(), took)
            });
            res.push(format!("{name}: populate {:?}, bystander worst {} us", worst.1, worst.0));
            // SAFETY: unmap what we mapped.
            unsafe { libc::munmap(p as *mut _, big) };
        }
        eprintln!("{}", res.join("\n"));
    }

    /// A `MAP_SHARED` memfd view like the title's pages, `len` bytes, not touched.
    fn memfd_view(len: usize) -> usize {
        // SAFETY: a fresh memfd of `len` bytes, mapped once, never closed (the test process ends).
        unsafe {
            let fd = libc::memfd_create(c"prefault-bench".as_ptr(), 0);
            assert!(fd >= 0 && libc::ftruncate(fd, len as i64) == 0);
            let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
            assert_ne!(p, libc::MAP_FAILED);
            p as usize
        }
    }

    /// What one pin-like walk of a range costs, per MiB, for a fresh range and for a resident one, one call
    /// against 2 MiB slices (`MADV_POPULATE_READ` takes `mmap_lock` for reading for the whole call, as the
    /// driver's page pin does for the whole import): the floor of an import's hold of the lock *after* the
    /// prefault. Run with `--run-ignored only --no-capture`.
    #[test]
    #[ignore = "bench: needs 256 MiB"]
    fn bench_pin_walk_cost() {
        let len = 256usize << 20;
        let p = memfd_view(len);
        let walk = |slice: u64| {
            let t = Instant::now();
            let mut at = 0u64;
            while at < len as u64 {
                let n = slice.min(len as u64 - at);
                // SAFETY: the bench's own mapping.
                assert_eq!(unsafe { libc::madvise((p as u64 + at) as *mut _, n as usize, libc::MADV_POPULATE_READ) }, 0);
                at += n;
            }
            t.elapsed()
        };
        let fresh = {
            let t = Instant::now();
            assert!(populate_sliced(p, len as u64, 2 << 20) > 0);
            t.elapsed()
        };
        let resident_one = walk(len as u64);
        let resident_sliced = walk(2 << 20);
        let mib = (len >> 20) as f64;
        eprintln!(
            "memfd 256 MiB: fresh populate (2 MiB slices) {:?} = {:.0} us/MiB | resident walk, one call {:?} = {:.0} us/MiB | resident walk, 2 MiB slices {:?} = {:.0} us/MiB",
            fresh, fresh.as_micros() as f64 / mib, resident_one, resident_one.as_micros() as f64 / mib, resident_sliced, resident_sliced.as_micros() as f64 / mib
        );
    }
}
