//! The pages of a chunk of a title backing are made resident through its file, before anything asks for the address-space lock.
//!
//! `VICTORY_PREFAULT_BACKING` (default on, `=0` = the populate alone; runtime, no warm). In w407 the census of the first ten seconds of the world names one
//! holder of `mmap_lock` in nearly every episode: `heap-publish` inside `MADV_POPULATE_WRITE` over a fresh 256 MiB view of the title's memfd, asleep in the
//! allocation or the swap-in of a page. The slices were already down to one to eight pages and a hold took 1 to 17 ms all the same; the title's own `mmap`
//! calls got through between two of them, one slice each: 95 to 363 ms at a time.
//!
//! `fallocate` over the same bytes of the file allocates what is missing and reads back what was swapped out **without `mmap_lock`** (it holds the
//! file's own lock, one slice at a time). It never changes a byte that is there; a missing page reads as zeros before and after. The populate that
//! follows finds every page present and only fills in the page table. The same pages end up resident as before. A refusal (no memory, not a memfd) leaves the rest to the populate.
//!
//! Counters `import.prefault_backing_{bytes,us,max_us,refused}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Bytes a call: the file's lock is free between two.
const SLICE: u64 = 1 << 20;
/// Larger starting batch slice when `VICTORY_IMPORT_BATCH=1` (adapts down on slow calls).
const BATCH_SLICE: u64 = 4 << 20;
/// The shortest call of an adapting commit.
const MIN_SLICE: u64 = 64 << 10;

static BYTES: AtomicU64 = AtomicU64::new(0);
static US: AtomicU64 = AtomicU64::new(0);
static MAX_US: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PREFAULT_BACKING").map_or(true, |v| v.trim() != "0"))
}

pub(super) fn fields() -> [(&'static str, u64); 4] {
    [
        ("import.prefault_backing_bytes", BYTES.load(Relaxed)),
        ("import.prefault_backing_us", US.load(Relaxed)),
        ("import.prefault_backing_max_us", MAX_US.load(Relaxed)),
        ("import.prefault_backing_refused", REFUSED.load(Relaxed)),
    ]
}

/// Makes `[at, at + len)` of the file resident. `false`: refused somewhere, the rest was not tried.
#[cfg(target_os = "linux")]
pub(super) fn commit(fd: i32, at: u64, len: u64) -> bool {
    commit_in(fd, at, len, false)
}

/// [`commit`]; `adapt`: slow calls get shorter, as the populate's do (whoever else wants the file's lock waits for one call).
#[cfg(target_os = "linux")]
pub(super) fn commit_in(fd: i32, at: u64, len: u64, adapt: bool) -> bool {
    commit_with_slice(fd, at, len, SLICE, adapt)
}

/// Batched adaptive `fallocate` (`VICTORY_IMPORT_BATCH=1`): starts at 4 MiB for
/// fewer inode-lock acquisitions and syscalls on fast tmpfs/memfd, and adapts
/// down to 64 KiB when a call slows past 750 us / 3 ms.
#[cfg(target_os = "linux")]
pub(super) fn commit_batched(fd: i32, at: u64, len: u64) -> bool {
    commit_with_slice(fd, at, len, BATCH_SLICE, true)
}

#[cfg(target_os = "linux")]
fn commit_with_slice(fd: i32, at: u64, len: u64, start_slice: u64, adapt: bool) -> bool {
    let end = at + len;
    let mut from = at;
    let mut slice = start_slice;
    while from < end {
        let n = slice.min(end - from);
        let began = std::time::Instant::now();
        // SAFETY: no memory of ours is named; the size of the file and the bytes in it stay.
        let r = unsafe { libc::fallocate(fd, libc::FALLOC_FL_KEEP_SIZE, from as i64, n as i64) };
        let us = began.elapsed().as_micros() as u64;
        US.fetch_add(us, Relaxed);
        MAX_US.fetch_max(us, Relaxed);
        if r != 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            REFUSED.fetch_add(1, Relaxed);
            return false;
        }
        BYTES.fetch_add(n, Relaxed);
        from += n;
        if adapt {
            slice = super::next_slice_coop(slice, us, start_slice).max(MIN_SLICE);
        }
    }
    true
}

#[cfg(not(target_os = "linux"))]
pub(super) fn commit(_fd: i32, _at: u64, _len: u64) -> bool {
    false
}

#[cfg(not(target_os = "linux"))]
pub(super) fn commit_in(_fd: i32, _at: u64, _len: u64, _adapt: bool) -> bool {
    false
}

#[cfg(not(target_os = "linux"))]
pub(super) fn commit_batched(_fd: i32, _at: u64, _len: u64) -> bool {
    false
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;

    fn memfd(len: u64) -> i32 {
        // SAFETY: a fresh file of our own.
        let fd = unsafe { libc::memfd_create(c"prefault-test".as_ptr(), 0) };
        assert!(fd >= 0);
        // SAFETY: as above.
        assert_eq!(unsafe { libc::ftruncate(fd, len as i64) }, 0);
        fd
    }

    fn view(fd: i32, len: u64) -> *mut u8 {
        // SAFETY: a new mapping of the whole file.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
        assert_ne!(p, libc::MAP_FAILED);
        p.cast()
    }

    fn stat(fd: i32) -> (u64, u64) {
        // SAFETY: `fd` is open; the struct is plain data.
        let mut s: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        assert_eq!(unsafe { libc::fstat(fd, &mut s) }, 0);
        (s.st_size as u64, s.st_blocks as u64 * 512)
    }

    #[test]
    fn the_part_is_resident_its_bytes_stay_and_the_file_keeps_its_size() {
        let (len, fd) = (8 * MIB, memfd(8 * MIB));
        let p = view(fd, len);
        // SAFETY: inside the mapping.
        unsafe { p.add(3 * MIB as usize + 5).write(77) };
        assert!(commit(fd, 2 * MIB, 3 * MIB + 4096));
        let (size, held) = stat(fd);
        assert_eq!(size, len);
        assert_eq!(held, 3 * MIB + 4096, "the part and nothing beside it");
        // SAFETY: inside the mapping.
        let bytes = unsafe { std::slice::from_raw_parts(p, len as usize) };
        assert!(bytes.iter().enumerate().all(|(i, b)| *b == if i == 3 * MIB as usize + 5 { 77 } else { 0 }));
        // Past the end: the size stays all the same.
        assert!(commit(fd, 7 * MIB, 2 * MIB));
        assert_eq!(stat(fd).0, len);
        // SAFETY: both are ours.
        unsafe { (libc::munmap(p.cast(), len as usize), libc::close(fd)) };
        assert!(!commit(-1, 0, 4096), "a refusal is told");
    }

    #[test]
    fn a_store_beside_the_commit_is_never_lost() {
        let len = 4 * MIB;
        for round in 1..=30u8 {
            let fd = memfd(len);
            let p = view(fd, len) as usize;
            let start = std::sync::Barrier::new(3);
            std::thread::scope(|s| {
                for t in 0..2usize {
                    let start = &start;
                    s.spawn(move || {
                        start.wait();
                        for page in (0..len as usize / 4096).rev().filter(|n| n % 2 == t) {
                            // SAFETY: inside the mapping, in a page of this thread alone.
                            unsafe { ((p + page * 4096 + 7) as *mut u8).write_volatile(round) };
                        }
                    });
                }
                start.wait();
                assert!(commit(fd, 0, len));
            });
            // SAFETY: inside the mapping; the writers are done.
            let bytes = unsafe { std::slice::from_raw_parts(p as *const u8, len as usize) };
            assert!(bytes.iter().enumerate().all(|(i, b)| *b == if i % 4096 == 7 { round } else { 0 }), "round {round}");
            // SAFETY: both are ours.
            unsafe { (libc::munmap(p as *mut _, len as usize), libc::close(fd)) };
        }
    }

    /// `cargo nextest run -p victory-gpu --lib --release --run-ignored only bench_mmap_beside --no-capture`
    #[test]
    #[ignore = "timing: prints how long another thread's mmap waits"]
    fn bench_mmap_beside_a_chunk() {
        for backing in [false, true, false, true] {
            let len = 256 * MIB;
            let fd = memfd(len);
            let p = view(fd, len) as usize;
            let done = AtomicBool::new(false);
            let (mut waits, mut took) = (Vec::new(), Duration::ZERO);
            std::thread::scope(|s| {
                s.spawn(|| {
                    let began = Instant::now();
                    if backing {
                        assert!(commit(fd, 0, len));
                    }
                    super::super::populate_sliced(p, len, 2 << 20);
                    took = began.elapsed();
                    done.store(true, Relaxed);
                });
                while !done.load(Relaxed) {
                    let began = Instant::now();
                    // SAFETY: a page of our own, mapped and unmapped.
                    unsafe {
                        let q = libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_READ, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
                        libc::munmap(q, 4096);
                    }
                    waits.push(began.elapsed().as_micros() as u64);
                }
            });
            waits.sort_unstable();
            let sum: u64 = waits.iter().filter(|w| **w >= 50).sum();
            println!("backing {backing}: chunk {took:?} | mmap+munmap longest {} us, over 50 us in all {sum} us of {} calls", waits.last().unwrap(), waits.len());
            // SAFETY: both are ours.
            unsafe { (libc::munmap(p as *mut _, len as usize), libc::close(fd)) };
        }
    }
}
