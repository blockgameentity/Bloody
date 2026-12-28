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
fn a_slow_slice_halves_and_a_fast_one_doubles_back() {
    let base = 2 << 20;
    assert_eq!(next_slice(base, 5_000, base), 1 << 20);
    assert_eq!(next_slice(1 << 20, 5_000, base), 512 << 10);
    assert_eq!(next_slice(MIN_SLICE, 50_000, base), MIN_SLICE, "never below the floor");
    assert_eq!(next_slice(512 << 10, 100, base), 1 << 20);
    assert_eq!(next_slice(base, 100, base), base, "never above the base");
    assert_eq!(next_slice(1 << 20, 800, base), 1 << 20, "in between: unchanged");
    assert_eq!(next_slice(64 << 10, 5_000, 64 << 10), 64 << 10, "a base below the floor stays");
}

#[test]
fn adapting_populates_the_same_pages_as_fixed_slices() {
    let len = 8 << 20;
    let (a, b) = (map(len), map(len));
    assert_eq!(resident(a, len), 0);
    // A fixed run of 1 MiB slices and an adaptive one (slices change size with the clock) leave every page resident.
    assert_eq!(populate_sliced(a + 100, len as u64 - 200, 1 << 20), 8);
    assert!(populate_with(b + 100, len as u64 - 200, 1 << 20, true) >= 8);
    assert_eq!(resident(a, len), resident(b, len));
    assert_eq!(resident(b, len), len / 4096);
}

#[test]
fn coop_policy_quarters_on_severe_stall_and_reaches_page_floor() {
    let base = 2 << 20;
    // Moderate stall (> 750 us, <= 3 ms) halves.
    assert_eq!(next_slice_coop(base, 1_000, base), 1 << 20);
    assert_eq!(next_slice_coop(128 << 10, 1_000, base), 64 << 10);
    // Severe stall (> 3 ms) quarters all the way to 4 KiB (1 page).
    assert_eq!(next_slice_coop(base, 5_000, base), 512 << 10);
    assert_eq!(next_slice_coop(128 << 10, 5_000, base), 32 << 10);
    assert_eq!(next_slice_coop(32 << 10, 5_000, base), 8 << 10);
    assert_eq!(next_slice_coop(8 << 10, 5_000, base), COOP_MIN_SLICE);
    assert_eq!(next_slice_coop(COOP_MIN_SLICE, 50_000, base), COOP_MIN_SLICE);
    // Fast (< 150 us) doubles back cleanly to base.
    assert_eq!(next_slice_coop(COOP_MIN_SLICE, 50, base), 8 << 10);
    assert_eq!(next_slice_coop(1 << 20, 50, base), base);
    assert_eq!(next_slice_coop(base, 50, base), base);
    // In between: unchanged.
    assert_eq!(next_slice_coop(128 << 10, 400, base), 128 << 10);
}

#[test]
fn coop_policy_persists_adapted_slice_and_populates_every_page() {
    let len = 4 << 20;
    let p = map(len);
    let persist = AtomicU64::new(COOP_MIN_SLICE);
    // Starting from the persisted 4 KiB floor, fast slices double back cleanly
    // and leave every single page resident.
    let (calls, all) = populate_with_policy(p, len as u64, 2 << 20, true, true, 50, Some(&persist));
    assert!(all);
    assert!(calls >= 2, "must populate in slices from persisted floor");
    assert_eq!(resident(p, len), len / 4096);
    assert!(persist.load(Relaxed) >= COOP_MIN_SLICE);
    assert!(persist.load(Relaxed) <= 2 << 20);
    let f = fields();
    assert_eq!(f.len(), 15);
    assert!(f.iter().any(|(k, _)| *k == "import.prefault_yields"));
    assert!(f.iter().any(|(k, _)| *k == "import.prefault_backoffs"));
    assert!(f.iter().any(|(k, _)| *k == "import.prefault_slice_min_bytes"));
    assert!(f.iter().any(|(k, _)| *k == "import.prefault_slice_last_bytes"));
    // SAFETY: unmap what we mapped.
    unsafe { libc::munmap(p as *mut _, len) };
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

/// What a writer of the address-space lock (the title's `mmap(MAP_FIXED)` of 64 KiB) waits while one thread
/// populates a fresh 256 MiB memfd view in slices of 2 MiB / 512 KiB / 128 KiB: p50 / p99 / max of the writer's
/// call, and the populate's own time (the cost of the finer slice). Run with `--run-ignored only --no-capture`.
#[test]
#[ignore = "bench: needs 256 MiB, ~3 s"]
fn bench_writer_wait_by_slice() {
    let len = 256usize << 20;
    let mut out = Vec::new();
    for slice in [2u64 << 20, 512 << 10, 128 << 10] {
        let p = memfd_view(len);
        // A second fd to map the writer's pieces from.
        // SAFETY: a memfd of our own for the writer's mappings.
        let wfd = unsafe { libc::memfd_create(c"prefault-writer".as_ptr(), 0) };
        assert!(wfd >= 0 && unsafe { libc::ftruncate(wfd, 64 << 20) } == 0);
        let stop = AtomicBool::new(false);
        let (lat, took) = std::thread::scope(|s| {
            let w = s.spawn(|| {
                // SAFETY: a reservation replaced piece by piece.
                let base = unsafe { libc::mmap(std::ptr::null_mut(), 64 * (64 << 10), libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
                assert_ne!(base, libc::MAP_FAILED);
                let (mut lat, mut i) = (Vec::<u32>::new(), 0usize);
                while !stop.load(Ordering::Relaxed) {
                    let t = Instant::now();
                    // SAFETY: inside the reservation.
                    let q = unsafe { libc::mmap(base.cast::<u8>().add((i % 64) * (64 << 10)).cast(), 64 << 10, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, wfd, ((i % 1000) * (64 << 10)) as libc::off_t) };
                    lat.push(t.elapsed().as_micros() as u32);
                    assert_ne!(q, libc::MAP_FAILED);
                    i += 1;
                    std::thread::sleep(std::time::Duration::from_micros(100));
                }
                lat
            });
            std::thread::sleep(std::time::Duration::from_millis(30));
            let t = Instant::now();
            populate_sliced(p, len as u64, slice);
            let took = t.elapsed();
            stop.store(true, Ordering::Relaxed);
            (w.join().unwrap(), took)
        });
        let mut lat = lat;
        lat.sort_unstable();
        let at = |q: f64| lat[((lat.len() as f64 * q) as usize).min(lat.len() - 1)];
        out.push(format!("slice {:>5} KiB: populate {:?} | writer mmap p50 {} p99 {} max {} us (n={})", slice >> 10, took, at(0.5), at(0.99), at(1.0), lat.len()));
        // SAFETY: our mapping and fd.
        unsafe { libc::munmap(p as *mut _, len); libc::close(wfd) };
    }
    eprintln!("{}", out.join("\n"));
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

#[test]
fn gaps_are_what_no_live_import_covers() {
    use super::skip::gaps;
    assert_eq!(gaps(100, 200, &[]), [(100, 200)]);
    assert_eq!(gaps(100, 200, &[(100, 200)]), []);
    assert_eq!(gaps(100, 200, &[(0, 300)]), []);
    assert_eq!(gaps(100, 200, &[(100, 150)]), [(150, 200)], "a span that grows");
    assert_eq!(gaps(100, 200, &[(150, 200)]), [(100, 150)]);
    assert_eq!(gaps(100, 200, &[(120, 130), (130, 140), (180, 250)]), [(100, 120), (140, 180)]);
}

#[test]
fn only_the_uncovered_part_is_populated() {
    let len = 4 << 20;
    let p = map(len);
    // A 2 MiB huge page would make the covered MiB beside a populated one resident too.
    // SAFETY: advice on the mapping just made.
    unsafe { libc::madvise(p as *mut _, len, libc::MADV_NOHUGEPAGE) };
    let base = p as u64;
    let parts = super::skip::plan(base, len as u64, &[(base, base + (1 << 20)), (base + (2 << 20), base + (3 << 20))]);
    for (lo, hi) in parts {
        populate_sliced(lo as usize, hi - lo, 2 << 20);
    }
    let mib = (1 << 20) / 4096;
    assert_eq!(resident(p, len), 2 * mib);
    assert_eq!(resident(p + (1 << 20), 1 << 20), mib);
    assert_eq!(resident(p + (3 << 20), 1 << 20), mib);
    let f = fields();
    assert!(f.iter().any(|&(k, v)| k == "import.prefault_skip_bytes" && v >= 2 << 20));
    // SAFETY: unmap what we mapped.
    unsafe { libc::munmap(p as *mut _, len) };
}
