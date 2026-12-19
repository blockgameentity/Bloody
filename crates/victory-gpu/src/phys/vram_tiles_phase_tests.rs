use super::*;

const P: u64 = victory_devmem::GRANULE;

fn pages(first: u64, n: u64) -> Vec<u64> {
    (0..n).map(|i| (first + i) * P).collect()
}

fn covered(ranges: &[(u64, u64)]) -> Vec<u64> {
    ranges.iter().flat_map(|&(a, l)| (0..l / P).map(move |i| a + i * P)).collect()
}

#[test]
fn a_run_of_tiles_with_contiguous_aliases_is_one_protect() {
    // 128 tiles, each shown at two places: a contiguous window and a second one 1 GiB away.
    let owned: Vec<Vec<u64>> = (0..128u64).map(|i| vec![(0x100 + i) * P, (0x40000 + i) * P]).collect();
    let tiles: Vec<(&[u64], bool)> = owned.iter().map(|a| (a.as_slice(), false)).collect();
    let (none, read) = plan_protect(&tiles);
    assert!(none.is_empty());
    assert_eq!(read, vec![(0x100 * P, 128 * P), (0x40000 * P, 128 * P)]);
}

#[test]
fn the_plan_covers_exactly_the_aliases_split_by_protection() {
    let a = pages(10, 3);
    let b = pages(13, 2); // continues a's window, other protection: stays apart
    let c = pages(100, 1);
    let tiles: Vec<(&[u64], bool)> = vec![(&a, true), (&b, false), (&c, true), (&a[..1], true)];
    let (none, read) = plan_protect(&tiles);
    let mut want_none: Vec<u64> = a.iter().chain(&c).copied().collect();
    want_none.sort_unstable();
    want_none.dedup();
    assert_eq!(covered(&none), want_none);
    assert_eq!(covered(&read), b);
    assert_eq!(none, vec![(10 * P, 3 * P), (100 * P, P)]);
}

/// Wall time of 128 per-tile `mprotect`s against one for the merged run, on anonymous memory beside
/// a few busy threads (the TLB shootdown part). A measurement for the log, not an assertion.
#[test]
#[ignore = "timing probe: cargo nextest run -p victory-gpu mprotect_probe --run-ignored all --no-capture"]
fn mprotect_probe() {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let tiles = 128usize;
    let len = tiles * P as usize;
    // SAFETY: a private anonymous mapping of our own.
    let base = unsafe {
        libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
    };
    assert_ne!(base, libc::MAP_FAILED);
    let stop = Arc::new(AtomicBool::new(false));
    let spinners: Vec<_> = (0..8)
        .map(|_| {
            let stop = stop.clone();
            let addr = base as usize;
            std::thread::spawn(move || {
                let mut x = 0u8;
                while !stop.load(Relaxed) {
                    // SAFETY: reads of the mapping, which stays readable in both modes below.
                    x = x.wrapping_add(unsafe { *((addr + 4096) as *const u8) });
                }
                x
            })
        })
        .collect();
    let time = |f: &dyn Fn()| {
        let t = std::time::Instant::now();
        for _ in 0..50 { f(); }
        t.elapsed() / 50
    };
    let per_tile = time(&|| {
        for i in 0..tiles {
            // SAFETY: inside the mapping.
            unsafe { libc::mprotect((base as usize + i * P as usize) as *mut _, P as usize, libc::PROT_READ) };
        }
        // SAFETY: restores the mapping.
        unsafe { libc::mprotect(base, len, libc::PROT_READ | libc::PROT_WRITE) };
    });
    let merged = time(&|| {
        // SAFETY: the whole mapping.
        unsafe { libc::mprotect(base, len, libc::PROT_READ) };
        // SAFETY: restores the mapping.
        unsafe { libc::mprotect(base, len, libc::PROT_READ | libc::PROT_WRITE) };
    });
    stop.store(true, Relaxed);
    for s in spinners { let _ = s.join(); }
    eprintln!("mprotect probe: {tiles} per-tile {per_tile:?} (+1 restore) vs merged {merged:?} (+1 restore)");
    // SAFETY: unmapping our own mapping.
    unsafe { libc::munmap(base, len) };
}
