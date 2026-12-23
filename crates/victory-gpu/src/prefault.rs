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
//! turns it off (the old single long pin); `=<MiB>` sets the slice (default 2), `VICTORY_IMPORT_PREFAULT_KIB=<KiB>` in KiB.
//!
//! **Adaptive (`VICTORY_PREFAULT_ADAPT`, default on, `=0` = fixed slices):** in w232 the census named a 2 MiB
//! `MADV_POPULATE_WRITE` run of the `heap-publish` thread as the only holder while 6 writers queued behind it
//! (192-738 ms at a time, the thread in `D` inside the populate: page allocation under memory pressure). A slice is
//! a stretch in which the writer at the head of the queue, and with it every page fault, waits, and what it costs
//! grows with its pages. On an idle machine a 2 MiB slice takes ~0.2 ms and a finer one only adds calls (the
//! bench is noisy there), so the slice stays 2 MiB until one takes over 1.5 ms, then halves (down to 128 KiB)
//! and doubles back once slices are fast again: a slow stretch is cut into pieces a waiter can get between.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Slice length in bytes; 0 = off.
fn slice() -> u64 {
    static S: OnceLock<u64> = OnceLock::new();
    *S.get_or_init(|| {
        if let Some(k) = std::env::var("VICTORY_IMPORT_PREFAULT_KIB").ok().and_then(|v| v.parse::<u64>().ok()) {
            return k.max(4) << 10;
        }
        match std::env::var("VICTORY_IMPORT_PREFAULT").ok().as_deref() {
            Some("0") => 0,
            Some(v) => v.parse::<u64>().map_or(DEFAULT_SLICE, |m| m.max(1) << 20),
            None => DEFAULT_SLICE,
        }
    })
}

const DEFAULT_SLICE: u64 = 2 << 20;
/// Finest slice the legacy adaptive policy (`VICTORY_PREFAULT_COOP=0`) goes down to.
const MIN_SLICE: u64 = 128 << 10;
/// A slice slower than this halves the next one in legacy adaptive mode (microseconds).
const SLOW_US: u64 = 1500;
/// Finest slice the cooperative policy goes down to (one 4 KiB page under severe stalls).
const COOP_MIN_SLICE: u64 = 4 << 10;
/// Target max single-call `madvise` hold time under the cooperative policy (microseconds).
const COOP_SLOW_US: u64 = 750;
/// Severe stall threshold (4x `COOP_SLOW_US` = 3 ms): quarter slice and briefly back off.
const COOP_SEVERE_US: u64 = COOP_SLOW_US * 4;
const DEFAULT_BACKOFF_US: u64 = 100;
const MAX_BACKOFF_US: u64 = 2000;

fn adaptive() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("VICTORY_PREFAULT_ADAPT").ok().as_deref(), Some("0" | "off")))
}

/// Whether the cooperative `mmap_lock`-friendly adaptive policy is enabled
/// (default ON; `VICTORY_PREFAULT_COOP=0|off|false` rolls back to 128 KiB / 1.5 ms, no yield).
fn coop() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_PREFAULT_COOP").ok().as_deref(),
            Some("0" | "off" | "false")
        )
    })
}

/// Cooperative sleep duration after a severe (`> 3 ms`) slice (`VICTORY_PREFAULT_BACKOFF_US`,
/// default 100 us; `0` = yield only).
fn backoff_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| {
        std::env::var("VICTORY_PREFAULT_BACKOFF_US")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(DEFAULT_BACKOFF_US, |v| v.min(MAX_BACKOFF_US))
    })
}

/// The slice after one of `cur` bytes took `took_us` under the legacy policy,
/// never above `base` or below [`MIN_SLICE`].
pub(crate) fn next_slice(cur: u64, took_us: u64, base: u64) -> u64 {
    let floor = MIN_SLICE.min(base);
    if took_us > SLOW_US {
        (cur / 2).max(floor)
    } else if took_us < SLOW_US / 5 {
        (cur * 2).min(base)
    } else {
        cur
    }
}

/// Cooperative step: halves above [`COOP_SLOW_US`], quarters above [`COOP_SEVERE_US`]
/// down to [`COOP_MIN_SLICE`] (one page), and doubles back below `COOP_SLOW_US / 5`.
pub(crate) fn next_slice_coop(cur: u64, took_us: u64, base: u64) -> u64 {
    let floor = COOP_MIN_SLICE.min(base);
    if took_us > COOP_SEVERE_US {
        (cur / 4).max(floor)
    } else if took_us > COOP_SLOW_US {
        (cur / 2).max(floor)
    } else if took_us < COOP_SLOW_US / 5 {
        (cur * 2).min(base)
    } else {
        cur
    }
}

static SLICE_US: AtomicU64 = AtomicU64::new(0);
static SLICE_MAX_US: AtomicU64 = AtomicU64::new(0);
static SLICE_OVER_1MS: AtomicU64 = AtomicU64::new(0);
static SLICE_OVER_5MS: AtomicU64 = AtomicU64::new(0);
static YIELDS: AtomicU64 = AtomicU64::new(0);
static BACKOFFS: AtomicU64 = AtomicU64::new(0);
static SLICE_MIN_BYTES: AtomicU64 = AtomicU64::new(u64::MAX);
static SLICE_LAST_BYTES: AtomicU64 = AtomicU64::new(0);
/// Persisted adaptive slice size across `before_import` calls when `coop()` is on.
static LAST_SLICE: AtomicU64 = AtomicU64::new(0);

/// `(name, value)` for the counters dump (`import.prefault_*`): one `madvise` is one hold of the lock (read side,
/// but a queued writer makes every later reader wait for it too), so its time is what a waiter can wait.
pub fn fields() -> [(&'static str, u64); 8] {
    let min = SLICE_MIN_BYTES.load(Relaxed);
    [
        ("import.prefault_slice_us", SLICE_US.load(Relaxed)),
        ("import.prefault_slice_max_us", SLICE_MAX_US.load(Relaxed)),
        ("import.prefault_slice_over_1ms", SLICE_OVER_1MS.load(Relaxed)),
        ("import.prefault_slice_over_5ms", SLICE_OVER_5MS.load(Relaxed)),
        ("import.prefault_yields", YIELDS.load(Relaxed)),
        ("import.prefault_backoffs", BACKOFFS.load(Relaxed)),
        ("import.prefault_slice_min_bytes", if min == u64::MAX { 0 } else { min }),
        ("import.prefault_slice_last_bytes", SLICE_LAST_BYTES.load(Relaxed)),
    ]
}

fn note_slice(us: u64, bytes: u64) {
    SLICE_US.fetch_add(us, Relaxed);
    SLICE_MAX_US.fetch_max(us, Relaxed);
    SLICE_MIN_BYTES.fetch_min(bytes, Relaxed);
    SLICE_LAST_BYTES.store(bytes, Relaxed);
    if us >= 1000 {
        SLICE_OVER_1MS.fetch_add(1, Relaxed);
        if us >= 5000 {
            SLICE_OVER_5MS.fetch_add(1, Relaxed);
        }
    }
}

/// Populates `[ptr, ptr + len)` in slices of `slice` bytes. Returns the number of slices that
/// were populated; stops at the first slice the kernel refuses (a `PROT_NONE` hole, no
/// `MADV_POPULATE_*`): the import that follows then behaves as before.
#[cfg(target_os = "linux")]
#[cfg_attr(not(test), allow(dead_code))] // the fixed-slice form; `before_import` takes the adaptive one
pub(crate) fn populate_sliced(ptr: usize, len: u64, slice: u64) -> u64 {
    populate_with(ptr, len, slice, false)
}

/// [`populate_sliced`], with the slice following [`next_slice`] when `adapt`.
#[cfg(target_os = "linux")]
#[cfg_attr(not(test), allow(dead_code))]
fn populate_with(ptr: usize, len: u64, slice: u64, adapt: bool) -> u64 {
    populate_with_policy(ptr, len, slice, adapt, false, 0, None)
}

#[cfg(target_os = "linux")]
fn populate_with_policy(
    ptr: usize,
    len: u64,
    slice: u64,
    adapt: bool,
    use_coop: bool,
    sleep_us: u64,
    persist: Option<&AtomicU64>,
) -> u64 {
    let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::Prefault);
    const PAGE: u64 = 4096;
    if slice == 0 || len == 0 {
        return 0;
    }
    let base = slice.max(PAGE) & !(PAGE - 1);
    let floor = if use_coop { COOP_MIN_SLICE.min(base) } else { MIN_SLICE.min(base) };
    let mut slice = if adapt && use_coop {
        match persist.map(|p| p.load(Relaxed)).filter(|&v| v != 0) {
            Some(prev) => prev.clamp(floor, base) & !(PAGE - 1),
            None => base,
        }
    } else {
        base
    };
    let start = ptr as u64 & !(PAGE - 1);
    let end = (ptr as u64 + len + PAGE - 1) & !(PAGE - 1);
    let mut at = start;
    let mut done = 0;
    let mut advice = libc::MADV_POPULATE_WRITE;
    while at < end {
        let n = slice.min(end - at);
        let began = std::time::Instant::now();
        // SAFETY: `madvise` over the caller's mapping; populate never changes contents.
        let r = unsafe { libc::madvise(at as *mut libc::c_void, n as usize, advice) };
        let mut took = began.elapsed().as_micros() as u64;
        note_slice(took, n);
        if r != 0 {
            // A read-only mapping refuses the write form: try the read form once.
            if advice == libc::MADV_POPULATE_WRITE
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::EFAULT)
            {
                let rbegan = std::time::Instant::now();
                // SAFETY: `madvise` over the caller's mapping; populate never changes contents.
                let rr = unsafe { libc::madvise(at as *mut libc::c_void, n as usize, libc::MADV_POPULATE_READ) };
                let rtook = rbegan.elapsed().as_micros() as u64;
                note_slice(rtook, n);
                took = took.saturating_add(rtook);
                if rr == 0 {
                    advice = libc::MADV_POPULATE_READ;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        done += 1;
        at += n;
        if adapt {
            slice = if use_coop {
                next_slice_coop(slice, took, base)
            } else {
                next_slice(slice, took, base)
            } & !(PAGE - 1);
            if use_coop && at < end {
                if took > COOP_SEVERE_US && sleep_us > 0 {
                    BACKOFFS.fetch_add(1, Relaxed);
                    std::thread::sleep(std::time::Duration::from_micros(sleep_us));
                } else if took > COOP_SLOW_US {
                    YIELDS.fetch_add(1, Relaxed);
                    std::thread::yield_now();
                }
            }
        }
    }
    if adapt && use_coop && let Some(p) = persist {
        p.store(slice, Relaxed);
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
    #[cfg(target_os = "linux")]
    let n = {
        let adapt = adaptive();
        let use_coop = adapt && coop();
        let sleep_us = if use_coop { backoff_us() } else { 0 };
        let persist = use_coop.then_some(&LAST_SLICE);
        populate_with_policy(ptr, len, s, adapt, use_coop, sleep_us, persist)
    };
    #[cfg(not(target_os = "linux"))]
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
        let calls = populate_with_policy(p, len as u64, 2 << 20, true, true, 50, Some(&persist));
        assert!(calls >= 2, "must populate in slices from persisted floor");
        assert_eq!(resident(p, len), len / 4096);
        assert!(persist.load(Relaxed) >= COOP_MIN_SLICE);
        assert!(persist.load(Relaxed) <= 2 << 20);
        let f = fields();
        assert_eq!(f.len(), 8);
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
}
