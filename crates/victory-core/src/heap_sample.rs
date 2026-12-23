//! Opt-in heap sampling (`VICTORY_HEAP_SAMPLE=<KiB>`, `1` = 256 KiB): which
//! call sites hold the live bytes of the process allocator.
//!
//! [`Sampling`] wraps the global allocator. When on, every thread counts the
//! bytes it allocates and each time the count crosses the interval the
//! allocation is recorded with a backtrace; a free of a recorded pointer drops
//! the record. Every 10 s a thread logs the live samples grouped by their first
//! few frames (`heap-sample ...`, each worth `max(size, interval)` bytes) plus
//! mimalloc's and glibc's own totals. Off: one relaxed load per allocation.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use parking_lot::Mutex;

const SLOTS: usize = 1 << 16;
static ON: AtomicBool = AtomicBool::new(false);
static INTERVAL: AtomicUsize = AtomicUsize::new(256 << 10);
static PTRS: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static RECS: Mutex<Vec<Option<Rec>>> = Mutex::new(Vec::new());

struct Rec {
    size: usize,
    trace: std::backtrace::Backtrace,
}

thread_local! {
    static LEFT: Cell<isize> = const { Cell::new(0) };
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

fn slot(ptr: usize) -> usize {
    (ptr >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 16)
}

/// The global allocator wrapper.
pub struct Sampling<A>(pub A);

// SAFETY: every call is forwarded to the wrapped allocator unchanged.
unsafe impl<A: GlobalAlloc> GlobalAlloc for Sampling<A> {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { self.0.alloc(l) };
        if ON.load(Relaxed) && !p.is_null() {
            sample(p as usize, l.size());
        }
        p
    }
    #[inline]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { self.0.alloc_zeroed(l) };
        if ON.load(Relaxed) && !p.is_null() {
            sample(p as usize, l.size());
        }
        p
    }
    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if ON.load(Relaxed) {
            forget(p as usize);
        }
        unsafe { self.0.dealloc(p, l) }
    }
    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        if ON.load(Relaxed) {
            forget(p as usize);
        }
        let q = unsafe { self.0.realloc(p, l, new) };
        if ON.load(Relaxed) && !q.is_null() {
            sample(q as usize, new);
        }
        q
    }
}

#[cold]
fn sample(ptr: usize, size: usize) {
    let hit = LEFT.try_with(|c| {
        c.set(c.get() - size as isize);
        if c.get() <= 0 {
            c.set(INTERVAL.load(Relaxed) as isize);
            true
        } else {
            false
        }
    });
    if hit != Ok(true) || BUSY.try_with(|b| b.replace(true)) != Ok(false) {
        return;
    }
    let s = slot(ptr);
    if PTRS[s].compare_exchange(0, ptr, Relaxed, Relaxed).is_ok() {
        let trace = std::backtrace::Backtrace::force_capture();
        let mut recs = RECS.lock();
        if recs.len() < SLOTS {
            recs.resize_with(SLOTS, || None);
        }
        let old = recs[s].replace(Rec { size, trace });
        drop(recs);
        drop(old);
    }
    let _ = BUSY.try_with(|b| b.set(false));
}

#[cold]
fn forget(ptr: usize) {
    let s = slot(ptr);
    if PTRS[s].load(Relaxed) == ptr && PTRS[s].compare_exchange(ptr, 0, Relaxed, Relaxed).is_ok() {
        let old = RECS.lock().get_mut(s).and_then(Option::take);
        // Freed outside the lock; its own frees must not be sampled.
        let was = BUSY.try_with(|b| b.replace(true));
        drop(old);
        if was == Ok(false) {
            let _ = BUSY.try_with(|b| b.set(false));
        }
    }
}

fn interesting(line: &str) -> bool {
    let name = line.split_once(": ").map_or(line, |x| x.1).trim();
    let last = name.rsplit("::").next().unwrap_or(name);
    ![
        "heap_sample", "alloc::", "core::", "std::", "mimalloc", "__rust", "hashbrown", "<alloc", "backtrace", "Vec<", "RawVec",
    ]
    .iter()
    .any(|s| name.contains(s))
        && !["alloc", "grow", "shrink", "clone", "start_thread", "with_capacity", "reserve", "from_iter", "extend"]
            .iter()
            .any(|s| last.contains(s))
}

/// Live sampled bytes grouped by call site, biggest first.
fn report() -> Vec<(usize, usize, String)> {
    let interval = INTERVAL.load(Relaxed);
    let traces: Vec<(usize, String)> = {
        let recs = RECS.lock();
        recs.iter().flatten().map(|r| (r.size.max(interval), r.trace.to_string())).collect()
    };
    let mut by: HashMap<String, (usize, usize)> = HashMap::new();
    for (w, t) in traces {
        let site: Vec<&str> = t
            .lines()
            .filter(|l| l.trim_start().starts_with(|c: char| c.is_ascii_digit()) && interesting(l))
            .take(6)
            .map(|l| l.split_once(": ").map_or(l, |x| x.1).trim())
            .collect();
        let e = by.entry(site.join(" < ")).or_default();
        e.0 += w;
        e.1 += 1;
    }
    let mut v: Vec<_> = by.into_iter().map(|(k, (b, n))| (b, n, k)).collect();
    v.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    v
}

#[cfg(windows)]
use libmimalloc_sys as _;

type MiOut = unsafe extern "C" fn(*const std::ffi::c_char, *mut std::ffi::c_void);

unsafe extern "C" {
    fn mi_stats_print_out(out: Option<MiOut>, arg: *mut std::ffi::c_void);
    fn mi_process_info(
        elapsed: *mut usize, user: *mut usize, sys: *mut usize, cur_rss: *mut usize,
        peak_rss: *mut usize, cur_commit: *mut usize, peak_commit: *mut usize, faults: *mut usize,
    );
}

/// mimalloc's own resident and committed MiB (what `other.mimalloc` of smaps
/// should be compared with the live bytes the sampler finds).
pub fn mi_numbers() -> (usize, usize) {
    let mut z = [0usize; 8];
    // SAFETY: eight valid out-pointers; mimalloc is linked into every binary that installs `Sampling`.
    unsafe {
        mi_process_info(&mut z[0], &mut z[1], &mut z[2], &mut z[3], &mut z[4], &mut z[5], &mut z[6], &mut z[7]);
    }
    (z[3] >> 20, z[5] >> 20)
}

fn glibc_numbers() -> (usize, usize, usize) {
    #[cfg(target_env = "gnu")]
    {
        // SAFETY: plain query of the process's malloc state.
        let m = unsafe { libc::mallinfo2() };
        return (m.arena >> 20, m.uordblks >> 20, m.fordblks >> 20);
    }
    #[cfg(not(target_env = "gnu"))]
    (0, 0, 0)
}

unsafe extern "C" fn collect_text(msg: *const std::ffi::c_char, arg: *mut std::ffi::c_void) {
    if msg.is_null() || arg.is_null() {
        return;
    }
    // SAFETY: mimalloc passes a NUL-terminated string; `arg` is the `String` of `mi_stats_text`.
    let (s, out) = unsafe { (std::ffi::CStr::from_ptr(msg), &mut *arg.cast::<String>()) };
    out.push_str(&s.to_string_lossy());
}

/// mimalloc's own statistics table (`mi_stats_print_out`): committed vs reserved, the live and peak
/// bytes of every size class and of each segment/page kind. `committed` minus the live heap is what
/// mimalloc holds free (the purge delay's business); the live part is ours.
pub fn mi_stats_text() -> String {
    let mut out = String::new();
    // SAFETY: the callback only appends to `out`, which outlives the call.
    unsafe { mi_stats_print_out(Some(collect_text), (&raw mut out).cast()) };
    out
}

/// `VICTORY_MI_STATS=1`: also log [`mi_stats_text`] with every 10 s totals line.
fn mi_stats_on() -> bool {
    std::env::var("VICTORY_MI_STATS").is_ok_and(|v| !matches!(v.trim(), "" | "0"))
}

/// Starts sampling when `VICTORY_HEAP_SAMPLE` is set (call once, after logging is up).
pub fn start_from_env() {
    let sample = std::env::var("VICTORY_HEAP_SAMPLE").ok();
    let stats = mi_stats_on();
    if sample.is_none() && !stats {
        return;
    }
    if let Some(v) = &sample {
        let kib = v.trim().parse::<usize>().unwrap_or(1).max(1);
        INTERVAL.store(if kib == 1 { 256 << 10 } else { kib << 10 }, Relaxed);
        ON.store(true, Relaxed);
    }
    let _ = std::thread::Builder::new().name("heap-sample".into()).spawn(move || {
        let _ = BUSY.try_with(|b| b.set(true));
        let t0 = std::time::Instant::now();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(10));
            let (mi_rss, mi_commit) = mi_numbers();
            let (arena, used, free) = glibc_numbers();
            tracing::info!(
                t = t0.elapsed().as_secs(), mi_rss_mib = mi_rss, mi_commit_mib = mi_commit,
                glibc_arena_mib = arena, glibc_used_mib = used, glibc_free_mib = free,
                "heap-sample totals"
            );
            if stats {
                for line in mi_stats_text().lines().filter(|l| !l.trim().is_empty()) {
                    tracing::info!(t = t0.elapsed().as_secs(), "mi-stats {line}");
                }
            }
            if sample.is_none() {
                continue;
            }
            for (b, n, site) in report().into_iter().take(14) {
                tracing::info!(t = t0.elapsed().as_secs(), mib = b >> 20, samples = n, "heap-sample {site}");
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_live_big_allocation_is_reported_and_its_free_removes_it() {
        let a = Sampling(std::alloc::System);
        INTERVAL.store(64 << 10, Relaxed);
        ON.store(true, Relaxed);
        let l = Layout::from_size_align(1 << 20, 16).unwrap();
        // SAFETY: a valid non-zero layout, freed below with the same layout.
        let p = unsafe { a.alloc(l) };
        let live = report();
        assert!(live.iter().map(|r| r.0).sum::<usize>() >= 1 << 20, "{live:?}");
        // SAFETY: `p` came from `a.alloc(l)`.
        unsafe { a.dealloc(p, l) };
        assert!(report().iter().all(|r| r.0 < 1 << 20));
        ON.store(false, Relaxed);
    }

    #[test]
    fn runtime_frames_are_skipped_in_a_site_name() {
        assert!(!interesting("  3: alloc_impl_runtime"));
        assert!(!interesting("  4: std::thread::spawn"));
        assert!(interesting("  5: victory_gpu::target::placed::make"));
    }
}
