//! Opt-in heap sampling (`VICTORY_HEAP_SAMPLE=<KiB>`, `1` = 256 KiB): which
//! call sites hold the live bytes of the process allocator.
//!
//! [`Sampling`] wraps the global allocator. When on, every thread counts the
//! bytes it allocates and each time the count crosses the interval the
//! allocation is recorded with a backtrace; a free of a recorded pointer drops
//! the record. Every 10 s a thread logs the live samples grouped by their first
//! few frames (`heap-sample ...`, each worth `max(size, interval)` bytes) plus
//! mimalloc's and glibc's own totals. Off: one relaxed load per allocation.
//! `res_mib` is what the kernel holds (RAM + swap) of a site's blocks; `heap_walk` splits the whole allocator.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use parking_lot::Mutex;

const SLOTS: usize = 1 << 16;
static ON: AtomicBool = AtomicBool::new(false);
static INTERVAL: AtomicUsize = AtomicUsize::new(256 << 10);
/// Samples lost because both their slots were taken.
static LOST: AtomicUsize = AtomicUsize::new(0);
static PTRS: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static RECS: Mutex<Vec<Option<Rec>>> = Mutex::new(Vec::new());

struct Rec {
    ptr: usize,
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
    let first = slot(ptr);
    let free = [first, first ^ 1].into_iter().find(|&s| PTRS[s].compare_exchange(0, ptr, Relaxed, Relaxed).is_ok());
    if free.is_none() {
        LOST.fetch_add(1, Relaxed);
    }
    if let Some(s) = free {
        let trace = std::backtrace::Backtrace::force_capture();
        let mut recs = RECS.lock();
        if recs.len() < SLOTS {
            recs.resize_with(SLOTS, || None);
        }
        let old = recs[s].replace(Rec { ptr, size, trace });
        drop(recs);
        drop(old);
    }
    let _ = BUSY.try_with(|b| b.set(false));
}

#[cold]
fn forget(ptr: usize) {
    let first = slot(ptr);
    let held = [first, first ^ 1].into_iter().find(|&s| PTRS[s].load(Relaxed) == ptr);
    if let Some(s) = held && PTRS[s].compare_exchange(ptr, 0, Relaxed, Relaxed).is_ok() {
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

/// Live sampled bytes grouped by call site, biggest first: `(bytes, samples, site, bytes the kernel holds)`.
fn report(ranges: &[crate::heap_walk::Range]) -> Vec<(usize, usize, String, usize)> {
    let interval = INTERVAL.load(Relaxed);
    let traces: Vec<(usize, usize, String)> = {
        let recs = RECS.lock();
        recs.iter()
            .flatten()
            .map(|r| {
                // A sample stands for `w` bytes, held in the same share as the block it was taken at.
                let w = r.size.max(interval);
                let (res, swap) = crate::heap_walk::held(ranges, r.ptr as u64, r.size as u64);
                (w, ((res + swap) as f64 / r.size.max(1) as f64 * w as f64) as usize, r.trace.to_string())
            })
            .collect()
    };
    let mut by: HashMap<String, (usize, usize, usize)> = HashMap::new();
    for (w, res, t) in traces {
        let site: Vec<&str> = t
            .lines()
            .filter(|l| l.trim_start().starts_with(|c: char| c.is_ascii_digit()) && interesting(l))
            .take(6)
            .map(|l| l.split_once(": ").map_or(l, |x| x.1).trim())
            .collect();
        let e = by.entry(site.join(" < ")).or_default();
        e.0 += w;
        e.1 += 1;
        e.2 += res;
    }
    let mut v: Vec<_> = by.into_iter().map(|(k, (b, n, r))| (b, n, k, r)).collect();
    v.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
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
    fn mi_collect(force: bool);
    fn mi_version() -> std::ffi::c_int;
    fn mi_option_set(option: std::ffi::c_int, value: std::ffi::c_long);
    fn mi_option_set_enabled(option: std::ffi::c_int, enable: bool);
}

/// Shared mimalloc v2/v3 (`libmimalloc-sys` 0.1.49) `mi_option_t` indices.
const MI_OPTION_PURGE_DECOMMITS: std::ffi::c_int = 5;
const MI_OPTION_PURGE_DELAY: std::ffi::c_int = 15;
const MI_OPTION_ARENA_PURGE_MULT: std::ffi::c_int = 24;
/// Mimalloc v2-only (`mi_version() < 300`) indices; in v3 index 26 is
/// `mi_option_disallow_arena_alloc` and index 37 is `mi_option_page_max_candidates`.
const MI_OPTION_V2_ABANDONED_PAGE_PURGE: std::ffi::c_int = 12;
const MI_OPTION_V2_MAX_SEGMENT_RECLAIM: std::ffi::c_int = 21;
const MI_OPTION_V2_PURGE_EXTEND_DELAY: std::ffi::c_int = 25;
const MI_OPTION_V2_ABANDONED_RECLAIM_ON_FREE: std::ffi::c_int = 26;
const MI_OPTION_V2_ALLOW_THP: std::ffi::c_int = 37;
/// Mimalloc v3 (`mi_version() >= 300`, default in `libmimalloc-sys` 0.1.49) indices.
const MI_OPTION_V3_PAGE_RECLAIM_ON_FREE: std::ffi::c_int = 35;
const MI_OPTION_V3_PAGE_CROSS_THREAD_MAX_RECLAIM: std::ffi::c_int = 42;
const MI_OPTION_V3_ALLOW_THP: std::ffi::c_int = 43;

/// Proactive mimalloc purge cadence under `VICTORY_RECLAIM_ZERO`.
const PURGE_IDLE_MS: u64 = 2000;
const PURGE_PRESSED_MS: u64 = 500;
const PURGE_PRESSURE_HEADROOM_KB: u64 = 8 << 20;

static PURGE_CYCLES: AtomicUsize = AtomicUsize::new(0);
static SERIESX_V4_TUNED: AtomicBool = AtomicBool::new(false);

/// Parses `VICTORY_MEM_SERIESX_V4` (`1|on|true`, trimmed ASCII case-insensitive).
/// Kept local to `victory-core` to avoid cyclic crate dependencies.
#[inline]
pub fn parse_mem_seriesx_v4(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Cached `VICTORY_MEM_SERIESX_V4` state (default OFF).
#[inline]
pub fn mem_seriesx_v4_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_mem_seriesx_v4(std::env::var("VICTORY_MEM_SERIESX_V4").ok().as_deref()))
}

/// Whether [`apply_seriesx_v4_options`] tuned the statically linked mimalloc instance.
#[inline]
pub fn seriesx_v4_mimalloc_tuned() -> bool {
    SERIESX_V4_TUNED.load(Relaxed)
}

/// Pure mimalloc option table applied when `VICTORY_RECLAIM_ZERO` or
/// `VICTORY_MEM_SERIESX_V4` is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MimallocTune {
    pub purge_decommits: bool,
    pub abandoned_page_purge: bool,
    pub purge_delay_ms: i64,
    pub max_segment_reclaim_pct: i64,
    pub arena_purge_mult: i64,
    pub purge_extend_delay: i64,
    pub abandoned_reclaim_on_free: bool,
    pub allow_thp: bool,
}

impl MimallocTune {
    /// Aggressive zero-reclaim-stall preset: decommit immediately on free,
    /// purge abandoned segments on thread exit, reclaim up to 50% abandoned
    /// segments per cycle, and disable THP to prevent `kcompactd` stalls.
    pub const fn reclaim_zero() -> Self {
        Self {
            purge_decommits: true,
            abandoned_page_purge: true,
            purge_delay_ms: 0,
            max_segment_reclaim_pct: 50,
            arena_purge_mult: 1,
            purge_extend_delay: 0,
            abandoned_reclaim_on_free: true,
            allow_thp: false,
        }
    }

    /// Series X `< 13.5 GiB` PSS preset (`VICTORY_MEM_SERIESX_V4=1`): raises
    /// `MI_OPTION_MAX_SEGMENT_RECLAIM` to `100%`, enables immediate reclaim on
    /// free, keeps zero purge delay, and disables THP.
    pub const fn seriesx_v4() -> Self {
        Self {
            purge_decommits: true,
            abandoned_page_purge: true,
            purge_delay_ms: 0,
            max_segment_reclaim_pct: 100,
            arena_purge_mult: 1,
            purge_extend_delay: 0,
            abandoned_reclaim_on_free: true,
            allow_thp: false,
        }
    }

    /// Selects the active preset while keeping default behavior unchanged when
    /// `VICTORY_MEM_SERIESX_V4` is off.
    pub const fn for_mode(seriesx_v4: bool) -> Self {
        if seriesx_v4 { Self::seriesx_v4() } else { Self::reclaim_zero() }
    }
}

/// Adaptive background purge interval in ms based on limited-cgroup headroom.
pub fn purge_interval_ms(headroom_kb: Option<u64>) -> u64 {
    if headroom_kb.is_some_and(|kb| kb < PURGE_PRESSURE_HEADROOM_KB) {
        PURGE_PRESSED_MS
    } else {
        PURGE_IDLE_MS
    }
}

/// Number of background `mi_collect(true)` purge cycles run so far.
pub fn reclaim_zero_purge_cycles() -> usize {
    PURGE_CYCLES.load(Relaxed)
}

/// Builds the `(option_index, value, is_bool)` list for mimalloc v2 or v3
/// (`libmimalloc-sys` 0.1.49) without requiring mimalloc in unit tests.
fn mimalloc_option_ops(t: MimallocTune, reclaim_on_free: bool, is_v3: bool) -> Vec<(std::ffi::c_int, std::ffi::c_long, bool)> {
    let mut ops = vec![
        (MI_OPTION_PURGE_DECOMMITS, std::ffi::c_long::from(t.purge_decommits), true),
        (MI_OPTION_PURGE_DELAY, t.purge_delay_ms as std::ffi::c_long, false),
        (MI_OPTION_ARENA_PURGE_MULT, t.arena_purge_mult as std::ffi::c_long, false),
    ];
    if is_v3 {
        if reclaim_on_free && t.abandoned_reclaim_on_free {
            ops.push((MI_OPTION_V3_PAGE_RECLAIM_ON_FREE, 1, false));
        }
        ops.push((MI_OPTION_V3_PAGE_CROSS_THREAD_MAX_RECLAIM, t.max_segment_reclaim_pct as std::ffi::c_long, false));
        ops.push((MI_OPTION_V3_ALLOW_THP, std::ffi::c_long::from(t.allow_thp), true));
    } else {
        ops.push((MI_OPTION_V2_ABANDONED_PAGE_PURGE, std::ffi::c_long::from(t.abandoned_page_purge), true));
        if reclaim_on_free {
            ops.push((MI_OPTION_V2_ABANDONED_RECLAIM_ON_FREE, std::ffi::c_long::from(t.abandoned_reclaim_on_free), true));
        }
        ops.push((MI_OPTION_V2_MAX_SEGMENT_RECLAIM, t.max_segment_reclaim_pct as std::ffi::c_long, false));
        ops.push((MI_OPTION_V2_PURGE_EXTEND_DELAY, t.purge_extend_delay as std::ffi::c_long, false));
        ops.push((MI_OPTION_V2_ALLOW_THP, std::ffi::c_long::from(t.allow_thp), true));
    }
    ops
}

/// Writes `t` directly to the statically linked mimalloc instance, selecting
/// exact v2 vs v3 `mi_option_t` indices via `mi_version()`.
fn apply_mimalloc_options(t: MimallocTune, set_reclaim_on_free: bool) {
    // SAFETY: `mimalloc` is statically linked into every binary that calls
    // `start_from_env()`, and indices match `libmimalloc-sys` 0.1.49 v2/v3 headers.
    unsafe {
        let is_v3 = mi_version() >= 300;
        for (opt, val, is_bool) in mimalloc_option_ops(t, set_reclaim_on_free, is_v3) {
            if is_bool {
                mi_option_set_enabled(opt, val != 0);
            } else {
                mi_option_set(opt, val);
            }
        }
    }
}

/// Applies [`MimallocTune::reclaim_zero`] to the linked mimalloc instance.
fn apply_reclaim_zero_options() {
    let t = MimallocTune::reclaim_zero();
    apply_mimalloc_options(t, false);
    tracing::info!(
        purge_delay_ms = t.purge_delay_ms,
        arena_purge_mult = t.arena_purge_mult,
        max_segment_reclaim_pct = t.max_segment_reclaim_pct,
        allow_thp = t.allow_thp,
        "VICTORY_RECLAIM_ZERO applied mimalloc purge tuning"
    );
}

/// Applies [`MimallocTune::seriesx_v4`] once to the statically linked mimalloc
/// instance when `VICTORY_MEM_SERIESX_V4=1` is enabled (no `dlsym` lookup).
fn apply_seriesx_v4_options() {
    static DONE: std::sync::Once = std::sync::Once::new();
    DONE.call_once(|| {
        let t = MimallocTune::seriesx_v4();
        apply_mimalloc_options(t, true);
        SERIESX_V4_TUNED.store(true, Relaxed);
        tracing::info!(
            purge_delay_ms = t.purge_delay_ms,
            purge_extend_delay = t.purge_extend_delay,
            arena_purge_mult = t.arena_purge_mult,
            max_segment_reclaim_pct = t.max_segment_reclaim_pct,
            abandoned_reclaim_on_free = t.abandoned_reclaim_on_free,
            allow_thp = t.allow_thp,
            "VICTORY_MEM_SERIESX_V4 applied static mimalloc purge tuning"
        );
    });
}

fn run_purge_cycle() {
    // SAFETY: `mimalloc` is linked into the host binary calling `start_from_env()`.
    unsafe {
        mi_collect(true);
    }
    crate::arena::trim_soon();
    PURGE_CYCLES.fetch_add(1, Relaxed);
}

/// mimalloc's own resident and committed MiB. On Linux both are the commit counter, which no purge lowers: the most
/// arena memory ever touched, not what is held now ([`crate::heap_walk`], `other.mimalloc` of smaps).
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
        (m.arena >> 20, m.uordblks >> 20, m.fordblks >> 20)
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

/// Starts sampling when `VICTORY_HEAP_SAMPLE` is set, and starts proactive
/// mimalloc/glibc purging when `VICTORY_RECLAIM_ZERO` is enabled (call once, after logging is up).
pub fn start_from_env() {
    let sample = std::env::var("VICTORY_HEAP_SAMPLE").ok();
    let stats = mi_stats_on();
    let reclaim_zero = crate::pagecache::reclaim_zero();
    let seriesx_v4 = mem_seriesx_v4_env();
    if seriesx_v4 {
        apply_seriesx_v4_options();
    } else if reclaim_zero {
        apply_reclaim_zero_options();
    }
    if reclaim_zero {
        let _ = std::thread::Builder::new().name("mi-reclaim".into()).spawn(|| {
            let _ = BUSY.try_with(|b| b.set(true));
            loop {
                let wait_ms = purge_interval_ms(crate::pagecache::memcg_headroom_kb());
                std::thread::sleep(std::time::Duration::from_millis(wait_ms));
                run_purge_cycle();
            }
        });
    }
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
            let (_, mi_commit) = mi_numbers();
            let ranges = crate::heap_walk::ranges();
            let (mut held, mut swapped) = (0, 0);
            for r in &ranges {
                let (a, b) = crate::heap_walk::held(std::slice::from_ref(r), r.start, r.pages.len() as u64 * 4096);
                (held, swapped) = (held + a, swapped + b);
            }
            let (arena, used, free) = glibc_numbers();
            tracing::info!(
                t = t0.elapsed().as_secs(), mi_resident_mib = held >> 20, mi_swapped_mib = swapped >> 20, mi_ever_committed_mib = mi_commit,
                glibc_arena_mib = arena, glibc_used_mib = used, glibc_free_mib = free,
                "heap-sample totals"
            );
            crate::heap_walk::log(t0.elapsed().as_secs(), &ranges);
            if stats {
                for line in mi_stats_text().lines().filter(|l| !l.trim().is_empty()) {
                    tracing::info!(t = t0.elapsed().as_secs(), "mi-stats {line}");
                }
            }
            if sample.is_none() {
                continue;
            }
            let sites = report(&ranges);
            let (live, res) = sites.iter().fold((0, 0), |a, s| (a.0 + s.0, a.1 + s.3));
            tracing::info!(
                t = t0.elapsed().as_secs(), live_mib = live >> 20, res_mib = res >> 20, sites = sites.len(),
                samples = sites.iter().map(|s| s.1).sum::<usize>(), lost = LOST.load(Relaxed), "heap-sample all sites"
            );
            for (b, n, site, r) in sites.into_iter().take(48) {
                tracing::info!(t = t0.elapsed().as_secs(), mib = b >> 20, res_mib = r >> 20, samples = n, "heap-sample {site}");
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
        let live = report(&[]);
        assert!(live.iter().map(|r| r.0).sum::<usize>() >= 1 << 20, "{live:?}");
        // SAFETY: `p` came from `a.alloc(l)`.
        unsafe { a.dealloc(p, l) };
        assert!(report(&[]).iter().all(|r| r.0 < 1 << 20));
        ON.store(false, Relaxed);
    }

    #[test]
    fn runtime_frames_are_skipped_in_a_site_name() {
        assert!(!interesting("  3: alloc_impl_runtime"));
        assert!(!interesting("  4: std::thread::spawn"));
        assert!(interesting("  5: victory_gpu::target::placed::make"));
    }

    #[test]
    fn reclaim_zero_mimalloc_tune_and_cadence_are_aggressive() {
        let t = MimallocTune::reclaim_zero();
        assert!(t.purge_decommits && t.abandoned_page_purge);
        assert_eq!(t.purge_delay_ms, 0);
        assert_eq!(t.arena_purge_mult, 1);
        assert_eq!(t.purge_extend_delay, 0);
        assert!(t.max_segment_reclaim_pct >= 50);
        assert!(!t.allow_thp, "disable THP to prevent compaction stalls");

        assert_eq!(purge_interval_ms(None), PURGE_IDLE_MS);
        assert_eq!(purge_interval_ms(Some(PURGE_PRESSURE_HEADROOM_KB)), PURGE_IDLE_MS);
        assert_eq!(purge_interval_ms(Some(PURGE_PRESSURE_HEADROOM_KB - 1)), PURGE_PRESSED_MS);
        const { assert!(PURGE_PRESSED_MS < PURGE_IDLE_MS) };
    }

    #[test]
    fn seriesx_v4_mimalloc_tune_raises_reclaim_to_100_without_changing_default() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("auto")] {
            assert!(!parse_mem_seriesx_v4(off), "{off:?}");
        }
        for on in [Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some(" True ")] {
            assert!(parse_mem_seriesx_v4(on), "{on:?}");
        }
        let rz = MimallocTune::for_mode(false);
        assert_eq!(rz, MimallocTune::reclaim_zero());
        assert_eq!(rz.max_segment_reclaim_pct, 50);

        let s4 = MimallocTune::for_mode(true);
        assert_eq!(s4, MimallocTune::seriesx_v4());
        assert_eq!(s4.max_segment_reclaim_pct, 100);
        assert_eq!(s4.purge_delay_ms, 0);
        assert_eq!(s4.purge_extend_delay, 0);
        assert_eq!(s4.arena_purge_mult, 1);
        assert!(s4.purge_decommits && s4.abandoned_page_purge && s4.abandoned_reclaim_on_free);
        assert!(!s4.allow_thp);
    }

    #[test]
    fn seriesx_v4_mimalloc_v3_never_disables_arena_alloc_or_page_candidates() {
        let v3_ops = mimalloc_option_ops(MimallocTune::seriesx_v4(), true, true);
        // Index 26 is `mi_option_disallow_arena_alloc` in v3; 37 is `mi_option_page_max_candidates`.
        assert!(v3_ops.iter().all(|&(opt, _, _)| opt != 26 && opt != 37), "{v3_ops:?}");
        assert!(v3_ops.contains(&(MI_OPTION_V3_PAGE_RECLAIM_ON_FREE, 1, false)));
        assert!(v3_ops.contains(&(MI_OPTION_V3_PAGE_CROSS_THREAD_MAX_RECLAIM, 100, false)));
        assert!(v3_ops.contains(&(MI_OPTION_V3_ALLOW_THP, 0, true)));

        let v2_ops = mimalloc_option_ops(MimallocTune::seriesx_v4(), true, false);
        assert!(v2_ops.contains(&(MI_OPTION_V2_ABANDONED_RECLAIM_ON_FREE, 1, true)));
        assert!(v2_ops.contains(&(MI_OPTION_V2_ALLOW_THP, 0, true)));
    }
}
