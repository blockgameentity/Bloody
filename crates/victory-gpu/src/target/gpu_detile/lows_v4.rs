//! Default-off `VICTORY_LOWS_V4=1` (`1|on|true`, trimmed ASCII case-insensitive)
//! runtime tail-latency controls for W11-18:
//! - Adaptive micro-chunking and fine-grained 64-slot clean sub-block tracking in
//!   `list::publish_detile_fast` (kills 920 ms / 1,658 ms single-chunk `heap-publish` stalls).
//! - Reusable bounded thread-local WC pull buffer + bounded non-rayon fan-out for
//!   heavy multi-mip/multi-layer CPU detiles inside `heap-scan-*` (kills 916 ms / 1,030 ms
//!   serial CPU detile stalls without rayon work-stealing deadlocks).
//! - Bounded seqlock retry in `gpu_detile::source` when `vram_tiles::generation()` is odd
//!   or bumped mid-lookup (avoids falling straight into the global `PINS` mutex / slow import).
//! - Bounded wake/re-probe slice in `gpu_detile::pending` for unbounded waiters so lost
//!   wakeups or ownership transfers never sleep past 2 ms.
//! - Lock-free snapshot and non-blocking fault diagnostics in `phys::vram_fault`.
//!
//! No shader cache key or translation output changes.

use std::cell::RefCell;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

const STATE_UNINIT: u8 = 0;
const STATE_OFF: u8 = 1;
const STATE_ON: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(STATE_UNINIT);
static REGISTER_COUNTERS: Once = Once::new();

/// Adaptive micro-chunk parameters for `heap-publish` under `VICTORY_LOWS_V4=1`.
pub(crate) const PUBLISH_CHUNK_INITIAL: usize = 32;
pub(crate) const PUBLISH_CHUNK_MIN: usize = 8;
pub(crate) const PUBLISH_CHUNK_MAX: usize = 64;
pub(crate) const PUBLISH_BUDGET_US: u64 = 4_000;
pub(crate) const PUBLISH_SLOW_CHUNK_US: u64 = 1_500;
pub(crate) const PUBLISH_FAST_CHUNK_US: u64 = 500;
pub(crate) const PUBLISH_YIELD_CHUNK_US: u64 = 1_000;

/// Heavy CPU detile thresholds and concurrency bounds.
pub(crate) const HEAVY_DETILE_BYTES: usize = 512 * 1024;
/// Minimum WC pull size to parallelize AVX2 `MOVNTDQA` streaming loads across scoped threads.
pub(crate) const PARALLEL_WC_BYTES: usize = 2 << 20;
pub(crate) const MAX_FANOUT_PERMITS: usize = 2;
pub(crate) const MAX_FANOUT_THREADS: usize = 4;
pub(crate) const MAX_HEAVY_DETILES: usize = 4;
/// Upper bound on per-thread retained WC pull scratch buffer (16 MiB).
pub(crate) const MAX_WC_BUF_BYTES: usize = 16 << 20;
/// Upper bound on the single shared oversized WC pull buffer (64 MiB).
pub(crate) const MAX_OVERSIZED_WC_BUF_BYTES: usize = 64 << 20;

/// Bounded fast-source seqlock retries when `vram_tiles::generation()` is odd or changes.
pub(crate) const FAST_SOURCE_MAX_RETRIES: usize = 4;

/// Bounded wake/re-probe slice for otherwise-unbounded `pending` waiters.
pub(crate) const PENDING_WAIT_SLICE: Duration = Duration::from_micros(2_000);

// Exported under `lows_v4.*`.
static DETILE_FANOUT_RUNS: AtomicU64 = AtomicU64::new(0);
static DETILE_FANOUT_SLICES: AtomicU64 = AtomicU64::new(0);
static DETILE_HEAVY_WAITS: AtomicU64 = AtomicU64::new(0);
static DETILE_HEAVY_MAX_US: AtomicU64 = AtomicU64::new(0);
static DETILE_WC_BUF_REUSES: AtomicU64 = AtomicU64::new(0);
static DETILE_WC_BYTES_REUSED: AtomicU64 = AtomicU64::new(0);
static DETILE_WC_PARALLEL_PULLS: AtomicU64 = AtomicU64::new(0);
static SOURCE_FAST_RETRIES: AtomicU64 = AtomicU64::new(0);
static SOURCE_FAST_RETRY_HITS: AtomicU64 = AtomicU64::new(0);
static SOURCE_SLOW_IMPORTS_OVER_10MS: AtomicU64 = AtomicU64::new(0);
static PENDING_ASK_REPROBES: AtomicU64 = AtomicU64::new(0);
static PENDING_WAIT_MAX_US: AtomicU64 = AtomicU64::new(0);
static PUBLISH_ADAPTIVE_SHRINKS: AtomicU64 = AtomicU64::new(0);
static PUBLISH_YIELDS: AtomicU64 = AtomicU64::new(0);
static PUBLISH_SUBBLOCK_SKIPS: AtomicU64 = AtomicU64::new(0);
static FAULT_UNLOCKED_SNAPSHOTS: AtomicU64 = AtomicU64::new(0);
static FAULT_STACK_SKIPS: AtomicU64 = AtomicU64::new(0);
static FAULT_READY_RETRIES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Deterministic per-thread override for unit and stress tests.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Parses a boolean runtime switch (`1|on|true`, trimmed ASCII case-insensitive).
#[inline]
pub(crate) fn parse_switch(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

#[cold]
fn init_enabled() -> bool {
    let on = parse_switch(std::env::var("VICTORY_LOWS_V4").ok().as_deref());
    STATE.store(if on { STATE_ON } else { STATE_OFF }, Ordering::Relaxed);
    if on {
        ensure_counters_registered();
    }
    on
}

/// Whether `VICTORY_LOWS_V4` is enabled (cached `AtomicU8`, default OFF).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        if on {
            ensure_counters_registered();
        }
        return on;
    }
    match STATE.load(Ordering::Relaxed) {
        STATE_ON => true,
        STATE_OFF => false,
        _ => init_enabled(),
    }
}

#[inline]
fn ensure_counters_registered() {
    REGISTER_COUNTERS.call_once(|| crate::counters::register_provider(export_counters));
}

/// Exports all `lows_v4.*` telemetry counters.
pub(crate) fn export_counters(out: &mut Vec<(String, u64)>) {
    let push = |out: &mut Vec<(String, u64)>, name: &str, v: &AtomicU64| {
        out.push((format!("lows_v4.{name}"), v.load(Ordering::Relaxed)));
    };
    push(out, "detile_fanout_runs", &DETILE_FANOUT_RUNS);
    push(out, "detile_fanout_slices", &DETILE_FANOUT_SLICES);
    push(out, "detile_heavy_waits", &DETILE_HEAVY_WAITS);
    push(out, "detile_heavy_max_us", &DETILE_HEAVY_MAX_US);
    push(out, "detile_wc_buf_reuses", &DETILE_WC_BUF_REUSES);
    push(out, "detile_wc_bytes_reused", &DETILE_WC_BYTES_REUSED);
    push(out, "detile_wc_parallel_pulls", &DETILE_WC_PARALLEL_PULLS);
    super::export_fallback_counters(out);
    super::buffered::export_counters(out);
    push(out, "source_fast_retries", &SOURCE_FAST_RETRIES);
    push(out, "source_fast_retry_hits", &SOURCE_FAST_RETRY_HITS);
    push(out, "source_slow_imports_over_10ms", &SOURCE_SLOW_IMPORTS_OVER_10MS);
    push(out, "pending_ask_reprobes", &PENDING_ASK_REPROBES);
    push(out, "pending_wait_max_us", &PENDING_WAIT_MAX_US);
    push(out, "publish_adaptive_shrinks", &PUBLISH_ADAPTIVE_SHRINKS);
    push(out, "publish_yields", &PUBLISH_YIELDS);
    push(out, "publish_subblock_skips", &PUBLISH_SUBBLOCK_SKIPS);
    push(out, "fault_unlocked_snapshots", &FAULT_UNLOCKED_SNAPSHOTS);
    push(out, "fault_stack_skips", &FAULT_STACK_SKIPS);
    push(out, "fault_ready_retries", &FAULT_READY_RETRIES);
}

/// Chooses the next micro-chunk size based on the previous chunk's wall time.
#[inline]
pub(crate) fn next_chunk_len(cur: usize, last_us: u64, min_len: usize, max_len: usize) -> usize {
    let min_l = min_len.max(1);
    let max_l = max_len.max(min_l);
    let next = if last_us >= PUBLISH_SLOW_CHUNK_US {
        let shrunk = (cur / 2).max(min_l);
        if shrunk < cur {
            PUBLISH_ADAPTIVE_SHRINKS.fetch_add(1, Ordering::Relaxed);
        }
        shrunk
    } else if last_us <= PUBLISH_FAST_CHUNK_US {
        cur.saturating_add((cur / 2).max(1)).min(max_l)
    } else {
        cur.clamp(min_l, max_l)
    };
    next.clamp(min_l, max_l)
}

#[inline]
pub(crate) fn note_publish_yield() {
    PUBLISH_YIELDS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_publish_subblock_skip(slots: u64) {
    PUBLISH_SUBBLOCK_SKIPS.fetch_add(slots, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_source_fast_retry() {
    SOURCE_FAST_RETRIES.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_source_fast_retry_hit() {
    SOURCE_FAST_RETRY_HITS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_source_import_us(us: u64) {
    if us >= 10_000 {
        SOURCE_SLOW_IMPORTS_OVER_10MS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_pending_reprobe() {
    PENDING_ASK_REPROBES.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_pending_wait_us(us: u64) {
    PENDING_WAIT_MAX_US.fetch_max(us, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_fault_unlocked_snapshot() {
    FAULT_UNLOCKED_SNAPSHOTS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_fault_stack_skip() {
    FAULT_STACK_SKIPS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_fault_ready_retry() {
    FAULT_READY_RETRIES.fetch_add(1, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Bounded reusable thread-local WC pull buffer
// ---------------------------------------------------------------------------

thread_local! {
    static WC_PULL_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Single process-wide reusable buffer for oversized (`16..=64 MiB`) WC pulls so
/// 4K/uncompressed textures avoid repeated `mmap`/`munmap` churn without inflating TLS.
static OVERSIZED_WC_BUF: Mutex<Option<Vec<u8>>> = Mutex::new(None);

#[derive(Clone, Copy)]
struct SendPtr(*mut u8);
// SAFETY: callers partition output into strictly disjoint byte ranges across threads.
unsafe impl Send for SendPtr {}
#[derive(Clone, Copy)]
struct SendConstPtr(*const u8);
// SAFETY: source buffer outlives scoped threads and is read-only.
unsafe impl Send for SendConstPtr {}

/// Parallel AVX2 `MOVNTDQA` streaming copy for `len >= PARALLEL_WC_BYTES`.
///
/// # Safety
/// `dst` and `src` must be valid for `len` bytes and non-overlapping.
unsafe fn copy_from_wc_parallel_raw(dst: *mut u8, src: *const u8, len: usize) {
    let serial = || unsafe { victory_core::nt_copy::copy_from_wc_raw(dst, src, len) };
    if len < PARALLEL_WC_BYTES { return serial(); }
    let Some(_permit) = FanoutPermit::try_acquire() else { return serial(); };
    let threads = (len / PARALLEL_WC_BYTES).clamp(2, MAX_FANOUT_THREADS);
    let chunk = (len.div_ceil(threads) + 4095) & !4095;
    if chunk >= len { return serial(); }
    DETILE_WC_PARALLEL_PULLS.fetch_add(1, Ordering::Relaxed);
    let (base_d, base_s) = (SendPtr(dst), SendConstPtr(src));
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads.saturating_sub(1));
        let mut off = chunk;
        while off < len {
            let n = (len - off).min(chunk);
            let (dp, sp) = (base_d, base_s);
            handles.push(scope.spawn(move || {
                let (d, s) = (dp, sp);
                // SAFETY: disjoint `[off..off+n)` slice within caller-guaranteed bounds.
                unsafe { victory_core::nt_copy::copy_from_wc_raw(d.0.add(off), s.0.add(off), n) };
            }));
            off += n;
        }
        // SAFETY: disjoint `[0..len.min(chunk))` slice within caller-guaranteed bounds.
        unsafe { victory_core::nt_copy::copy_from_wc_raw(base_d.0, base_s.0, len.min(chunk)) };
        for h in handles { let _ = h.join(); }
    });
}

/// Copies `src` into `dst` (same length), fanning out AVX2 `MOVNTDQA` streaming
/// loads across up to `MAX_FANOUT_THREADS` scoped OS threads when `src.len() >= PARALLEL_WC_BYTES`
/// and a fan-out permit is available.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn copy_from_wc_parallel(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "copy_from_wc_parallel length mismatch");
    // SAFETY: `dst` and `src` are disjoint valid slices of identical length.
    unsafe { copy_from_wc_parallel_raw(dst.as_mut_ptr(), src.as_ptr(), src.len()) };
}

/// Parallel streaming pull from WC/UC memory into a newly allocated cached `Vec<u8>`
/// without zero-initializing the output buffer first.
pub(crate) fn copy_from_wc_parallel_to_vec(src: &[u8]) -> Vec<u8> {
    if src.len() < PARALLEL_WC_BYTES {
        return victory_core::nt_copy::copy_from_wc_to_vec(src);
    }
    let mut out = Vec::with_capacity(src.len());
    // SAFETY: `out` has capacity >= `src.len()`, and `copy_from_wc_parallel_raw`
    // writes every byte in `0..src.len()` before `set_len`.
    unsafe {
        copy_from_wc_parallel_raw(out.as_mut_ptr(), src.as_ptr(), src.len());
        out.set_len(src.len());
    }
    out
}

#[inline]
fn fill_wc_buf(buf: &mut Vec<u8>, raw: &[u8]) -> bool {
    let reused = buf.capacity() >= raw.len() && !raw.is_empty();
    buf.clear();
    if buf.capacity() < raw.len() {
        // `len` is 0 after `clear()`, so `reserve_exact(raw.len())` avoids both
        // under-reserving and Vec's 2x doubling past the retention cap.
        buf.reserve_exact(raw.len());
    }
    // SAFETY: `buf.capacity() >= raw.len()` and `copy_from_wc_parallel_raw`
    // initializes every byte in `0..raw.len()` before `set_len`.
    unsafe {
        copy_from_wc_parallel_raw(buf.as_mut_ptr(), raw.as_ptr(), raw.len());
        buf.set_len(raw.len());
    }
    if reused {
        DETILE_WC_BUF_REUSES.fetch_add(1, Ordering::Relaxed);
        DETILE_WC_BYTES_REUSED.fetch_add(raw.len() as u64, Ordering::Relaxed);
    }
    reused
}

/// Copies `raw` from WC/UC memory into a reusable thread-local buffer (capped at
/// `MAX_WC_BUF_BYTES` retention per thread) — or the single shared oversized buffer
/// for `16..=64 MiB` pulls — and passes the cached slice to `f`.
pub(crate) fn with_wc_pull_buf<R>(raw: &[u8], f: impl FnOnce(&[u8]) -> R) -> R {
    if raw.len() > MAX_WC_BUF_BYTES {
        if raw.len() <= MAX_OVERSIZED_WC_BUF_BYTES
            && let Some(mut slot) = OVERSIZED_WC_BUF.try_lock()
        {
            let mut buf = slot.take().unwrap_or_default();
            drop(slot);
            fill_wc_buf(&mut buf, raw);
            let out = f(&buf);
            buf.clear();
            if buf.capacity() <= MAX_OVERSIZED_WC_BUF_BYTES {
                let mut slot = OVERSIZED_WC_BUF.lock();
                if slot.as_ref().is_none_or(|cur| cur.capacity() < buf.capacity()) {
                    *slot = Some(buf);
                }
            }
            return out;
        }
        let tmp = copy_from_wc_parallel_to_vec(raw);
        return f(&tmp);
    }
    let taken = WC_PULL_BUF.with(|cell| {
        cell.try_borrow_mut().ok().map(|mut g| std::mem::take(&mut *g))
    });
    let Some(mut buf) = taken else {
        let tmp = copy_from_wc_parallel_to_vec(raw);
        return f(&tmp);
    };
    fill_wc_buf(&mut buf, raw);
    let out = f(&buf);
    buf.clear();
    if buf.capacity() <= MAX_WC_BUF_BYTES {
        WC_PULL_BUF.with(|cell| {
            if let Ok(mut g) = cell.try_borrow_mut()
                && g.capacity() < buf.capacity()
            {
                *g = buf;
            }
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Bounded heavy CPU detile limiter & non-rayon multi-mip/slice fan-out
// ---------------------------------------------------------------------------

static FANOUT_ACTIVE: AtomicUsize = AtomicUsize::new(0);
static HEAVY_STATE: Mutex<usize> = Mutex::new(0);
static HEAVY_CV: Condvar = Condvar::new();

struct HeavyPermit;

impl HeavyPermit {
    fn acquire() -> Self {
        let mut active = HEAVY_STATE.lock();
        if *active >= MAX_HEAVY_DETILES {
            DETILE_HEAVY_WAITS.fetch_add(1, Ordering::Relaxed);
            while *active >= MAX_HEAVY_DETILES {
                HEAVY_CV.wait(&mut active);
            }
        }
        *active += 1;
        Self
    }
}

impl Drop for HeavyPermit {
    fn drop(&mut self) {
        let mut active = HEAVY_STATE.lock();
        *active = active.saturating_sub(1);
        HEAVY_CV.notify_one();
    }
}

struct FanoutPermit;

impl FanoutPermit {
    fn try_acquire() -> Option<Self> {
        let mut cur = FANOUT_ACTIVE.load(Ordering::Relaxed);
        while cur < MAX_FANOUT_PERMITS {
            match FANOUT_ACTIVE.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Self),
                Err(next) => cur = next,
            }
        }
        None
    }
}

impl Drop for FanoutPermit {
    fn drop(&mut self) {
        FANOUT_ACTIVE.fetch_sub(1, Ordering::Release);
    }
}

#[cfg(test)]
pub(crate) fn fanout_active_for_test() -> usize {
    FANOUT_ACTIVE.load(Ordering::Acquire)
}

#[cfg(test)]
pub(crate) fn heavy_active_for_test() -> usize {
    *HEAVY_STATE.lock()
}

/// Runs `f` over `specs`, preserving exact output order.
/// When `specs.len() > 1 && total_bytes >= HEAVY_DETILE_BYTES`, acquires a bounded
/// heavy-detile permit (preventing 8-way DRAM/LLC thrash) and, if a fan-out permit
/// is available, fans out slices across up to `MAX_FANOUT_THREADS` scoped OS threads
/// (works both inside rayon and on plain threads like `heap-publish`, with zero
/// rayon re-entrancy or deadlock risk).
pub(crate) fn run_detile_specs<S, R, E>(
    specs: &[S],
    total_bytes: usize,
    _in_rayon: bool,
    f: impl Fn(S) -> Result<R, E> + Sync,
) -> Result<Vec<R>, E>
where
    S: Copy + Send + Sync,
    R: Send,
    E: Send,
{
    if specs.len() <= 1 || total_bytes < HEAVY_DETILE_BYTES {
        return specs.iter().copied().map(f).collect();
    }
    let began = Instant::now();
    let _heavy = HeavyPermit::acquire();
    let fanout = FanoutPermit::try_acquire();
    let result = if let Some(_fanout) = fanout {
        let threads = specs.len().min(MAX_FANOUT_THREADS);
        DETILE_FANOUT_RUNS.fetch_add(1, Ordering::Relaxed);
        DETILE_FANOUT_SLICES.fetch_add(specs.len() as u64, Ordering::Relaxed);
        run_scoped_fanout(specs, threads, &f)
    } else {
        specs.iter().copied().map(f).collect()
    };
    DETILE_HEAVY_MAX_US.fetch_max(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    result
}

fn run_scoped_fanout<S, R, E>(
    specs: &[S],
    threads: usize,
    f: &(impl Fn(S) -> Result<R, E> + Sync),
) -> Result<Vec<R>, E>
where
    S: Copy + Send + Sync,
    R: Send,
    E: Send,
{
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_err: Mutex<Option<E>> = Mutex::new(None);
    let n = specs.len();

    let worker = || -> Vec<(usize, R)> {
        let mut local = Vec::new();
        loop {
            if failed.load(Ordering::Relaxed) {
                break;
            }
            let idx = next.fetch_add(1, Ordering::Relaxed);
            if idx >= n {
                break;
            }
            match f(specs[idx]) {
                Ok(val) => local.push((idx, val)),
                Err(err) => {
                    failed.store(true, Ordering::Release);
                    let mut g = first_err.lock();
                    if g.is_none() {
                        *g = Some(err);
                    }
                    break;
                }
            }
        }
        local
    };

    let chunks = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads.saturating_sub(1));
        for _ in 1..threads {
            handles.push(scope.spawn(worker));
        }
        let mut all = Vec::with_capacity(threads);
        all.push(worker());
        for h in handles {
            if let Ok(part) = h.join() {
                all.push(part);
            } else {
                failed.store(true, Ordering::Release);
            }
        }
        all
    });

    if let Some(err) = first_err.into_inner() {
        return Err(err);
    }
    let mut ordered: Vec<Option<R>> = (0..n).map(|_| None).collect();
    for part in chunks {
        for (idx, val) in part {
            ordered[idx] = Some(val);
        }
    }
    let mut out = Vec::with_capacity(n);
    for item in ordered {
        if let Some(v) = item {
            out.push(v);
        }
    }
    Ok(out)
}

/// Returns `true` when an image without `block_view_compatible` can still be
/// safely written by the GPU detile storage-view fallback without VUID errors
/// (same-format `STORAGE` image, or mutable + compatible `STORAGE_IMAGE` format).
#[inline]
pub(super) fn can_view_without_block_flag(
    device: &victory_vulkan::device::Device,
    d: &victory_vulkan::image::Description,
    view_format: ash::vk::Format,
) -> bool {
    can_view_without_block_flag_with(d, view_format, |vf| {
        device
            .optimal_format_features(vf)
            .contains(ash::vk::FormatFeatureFlags2::STORAGE_IMAGE)
    })
}

#[inline]
pub(super) fn can_view_without_block_flag_with(
    d: &victory_vulkan::image::Description,
    view_format: ash::vk::Format,
    supports_storage: impl FnOnce(ash::vk::Format) -> bool,
) -> bool {
    if !d.usage.contains(ash::vk::ImageUsageFlags::STORAGE) {
        return false;
    }
    if view_format == d.format {
        return true;
    }
    d.mutable_format
        && victory_vulkan::format::view_format_compatible(d.format, view_format)
        && supports_storage(view_format)
}

#[cfg(test)]
#[path = "lows_v4_tests.rs"]
mod tests;
