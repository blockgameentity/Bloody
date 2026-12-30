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
pub(crate) const MAX_FANOUT_PERMITS: usize = 2;
pub(crate) const MAX_FANOUT_THREADS: usize = 4;
pub(crate) const MAX_HEAVY_DETILES: usize = 4;
/// Upper bound on per-thread retained WC pull scratch buffer (16 MiB).
pub(crate) const MAX_WC_BUF_BYTES: usize = 16 << 20;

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

/// Copies `raw` from WC/UC memory into a reusable thread-local buffer (capped at
/// `MAX_WC_BUF_BYTES` retention on return) and passes the cached slice to `f`.
/// Falls back to a transient `Vec<u8>` if the buffer is re-entered or `raw` exceeds the cap.
pub(crate) fn with_wc_pull_buf<R>(raw: &[u8], f: impl FnOnce(&[u8]) -> R) -> R {
    if raw.len() > MAX_WC_BUF_BYTES {
        let tmp = victory_core::nt_copy::copy_from_wc_to_vec(raw);
        return f(&tmp);
    }
    let taken = WC_PULL_BUF.with(|cell| {
        cell.try_borrow_mut().ok().map(|mut g| std::mem::take(&mut *g))
    });
    let Some(mut buf) = taken else {
        let tmp = victory_core::nt_copy::copy_from_wc_to_vec(raw);
        return f(&tmp);
    };
    let reused = buf.capacity() >= raw.len() && !raw.is_empty();
    buf.clear();
    if buf.capacity() < raw.len() {
        buf.reserve(raw.len() - buf.capacity());
    }
    // SAFETY: `buf.capacity() >= raw.len()` and `copy_from_wc` initializes every byte of `0..raw.len()`.
    unsafe {
        buf.set_len(raw.len());
    }
    victory_core::nt_copy::copy_from_wc(&mut buf, raw);
    if reused {
        DETILE_WC_BUF_REUSES.fetch_add(1, Ordering::Relaxed);
        DETILE_WC_BYTES_REUSED.fetch_add(raw.len() as u64, Ordering::Relaxed);
    }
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
/// When `in_rayon && specs.len() > 1 && total_bytes >= HEAVY_DETILE_BYTES`, acquires
/// a bounded heavy-detile permit (preventing 8-way DRAM/LLC thrash) and, if a
/// fan-out permit is available, fans out slices across up to `MAX_FANOUT_THREADS`
/// scoped OS threads (no rayon re-entrancy, zero deadlock risk).
pub(crate) fn run_detile_specs<S, R, E>(
    specs: &[S],
    total_bytes: usize,
    in_rayon: bool,
    f: impl Fn(S) -> Result<R, E> + Sync,
) -> Result<Vec<R>, E>
where
    S: Copy + Send + Sync,
    R: Send,
    E: Send,
{
    if specs.len() <= 1 || total_bytes < HEAVY_DETILE_BYTES || !in_rayon {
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

#[cfg(test)]
#[path = "lows_v4_tests.rs"]
mod tests;
