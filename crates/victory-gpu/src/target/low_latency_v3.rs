//! `VICTORY_LOW_LATENCY_V3=1` (`1|on|true`, trimmed ASCII case-insensitive, default OFF):
//! runtime tail-latency controls for background `heap-fresh` remake/detile bursts and
//! prep-outside-lock commits.
//!
//! No shader cache key or translation output changes. When disabled (the default), every
//! hot path pays a single `Relaxed` `AtomicU8` load and keeps baseline behaviour exactly.
//!
//! Live evidence (`r200-w7-base` / `r200-w7-rt-safe`, `counters-1-1.json`):
//! - Critical path `p50` 32.5 / 32.7 ms, `p90` 103.8 / 127.6 ms, `max` 599.7 / 814.9 ms.
//! - `lock.queue_access.max_us` = 214.5 / 437.1 ms; `dur.detile_flush_submit.max_us` = 214.5 / 437.1 ms.
//! - `t.detile_run.heap-fresh.max_us` = 214.6 / 437.3 ms (sum 2.28 / 3.00 s, ~82-91% of all `detile_run`).
//! - `t.import.heap-fresh.max_us` = 20.3 / 29.2 ms (sum 2.50 / 2.71 s, ~73-76% of all `import`).
//! - `heap_fresh.unnamed` = 283,925 / 273,983 redundant re-checks per run (`skip.clear()` every 1 s).
//! - `heap_fresh` saved up to 4 x 16 MiB = 64 MiB of remake budget and executed it in one
//!   unbounded pass with no time cap, no chunking, and no cooperative yield.
//!
//! With `VICTORY_LOW_LATENCY_V3=1`:
//! 1. Tightens `heap-fresh` pass budgets (16 MiB hash, 4 MiB remake / 8 MiB max burst) so an
//!    idle period never banks a 64 MiB remake cliff.
//! 2. Breaks `heap-fresh` passes into bounded micro-chunks (<= 4 items or 2 ms wall time) with
//!    cooperative yields between chunks and an 8 ms per-pass wall-clock cap; deferred items
//!    keep their `dirty` marks and continue on the next pass in exact order (no drops, no starvation).
//! 3. Extends `heap-fresh` unnamed-skip recheck interval from 1 s to 4 s, cutting redundant
//!    `named(key)` churn by ~4x while still catching descriptors that start naming an address again.
//! 4. Provides [`with_prep_outside_lock`] to keep slow source-import / CPU prep strictly outside
//!    shared mutexes while timing `prep_us` and `hold_us`.
//!
//! Counters exported under `low_latency_v3.*`.

use std::sync::Once;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::{Mutex, MutexGuard};

/// Default runtime switch state (uninitialized).
const STATE_UNINIT: u8 = 0;
const STATE_OFF: u8 = 1;
const STATE_ON: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(STATE_UNINIT);
static PROVIDER_ONCE: Once = Once::new();

// Telemetry counters exported under `low_latency_v3.*`.
static HEAP_FRESH_CHUNKS: AtomicU64 = AtomicU64::new(0);
static HEAP_FRESH_YIELDS: AtomicU64 = AtomicU64::new(0);
static HEAP_FRESH_TIME_STOPS: AtomicU64 = AtomicU64::new(0);
static HEAP_FRESH_DEFERRED: AtomicU64 = AtomicU64::new(0);
static HEAP_FRESH_MAX_CHUNK_US: AtomicU64 = AtomicU64::new(0);
static HEAP_FRESH_MAX_PASS_US: AtomicU64 = AtomicU64::new(0);
static HEAP_FRESH_UNNAMED_SKIPPED: AtomicU64 = AtomicU64::new(0);
static PREP_OUTSIDE_LOCK_CALLS: AtomicU64 = AtomicU64::new(0);
static PREP_OUTSIDE_LOCK_US: AtomicU64 = AtomicU64::new(0);
static LOCK_HOLD_MAX_US: AtomicU64 = AtomicU64::new(0);
static LOCK_HOLD_OVER_1MS: AtomicU64 = AtomicU64::new(0);

/// Micro-chunking and pacing policy for `VICTORY_LOW_LATENCY_V3=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Policy {
    /// Maximum `heap-fresh` texture evaluations per micro-chunk before yielding.
    pub(crate) heap_fresh_max_items_per_chunk: usize,
    /// Soft wall-clock budget per micro-chunk in microseconds.
    pub(crate) heap_fresh_chunk_time_budget_us: u64,
    /// Soft wall-clock cap per 100 ms `heap-fresh` pass in microseconds (after >= 1 item).
    pub(crate) heap_fresh_pass_time_budget_us: u64,
    /// Max bytes hashed per `heap-fresh` pass (also max burst saved).
    pub(crate) heap_fresh_hash_bytes_per_pass: u64,
    /// Max remake cost bytes added per `heap-fresh` pass.
    pub(crate) heap_fresh_remake_bytes_per_pass: u64,
    /// Max remake cost bytes saved across idle passes (prevents 64 MiB post-idle cliffs).
    pub(crate) heap_fresh_remake_bytes_max: u64,
    /// Interval before re-checking `heap_owners::named(key)` for unnamed dirty marks.
    pub(crate) heap_fresh_unnamed_recheck_ms: u64,
    /// Cooperative pause between micro-chunks when a chunk ran long enough to risk contention.
    pub(crate) heap_fresh_yield_pause_us: u64,
}

pub(crate) const DEFAULT_POLICY: Policy = Policy {
    heap_fresh_max_items_per_chunk: 4,
    heap_fresh_chunk_time_budget_us: 2_000,
    heap_fresh_pass_time_budget_us: 8_000,
    heap_fresh_hash_bytes_per_pass: 16 << 20,
    heap_fresh_remake_bytes_per_pass: 4 << 20,
    heap_fresh_remake_bytes_max: 8 << 20,
    heap_fresh_unnamed_recheck_ms: 4_000,
    heap_fresh_yield_pause_us: 250,
};

/// Parses a boolean runtime switch accepting `1|on|true` (trimmed, ASCII case-insensitive).
#[inline]
pub(crate) fn parse_flag(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

fn ensure_provider_registered() {
    PROVIDER_ONCE.call_once(|| {
        crate::counters::register_provider(fields);
    });
}

#[cold]
fn init_enabled() -> bool {
    let on = parse_flag(std::env::var("VICTORY_LOW_LATENCY_V3").ok().as_deref());
    if on {
        ensure_provider_registered();
        tracing::info!(
            chunk_items = DEFAULT_POLICY.heap_fresh_max_items_per_chunk,
            chunk_us = DEFAULT_POLICY.heap_fresh_chunk_time_budget_us,
            pass_us = DEFAULT_POLICY.heap_fresh_pass_time_budget_us,
            remake_mib = DEFAULT_POLICY.heap_fresh_remake_bytes_per_pass >> 20,
            remake_max_mib = DEFAULT_POLICY.heap_fresh_remake_bytes_max >> 20,
            unnamed_recheck_ms = DEFAULT_POLICY.heap_fresh_unnamed_recheck_ms,
            "victory-gpu: VICTORY_LOW_LATENCY_V3=1 active (bounded micro-chunked heap-fresh + prep-outside-lock)"
        );
    }
    STATE.store(if on { STATE_ON } else { STATE_OFF }, Relaxed);
    on
}

/// Whether `VICTORY_LOW_LATENCY_V3=1` is enabled (default OFF; cached `AtomicU8`).
#[inline]
pub(crate) fn enabled() -> bool {
    match STATE.load(Relaxed) {
        STATE_ON => true,
        STATE_OFF => false,
        _ => init_enabled(),
    }
}

/// Active low-latency micro-chunking policy.
#[inline]
pub(crate) const fn policy() -> Policy {
    DEFAULT_POLICY
}

/// Snapshot of `low_latency_v3.*` telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Snapshot {
    pub(crate) enabled: bool,
    pub(crate) heap_fresh_chunks: u64,
    pub(crate) heap_fresh_yields: u64,
    pub(crate) heap_fresh_time_stops: u64,
    pub(crate) heap_fresh_deferred: u64,
    pub(crate) heap_fresh_max_chunk_us: u64,
    pub(crate) heap_fresh_max_pass_us: u64,
    pub(crate) heap_fresh_unnamed_skipped: u64,
    pub(crate) prep_outside_lock_calls: u64,
    pub(crate) prep_outside_lock_us: u64,
    pub(crate) lock_hold_max_us: u64,
    pub(crate) lock_hold_over_1ms: u64,
}

/// Reads current `low_latency_v3.*` counters.
pub(crate) fn snapshot() -> Snapshot {
    Snapshot {
        enabled: enabled(),
        heap_fresh_chunks: HEAP_FRESH_CHUNKS.load(Relaxed),
        heap_fresh_yields: HEAP_FRESH_YIELDS.load(Relaxed),
        heap_fresh_time_stops: HEAP_FRESH_TIME_STOPS.load(Relaxed),
        heap_fresh_deferred: HEAP_FRESH_DEFERRED.load(Relaxed),
        heap_fresh_max_chunk_us: HEAP_FRESH_MAX_CHUNK_US.load(Relaxed),
        heap_fresh_max_pass_us: HEAP_FRESH_MAX_PASS_US.load(Relaxed),
        heap_fresh_unnamed_skipped: HEAP_FRESH_UNNAMED_SKIPPED.load(Relaxed),
        prep_outside_lock_calls: PREP_OUTSIDE_LOCK_CALLS.load(Relaxed),
        prep_outside_lock_us: PREP_OUTSIDE_LOCK_US.load(Relaxed),
        lock_hold_max_us: LOCK_HOLD_MAX_US.load(Relaxed),
        lock_hold_over_1ms: LOCK_HOLD_OVER_1MS.load(Relaxed),
    }
}

/// Appends all `low_latency_v3.*` counter pairs to `out`.
pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    let s = snapshot();
    out.push(("low_latency_v3.enabled".to_owned(), u64::from(s.enabled)));
    out.push(("low_latency_v3.heap_fresh_chunks".to_owned(), s.heap_fresh_chunks));
    out.push(("low_latency_v3.heap_fresh_yields".to_owned(), s.heap_fresh_yields));
    out.push(("low_latency_v3.heap_fresh_time_stops".to_owned(), s.heap_fresh_time_stops));
    out.push(("low_latency_v3.heap_fresh_deferred".to_owned(), s.heap_fresh_deferred));
    out.push(("low_latency_v3.heap_fresh_max_chunk_us".to_owned(), s.heap_fresh_max_chunk_us));
    out.push(("low_latency_v3.heap_fresh_max_pass_us".to_owned(), s.heap_fresh_max_pass_us));
    out.push(("low_latency_v3.heap_fresh_unnamed_skipped".to_owned(), s.heap_fresh_unnamed_skipped));
    out.push(("low_latency_v3.prep_outside_lock_calls".to_owned(), s.prep_outside_lock_calls));
    out.push(("low_latency_v3.prep_outside_lock_us".to_owned(), s.prep_outside_lock_us));
    out.push(("low_latency_v3.lock_hold_max_us".to_owned(), s.lock_hold_max_us));
    out.push(("low_latency_v3.lock_hold_over_1ms".to_owned(), s.lock_hold_over_1ms));
}

#[inline]
fn record_max(slot: &AtomicU64, value: u64) {
    slot.fetch_max(value, Relaxed);
}

/// Records the completion of one `heap-fresh` micro-chunk.
#[inline]
pub(crate) fn record_chunk(chunk_us: u64) {
    HEAP_FRESH_CHUNKS.fetch_add(1, Relaxed);
    record_max(&HEAP_FRESH_MAX_CHUNK_US, chunk_us);
}

/// Records the completion of one `heap-fresh` pass.
#[inline]
pub(crate) fn record_pass(pass_us: u64, time_stopped: bool, deferred: u64) {
    record_max(&HEAP_FRESH_MAX_PASS_US, pass_us);
    if time_stopped {
        HEAP_FRESH_TIME_STOPS.fetch_add(1, Relaxed);
    }
    if deferred > 0 {
        HEAP_FRESH_DEFERRED.fetch_add(deferred, Relaxed);
    }
}

/// Records one unnamed-texture skip avoided or extended under V3.
#[inline]
pub(crate) fn record_unnamed_skip() {
    HEAP_FRESH_UNNAMED_SKIPPED.fetch_add(1, Relaxed);
}

/// Yields CPU cleanly between background micro-chunks so critical-path recording
/// and submit threads never pile up behind back-to-back import/detile bursts.
#[inline]
pub(crate) fn yield_between_chunks(chunk_us: u64, pause_us: u64) {
    HEAP_FRESH_YIELDS.fetch_add(1, Relaxed);
    if chunk_us >= 500 && pause_us > 0 {
        std::thread::sleep(Duration::from_micros(pause_us));
    } else {
        std::thread::yield_now();
    }
}

/// Summary returned by [`run_chunked`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChunkRunStats {
    pub(crate) processed: usize,
    pub(crate) deferred: usize,
    pub(crate) chunks: usize,
    pub(crate) yields: usize,
    pub(crate) time_stopped: bool,
    pub(crate) max_chunk_us: u64,
    pub(crate) pass_us: u64,
}

/// Executes `items` in bounded micro-chunks enforcing per-chunk item count,
/// per-chunk wall-clock budget, and per-pass wall-clock cap (always guaranteeing
/// at least 1 item of forward progress per pass).
pub(crate) fn run_chunked<T>(
    items: &[T],
    pol: Policy,
    mut work: impl FnMut(&T),
    mut on_yield: impl FnMut(u64),
) -> ChunkRunStats {
    let mut stats = ChunkRunStats::default();
    if items.is_empty() {
        return stats;
    }
    let max_items = pol.heap_fresh_max_items_per_chunk.max(1);
    let pass_began = Instant::now();
    let mut chunk_began = pass_began;
    let mut chunk_items = 0usize;

    for (idx, item) in items.iter().enumerate() {
        if stats.processed > 0 && pass_began.elapsed().as_micros() as u64 >= pol.heap_fresh_pass_time_budget_us {
            stats.time_stopped = true;
            stats.deferred = items.len() - idx;
            break;
        }
        work(item);
        stats.processed += 1;
        chunk_items += 1;

        let chunk_us = chunk_began.elapsed().as_micros() as u64;
        let more = idx + 1 < items.len();
        if chunk_items >= max_items || chunk_us >= pol.heap_fresh_chunk_time_budget_us {
            stats.chunks += 1;
            stats.max_chunk_us = stats.max_chunk_us.max(chunk_us);
            if more && pass_began.elapsed().as_micros() as u64 >= pol.heap_fresh_pass_time_budget_us {
                stats.time_stopped = true;
                stats.deferred = items.len() - (idx + 1);
                break;
            }
            if more {
                stats.yields += 1;
                on_yield(chunk_us);
                chunk_began = Instant::now();
            }
            chunk_items = 0;
        }
    }
    if chunk_items > 0 {
        let chunk_us = chunk_began.elapsed().as_micros() as u64;
        stats.chunks += 1;
        stats.max_chunk_us = stats.max_chunk_us.max(chunk_us);
    }
    stats.pass_us = pass_began.elapsed().as_micros() as u64;
    stats
}

/// Runs `prepare` strictly **outside** `lock`, then acquires `lock` only for the
/// fast `commit` step. Records `prep_us` and `hold_us` telemetry.
#[inline]
pub(crate) fn with_prep_outside_lock<S, P, R>(
    lock: &Mutex<S>,
    prepare: impl FnOnce() -> P,
    commit: impl FnOnce(&mut MutexGuard<'_, S>, P) -> R,
) -> (R, u64, u64) {
    let prep_began = Instant::now();
    let prepared = prepare();
    let prep_us = prep_began.elapsed().as_micros() as u64;

    let mut guard = lock.lock();
    let hold_began = Instant::now();
    let out = commit(&mut guard, prepared);
    let hold_us = hold_began.elapsed().as_micros() as u64;
    drop(guard);

    PREP_OUTSIDE_LOCK_CALLS.fetch_add(1, Relaxed);
    PREP_OUTSIDE_LOCK_US.fetch_add(prep_us, Relaxed);
    record_max(&LOCK_HOLD_MAX_US, hold_us);
    if hold_us >= 1_000 {
        LOCK_HOLD_OVER_1MS.fetch_add(1, Relaxed);
    }
    (out, prep_us, hold_us)
}

#[cfg(test)]
#[path = "low_latency_v3_tests.rs"]
mod tests;
