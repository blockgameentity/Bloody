//! Default-off `VICTORY_PUBLISH_DETILE_FAST=1` optimizations for `heap-publish`
//! and `heap_scan`:
//! - Chunked, time-budgeted stamping with incremental commits and a lossless
//!   leftover index queue so background `heap-publish` passes stay well below
//!   15 ms instead of blocking for hundreds of ms (e.g. `n=216`: 726.8 ms).
//! - Lock-free per-1024-slot clean-block sweep skip tracker with a short TTL so
//!   rapid background sweeps skip already-verified clean regions while explicit
//!   `dirty`, `retry`, and `rescan` ranges always scan immediately.
//! - Exports `publish_detile_fast.{publish_chunks,publish_max_us,
//!   detile_flushes_capped,detile_prep_unlocked_us,scan_skipped}`.

use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use crate::target::gpu_detile::lows_v4;
use parking_lot::Mutex;

/// Maximum jobs stamped before committing results and checking the time budget.
pub(super) const PUBLISH_CHUNK_JOBS: usize = 256;
/// Soft wall-clock budget for one background `heap-publish` pass (8 ms).
pub(super) const PUBLISH_BUDGET_US: u64 = 8_000;
/// Slot span tracked by each clean-sweep block (matches `FAST_WINDOW`).
pub(super) const SKIP_BLOCK_SLOTS: usize = 1024;
/// Number of blocks covering `MOST` (`1 << 21`) descriptors (`16 KiB` static).
const MAX_BLOCKS: usize = (1 << 21) / SKIP_BLOCK_SLOTS;
/// Short safety TTL (ms) before a verified-clean block is re-swept to catch
/// any unannounced guest descriptor writes (8x the 4 ms sweep interval).
pub(super) const CLEAN_TTL_MS: u64 = 32;
/// Extended sub-block clean TTL under `VICTORY_LOWS_V4=1`: must exceed one
/// round-robin sweep wrap of a live descriptor heap (~1.35-1.61 s for ~342k
/// slots at 1,024 slots / 4 ms) so verified-clean 64-slot sub-blocks are
/// actually skipped on the next wrap while announced writes still invalidate
/// immediately via `note_dirty_addr`.
pub(super) const CLEAN_TTL_SUBBLOCK_MS: u64 = 2_000;

static REGISTER_COUNTERS: Once = Once::new();
static PUBLISH_CHUNKS: AtomicU64 = AtomicU64::new(0);
static PUBLISH_MAX_US: AtomicU64 = AtomicU64::new(0);
static SCAN_SKIPPED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Deterministic per-thread override for unit/stress tests.
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `VICTORY_PUBLISH_DETILE_FAST` is enabled (cached in `victory-vulkan`, default OFF).
#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        if on {
            ensure_counters_registered();
        }
        return on;
    }
    let on = victory_vulkan::detile::publish_detile_fast_enabled();
    if on {
        ensure_counters_registered();
    }
    on
}

#[inline]
fn ensure_counters_registered() {
    REGISTER_COUNTERS.call_once(|| crate::counters::register_provider(export_counters));
}

/// Appends all `publish_detile_fast.*` counters for report/JSON export.
pub(super) fn export_counters(out: &mut Vec<(String, u64)>) {
    let vk = victory_vulkan::detile::publish_detile_fast_stats();
    out.push((
        "publish_detile_fast.publish_chunks".to_owned(),
        PUBLISH_CHUNKS.load(Relaxed),
    ));
    out.push((
        "publish_detile_fast.publish_max_us".to_owned(),
        PUBLISH_MAX_US.load(Relaxed),
    ));
    out.push((
        "publish_detile_fast.detile_flushes_capped".to_owned(),
        vk.detile_flushes_capped,
    ));
    out.push((
        "publish_detile_fast.detile_prep_unlocked_us".to_owned(),
        vk.detile_prep_unlocked_us,
    ));
    out.push((
        "publish_detile_fast.scan_skipped".to_owned(),
        SCAN_SKIPPED.load(Relaxed),
    ));
}

#[inline]
pub(super) fn record_chunk_us(us: u64) {
    PUBLISH_CHUNKS.fetch_add(1, Relaxed);
    PUBLISH_MAX_US.fetch_max(us, Relaxed);
}

#[inline]
pub(super) fn record_pass_us(us: u64) {
    PUBLISH_MAX_US.fetch_max(us, Relaxed);
}

/// Snapshot of the `victory-gpu`-side counters (used by tests).
#[cfg(test)]
pub(super) fn local_stats() -> (u64, u64, u64) {
    (
        PUBLISH_CHUNKS.load(Relaxed),
        PUBLISH_MAX_US.load(Relaxed),
        SCAN_SKIPPED.load(Relaxed),
    )
}

/// Stamps `jobs` in slices of at most `chunk_size`, calling `commit_chunk` after
/// each slice so no lock is held across stamping and completed descriptors become
/// visible immediately. When `budget_us` is reached with remaining jobs, passes
/// the unprocessed tail to `requeue_rest` and returns `(processed, true)`.
///
/// Always processes at least one chunk to guarantee forward progress.
pub(super) fn stamp_chunked_with<J, R>(
    jobs: &[J],
    chunk_size: usize,
    budget_us: u64,
    results: &mut Vec<R>,
    mut stamp_chunk: impl FnMut(&[J], &mut Vec<R>),
    mut commit_chunk: impl FnMut(&[R]),
    mut requeue_rest: impl FnMut(&[J]),
) -> (usize, bool) {
    if jobs.is_empty() {
        return (0, false);
    }
    let adaptive = lows_v4::enabled();
    let eff_budget = if adaptive {
        budget_us.min(lows_v4::PUBLISH_BUDGET_US)
    } else {
        budget_us
    };
    let mut cur_chunk = if adaptive {
        chunk_size.min(lows_v4::PUBLISH_CHUNK_INITIAL).max(1)
    } else {
        chunk_size.max(1)
    };
    let max_chunk = if adaptive {
        chunk_size.min(lows_v4::PUBLISH_CHUNK_MAX).max(cur_chunk)
    } else {
        cur_chunk
    };
    let min_chunk = if adaptive {
        lows_v4::PUBLISH_CHUNK_MIN.min(cur_chunk).max(1)
    } else {
        cur_chunk
    };
    let pass_began = Instant::now();
    let mut processed = 0usize;
    while processed < jobs.len() {
        let end = processed.saturating_add(cur_chunk).min(jobs.len());
        let chunk_began = Instant::now();
        results.clear();
        stamp_chunk(&jobs[processed..end], results);
        commit_chunk(results);
        results.clear();
        let chunk_us = chunk_began.elapsed().as_micros() as u64;
        record_chunk_us(chunk_us);
        processed = end;
        if processed < jobs.len()
            && pass_began.elapsed().as_micros() as u64 >= eff_budget
        {
            requeue_rest(&jobs[processed..]);
            record_pass_us(pass_began.elapsed().as_micros() as u64);
            return (processed, true);
        }
        if adaptive && processed < jobs.len() {
            cur_chunk = lows_v4::next_chunk_len(cur_chunk, chunk_us, min_chunk, max_chunk);
            if chunk_us >= lows_v4::PUBLISH_YIELD_CHUNK_US {
                lows_v4::note_publish_yield();
                std::thread::yield_now();
            }
        }
    }
    record_pass_us(pass_began.elapsed().as_micros() as u64);
    (processed, false)
}

// ---------------------------------------------------------------------------
// Lossless leftover index queue for yielded chunked publishes
// ---------------------------------------------------------------------------

struct Leftover {
    start: u64,
    count: u32,
    step: u64,
    indices: Vec<usize>,
}

impl Leftover {
    const fn empty() -> Self {
        Self {
            start: 0,
            count: 0,
            step: 0,
            indices: Vec::new(),
        }
    }
}

static LEFTOVER: Mutex<Leftover> = Mutex::new(Leftover::empty());
static HAS_LEFTOVER: AtomicBool = AtomicBool::new(false);

#[inline]
pub(super) fn has_leftover() -> bool {
    HAS_LEFTOVER.load(std::sync::atomic::Ordering::Acquire)
}

pub(super) fn clear_leftover() {
    if !has_leftover() {
        return;
    }
    let mut g = LEFTOVER.lock();
    g.indices.clear();
    g.start = 0;
    g.count = 0;
    g.step = 0;
    HAS_LEFTOVER.store(false, std::sync::atomic::Ordering::Release);
}

pub(super) fn push_leftover(
    start: u64,
    count: u32,
    step: u64,
    indices: impl IntoIterator<Item = usize>,
) {
    let mut g = LEFTOVER.lock();
    if g.start != start || g.count != count || g.step != step {
        g.indices.clear();
        g.start = start;
        g.count = count;
        g.step = step;
    }
    g.indices.extend(indices);
    let any = !g.indices.is_empty();
    HAS_LEFTOVER.store(any, std::sync::atomic::Ordering::Release);
}

/// Drains any pending leftover indices matching `(start, count, step)` into
/// `(i, i + 1)` ranges (clamped to `< readable`). Stale geometry entries are dropped.
pub(super) fn drain_leftover_ranges(
    start: u64,
    count: u32,
    step: u64,
    readable: usize,
    out: &mut Vec<(usize, usize)>,
) {
    if !has_leftover() {
        return;
    }
    let mut g = LEFTOVER.lock();
    HAS_LEFTOVER.store(false, std::sync::atomic::Ordering::Release);
    if g.start != start || g.count != count || g.step != step {
        g.indices.clear();
        return;
    }
    out.reserve(g.indices.len());
    for i in g.indices.drain(..) {
        if i < readable {
            out.push((i, i + 1));
        }
    }
}

// ---------------------------------------------------------------------------
// Lock-free clean-region sweep skip tracker (16 KiB static, zero allocation)
// ---------------------------------------------------------------------------

/// Slot span of each fine-grained sub-block (16 sub-blocks per 1024-slot block).
pub(super) const SUB_BLOCK_SLOTS: usize = SKIP_BLOCK_SLOTS / 16;

/// Tracks verified-clean 1024-slot descriptor blocks (and, under `VICTORY_LOWS_V4=1`,
/// lock-free linearizable 64-slot sub-blocks packed as `(expiry_ms << 16) | clean_mask`)
/// so background sweeps skip redundant scans for up to `CLEAN_TTL_MS` unless invalidated.
pub(super) struct CleanBlocks {
    until_ms: [AtomicU64; MAX_BLOCKS],
    /// Packed `(expiry_ms << 16) | clean_mask_u16` for 64-slot sub-blocks (`lows_v4`).
    sub_state: [AtomicU64; MAX_BLOCKS],
}

impl CleanBlocks {
    pub(super) const fn new() -> Self {
        Self {
            until_ms: [const { AtomicU64::new(0) }; MAX_BLOCKS],
            sub_state: [const { AtomicU64::new(0) }; MAX_BLOCKS],
        }
    }

    pub(super) fn clear(&self) {
        for (slot, sub) in self.until_ms.iter().zip(&self.sub_state) {
            slot.store(0, Relaxed);
            sub.store(0, Relaxed);
        }
    }

    #[inline]
    fn sub_mask_for_block(block: usize, first: usize, end: usize) -> u16 {
        let base = block * SKIP_BLOCK_SLOTS;
        let lo = first.saturating_sub(base).min(SKIP_BLOCK_SLOTS);
        let hi = end.saturating_sub(base).min(SKIP_BLOCK_SLOTS);
        if lo >= hi {
            return 0;
        }
        let s0 = lo / SUB_BLOCK_SLOTS;
        let s1 = (hi - 1) / SUB_BLOCK_SLOTS;
        let mut mask = 0u16;
        for s in s0..=s1 {
            mask |= 1u16 << s;
        }
        mask
    }

    /// Invalidates every block (and 64-slot sub-block) touched by `[first, end)`.
    #[inline]
    pub(super) fn mark_dirty_indices(&self, first: usize, end: usize) {
        if first >= end {
            return;
        }
        let b0 = (first / SKIP_BLOCK_SLOTS).min(MAX_BLOCKS - 1);
        let b1 = ((end - 1) / SKIP_BLOCK_SLOTS).min(MAX_BLOCKS - 1);
        for b in b0..=b1 {
            if self.until_ms[b].load(Relaxed) != 0 {
                self.until_ms[b].store(0, Relaxed);
            }
            let cur = self.sub_state[b].load(Relaxed);
            if cur != 0 {
                let clr = u64::from(Self::sub_mask_for_block(b, first, end));
                if clr != 0 && (cur & clr) != 0 {
                    self.sub_state[b].fetch_and(!clr, Relaxed);
                }
            }
        }
    }

    /// Invalidates every block touched by an announced write at `[at, at + count * step)`.
    #[inline]
    pub(super) fn mark_dirty_addr(&self, start: u64, step: u64, at: u64, count: u32) {
        if count == 0 || at < start {
            return;
        }
        let step_nz = step.max(1);
        let delta = at - start;
        let first = if step_nz.is_power_of_two() {
            (delta >> step_nz.trailing_zeros()) as usize
        } else {
            (delta / step_nz) as usize
        };
        let end = first.saturating_add(count as usize);
        self.mark_dirty_indices(first, end);
    }

    /// Returns `true` if every block overlapping `[lo, hi)` is still within its
    /// verified-clean TTL at `now_ms`.
    #[inline]
    pub(super) fn is_range_clean(&self, lo: usize, hi: usize, now_ms: u64) -> bool {
        if lo >= hi || hi > MAX_BLOCKS * SKIP_BLOCK_SLOTS {
            return false;
        }
        let b0 = lo / SKIP_BLOCK_SLOTS;
        let b1 = (hi - 1) / SKIP_BLOCK_SLOTS;
        for b in b0..=b1 {
            if self.until_ms[b].load(Relaxed) <= now_ms {
                return false;
            }
        }
        true
    }

    /// Marks every full aligned block contained in `[lo, hi)` as clean until
    /// `now_ms + CLEAN_TTL_MS` (never storing `0`, which denotes dirty).
    #[inline]
    pub(super) fn mark_sweep_clean(&self, lo: usize, hi: usize, now_ms: u64) {
        if hi.saturating_sub(lo) < SKIP_BLOCK_SLOTS {
            return;
        }
        let first_full = lo.div_ceil(SKIP_BLOCK_SLOTS);
        let end_full = (hi / SKIP_BLOCK_SLOTS).min(MAX_BLOCKS);
        let expiry = now_ms.saturating_add(CLEAN_TTL_MS).max(1);
        for b in first_full..end_full {
            self.until_ms[b].store(expiry, Relaxed);
        }
    }

    /// Fine-grained 64-slot sub-block clean check (`VICTORY_LOWS_V4=1`).
    #[inline]
    pub(super) fn is_range_clean_sub(&self, lo: usize, hi: usize, now_ms: u64) -> bool {
        if lo >= hi || hi > MAX_BLOCKS * SKIP_BLOCK_SLOTS {
            return false;
        }
        let b0 = lo / SKIP_BLOCK_SLOTS;
        let b1 = (hi - 1) / SKIP_BLOCK_SLOTS;
        for b in b0..=b1 {
            let need = u64::from(Self::sub_mask_for_block(b, lo, hi));
            let packed = self.sub_state[b].load(Relaxed);
            let expiry = packed >> 16;
            if expiry <= now_ms || (packed & need) != need {
                return false;
            }
        }
        true
    }

    /// Marks every full aligned 64-slot sub-block contained in `[lo, hi)` as clean
    /// until `now_ms + ttl_ms` using a single CAS loop (`VICTORY_LOWS_V4=1`).
    #[inline]
    pub(super) fn mark_sweep_clean_sub_ttl(
        &self,
        lo: usize,
        hi: usize,
        now_ms: u64,
        ttl_ms: u64,
    ) {
        if hi.saturating_sub(lo) < SUB_BLOCK_SLOTS || lo >= MAX_BLOCKS * SKIP_BLOCK_SLOTS {
            return;
        }
        let hi_clamped = hi.min(MAX_BLOCKS * SKIP_BLOCK_SLOTS);
        let b0 = lo / SKIP_BLOCK_SLOTS;
        let b1 = (hi_clamped - 1) / SKIP_BLOCK_SLOTS;
        let ttl = ttl_ms.max(1);
        let expiry = now_ms.saturating_add(ttl).max(1);
        let half_exp = now_ms.saturating_add(ttl / 2);
        for b in b0..=b1 {
            let base = b * SKIP_BLOCK_SLOTS;
            let blo = lo.max(base) - base;
            let bhi = hi_clamped.min(base + SKIP_BLOCK_SLOTS) - base;
            let s0 = blo.div_ceil(SUB_BLOCK_SLOTS);
            let s1 = bhi / SUB_BLOCK_SLOTS;
            if s0 >= s1 {
                continue;
            }
            let mut add = 0u64;
            for s in s0..s1 {
                add |= 1u64 << s;
            }
            let mut cur = self.sub_state[b].load(Relaxed);
            loop {
                let cur_exp = cur >> 16;
                let cur_mask = cur & 0xFFFF;
                // Reset expired masks; if adding new bits to a >50%-aged block,
                // start a fresh window so new sub-blocks do not inherit a tiny TTL.
                let fresh = cur_exp <= now_ms || ((add & !cur_mask) != 0 && cur_exp < half_exp);
                let next = if fresh {
                    (expiry << 16) | add
                } else {
                    (cur_exp << 16) | cur_mask | add
                };
                match self.sub_state[b].compare_exchange_weak(cur, next, Relaxed, Relaxed) {
                    Ok(_) => break,
                    Err(v) => cur = v,
                }
            }
        }
    }

    /// Marks every full aligned 64-slot sub-block contained in `[lo, hi)` as clean
    /// until `now_ms + CLEAN_TTL_MS` (`VICTORY_LOWS_V4=1`).
    #[inline]
    pub(super) fn mark_sweep_clean_sub(&self, lo: usize, hi: usize, now_ms: u64) {
        self.mark_sweep_clean_sub_ttl(lo, hi, now_ms, CLEAN_TTL_MS);
    }

    /// Trims/splits `[lo, hi)` around clean 64-slot sub-blocks, appending only
    /// non-clean sub-ranges to `out` and returning the exact number of skipped slots.
    pub(super) fn filter_range_sub(
        &self,
        lo: usize,
        hi: usize,
        now_ms: u64,
        out: &mut Vec<(usize, usize)>,
    ) -> u64 {
        if lo >= hi {
            return 0;
        }
        if hi > MAX_BLOCKS * SKIP_BLOCK_SLOTS {
            out.push((lo, hi));
            return 0;
        }
        let mut skipped = 0u64;
        let mut run_start: Option<usize> = None;
        let mut pos = lo;
        while pos < hi {
            let next = ((pos / SUB_BLOCK_SLOTS) + 1)
                .saturating_mul(SUB_BLOCK_SLOTS)
                .min(hi);
            let b = pos / SKIP_BLOCK_SLOTS;
            let bit = 1u64 << ((pos % SKIP_BLOCK_SLOTS) / SUB_BLOCK_SLOTS);
            let packed = self.sub_state[b].load(Relaxed);
            let clean = (packed >> 16) > now_ms && (packed & bit) != 0;
            if clean {
                if let Some(rs) = run_start.take() {
                    out.push((rs, pos));
                }
                skipped = skipped.saturating_add((next - pos) as u64);
            } else if run_start.is_none() {
                run_start = Some(pos);
            }
            pos = next;
        }
        if let Some(rs) = run_start {
            out.push((rs, hi));
        }
        skipped
    }
}

static CLEAN_BLOCKS: CleanBlocks = CleanBlocks::new();

#[inline]
pub(super) fn clear_clean_blocks() {
    CLEAN_BLOCKS.clear();
}

#[inline]
pub(super) fn note_dirty_addr(start: u64, step: u64, at: u64, count: u32) {
    CLEAN_BLOCKS.mark_dirty_addr(start, step, at, count);
}

#[inline]
pub(super) fn note_dirty_indices(first: usize, end: usize) {
    CLEAN_BLOCKS.mark_dirty_indices(first, end);
}

/// Filters out background sweep ranges (or clean 64-slot sub-blocks under
/// `VICTORY_LOWS_V4=1`) still verified clean at `now_ms`, counting skipped slots
/// in `publish_detile_fast.scan_skipped` and `lows_v4.publish_subblock_skips`.
pub(super) fn filter_sweep_ranges(ranges: &mut Vec<(usize, usize)>, now_ms: u64) {
    let sub = lows_v4::enabled();
    let mut skipped = 0u64;
    if sub {
        let mut kept = Vec::with_capacity(ranges.len());
        for &(lo, hi) in ranges.iter() {
            skipped = skipped.saturating_add(CLEAN_BLOCKS.filter_range_sub(lo, hi, now_ms, &mut kept));
        }
        *ranges = kept;
    } else {
        ranges.retain(|&(lo, hi)| {
            if CLEAN_BLOCKS.is_range_clean(lo, hi, now_ms) {
                skipped = skipped.saturating_add((hi - lo) as u64);
                false
            } else {
                true
            }
        });
    }
    if skipped != 0 {
        SCAN_SKIPPED.fetch_add(skipped, Relaxed);
        if sub {
            lows_v4::note_publish_subblock_skip(skipped);
        }
    }
}

/// Marks swept ranges that yielded zero jobs as clean until `now_ms + TTL`.
pub(super) fn mark_sweep_ranges_clean(ranges: &[(usize, usize)], now_ms: u64) {
    let sub = lows_v4::enabled();
    for &(lo, hi) in ranges {
        if sub {
            CLEAN_BLOCKS.mark_sweep_clean_sub_ttl(lo, hi, now_ms, CLEAN_TTL_SUBBLOCK_MS);
        } else {
            CLEAN_BLOCKS.mark_sweep_clean(lo, hi, now_ms);
        }
    }
}

#[cfg(test)]
#[path = "publish_detile_fast_tests.rs"]
mod tests;
