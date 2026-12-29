//! `VICTORY_PROMOTE_V4=1` (default OFF; `1|on|true`, trimmed ASCII case-insensitive, cached `AtomicU8`,
//! runtime only — no shader cache key change): accelerates `vram_shadow` candidate admission and watch
//! capacity while preserving coherency, UMA/Steam Deck opt-out, and strict shadow-only VRAM caps.
//!
//! Safety: disabled on UMA / Steam Deck (`devmem::unified_memory()`); `shadow_cap_bytes()` enforces
//! `budget::budget().min(1 GiB)` on **live** `REG.bytes` (never `vram_ledger_total` or retiring orphans
//! from aborted batches, which caused `r200-w9-clean-19`'s `3.56 GiB` peak and `paced_ledger_refused=1033`).
//! Counters: `promote_v4.*`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// Lowered pre-watch admission delay (legacy `knobs::delay_ms()` = 1500 ms).
/// The full `counters::LOOK_MS` (1000 ms) + seal coherency window still runs afterwards.
pub(in crate::phys::vram_shadow) const DELAY_MS: u64 = 250;
/// Faster expiry of unripe 1-frame transient ranges (legacy `verdict::unripe_after()` = 8 s).
pub(in crate::phys::vram_shadow) const UNRIPE_IDLE: Duration = Duration::from_secs(3);
/// Candidate table capacity under V4 (legacy `cands::MAX` = 4096).
pub(in crate::phys::vram_shadow) const MAX_CANDS: usize = 8192;
/// Large candidate capacity under V4 (legacy `cands_large::MAX_LARGE` = 1024).
pub(in crate::phys::vram_shadow) const MAX_LARGE: usize = 2048;
/// Distinct frames required for a late-arriving watched+sealed large range (legacy `LATE_HITS` = 8).
pub(in crate::phys::vram_shadow) const LATE_HITS_WATCHED: u32 = 3;
/// Small/medium watch table capacity under V4 (legacy `counters::WATCH_MOST` = 512).
pub(in crate::phys::vram_shadow) const WATCH_MOST: usize = 1024;
/// Large watch table capacity under V4 (legacy `counters::LARGE_MOST` = 128).
pub(in crate::phys::vram_shadow) const LARGE_MOST: usize = 256;
/// Refused large-range backoff history cap under V4 (legacy `large_move::TRIES_MOST` = 256).
pub(in crate::phys::vram_shadow) const LARGE_TRIES_MOST: usize = 512;
/// Small shadow cap under V4 (matches `steady::SMALL_CAP`; legacy = 192 with counters / 64 bare).
pub(in crate::phys::vram_shadow) const SMALL_CAP: usize = 384;
/// Frames a range must be written before `steady.rs` promotes it under V4 (legacy `WINDOW` = 90).
/// Hardened to 60 (from 30) so high-FPS bursts do not admit short-lived streaming ranges.
pub(in crate::phys::vram_shadow) const STEADY_WINDOW: u64 = 60;
/// Steady tracking book capacity under V4 (legacy `steady::BOOK_MOST` = 8192).
pub(in crate::phys::vram_shadow) const STEADY_BOOK_MOST: usize = 16384;
/// Minimum shadows required to flush a batch immediately unless `total_bytes >= MIN_BATCH_BYTES`
/// or `MAX_COALESCE_WAIT_FRAMES` has elapsed since the first tiny batch was held back.
pub(in crate::phys::vram_shadow) const MIN_BATCH_SHADOWS: usize = 8;
/// Minimum total bytes required to flush a batch with fewer than `MIN_BATCH_SHADOWS` shadows (16 MiB).
pub(in crate::phys::vram_shadow) const MIN_BATCH_BYTES: u64 = 16 << 20;
/// Maximum shadows admitted into one coalesced `wait_idle()` batch.
/// Replaces the W8 trickle-of-2 cap (`MAX_CREATIONS_PER_FRAME = 2`) that exploded `gpu_wait.create.calls`
/// from 42 -> 129 (2.95 s -> 8.95 s) in `r200-w8-rt-warm`.
pub(in crate::phys::vram_shadow) const MAX_BATCH_SHADOWS: usize = 32;
/// Maximum bytes uploaded across one coalesced `wait_idle()` batch (64 MiB).
/// A single range larger than this may still proceed alone on an empty batch so it never starves.
pub(in crate::phys::vram_shadow) const MAX_BATCH_BYTES: u64 = 64 << 20;
/// Hard ceiling on shadow-only VRAM usage on discrete GPUs (1.0 GiB; scaled lower by `budget::budget()`).
pub(in crate::phys::vram_shadow) const MAX_SHADOW_CAP_BYTES: u64 = 1024 << 20;
/// Priority tiers for batch admission: `>= 1 MiB` first, `>= 64 KiB` second, tiny `< 64 KiB` last.
pub(in crate::phys::vram_shadow) const PRIO_LARGE_BYTES: u64 = 1 << 20;
pub(in crate::phys::vram_shadow) const PRIO_MEDIUM_BYTES: u64 = 64 << 10;
/// Maximum frames a tiny batch (`< MIN_BATCH_SHADOWS && < MIN_BATCH_BYTES`) waits to coalesce before flushing.
pub(in crate::phys::vram_shadow) const MAX_COALESCE_WAIT_FRAMES: u64 = 20;
/// Wall-clock ceiling for tiny batch coalescing so low boot FPS never spins preparing-then-aborting buffers.
pub(in crate::phys::vram_shadow) const MAX_COALESCE_WALL: Duration = Duration::from_millis(500);
/// Minimum frames between committed `wait_idle()` shadow-creation batches.
pub(in crate::phys::vram_shadow) const INTER_BATCH_COOLOFF_FRAMES: u64 = 24;
/// Wall-clock ceiling for inter-batch cooloff (24 frames is ~7.7 s at 3 fps boot, which caused orphan churn).
pub(in crate::phys::vram_shadow) const MAX_COOLOFF_WALL: Duration = Duration::from_millis(500);

static C_UMA_GATED: AtomicU64 = AtomicU64::new(0);
static C_CANDS_FAST_EXPIRED: AtomicU64 = AtomicU64::new(0);
static C_CANDS_HEADROOM_TAKEN: AtomicU64 = AtomicU64::new(0);
static C_LARGE_LATE_FAST_HITS: AtomicU64 = AtomicU64::new(0);
static C_LARGE_HEADROOM_TAKEN: AtomicU64 = AtomicU64::new(0);
static C_WATCH_HEADROOM_USED: AtomicU64 = AtomicU64::new(0);
static C_LARGE_WATCH_HEADROOM_USED: AtomicU64 = AtomicU64::new(0);
static C_STEADY_TRAPPED_ADMITTED: AtomicU64 = AtomicU64::new(0);
static C_STEADY_SMALL_SKIPPED: AtomicU64 = AtomicU64::new(0);
static C_STEADY_FAST_WINDOW: AtomicU64 = AtomicU64::new(0);
static C_BUDGET_REFUSED: AtomicU64 = AtomicU64::new(0);
static C_PACED_DEFERRED: AtomicU64 = AtomicU64::new(0);
static C_PACED_LARGE_COOLOFF: AtomicU64 = AtomicU64::new(0);
static C_PACED_BATCHES_SKIPPED: AtomicU64 = AtomicU64::new(0);
static C_PACED_BATCHES_ADMITTED: AtomicU64 = AtomicU64::new(0);
static C_PACED_TINY_DEFERRED: AtomicU64 = AtomicU64::new(0);
static C_PACED_TINY_FLUSHED: AtomicU64 = AtomicU64::new(0);
static C_PACED_COOLOFF_SKIPPED: AtomicU64 = AtomicU64::new(0);
static C_PACED_LEDGER_REFUSED: AtomicU64 = AtomicU64::new(0);
static C_PACED_WALL_FLUSHED: AtomicU64 = AtomicU64::new(0);
static C_PACED_TINY_SKIPPED: AtomicU64 = AtomicU64::new(0);
static C_PACED_PRIO_ADMITTED: AtomicU64 = AtomicU64::new(0);
static C_PACED_RETIRE_BACKLOG_BYTES: AtomicU64 = AtomicU64::new(0);
static C_PACED_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static C_PUBLISH_SKIPPED_DEAD: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_STEADY_SMALL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_STEADY_TRAPPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(in crate::phys::vram_shadow) fn set_test_override(val: Option<bool>) {
    TEST_OVERRIDE.with(|c| c.set(val));
}

#[cfg(test)]
pub(in crate::phys::vram_shadow) fn set_test_steady_small(val: Option<bool>) {
    TEST_STEADY_SMALL.with(|c| c.set(val));
}

#[cfg(test)]
pub(in crate::phys::vram_shadow) fn set_test_steady_trapped(val: Option<bool>) {
    TEST_STEADY_TRAPPED.with(|c| c.set(val));
}

/// Parses `1|on|true` (trimmed, ASCII case-insensitive). Everything else is off.
pub(in crate::phys::vram_shadow) fn parse_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

#[cold]
fn init_flag(cell: &AtomicU8, name: &str) -> bool {
    let on = parse_enabled(std::env::var(name).ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Raw env switch (or test override), cached in an `AtomicU8`.
#[inline]
pub(in crate::phys::vram_shadow) fn raw_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_PROMOTE_V4"),
    }
}

/// Whether V4 is allowed on this device: `false` on UMA / Steam Deck once a device exists.
#[inline]
pub(in crate::phys::vram_shadow) fn enabled() -> bool {
    if !raw_enabled() {
        return false;
    }
    if crate::record::shared().is_some() && crate::devmem::unified_memory() {
        C_UMA_GATED.fetch_add(1, Relaxed);
        return false;
    }
    true
}

/// Opt-in companion switch for untrapped small steady shadows (`VICTORY_PROMOTE_V4_STEADY_SMALL=1`).
/// Off by default so `VICTORY_PROMOTE_V4=1` never promotes untrapped steady ranges.
#[inline]
pub(in crate::phys::vram_shadow) fn steady_small_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_STEADY_SMALL.with(std::cell::Cell::get) {
        return v;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_PROMOTE_V4_STEADY_SMALL"),
    }
}

/// Opt-in companion switch for page-trapped steady shadows (`VICTORY_PROMOTE_V4_STEADY_TRAPPED=1`).
/// Off by default after `r200-w7-rt-all` showed 69 steady-trapped admissions drove 65 unbatched
/// synchronous GPU-idle drains and spiked `faults_by_title` 2->13 / `demoted.cpu_write` 1->3.
#[inline]
pub(in crate::phys::vram_shadow) fn steady_trapped_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_STEADY_TRAPPED.with(std::cell::Cell::get) {
        return v;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_PROMOTE_V4_STEADY_TRAPPED"),
    }
}

/// Whether either V4 steady sub-switch is enabled while V4 itself is active.
#[inline]
pub(in crate::phys::vram_shadow) fn steady_any_enabled() -> bool {
    enabled() && (steady_trapped_enabled() || steady_small_enabled())
}

/// Coalesced batch pacing state (`parking_lot::Mutex` protected).
#[derive(Default)]
struct PacerState {
    frame: u64,
    last_batch_frame: Option<u64>,
    last_batch_at: Option<std::time::Instant>,
    last_batch_count: usize,
    last_batch_bytes: u64,
    tiny_wait_since: Option<u64>,
    tiny_wait_since_at: Option<std::time::Instant>,
}

/// Priority tier for shadow admission: large `>= 1 MiB` (0), medium `>= 64 KiB` (1), tiny `< 64 KiB` (2).
#[inline]
pub(in crate::phys::vram_shadow) fn priority_tier(len: u64) -> u8 {
    if len >= PRIO_LARGE_BYTES {
        0
    } else if len >= PRIO_MEDIUM_BYTES {
        1
    } else {
        2
    }
}

/// Coalesces shadow creations into large batches (up to `MAX_BATCH_SHADOWS` / `MAX_BATCH_BYTES`)
/// under a single `wait_idle()`, enforces `INTER_BATCH_COOLOFF_FRAMES` (capped by `MAX_COOLOFF_WALL`),
/// prioritizes `>= 64 KiB` / `>= 1 MiB` ranges over tiny junk, and enforces the strict shadow-only
/// cap (`budget::budget().min(MAX_SHADOW_CAP_BYTES)`).
#[derive(Default)]
pub(in crate::phys::vram_shadow) struct Pacer(parking_lot::Mutex<PacerState>);

impl Pacer {
    pub(in crate::phys::vram_shadow) const fn new() -> Self {
        Self(parking_lot::Mutex::new(PacerState {
            frame: 0,
            last_batch_frame: None,
            last_batch_at: None,
            last_batch_count: 0,
            last_batch_bytes: 0,
            tiny_wait_since: None,
            tiny_wait_since_at: None,
        }))
    }

    #[cfg(test)]
    pub(in crate::phys::vram_shadow) fn reset(&self) {
        *self.0.lock() = PacerState::default();
    }

    /// Frame-deterministic wrapper over [`Self::admit_batch_at`] for unit tests.
    #[cfg(test)]
    pub(in crate::phys::vram_shadow) fn admit_batch_with_ledger(
        &self,
        frame: u64,
        ranges: &[(u64, u64)],
        existing_live_bytes: u64,
        budget_cap: u64,
    ) -> Vec<bool> {
        self.admit_batch_at(frame, ranges, existing_live_bytes, budget_cap, None)
    }

    /// Evaluates a batch of `(start, end)` ranges against coalesced batch policy, priority ordering,
    /// and the strict shadow-only VRAM cap (`existing_live_bytes`, NEVER total VRAM or retiring orphans).
    pub(in crate::phys::vram_shadow) fn admit_batch_at(
        &self,
        frame: u64,
        ranges: &[(u64, u64)],
        existing_live_bytes: u64,
        budget_cap: u64,
        now: Option<std::time::Instant>,
    ) -> Vec<bool> {
        if ranges.is_empty() {
            return Vec::new();
        }
        let mut state = self.0.lock();
        if frame < state.frame {
            state.last_batch_frame = None;
            state.last_batch_at = None;
            state.tiny_wait_since = None;
            state.tiny_wait_since_at = None;
            state.last_batch_count = 0;
            state.last_batch_bytes = 0;
        }
        state.frame = frame;

        if let Some(last) = state.last_batch_frame
            && frame.saturating_sub(last) < INTER_BATCH_COOLOFF_FRAMES
        {
            let wall_expired = matches!((now, state.last_batch_at), (Some(n), Some(prev)) if n.saturating_duration_since(prev) >= MAX_COOLOFF_WALL);
            if !wall_expired {
                C_PACED_COOLOFF_SKIPPED.fetch_add(1, Relaxed);
                C_PACED_LARGE_COOLOFF.fetch_add(1, Relaxed);
                C_PACED_DEFERRED.fetch_add(ranges.len() as u64, Relaxed);
                return vec![false; ranges.len()];
            }
            C_PACED_WALL_FLUSHED.fetch_add(1, Relaxed);
        }

        let total_bytes: u64 = ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
        let is_tiny = ranges.len() < MIN_BATCH_SHADOWS && total_bytes < MIN_BATCH_BYTES;
        if is_tiny {
            let since = *state.tiny_wait_since.get_or_insert(frame);
            let since_at = now.map(|n| *state.tiny_wait_since_at.get_or_insert(n));
            let wall_expired = matches!((now, since_at), (Some(n), Some(prev)) if n.saturating_duration_since(prev) >= MAX_COALESCE_WALL);
            if frame.saturating_sub(since) < MAX_COALESCE_WAIT_FRAMES && !wall_expired {
                C_PACED_TINY_DEFERRED.fetch_add(1, Relaxed);
                C_PACED_DEFERRED.fetch_add(ranges.len() as u64, Relaxed);
                return vec![false; ranges.len()];
            }
            if wall_expired {
                C_PACED_WALL_FLUSHED.fetch_add(1, Relaxed);
            }
            C_PACED_TINY_FLUSHED.fetch_add(1, Relaxed);
        }

        // Prioritize large (`>= 1 MiB`) then medium (`>= 64 KiB`) ranges ahead of tiny `< 64 KiB` junk.
        let mut order: Vec<usize> = (0..ranges.len()).collect();
        order.sort_by_key(|&i| {
            let len = ranges[i].1.saturating_sub(ranges[i].0);
            (priority_tier(len), std::cmp::Reverse(len), i)
        });

        let mut admitted_count = 0usize;
        let mut admitted_bytes = 0u64;
        let mut prio_admitted = 0u64;
        let mut deferred = 0u64;
        let mut tiny_skipped = 0u64;
        let mut ledger_refused = 0u64;
        let mut out = vec![false; ranges.len()];
        for i in order {
            let (start, end) = ranges[i];
            let len = end.saturating_sub(start);
            let tier = priority_tier(len);
            if admitted_count >= MAX_BATCH_SHADOWS {
                deferred += 1;
                tiny_skipped += u64::from(tier == 2);
                continue;
            }
            let fits_bytes = admitted_bytes.saturating_add(len) <= MAX_BATCH_BYTES;
            let lone_oversized = len > MAX_BATCH_BYTES && admitted_count == 0 && admitted_bytes == 0;
            if !fits_bytes && !lone_oversized {
                deferred += 1;
                tiny_skipped += u64::from(tier == 2);
                continue;
            }
            if existing_live_bytes.saturating_add(admitted_bytes).saturating_add(len) > budget_cap {
                deferred += 1;
                ledger_refused += 1;
                continue;
            }
            admitted_count += 1;
            admitted_bytes = admitted_bytes.saturating_add(len);
            prio_admitted += u64::from(tier < 2);
            out[i] = true;
        }
        if deferred != 0 {
            C_PACED_DEFERRED.fetch_add(deferred, Relaxed);
        }
        if tiny_skipped != 0 {
            C_PACED_TINY_SKIPPED.fetch_add(tiny_skipped, Relaxed);
        }
        if prio_admitted != 0 {
            C_PACED_PRIO_ADMITTED.fetch_add(prio_admitted, Relaxed);
        }
        if ledger_refused != 0 {
            C_PACED_LEDGER_REFUSED.fetch_add(ledger_refused, Relaxed);
            C_BUDGET_REFUSED.fetch_add(ledger_refused, Relaxed);
        }
        if admitted_count > 0 {
            state.last_batch_frame = Some(frame);
            state.last_batch_at = now;
            state.last_batch_count = admitted_count;
            state.last_batch_bytes = admitted_bytes;
            state.tiny_wait_since = None;
            state.tiny_wait_since_at = None;
            C_PACED_BATCHES_ADMITTED.fetch_add(1, Relaxed);
        }
        out
    }

    #[cfg(test)]
    pub(in crate::phys::vram_shadow) fn snapshot(&self) -> (u64, Option<u64>, usize, u64, Option<u64>) {
        let s = self.0.lock();
        (s.frame, s.last_batch_frame, s.last_batch_count, s.last_batch_bytes, s.tiny_wait_since)
    }
}

static PACER: Pacer = Pacer::new();

/// Strict shadow-only VRAM cap: `budget::budget()` clamped to `<= MAX_SHADOW_CAP_BYTES` (1.0 GiB).
/// Never checks `vram_ledger_total > 13.5 GiB` so shadows cannot starve or be starved by other pools.
#[inline]
pub(in crate::phys::vram_shadow) fn shadow_cap_bytes() -> u64 {
    super::super::budget::budget().min(MAX_SHADOW_CAP_BYTES)
}

fn live_shadow_bytes() -> u64 {
    super::super::REG.lock().bytes
}

fn shadow_ledger_bytes() -> u64 {
    for (name, val) in victory_vulkan::vram_ledger::fields() {
        if name == "vram_alloc.phys_vram_shadow_device.bytes" {
            return val;
        }
    }
    0
}

/// Applies V4 coalesced batch pacing, priority ordering, and the strict shadow-only VRAM cap.
/// Uses **live** `REG.bytes` (not retiring orphan allocations in `phys_vram_shadow_device`) so a
/// transient retire backlog can never trip `paced_ledger_refused` and starve all future promotions.
/// Returns `None` when V4 is disabled so legacy behavior is untouched.
pub(in crate::phys::vram_shadow) fn pace_batch(frame: u64, ranges: &[(u64, u64)]) -> Option<Vec<bool>> {
    if !enabled() {
        return None;
    }
    let batch_total: u64 = ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
    let live_total = live_shadow_bytes();
    let ledger_total = shadow_ledger_bytes();
    C_PACED_LIVE_BYTES.store(live_total, Relaxed);
    C_PACED_RETIRE_BACKLOG_BYTES.store(ledger_total.saturating_sub(live_total), Relaxed);
    // `making::settle` runs after `life::prepare` already added this batch's ranges to `REG.bytes`.
    let existing_live = live_total.saturating_sub(batch_total);
    let cap = shadow_cap_bytes();
    Some(PACER.admit_batch_at(frame, ranges, existing_live, cap, Some(std::time::Instant::now())))
}

#[cfg(test)]
pub(in crate::phys::vram_shadow) fn reset_global_pacer() {
    PACER.reset();
}

/// Pure policy helper: whether a promotion of `len` bytes fits within `budget` (from `budget.rs`).
#[inline]
#[allow(dead_code)] // exercised by tests and policy checks
pub(in crate::phys::vram_shadow) fn fits_budget(live_bytes: u64, len: u64, budget: u64) -> bool {
    let ok = live_bytes.saturating_add(len) <= budget;
    if !ok {
        C_BUDGET_REFUSED.fetch_add(1, Relaxed);
    }
    ok
}

/// Pure policy helper: whether `[start, start + len)` has enough whole 4 KiB pages for a
/// fault-coherent trapped shadow (`PROT_NONE`).
#[inline]
#[allow(dead_code)] // exercised by tests and policy checks
pub(in crate::phys::vram_shadow) fn is_trapped_eligible(start: u64, len: u64) -> bool {
    super::super::plan::whole_pages(start, len) >= super::super::MIN_PAGES
}

#[inline]
pub(in crate::phys::vram_shadow) fn max_cands(legacy: usize) -> usize {
    if enabled() { MAX_CANDS } else { legacy }
}

#[inline]
pub(in crate::phys::vram_shadow) fn max_large(legacy: usize) -> usize {
    if enabled() { MAX_LARGE } else { legacy }
}

#[inline]
pub(in crate::phys::vram_shadow) fn late_hits(legacy: u32, watched: bool) -> u32 {
    if enabled() && watched {
        C_LARGE_LATE_FAST_HITS.fetch_add(1, Relaxed);
        LATE_HITS_WATCHED
    } else {
        legacy
    }
}

#[inline]
pub(in crate::phys::vram_shadow) fn watch_most(legacy: usize) -> usize {
    if enabled() { WATCH_MOST } else { legacy }
}

#[inline]
pub(in crate::phys::vram_shadow) fn large_most(legacy: usize) -> usize {
    if enabled() { LARGE_MOST } else { legacy }
}

#[inline]
pub(in crate::phys::vram_shadow) fn large_tries_most(legacy: usize) -> usize {
    if enabled() { LARGE_TRIES_MOST } else { legacy }
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_cands_fast_expired(n: u64) {
    if n != 0 {
        C_CANDS_FAST_EXPIRED.fetch_add(n, Relaxed);
    }
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_cands_headroom_taken() {
    C_CANDS_HEADROOM_TAKEN.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_large_headroom_taken() {
    C_LARGE_HEADROOM_TAKEN.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_watch_headroom_used(len: usize, legacy: usize) {
    if len > legacy {
        C_WATCH_HEADROOM_USED.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_large_watch_headroom_used(len: usize, legacy: usize) {
    if len > legacy {
        C_LARGE_WATCH_HEADROOM_USED.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_steady_trapped_admitted() {
    C_STEADY_TRAPPED_ADMITTED.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_steady_small_skipped() {
    C_STEADY_SMALL_SKIPPED.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_steady_fast_window() {
    C_STEADY_FAST_WINDOW.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_paced_batch_skipped() {
    C_PACED_BATCHES_SKIPPED.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::phys::vram_shadow) fn note_publish_skipped_dead() {
    C_PUBLISH_SKIPPED_DEAD.fetch_add(1, Relaxed);
}

pub(in crate::phys::vram_shadow) fn counts(out: &mut Vec<(String, u64)>) {
    let on = enabled();
    for (name, v) in [
        ("on", u64::from(on)),
        ("uma_gated", C_UMA_GATED.load(Relaxed)),
        ("cands_expire_enabled", u64::from(super::super::cands::on())),
        ("cands_fast_expired", C_CANDS_FAST_EXPIRED.load(Relaxed)),
        ("cands_headroom_taken", C_CANDS_HEADROOM_TAKEN.load(Relaxed)),
        ("large_late_fast_hits", C_LARGE_LATE_FAST_HITS.load(Relaxed)),
        ("large_headroom_taken", C_LARGE_HEADROOM_TAKEN.load(Relaxed)),
        ("watch_headroom_used", C_WATCH_HEADROOM_USED.load(Relaxed)),
        ("large_watch_headroom_used", C_LARGE_WATCH_HEADROOM_USED.load(Relaxed)),
        ("steady_trapped_on", u64::from(steady_trapped_enabled())),
        ("steady_trapped_admitted", C_STEADY_TRAPPED_ADMITTED.load(Relaxed)),
        ("steady_small_skipped", C_STEADY_SMALL_SKIPPED.load(Relaxed)),
        ("steady_fast_window", C_STEADY_FAST_WINDOW.load(Relaxed)),
        ("budget_refused", C_BUDGET_REFUSED.load(Relaxed)),
        ("paced_deferred", C_PACED_DEFERRED.load(Relaxed)),
        ("paced_large_cooloff", C_PACED_LARGE_COOLOFF.load(Relaxed)),
        ("paced_batches_skipped", C_PACED_BATCHES_SKIPPED.load(Relaxed)),
        ("paced_batches_admitted", C_PACED_BATCHES_ADMITTED.load(Relaxed)),
        ("paced_tiny_deferred", C_PACED_TINY_DEFERRED.load(Relaxed)),
        ("paced_tiny_flushed", C_PACED_TINY_FLUSHED.load(Relaxed)),
        ("paced_cooloff_skipped", C_PACED_COOLOFF_SKIPPED.load(Relaxed)),
        ("paced_ledger_refused", C_PACED_LEDGER_REFUSED.load(Relaxed)),
        ("paced_wall_flushed", C_PACED_WALL_FLUSHED.load(Relaxed)),
        ("paced_tiny_skipped", C_PACED_TINY_SKIPPED.load(Relaxed)),
        ("paced_prio_admitted", C_PACED_PRIO_ADMITTED.load(Relaxed)),
        ("paced_cap_bytes", shadow_cap_bytes()),
        ("paced_live_bytes", C_PACED_LIVE_BYTES.load(Relaxed)),
        ("paced_retire_backlog_bytes", C_PACED_RETIRE_BACKLOG_BYTES.load(Relaxed)),
        ("publish_skipped_dead", C_PUBLISH_SKIPPED_DEAD.load(Relaxed)),
        ("delay_ms", super::delay_ms()),
        ("small_cap", super::small_cap() as u64),
    ] {
        out.push((format!("promote_v4.{name}"), v));
    }
}

#[cfg(test)]
#[path = "tests_promote_v4.rs"]
mod tests;
