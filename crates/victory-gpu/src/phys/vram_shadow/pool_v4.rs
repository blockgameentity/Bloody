//! `VICTORY_PCIE_POOL_V4=1` (default OFF; `1|on|true`, trimmed ASCII case-insensitive, cached
//! `AtomicU8`, runtime only — no shader cache key change) and `batch.rs` pre-gating (`PreGate`).
//!
//! ## Evidence (`r200-w10-vis-fixed`)
//! 1. **`host.pool` writes jumped to `209.2 MB/f` (`156.87 GB` over 750 census frames):**
//!    - `0x7073840000+25165824` (24 MiB): `145.89 GB` (`93.0%` of ALL `host.pool` writes).
//!    - `0x7071340000+37748736` (36 MiB): `6.72 GB` (`4.3%`).
//!    - Both were page-aligned pool buffers promoted late (`03:26:04..03:26:05`, 8–9 s after
//!      `03:25:56` boot) because `batch::in_turn()` sorted ascending when `pcie_slim_v3` was off,
//!      and strict prefix packing split `48 MiB`, `36 MiB`, `25 MiB`, `24 MiB` across separate
//!      batches separated by `500 ms` cooloff windows.
//! 2. **`batch.rs` transient VRAM peak (`2.67 GiB` = `2,864 MiB` vs `717 MiB` live) and epoch storm:**
//!    - `promote_v4.paced_batches_admitted = 32` vs **`paced_batches_skipped = 89`**,
//!      `vram_shadow.batch.later = 832` (`paced_cooloff_skipped = 60`, `paced_tiny_deferred = 29`).
//!    - `batch::together()` called `life::prepare()` (allocating VRAM buffers, trapping pages,
//!      demoting tiles, inserting into `REG`, and bumping `PUB_SEQ` twice per member) BEFORE
//!      `making::settle()` ran `promote_v4::pace_batch()`.
//!    - [`PreGate`] mirrors `promote_v4`'s cooloff, tiny-batch coalesce, batch count/byte caps,
//!      and shadow-only budget BEFORE `go()` / `life::prepare()` so skipped batches allocate
//!      **0 bytes** and bump **0 epochs**.
//!
//! Safety: `VICTORY_PCIE_POOL_V4` is disabled on UMA / Steam Deck (`devmem::unified_memory()`).
//! Counters: `vram_shadow.pool_v4.*`, `vram_shadow.batch.pregate.*`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_devmem::GRANULE;

use crate::phys::vram_shadow::knobs::promote_v4;

/// Minimum byte length for `VICTORY_PCIE_POOL_V4` hot pool prioritization (64 KiB).
pub(super) const HOT_POOL_MIN_BYTES: u64 = 64 << 10;
/// Threshold for counting a giant pool admission (`>= 12 MiB`).
pub(super) const GIANT_POOL_BYTES: u64 = 12 << 20;

static C_REORDERED: AtomicU64 = AtomicU64::new(0);
static C_PACKED_BATCHES: AtomicU64 = AtomicU64::new(0);
static C_GIANT_ADMITTED: AtomicU64 = AtomicU64::new(0);
static C_MEDIUM_ADMITTED: AtomicU64 = AtomicU64::new(0);
static C_SKIPPED_SMALL_FOR_POOL: AtomicU64 = AtomicU64::new(0);
static C_POOL_BYTES_SELECTED: AtomicU64 = AtomicU64::new(0);

static C_PREGATE_COOLOFF: AtomicU64 = AtomicU64::new(0);
static C_PREGATE_TINY: AtomicU64 = AtomicU64::new(0);
static C_PREGATE_BUDGET: AtomicU64 = AtomicU64::new(0);
static C_PREGATE_CAP_DEFERRED: AtomicU64 = AtomicU64::new(0);
static C_PREGATE_MEMBERS_SAVED: AtomicU64 = AtomicU64::new(0);
static C_PREGATE_BYTES_SAVED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_override(val: Option<bool>) {
    TEST_OVERRIDE.with(|c| c.set(val));
}

/// Parses `1|on|true` (trimmed, ASCII case-insensitive). Everything else is off.
pub(super) fn parse_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = parse_enabled(std::env::var("VICTORY_PCIE_POOL_V4").ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Raw switch state (cached `AtomicU8`), before UMA gating.
#[inline]
pub(super) fn raw_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// Whether `VICTORY_PCIE_POOL_V4` is active on this device (always `false` on UMA / Steam Deck).
#[inline]
pub(super) fn enabled() -> bool {
    if !raw_enabled() {
        return false;
    }
    if crate::record::shared().is_some() && crate::devmem::unified_memory() {
        return false;
    }
    true
}

/// Pure eligibility predicate for page-aligned hot pool buffers (`>= 64 KiB`).
#[inline]
pub(super) fn qualifies_hot_pool(start: u64, len: u64, max_bytes: u64, in_pool: bool) -> bool {
    in_pool && start >= 0x10000 && start % GRANULE == 0 && len >= HOT_POOL_MIN_BYTES && len <= max_bytes
}

/// Live check for whether `(start, len)` is a hot page-aligned pool buffer under `VICTORY_PCIE_POOL_V4=1`.
#[inline]
pub(super) fn is_hot_pool(start: u64, len: u64) -> bool {
    enabled() && qualifies_hot_pool(start, len, crate::phys::vram_shadow::max_bytes(), crate::devmem::pool::contains_range(start, len))
}

/// Sort key for `batch::in_turn()` when `VICTORY_PCIE_POOL_V4=1` is active:
/// hot pool buffers sort first, largest-first (`48 -> 36 -> 25 -> 24 -> 16 MiB`), so giant
/// GPU writers move in Batch #1/#2 instead of behind small boot ranges.
#[inline]
pub(super) fn sort_key(pool_v4_on: bool, v3_on: bool, prio: bool, hot_pool: bool, len: u64, start: u64) -> (bool, u64, u64) {
    if pool_v4_on {
        let boosted = prio || hot_pool;
        let order_len = if boosted { u64::MAX - len } else { len };
        return (!boosted, order_len, start);
    }
    crate::phys::pcie_slim_v3::pool_batch_sort_key(v3_on, prio, len, start)
}

#[inline]
pub(super) fn note_reordered(n: u64) {
    if n != 0 {
        C_REORDERED.fetch_add(n, Relaxed);
    }
}

/// Greedy best-fit packing of ranges into a single batch respecting `(max_shadows, max_bytes, room_bytes)`.
///
/// With `best_fit == true` (`VICTORY_PCIE_POOL_V4=1`), a candidate that would overflow `max_bytes`
/// is skipped so smaller hot pool buffers behind it still pack into the current batch
/// (e.g. `48 MiB + 16 MiB = 64 MiB`, `36 MiB + 24 MiB = 60 MiB`) instead of wasting a cooloff cycle.
/// With `best_fit == false`, strict prefix stopping is preserved.
///
/// Returns `(selected_indices, deferred_count, deferred_bytes)`.
pub(super) fn select_indices(
    lens: &[u64],
    best_fit: bool,
    max_shadows: usize,
    max_bytes: u64,
    room_bytes: u64,
) -> (Vec<usize>, usize, u64) {
    let mut picked = Vec::with_capacity(lens.len().min(max_shadows));
    let mut bytes = 0u64;
    let mut deferred = 0usize;
    let mut deferred_bytes = 0u64;

    for (i, &len) in lens.iter().enumerate() {
        if picked.len() >= max_shadows {
            deferred += lens.len() - i;
            deferred_bytes = deferred_bytes.saturating_add(lens[i..].iter().copied().sum());
            break;
        }
        let fits_batch = bytes.saturating_add(len) <= max_bytes;
        let lone_oversized = len > max_bytes && picked.is_empty() && bytes == 0;
        let fits_budget = bytes.saturating_add(len) <= room_bytes;
        if (fits_batch || lone_oversized) && fits_budget {
            picked.push(i);
            bytes = bytes.saturating_add(len);
        } else if best_fit {
            deferred += 1;
            deferred_bytes = deferred_bytes.saturating_add(len);
        } else {
            deferred += lens.len() - i;
            deferred_bytes = deferred_bytes.saturating_add(lens[i..].iter().copied().sum());
            break;
        }
    }
    (picked, deferred, deferred_bytes)
}

/// Pops selected ranges from `rest` into `Vec<(u64, u64, bool)>`, leaving unselected items in order.
/// Records `pool_v4` telemetry when packing hot pool ranges.
pub(super) fn pop_selected(
    rest: &mut VecDeque<(u64, u64, bool)>,
    best_fit: bool,
    max_shadows: usize,
    max_bytes: u64,
    room_bytes: u64,
) -> Vec<(u64, u64, bool)> {
    let lens: Vec<u64> = rest.iter().map(|r| r.1).collect();
    let (picked, deferred, deferred_bytes) = select_indices(&lens, best_fit, max_shadows, max_bytes, room_bytes);
    if deferred != 0 {
        C_PREGATE_CAP_DEFERRED.fetch_add(deferred as u64, Relaxed);
        C_PREGATE_MEMBERS_SAVED.fetch_add(deferred as u64, Relaxed);
        C_PREGATE_BYTES_SAVED.fetch_add(deferred_bytes, Relaxed);
    }
    if picked.is_empty() {
        return Vec::new();
    }
    let mut keep_flags = vec![false; rest.len()];
    for &i in &picked {
        keep_flags[i] = true;
    }
    let mut out = Vec::with_capacity(picked.len());
    let mut remaining = VecDeque::with_capacity(rest.len() - picked.len());
    let mut skipped_small = 0u64;
    let mut giant = 0u64;
    let mut medium = 0u64;
    let mut pool_bytes = 0u64;
    for (r, take) in rest.drain(..).zip(keep_flags) {
        if take {
            if best_fit && r.1 >= GIANT_POOL_BYTES {
                giant += 1;
                pool_bytes = pool_bytes.saturating_add(r.1);
            } else if best_fit && r.1 >= HOT_POOL_MIN_BYTES {
                medium += 1;
                pool_bytes = pool_bytes.saturating_add(r.1);
            }
            out.push(r);
        } else {
            if best_fit && r.1 < HOT_POOL_MIN_BYTES && (giant > 0 || medium > 0) {
                skipped_small += 1;
            }
            remaining.push_back(r);
        }
    }
    *rest = remaining;
    if best_fit && (giant > 0 || medium > 0) {
        C_PACKED_BATCHES.fetch_add(1, Relaxed);
        C_GIANT_ADMITTED.fetch_add(giant, Relaxed);
        C_MEDIUM_ADMITTED.fetch_add(medium, Relaxed);
        C_SKIPPED_SMALL_FOR_POOL.fetch_add(skipped_small, Relaxed);
        C_POOL_BYTES_SELECTED.fetch_add(pool_bytes, Relaxed);
    }
    out
}

/// Pre-gate decision made BEFORE calling `go()` or `life::prepare()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreDecision {
    Proceed,
    Cooloff,
    TinyWait,
    BudgetFull,
}

/// Mirror parameters matching `promote_v4::Pacer`.
#[derive(Clone, Copy, Debug)]
pub(super) struct PreGateConfig {
    pub(super) min_shadows: usize,
    pub(super) min_bytes: u64,
    pub(super) cooloff_frames: u64,
    pub(super) cooloff_wall: Duration,
    pub(super) coalesce_frames: u64,
    pub(super) coalesce_wall: Duration,
}

impl PreGateConfig {
    pub(super) fn from_promote_v4() -> Self {
        Self {
            min_shadows: promote_v4::MIN_BATCH_SHADOWS,
            min_bytes: promote_v4::MIN_BATCH_BYTES,
            cooloff_frames: promote_v4::INTER_BATCH_COOLOFF_FRAMES,
            cooloff_wall: promote_v4::MAX_COOLOFF_WALL,
            coalesce_frames: promote_v4::MAX_COALESCE_WAIT_FRAMES,
            coalesce_wall: promote_v4::MAX_COALESCE_WALL,
        }
    }
}

#[derive(Default)]
struct PreGateState {
    frame: u64,
    last_admitted_frame: Option<u64>,
    last_admitted_at: Option<Instant>,
    tiny_since_frame: Option<u64>,
    tiny_since_at: Option<Instant>,
}

/// Lightweight side-effect-free mirror of `promote_v4::Pacer` evaluated BEFORE `life::prepare()`.
/// Guarantees skipped batches allocate **0 bytes** of VRAM and bump **0 shadow epochs**.
pub(super) struct PreGate(Mutex<PreGateState>);

impl PreGate {
    pub(super) const fn new() -> Self {
        Self(Mutex::new(PreGateState {
            frame: 0,
            last_admitted_frame: None,
            last_admitted_at: None,
            tiny_since_frame: None,
            tiny_since_at: None,
        }))
    }

    #[cfg(test)]
    pub(super) fn reset(&self) {
        *self.0.lock() = PreGateState::default();
    }

    /// Checks whether a candidate batch `(count, total_bytes)` may call `life::prepare()` now.
    pub(super) fn check(
        &self,
        cfg: &PreGateConfig,
        frame: u64,
        count: usize,
        total_bytes: u64,
        live_bytes: u64,
        cap_bytes: u64,
        min_range_len: u64,
        now: Instant,
    ) -> PreDecision {
        if count == 0 {
            return PreDecision::Proceed;
        }
        let mut s = self.0.lock();
        if frame < s.frame {
            s.last_admitted_frame = None;
            s.last_admitted_at = None;
            s.tiny_since_frame = None;
            s.tiny_since_at = None;
        }
        s.frame = frame;

        if let Some(last) = s.last_admitted_frame
            && frame.saturating_sub(last) < cfg.cooloff_frames
        {
            let wall_expired = s
                .last_admitted_at
                .is_some_and(|prev| now.saturating_duration_since(prev) >= cfg.cooloff_wall);
            if !wall_expired {
                C_PREGATE_COOLOFF.fetch_add(1, Relaxed);
                C_PREGATE_MEMBERS_SAVED.fetch_add(count as u64, Relaxed);
                C_PREGATE_BYTES_SAVED.fetch_add(total_bytes, Relaxed);
                return PreDecision::Cooloff;
            }
        }

        if live_bytes.saturating_add(min_range_len) > cap_bytes {
            C_PREGATE_BUDGET.fetch_add(1, Relaxed);
            C_PREGATE_MEMBERS_SAVED.fetch_add(count as u64, Relaxed);
            C_PREGATE_BYTES_SAVED.fetch_add(total_bytes, Relaxed);
            return PreDecision::BudgetFull;
        }

        let is_tiny = count < cfg.min_shadows && total_bytes < cfg.min_bytes;
        if is_tiny {
            let since = *s.tiny_since_frame.get_or_insert(frame);
            let since_at = *s.tiny_since_at.get_or_insert(now);
            let wall_expired = now.saturating_duration_since(since_at) >= cfg.coalesce_wall;
            if frame.saturating_sub(since) < cfg.coalesce_frames && !wall_expired {
                C_PREGATE_TINY.fetch_add(1, Relaxed);
                C_PREGATE_MEMBERS_SAVED.fetch_add(count as u64, Relaxed);
                C_PREGATE_BYTES_SAVED.fetch_add(total_bytes, Relaxed);
                return PreDecision::TinyWait;
            }
        }
        PreDecision::Proceed
    }

    /// Synchronizes mirror state after `making::settle()` returns.
    /// `admitted`: true when the batch was NOT rejected wholesale as `Err(Why::Later)`.
    pub(super) fn note_settled(
        &self,
        frame: u64,
        now: Instant,
        admitted: bool,
        was_tiny: bool,
        budget_ok: bool,
    ) {
        let mut s = self.0.lock();
        if admitted {
            s.frame = s.frame.max(frame);
            s.last_admitted_frame = Some(frame);
            s.last_admitted_at = Some(now);
            s.tiny_since_frame = None;
            s.tiny_since_at = None;
        } else if budget_ok {
            // `promote_v4::PACER` rejected the batch (e.g. triggered externally by `alone()` /
            // `make_steady()`): mirror its active cooloff or tiny-wait window immediately.
            s.frame = s.frame.max(frame);
            if was_tiny && s.tiny_since_frame.is_none() {
                s.tiny_since_frame = Some(frame);
                s.tiny_since_at = Some(now);
            } else if !was_tiny {
                s.last_admitted_frame = Some(frame);
                s.last_admitted_at = Some(now);
            }
        }
    }
}

pub(super) static PRE_GATE: PreGate = PreGate::new();

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("on", u64::from(enabled())),
        ("reordered", C_REORDERED.load(Relaxed)),
        ("packed_batches", C_PACKED_BATCHES.load(Relaxed)),
        ("giant_admitted", C_GIANT_ADMITTED.load(Relaxed)),
        ("medium_admitted", C_MEDIUM_ADMITTED.load(Relaxed)),
        ("skipped_small_for_pool", C_SKIPPED_SMALL_FOR_POOL.load(Relaxed)),
        ("pool_bytes_selected", C_POOL_BYTES_SELECTED.load(Relaxed)),
    ] {
        out.push((format!("vram_shadow.pool_v4.{n}"), v));
    }
    for (n, v) in [
        ("cooloff", C_PREGATE_COOLOFF.load(Relaxed)),
        ("tiny", C_PREGATE_TINY.load(Relaxed)),
        ("budget", C_PREGATE_BUDGET.load(Relaxed)),
        ("cap_deferred", C_PREGATE_CAP_DEFERRED.load(Relaxed)),
        ("members_saved", C_PREGATE_MEMBERS_SAVED.load(Relaxed)),
        ("bytes_saved", C_PREGATE_BYTES_SAVED.load(Relaxed)),
    ] {
        out.push((format!("vram_shadow.batch.pregate.{n}"), v));
    }
}

#[cfg(test)]
#[path = "tests_pool_v4.rs"]
mod tests;
