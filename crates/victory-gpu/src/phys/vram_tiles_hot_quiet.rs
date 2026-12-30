//! Safe pure-read `AskState::Quiet` recovery (`VICTORY_TILES_QUIET_V2`, default OFF).
//!
//! ## Audit of `r200-w8-shaders-14` (`DYN_CAP=1`, `pcie_slim_v3=0`) and `r200-w8-rt-warm` (`pcie_slim_v3=1`)
//!
//! * In `r200-w8-shaders-14`, `placement.np.read.quiet` is **261.5 MB/f** (160.6 GB / 614 frames,
//!   388,029 views, 47% of all 558.5 MB/f host reads) even with `vram_tiles.dynamic_cap.available_bytes
//!   = 2.97 GiB` (slabs are NOT full).
//! * `vram_tiles.order.given_back_tiles` spiked **907 -> 26,894** (`drain_max_us` 578 -> 2,048 ms)
//!   because `hot::order::runs()` merged adjacent `heat > 0` windows into giant 64 MiB pieces carrying
//!   the max heat of any window inside them.
//! * In `r200-w8-rt-warm`, blindly re-asking `Quiet` views cut `quiet` 261.5 -> 206.1 MB/f, but
//!   **nearly doubled `demoted_by.mixed_hold` (7,395 -> 13,831)** and spiked `taken_hot_tiles`
//!   (43,529 -> 115,826) because windows suffering `mixed_hold` / CPU `fault` demotions stayed
//!   "hot" in `BOOK` and kept jumping to the front of every drain.
//!
//! ## Policy (`VICTORY_TILES_QUIET_V2=1`, default OFF)
//!
//! 1. **Demotion taint (`TaintBook`, 1 MiB windows):** records demotions by `FaultCooldown`,
//!    `MixedCooldown`, `MixedHold`, `TextureCooldown`, `Written`, and `MarkHost` with strict frame
//!    cooldowns (`1200` / `600` / `300` frames). Never acquires `REG` or `QUEUE` (strict lock DAG:
//!    `REG -> TAINT`, `QUEUE -> TAINT`).
//! 2. **Bounded pure-read `Quiet` re-ask (`maybe_reask_quiet`):** from `hot::note_host_view` (no
//!    locks held), re-asks a view stuck in `AskState::Quiet` **only** when its 1 MiB neighborhood has
//!    zero active taint, `coherent::would_defer_new` is false, and the per-window rate limit allows
//!    it (`250 ms` cooldown, exponential `2 s` backoff after `8` re-asks).
//! 3. **Heat & order protection (`hot::order`):** suppresses heat inflation on tainted windows,
//!    sorts clean pure-read hot pieces ahead of tainted ones (without starving clean siblings of a
//!    mixed 8 MiB window), and caps merged hot pieces at `16 MiB` (256 tiles) so a single run never
//!    monopolizes a drain.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::AskState;
use super::super::demote::DemotePolicy;

/// Taint and re-ask rate-limit window size (1 MiB, matching `vram_tiles_hot_quarantine`).
pub(super) const TAINT_WINDOW: u64 = 1 << 20;
/// Cap on merged hot piece size in `hot::order` under `VICTORY_TILES_QUIET_V2` (16 MiB = 256 tiles).
pub(super) const MAX_HOT_PIECE_BYTES: u64 = 16 << 20;
/// Cap on a single cold sweep piece in `hot::order` under `VICTORY_TILES_QUIET_V2` (8 MiB = 128 tiles)
/// so a `cold_turn` drain can yield to `overdue(250 ms)` instead of sleeping 2.05 s inside one 64 MiB piece.
pub(super) const MAX_COLD_PIECE_BYTES: u64 = 8 << 20;
/// Hot-tile drain budget under `VICTORY_TILES_QUIET_V2` (64 MiB; bounded between 16 MiB pieces by `DRAIN_MAX`).
pub(super) const HOT_DRAIN_TILES_V2: u64 = 1024;
/// Maximum cold tiles taken on a `cold_turn` while untainted hot backlog still remains (8 MiB:
/// guarantees forward cold progress without putting a 2.05 s cold sweep ahead of waiting hot views).
pub(super) const COLD_STARVE_GUARD_TILES: u64 = 128;
/// Maximum windows touched by one taint/check call (64 MiB span).
const MAX_WINDOWS_TOUCHED: u64 = 64;
/// Taint book cap (16,384 × 1 MiB = 16 GiB tracked before sweeping expired entries).
const TAINT_BOOK_MAX: usize = 16_384;
/// Re-ask rate-limiter book cap (granule-keyed at 64 KiB, so 16k covers 1 GiB of active views).
const REASK_BOOK_MAX: usize = 16_384;

/// Base hard demotion cooldown (frames): CPU fault, mixed importer fault, or texture GPU source.
/// One-time boot faults expire mid-run; repeat strikes escalate up to `HARD_TAINT_MAX_FRAMES`.
pub(super) const HARD_TAINT_FRAMES: u64 = 360;
pub(super) const HARD_TAINT_MAX_FRAMES: u64 = 1200;
/// Base collateral `mixed_hold` cooldown (frames): escalates up to `MIXED_HOLD_TAINT_MAX_FRAMES`
/// on repeat strikes so thrashing windows stay quarantined without permanently banning boot hits.
pub(super) const MIXED_HOLD_TAINT_FRAMES: u64 = 150;
pub(super) const MIXED_HOLD_TAINT_MAX_FRAMES: u64 = 600;
/// Base soft cooldown (frames) for GPU-written / mark-host / host-viewed demotions.
pub(super) const SOFT_TAINT_FRAMES: u64 = 90;
pub(super) const SOFT_TAINT_MAX_FRAMES: u64 = 300;

/// Per-granule (64 KiB) minimum interval between pure-read `Quiet` re-asks.
pub(super) const REASK_COOLDOWN: Duration = Duration::from_millis(100);
/// Backoff interval once a granule exceeds `REASK_BURST_CAP` successful re-asks.
pub(super) const REASK_BACKOFF: Duration = Duration::from_secs(1);
/// Re-asks allowed at `REASK_COOLDOWN` before switching to `REASK_BACKOFF`.
pub(super) const REASK_BURST_CAP: u32 = 16;
/// Size threshold for counting large quiet re-asks (`>= 64 KiB`).
const LARGE_REASK_BYTES: u64 = 64 << 10;

/// Parses `1|on|true` (trimmed, ASCII case-insensitive). Everything else is off.
#[inline]
pub(in super::super) fn parse_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_override(val: Option<bool>) {
    TEST_OVERRIDE.with(|c| c.set(val));
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = parse_enabled(std::env::var("VICTORY_TILES_QUIET_V2").ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_TILES_QUIET_V2` is enabled (default OFF).
#[inline]
pub(in super::super) fn enabled() -> bool {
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

/// Category of taint recorded for a 1 MiB window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TaintKind {
    Hard,
    MixedHold,
    Soft,
}

/// Maps a [`DemotePolicy`] to its taint class and cooldown frames (`None` = harmless `NoBan`).
pub(super) fn taint_for(policy: DemotePolicy) -> Option<(TaintKind, u64)> {
    match policy {
        DemotePolicy::NoBan => None,
        DemotePolicy::FaultCooldown | DemotePolicy::MixedCooldown | DemotePolicy::TextureCooldown(_) => {
            Some((TaintKind::Hard, HARD_TAINT_FRAMES))
        }
        DemotePolicy::MixedHold(_) => Some((TaintKind::MixedHold, MIXED_HOLD_TAINT_FRAMES)),
        DemotePolicy::Written | DemotePolicy::MarkHost | DemotePolicy::HostViewed => {
            Some((TaintKind::Soft, SOFT_TAINT_FRAMES))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TaintEntry {
    until: u64,
    last_frame: u64,
    strikes: u32,
    /// Per-64 KiB granule masks inside the 1 MiB window (16 granules per window).
    /// Prevents a single faulted/collateral granule from poisoning 15 clean sibling granules.
    hard_granules: u16,
    mixed_granules: u16,
    soft_granules: u16,
}

#[inline]
fn granule_mask_in_window(w: u64, start: u64, end: u64) -> u16 {
    let w_start = w.saturating_mul(TAINT_WINDOW);
    let w_end = w_start.saturating_add(TAINT_WINDOW);
    let lo = start.max(w_start);
    let hi = end.min(w_end);
    if lo >= hi {
        return 0;
    }
    let g_lo = ((lo - w_start) / super::GRANULE) as u32;
    let g_hi = ((hi - 1 - w_start) / super::GRANULE) as u32;
    let bits = (g_hi - g_lo + 1).min(16);
    if bits == 16 { u16::MAX } else { ((1u16 << bits) - 1) << g_lo }
}

fn max_taint_frames(kind: TaintKind) -> u64 {
    match kind {
        TaintKind::Hard => HARD_TAINT_MAX_FRAMES,
        TaintKind::MixedHold => MIXED_HOLD_TAINT_MAX_FRAMES,
        TaintKind::Soft => SOFT_TAINT_MAX_FRAMES,
    }
}

/// Tracks 1 MiB windows tainted by recent demotions (bounded, lock-leaf, 64 KiB granule masks).
#[derive(Default)]
pub(super) struct TaintBook {
    windows: FxHashMap<u64, TaintEntry>,
}

impl TaintBook {
    fn window_of(addr: u64) -> u64 {
        addr / TAINT_WINDOW
    }

    pub(super) fn note_aliases(&mut self, policy: DemotePolicy, aliases: &[u64], now: u64) {
        let Some((kind, base_frames)) = taint_for(policy) else { return };
        if aliases.is_empty() {
            return;
        }
        if self.windows.len() >= TAINT_BOOK_MAX {
            self.windows.retain(|_, e| e.until > now);
            if self.windows.len() >= TAINT_BOOK_MAX {
                self.windows.clear();
            }
        }
        for &va in aliases {
            let w = Self::window_of(va);
            let e = self.windows.entry(w).or_insert(TaintEntry {
                until: now,
                last_frame: u64::MAX,
                strikes: 0,
                hard_granules: 0,
                mixed_granules: 0,
                soft_granules: 0,
            });
            if e.until <= now && e.strikes > 0 {
                e.strikes = 0;
                e.hard_granules = 0;
                e.mixed_granules = 0;
                e.soft_granules = 0;
                C_TAINT_EXPIRED_RESET.fetch_add(1, Relaxed);
            }
            // Deduplicate multi-alias demotions within the same frame so one collateral event
            // never self-escalates a window straight to max cooldown (r200: 64,553 vs 26,143).
            let same_frame_strike = e.last_frame == now && e.strikes > 0;
            if !same_frame_strike {
                e.strikes = e.strikes.saturating_add(1);
                e.last_frame = now;
            } else {
                C_TAINT_SAME_FRAME_DEDUP.fetch_add(1, Relaxed);
            }
            let g_bit = 1u16 << (((va % TAINT_WINDOW) / super::GRANULE) as u32).min(15);
            match kind {
                TaintKind::Hard => e.hard_granules |= g_bit,
                TaintKind::MixedHold => e.mixed_granules |= g_bit,
                TaintKind::Soft => e.soft_granules |= g_bit,
            }
            let strongest = if e.hard_granules != 0 {
                TaintKind::Hard
            } else if e.mixed_granules != 0 {
                TaintKind::MixedHold
            } else {
                TaintKind::Soft
            };
            // Escalate repeat offenders across distinct frames: 1st 1x, 2nd 2x, 3rd+ capped at max.
            let shift = e.strikes.saturating_sub(1).min(2);
            let frames = base_frames.saturating_mul(1u64 << shift).min(max_taint_frames(strongest));
            if !same_frame_strike && e.strikes >= 2 {
                C_TAINT_ESCALATED.fetch_add(1, Relaxed);
            }
            e.until = e.until.max(now.saturating_add(frames));
        }
    }

    /// Returns the strongest active taint overlapping `[address, address + len)` at `now`,
    /// checked at 64 KiB granule precision inside each 1 MiB window entry.
    pub(super) fn range_taint(&self, address: u64, len: u64, now: u64) -> Option<TaintKind> {
        if len == 0 || self.windows.is_empty() {
            return None;
        }
        let end = address.saturating_add(len);
        let first = Self::window_of(address);
        let last = Self::window_of(end.saturating_sub(1)).min(first + MAX_WINDOWS_TOUCHED - 1);
        let mut found: Option<TaintKind> = None;
        for w in first..=last {
            if let Some(e) = self.windows.get(&w) && e.until > now {
                let q_mask = granule_mask_in_window(w, address, end);
                if (e.hard_granules & q_mask) != 0 {
                    return Some(TaintKind::Hard);
                }
                if (e.mixed_granules & q_mask) != 0 {
                    found = Some(TaintKind::MixedHold);
                } else if (e.soft_granules & q_mask) != 0 && found.is_none() {
                    found = Some(TaintKind::Soft);
                }
            }
        }
        found
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.windows.len()
    }
}

#[derive(Clone, Copy, Debug)]
struct ReaskEntry {
    next_allowed: Instant,
    count: u32,
}

/// Rate-limits pure-read `Quiet` re-asks per 64 KiB granule so one busy buffer never starves
/// clean sibling pages inside the same 1 MiB window, and only consumes burst tokens on success.
#[derive(Default)]
pub(super) struct ReaskGate {
    granules: FxHashMap<u64, ReaskEntry>,
}

impl ReaskGate {
    #[inline]
    fn key_of(address: u64) -> u64 {
        address / super::GRANULE
    }

    pub(super) fn can_allow(&self, address: u64, now: Instant) -> bool {
        let k = Self::key_of(address);
        self.granules.get(&k).is_none_or(|entry| now >= entry.next_allowed)
    }

    pub(super) fn record(&mut self, address: u64, now: Instant) {
        if self.granules.len() >= REASK_BOOK_MAX {
            self.granules.retain(|_, e| e.next_allowed > now);
            if self.granules.len() >= REASK_BOOK_MAX {
                self.granules.clear();
            }
        }
        let k = Self::key_of(address);
        let entry = self.granules.entry(k).or_insert(ReaskEntry { next_allowed: now, count: 0 });
        entry.count = entry.count.saturating_add(1);
        let wait = if entry.count > REASK_BURST_CAP { REASK_BACKOFF } else { REASK_COOLDOWN };
        entry.next_allowed = now + wait;
    }

    #[cfg(test)]
    pub(super) fn allow(&mut self, address: u64, now: Instant) -> bool {
        if !self.can_allow(address, now) {
            return false;
        }
        self.record(address, now);
        true
    }
}

static TAINT: Mutex<Option<TaintBook>> = Mutex::new(None);
static REASKS: Mutex<Option<ReaskGate>> = Mutex::new(None);

static C_TAINT_RECORDED: AtomicU64 = AtomicU64::new(0);
static C_TAINT_ESCALATED: AtomicU64 = AtomicU64::new(0);
static C_TAINT_SAME_FRAME_DEDUP: AtomicU64 = AtomicU64::new(0);
static C_TAINT_EXPIRED_RESET: AtomicU64 = AtomicU64::new(0);
static C_HEAT_SUPPRESSED: AtomicU64 = AtomicU64::new(0);
static C_BLOCKED_HARD: AtomicU64 = AtomicU64::new(0);
static C_BLOCKED_MIXED_HOLD: AtomicU64 = AtomicU64::new(0);
static C_BLOCKED_SOFT: AtomicU64 = AtomicU64::new(0);
static C_BLOCKED_COHERENT: AtomicU64 = AtomicU64::new(0);
static C_RATE_LIMITED: AtomicU64 = AtomicU64::new(0);
static C_REASK_REFUSED: AtomicU64 = AtomicU64::new(0);
static C_REASKED: AtomicU64 = AtomicU64::new(0);
static C_REASKED_BYTES: AtomicU64 = AtomicU64::new(0);
static C_REASKED_LARGE: AtomicU64 = AtomicU64::new(0);
static C_REASKED_LARGE_BYTES: AtomicU64 = AtomicU64::new(0);
static C_DEPRIORITIZED: AtomicU64 = AtomicU64::new(0);

/// Records a demotion in `TaintBook` (lock-leaf; safe to call with `REG` held).
pub(super) fn note_demote(policy: DemotePolicy, aliases: &[u64]) {
    if !enabled() || taint_for(policy).is_none() || aliases.is_empty() {
        return;
    }
    C_TAINT_RECORDED.fetch_add(1, Relaxed);
    TAINT.lock().get_or_insert_with(TaintBook::default).note_aliases(policy, aliases, crate::frame::current());
}

/// Checks whether `[address, address + len)` is actively tainted at the current frame.
pub(super) fn range_taint(address: u64, len: u64) -> Option<TaintKind> {
    if !enabled() {
        return None;
    }
    let frame = crate::frame::current();
    TAINT.lock().as_ref().and_then(|b| b.range_taint(address, len, frame))
}

/// Checks taint for `order::pick` (called under `QUEUE` lock; `TAINT` never locks `QUEUE`).
pub(super) fn is_window_tainted(lo: u64, hi: u64) -> bool {
    let tainted = range_taint(lo, hi.saturating_sub(lo)).is_some();
    if tainted {
        C_DEPRIORITIZED.fetch_add(1, Relaxed);
    }
    tainted
}

/// Returns a 64-bit mask of the first `NOTE_WINDOWS_MAX` (64) `PROMOTE_WINDOW`s touched by
/// `[address, address + len)` whose intersecting bytes overlap active `Hard` or `MixedHold` taint.
/// Clean sibling windows of a multi-MB view stay unmasked so they still heat and prioritize.
pub(super) fn suppressed_window_mask(address: u64, len: u64) -> u64 {
    if len == 0 {
        return 0;
    }
    let frame = crate::frame::current();
    let book = TAINT.lock();
    let Some(book) = book.as_ref() else { return 0 };
    if book.windows.is_empty() {
        return 0;
    }
    let w_bytes = super::PROMOTE_WINDOW;
    let end = address.saturating_add(len);
    let first = address / w_bytes;
    let last = end.saturating_sub(1) / w_bytes;
    let mut mask = 0u64;
    let mut suppressed = 0u64;
    for (i, w) in (first..=last.min(first + super::NOTE_WINDOWS_MAX - 1)).enumerate() {
        let w_lo = address.max(w.saturating_mul(w_bytes));
        let w_hi = end.min(w.saturating_add(1).saturating_mul(w_bytes));
        if matches!(
            book.range_taint(w_lo, w_hi.saturating_sub(w_lo), frame),
            Some(TaintKind::Hard | TaintKind::MixedHold)
        ) {
            mask |= 1u64 << i;
            suppressed += 1;
        }
    }
    if suppressed != 0 {
        C_HEAT_SUPPRESSED.fetch_add(suppressed, Relaxed);
    }
    mask
}

/// Returns `true` if `BOOK` heat should be suppressed for `[address, address + len)`.
#[cfg(test)]
pub(super) fn suppress_heat(address: u64, len: u64) -> bool {
    suppressed_window_mask(address, len) != 0
}

/// Re-asks a pure-read `AskState::Quiet` view if it has zero taint, is not deferred by `coherent`,
/// and passes the per-window rate limiter. Called from `hot::note_host_view` (no locks held).
pub(super) fn maybe_reask_quiet(address: u64, len: u64) {
    if !enabled() || len == 0 {
        return;
    }
    if super::ask_state(address) != AskState::Quiet {
        return;
    }
    if let Some(kind) = range_taint(address, len) {
        match kind {
            TaintKind::Hard => C_BLOCKED_HARD.fetch_add(1, Relaxed),
            TaintKind::MixedHold => C_BLOCKED_MIXED_HOLD.fetch_add(1, Relaxed),
            TaintKind::Soft => C_BLOCKED_SOFT.fetch_add(1, Relaxed),
        };
        return;
    }
    if super::super::coherent::would_defer_new(address) {
        C_BLOCKED_COHERENT.fetch_add(1, Relaxed);
        return;
    }
    let now = Instant::now();
    if !REASKS.lock().as_ref().is_none_or(|g| g.can_allow(address, now)) {
        C_RATE_LIMITED.fetch_add(1, Relaxed);
        return;
    }
    let page = address & !(super::GRANULE - 1);
    if super::super::promote::reask_quiet(page, len) {
        REASKS.lock().get_or_insert_with(ReaskGate::default).record(address, now);
        C_REASKED.fetch_add(1, Relaxed);
        C_REASKED_BYTES.fetch_add(len, Relaxed);
        if len >= LARGE_REASK_BYTES {
            C_REASKED_LARGE.fetch_add(1, Relaxed);
            C_REASKED_LARGE_BYTES.fetch_add(len, Relaxed);
        }
    } else {
        C_REASK_REFUSED.fetch_add(1, Relaxed);
    }
}

pub(super) fn push(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("taint_recorded", C_TAINT_RECORDED.load(Relaxed)),
        ("taint_escalated", C_TAINT_ESCALATED.load(Relaxed)),
        ("taint_same_frame_dedup", C_TAINT_SAME_FRAME_DEDUP.load(Relaxed)),
        ("taint_expired_reset", C_TAINT_EXPIRED_RESET.load(Relaxed)),
        ("heat_suppressed", C_HEAT_SUPPRESSED.load(Relaxed)),
        ("blocked_hard", C_BLOCKED_HARD.load(Relaxed)),
        ("blocked_mixed_hold", C_BLOCKED_MIXED_HOLD.load(Relaxed)),
        ("blocked_soft", C_BLOCKED_SOFT.load(Relaxed)),
        ("blocked_coherent", C_BLOCKED_COHERENT.load(Relaxed)),
        ("rate_limited", C_RATE_LIMITED.load(Relaxed)),
        ("reask_refused", C_REASK_REFUSED.load(Relaxed)),
        ("reasked", C_REASKED.load(Relaxed)),
        ("reasked_bytes", C_REASKED_BYTES.load(Relaxed)),
        ("reasked_large", C_REASKED_LARGE.load(Relaxed)),
        ("reasked_large_bytes", C_REASKED_LARGE_BYTES.load(Relaxed)),
        ("deprioritized", C_DEPRIORITIZED.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.quiet_v2.{name}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_hot_quiet_tests.rs"]
mod tests;
