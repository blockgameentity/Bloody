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
/// Maximum windows touched by one taint/check call (64 MiB span).
const MAX_WINDOWS_TOUCHED: u64 = 64;
/// Taint book cap (16,384 × 1 MiB = 16 GiB tracked before sweeping expired entries).
const TAINT_BOOK_MAX: usize = 16_384;
/// Re-ask rate-limiter book cap.
const REASK_BOOK_MAX: usize = 4_096;

/// Hard demotion cooldown (frames): CPU fault, mixed importer fault, or texture GPU source.
pub(super) const HARD_TAINT_FRAMES: u64 = 1200;
/// Collateral `mixed_hold` cooldown (frames): prevents `mixed_hold` demotion thrash storms.
pub(super) const MIXED_HOLD_TAINT_FRAMES: u64 = 600;
/// Soft cooldown (frames) for GPU-written / mark-host / host-viewed demotions.
pub(super) const SOFT_TAINT_FRAMES: u64 = 300;

/// Per-window minimum interval between pure-read `Quiet` re-asks.
pub(super) const REASK_COOLDOWN: Duration = Duration::from_millis(250);
/// Backoff interval once a window exceeds `REASK_BURST_CAP` re-asks.
pub(super) const REASK_BACKOFF: Duration = Duration::from_secs(2);
/// Re-asks allowed at `REASK_COOLDOWN` before switching to `REASK_BACKOFF`.
pub(super) const REASK_BURST_CAP: u32 = 8;

/// Parses `1|on|true` (trimmed, ASCII case-insensitive). Everything else is off.
#[inline]
pub(super) fn parse_enabled(value: Option<&str>) -> bool {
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
pub(super) fn enabled() -> bool {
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
    kind: TaintKind,
    strikes: u32,
}

/// Tracks 1 MiB windows tainted by recent demotions (bounded, lock-leaf).
#[derive(Default)]
pub(super) struct TaintBook {
    windows: FxHashMap<u64, TaintEntry>,
}

impl TaintBook {
    fn window_of(addr: u64) -> u64 {
        addr / TAINT_WINDOW
    }

    pub(super) fn note_aliases(&mut self, policy: DemotePolicy, aliases: &[u64], now: u64) {
        let Some((kind, frames)) = taint_for(policy) else { return };
        if aliases.is_empty() {
            return;
        }
        if self.windows.len() >= TAINT_BOOK_MAX {
            self.windows.retain(|_, e| e.until > now);
            if self.windows.len() >= TAINT_BOOK_MAX {
                self.windows.clear();
            }
        }
        let until = now.saturating_add(frames);
        for &va in aliases {
            let w = Self::window_of(va);
            let e = self.windows.entry(w).or_insert(TaintEntry { until, kind, strikes: 0 });
            e.until = e.until.max(until);
            e.strikes = e.strikes.saturating_add(1);
            if matches!(kind, TaintKind::Hard)
                || matches!((e.kind, kind), (TaintKind::Soft, TaintKind::MixedHold))
            {
                e.kind = kind;
            }
        }
    }

    /// Returns the strongest active taint overlapping `[address, address + len)` at `now`.
    pub(super) fn range_taint(&self, address: u64, len: u64, now: u64) -> Option<TaintKind> {
        if len == 0 || self.windows.is_empty() {
            return None;
        }
        let first = Self::window_of(address);
        let last = Self::window_of(address.saturating_add(len - 1)).min(first + MAX_WINDOWS_TOUCHED - 1);
        let mut found: Option<TaintKind> = None;
        for w in first..=last {
            if let Some(e) = self.windows.get(&w) && e.until > now {
                match e.kind {
                    TaintKind::Hard => return Some(TaintKind::Hard),
                    TaintKind::MixedHold => found = Some(TaintKind::MixedHold),
                    TaintKind::Soft => {
                        if found.is_none() {
                            found = Some(TaintKind::Soft);
                        }
                    }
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

/// Rate-limits pure-read `Quiet` re-asks per 1 MiB window so fruitless pages cannot spin.
#[derive(Default)]
pub(super) struct ReaskGate {
    windows: FxHashMap<u64, ReaskEntry>,
}

impl ReaskGate {
    pub(super) fn allow(&mut self, address: u64, now: Instant) -> bool {
        if self.windows.len() >= REASK_BOOK_MAX {
            self.windows.retain(|_, e| e.next_allowed > now);
            if self.windows.len() >= REASK_BOOK_MAX {
                self.windows.clear();
            }
        }
        let w = address / TAINT_WINDOW;
        let entry = self.windows.entry(w).or_insert(ReaskEntry { next_allowed: now, count: 0 });
        if now < entry.next_allowed {
            return false;
        }
        entry.count = entry.count.saturating_add(1);
        let wait = if entry.count > REASK_BURST_CAP { REASK_BACKOFF } else { REASK_COOLDOWN };
        entry.next_allowed = now + wait;
        true
    }
}

static TAINT: Mutex<Option<TaintBook>> = Mutex::new(None);
static REASKS: Mutex<Option<ReaskGate>> = Mutex::new(None);

static C_TAINT_RECORDED: AtomicU64 = AtomicU64::new(0);
static C_HEAT_SUPPRESSED: AtomicU64 = AtomicU64::new(0);
static C_BLOCKED_HARD: AtomicU64 = AtomicU64::new(0);
static C_BLOCKED_MIXED_HOLD: AtomicU64 = AtomicU64::new(0);
static C_BLOCKED_SOFT: AtomicU64 = AtomicU64::new(0);
static C_BLOCKED_COHERENT: AtomicU64 = AtomicU64::new(0);
static C_RATE_LIMITED: AtomicU64 = AtomicU64::new(0);
static C_REASKED: AtomicU64 = AtomicU64::new(0);
static C_REASKED_BYTES: AtomicU64 = AtomicU64::new(0);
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

/// Returns `true` if `BOOK` heat should be suppressed for `[address, address + len)`.
pub(super) fn suppress_heat(address: u64, len: u64) -> bool {
    let suppress = matches!(range_taint(address, len), Some(TaintKind::Hard | TaintKind::MixedHold));
    if suppress {
        C_HEAT_SUPPRESSED.fetch_add(1, Relaxed);
    }
    suppress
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
    if !REASKS.lock().get_or_insert_with(ReaskGate::default).allow(address, Instant::now()) {
        C_RATE_LIMITED.fetch_add(1, Relaxed);
        return;
    }
    let page = address & !(super::GRANULE - 1);
    if super::super::promote::reask_quiet(page, len) {
        C_REASKED.fetch_add(1, Relaxed);
        C_REASKED_BYTES.fetch_add(len, Relaxed);
    }
}

pub(super) fn push(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("taint_recorded", C_TAINT_RECORDED.load(Relaxed)),
        ("heat_suppressed", C_HEAT_SUPPRESSED.load(Relaxed)),
        ("blocked_hard", C_BLOCKED_HARD.load(Relaxed)),
        ("blocked_mixed_hold", C_BLOCKED_MIXED_HOLD.load(Relaxed)),
        ("blocked_soft", C_BLOCKED_SOFT.load(Relaxed)),
        ("blocked_coherent", C_BLOCKED_COHERENT.load(Relaxed)),
        ("rate_limited", C_RATE_LIMITED.load(Relaxed)),
        ("reasked", C_REASKED.load(Relaxed)),
        ("reasked_bytes", C_REASKED_BYTES.load(Relaxed)),
        ("deprioritized", C_DEPRIORITIZED.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.quiet_v2.{name}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_hot_quiet_tests.rs"]
mod tests;
