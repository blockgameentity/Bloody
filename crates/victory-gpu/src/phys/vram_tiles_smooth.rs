//! Smoother `vram_tiles` promotion/demotion (`VICTORY_VRAM_TILES_SMOOTH=1`, default off).
//!
//! Targets 0.1% low stalls observed in live runs (`r200-base` / `r200-rt-all`):
//! 1. **Stricter demote backoff**: drops the short 120-frame first probation on fast CPU touches
//!    (immediate 600-frame probation, ban on the 2nd fast touch), raises fault cooldowns from
//!    `30` frames / `3` strikes / `600`-frame forgive to `120` frames / `2` strikes / `2400`-frame
//!    forgive, and stops `cooled()` from wiping promoter-queue backoffs on every quarantine expiry.
//! 2. **Tighter `mprotect` coalescing & contention relief**: lets `ensure_span` cross already-owned
//!    spans of the same `(backing, fd)` into one `promote_batch` / `protect_batch`, and lowers
//!    `vram_tiles_govern`'s `mprotect` relief threshold from `2 ms` (cap `20 ms`, 1x) to `0.5 ms`
//!    (cap `100 ms`, 2x).
//! 3. **No `REG` hold across slow `mprotect`**: `snapshot_tile_to_read`, `snapshot_batch`,
//!    `evict_coldest`, and `roll_back` book their view ranges via `phase::open::{try_open, wait_remaps}`
//!    and drop `REG` before issuing `reprotect_read` / `unprotect`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use super::phase::open;
use super::reglock::{RegGuard, Registry};

/// Fault cooldown parameters when smooth mode is on (`base`, `max_strikes`, `forgive`).
pub(super) const FAULT_BASE_FRAMES: u64 = 120;
pub(super) const FAULT_MAX_STRIKES: u32 = 2;
pub(super) const FAULT_FORGIVE_FRAMES: u64 = 2400;

/// Contention relief parameters when smooth mode is on.
pub(super) const RELIEF_US: u64 = 500;
pub(super) const RELIEF_MAX_US: u64 = 100_000;
pub(super) const RELIEF_MULT: u64 = 2;

static BACKOFF_LIFT_SKIPPED: AtomicU64 = AtomicU64::new(0);
static OWNED_SPANS_CROSSED: AtomicU64 = AtomicU64::new(0);
static PROTECT_OUTSIDE_REG: AtomicU64 = AtomicU64::new(0);
static PROTECT_REMAP_WAITS: AtomicU64 = AtomicU64::new(0);
static RELIEF_APPLIED: AtomicU64 = AtomicU64::new(0);

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = !matches!(std::env::var("VICTORY_VRAM_TILES_SMOOTH").ok().as_deref().map(str::trim), Some("0" | "off" | "false"));
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_VRAM_TILES_SMOOTH` is enabled (default ON; `=0` disables).
#[inline]
pub(super) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// Pure policy helper: fault `(base, max_strikes)` and `forgive` frames.
#[inline]
pub(super) fn fault_params_for(smooth: bool, limits: (u64, u32), forgive: u64) -> ((u64, u32), u64) {
    if !smooth {
        return (limits, forgive);
    }
    let base = limits.0.max(FAULT_BASE_FRAMES);
    let strikes = limits.1.min(FAULT_MAX_STRIKES);
    let forgive = if forgive == 0 { 0 } else { forgive.max(FAULT_FORGIVE_FRAMES) };
    ((base, strikes), forgive)
}

#[inline]
pub(super) fn fault_params(limits: (u64, u32), forgive: u64) -> ((u64, u32), u64) {
    fault_params_for(enabled(), limits, forgive)
}

/// Pure policy helper: first probation step (`None` skips the short 120-frame step).
#[inline]
pub(super) fn first_probation_for(smooth: bool, default: Option<u64>) -> Option<u64> {
    if smooth { None } else { default }
}

#[inline]
pub(super) fn first_probation(default: Option<u64>) -> Option<u64> {
    first_probation_for(enabled(), default)
}

/// Whether `cooled()` may wipe promoter-queue backoffs when a quarantine expires.
#[inline]
pub(super) fn should_lift_backoff_for(smooth: bool) -> bool {
    !smooth
}

#[inline]
pub(super) fn should_lift_backoff() -> bool {
    let lift = should_lift_backoff_for(enabled());
    if !lift {
        BACKOFF_LIFT_SKIPPED.fetch_add(1, Relaxed);
    }
    lift
}

/// Whether `ensure_span` may skip already-owned spans of the same `(backing, fd)` to stay in one batch.
#[inline]
pub(super) fn coalesce_across_owned() -> bool {
    enabled()
}

#[inline]
pub(super) fn note_owned_span_crossed() {
    OWNED_SPANS_CROSSED.fetch_add(1, Relaxed);
}

#[inline]
pub(super) fn note_protect_outside_reg() {
    PROTECT_OUTSIDE_REG.fetch_add(1, Relaxed);
}

#[inline]
pub(super) fn note_remap_wait() {
    PROTECT_REMAP_WAITS.fetch_add(1, Relaxed);
}

/// Pure contention-relief calculation for `vram_tiles_govern::settle`.
#[inline]
pub(super) fn relief_for(smooth: bool, protect_us: u64) -> Duration {
    if !smooth {
        return if protect_us > 2_000 { Duration::from_micros(protect_us.min(20_000)) } else { Duration::ZERO };
    }
    if protect_us > RELIEF_US {
        Duration::from_micros(protect_us.saturating_mul(RELIEF_MULT).min(RELIEF_MAX_US))
    } else {
        Duration::ZERO
    }
}

#[inline]
pub(super) fn relief(protect_us: u64) -> Duration {
    let d = relief_for(enabled(), protect_us);
    if enabled() && !d.is_zero() {
        RELIEF_APPLIED.fetch_add(1, Relaxed);
    }
    d
}

/// Generic 3-step booked operation that releases a lock before running a slow syscall (`mprotect`).
///
/// 1. Under `lock()`: calls `prepare` to validate state and gather `(ranges, ctx)`.
///    If `ranges` is empty, calls `commit` immediately while still holding the lock.
/// 2. Calls non-blocking `try_open(&ranges)`. If an overlapping remap is in flight, drops the lock,
///    calls `wait_remaps(&ranges)`, and retries (up to `max_retries`; returning `None` if exhausted
///    without calling `op`).
/// 3. Marks ready via `mark_before_drop(&mut guard, &ctx)`, drops the lock, runs `op(&ranges)` with
///    the lock free, re-acquires the lock, and runs `commit(&mut guard, ctx, op_result)`.
///
/// `_booking` (`B`) stays alive until after `commit` finishes so remaps cannot race `op` or `commit`.
pub(super) fn with_booked_outside_reg<G, Ctx, B, OpOut, R>(
    mut lock: impl FnMut() -> G,
    mut try_open: impl FnMut(&[(u64, u64)]) -> Option<B>,
    mut wait_remaps: impl FnMut(&[(u64, u64)]),
    mut prepare: impl FnMut(&mut G) -> Result<(Vec<(u64, u64)>, Ctx), R>,
    mut mark_before_drop: impl FnMut(&mut G, &Ctx),
    op: impl FnOnce(&[(u64, u64)]) -> OpOut,
    commit: impl FnOnce(&mut G, Ctx, OpOut) -> R,
    max_retries: usize,
) -> Option<R> {
    let mut attempt = 0usize;
    loop {
        let mut guard = lock();
        let (ranges, ctx) = match prepare(&mut guard) {
            Ok(v) => v,
            Err(early) => return Some(early),
        };
        if ranges.is_empty() {
            // Caller only enters `op` when there are ranges to protect.
            drop(guard);
            let out = op(&[]);
            let mut guard = lock();
            return Some(commit(&mut guard, ctx, out));
        }
        let Some(booking) = try_open(&ranges) else {
            drop(guard);
            if attempt >= max_retries {
                return None;
            }
            attempt += 1;
            note_remap_wait();
            wait_remaps(&ranges);
            continue;
        };
        mark_before_drop(&mut guard, &ctx);
        drop(guard);
        note_protect_outside_reg();
        let out = op(&ranges);
        let mut guard = lock();
        let res = commit(&mut guard, ctx, out);
        drop(guard);
        drop(booking);
        return Some(res);
    }
}

/// Convenience wrapper wired to `phase::open::{try_open, wait_remaps}` and `REG`.
pub(super) fn run_booked_outside_reg<Ctx, OpOut, R>(
    prepare: impl FnMut(&mut Registry) -> Result<(Vec<(u64, u64)>, Ctx), R>,
    mark_before_drop: impl FnMut(&mut Registry, &Ctx),
    op: impl FnOnce(&[(u64, u64)]) -> OpOut,
    commit: impl FnOnce(&mut Registry, Ctx, OpOut) -> R,
) -> R {
    let mut prepare = prepare;
    let mut mark_before_drop = mark_before_drop;
    with_booked_outside_reg(
        || super::REG.lock_for(super::remap_fast::Inflight::None),
        open::try_open,
        open::wait_remaps,
        |g: &mut RegGuard<'_>| prepare(g),
        |g: &mut RegGuard<'_>, ctx| mark_before_drop(g, ctx),
        op,
        |g: &mut RegGuard<'_>, ctx, out| commit(g, ctx, out),
        usize::MAX,
    )
    .expect("unbounded remap retries")
}

/// Marks `tiles` dead if needed — helper for keeping call sites readable.
#[inline]
pub(super) fn has_va_gap(prev_end: Option<u64>, next_start: u64) -> bool {
    prev_end.is_some_and(|end| end != next_start)
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("backoff_lift_skipped", BACKOFF_LIFT_SKIPPED.load(Relaxed)),
        ("owned_spans_crossed", OWNED_SPANS_CROSSED.load(Relaxed)),
        ("protect_outside_reg", PROTECT_OUTSIDE_REG.load(Relaxed)),
        ("protect_remap_waits", PROTECT_REMAP_WAITS.load(Relaxed)),
        ("relief_applied", RELIEF_APPLIED.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.smooth.{name}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_smooth_tests.rs"]
mod tests;
