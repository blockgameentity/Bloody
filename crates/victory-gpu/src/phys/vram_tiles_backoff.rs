//! How long a page stays off the tiles, by what put it there (`VICTORY_COOLING_BACKOFF`, default on, `=0` = the fixed holds and
//! lasting strikes from before 2026-12-23).
//!
//! **Why (w237, 14.9 fps).** 235 of the 302 MB a frame the GPU read over PCIe were `cooling` pages. The 1200-frame hot-first quarantine
//! was not the cause: it needs `VICTORY_VRAM_PROMOTE_HOT=1` and held nothing (`hot.quarantine.on` 0). What did:
//! * the mixed-view quarantine: 26.6k page holds for 910 views, **600 frames (40 s) at the first fallback**, of which only 153 ever
//!   came back; twice the gap since the last one on a repeat, so a view that had been healthy for long was held for longer;
//! * the views over those pages: each found its page cooling, and quarantined **its own** pages for 600 more frames, and so on;
//! * `MixedCooldown` (host imports, texture makers; 7.4k demotions): `30 << n` frames, without end and never forgotten;
//! * strikes that last for the run: a page touched four times in ten minutes was banned like one written every frame, and an importer's
//!   demotions counted as the CPU's.
//!
//! **The rules now.** A first hold is short, only a *relapse* makes the next one longer, and health is what ends a history:
//! * a view ([`next`]): 60 frames (rounded up to a 16-frame grid,
//!   `VICTORY_COOLING_FINE_GRID`), doubled each time it is mixed again soon after its hold ended; kept when it was whole for at least as
//!   long as it had been held (and [`RELAPSE`] frames); forgotten after four times that. A fallback inside a running hold is the same
//!   episode and changes nothing;
//! * a view that is mixed only because a page of it cools **for somebody else** (`cause::Cause::Collateral`) waits for that page and no
//!   longer, and is given no history: the chain ends when its first link does;
//! * a view with a banned page can never be whole: it starts at 600 frames;
//! * a page the CPU touched: the same 30, 60, 120 frames and the ban, but [`forgive_frames`] quiet frames *as a tile* take a strike back;
//! * a page the CPU touched within a few frames of its making (`fast_ban`): [`FIRST_PROBATION`] frames at the first time (an initialisation that
//!   was still running), [`PROBATION`] at the second, the ban at the third (`VICTORY_COOLING_PROBATION`, below);
//! * a page an importer took: `30 << n` up to 960 frames, with strikes of its own (`TileRegistry::demote_page_soft`).
//!
//! A page the title really writes every frame ends where it ended before: banned, after two more faults at most.
//!
//! **The first probation (`VICTORY_COOLING_PROBATION`, default 120 frames; `=0` = one step of 600, then the ban).** A cooling page keeps every
//! view over it on the host, whatever that view's other pages do. w239 (13 fps): 581 probations and 360 bans at a fast touch (a ban also follows an
//! ordinary strike, so at least 221 probations did not end in one), each 600 frames, ~45 s, for the page and all its views. That is at most
//! ~350k page-frames, against an estimated 180k of the ordinary 30-120 frame cooldowns. With a first step of 120 a page touched once is back
//! five times sooner; a page that is written on gets the 600 frames at its second touch and the ban at its third: at most one demotion more
//! for each (360 against w239's 5,081 fault demotions). A page whose writes end between the two steps is out for 720 frames, not 600.
//! CPU-proved only: which kind of page is the common one needs a live A/B (`backoff.{probations,probation_seconds,probation_bans}`).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use victory_devmem::vram_tiles::{Backoff, PageKey, TileEntry, TileRegistry};

/// Hold ends are rounded up to this grid, so that holds expire together.
pub(super) const GRID_FRAMES: u64 = 64;
/// The grid of a hold shorter than [`FINE_BELOW`] (`VICTORY_COOLING_FINE_GRID`, default on, `=0` = all holds on [`GRID_FRAMES`]). On the
/// 64-frame grid a first view hold of 60 frames lasted 60..124; on this one 60..76. Only [`next`]'s holds (views; hot-first windows stay coarse): the
/// CPU-touch cooldowns, probations and bans have no grid and do not change. How often a view relapses decides how often it is held,
/// not the grid. The release is seen at the tick (once a second), so above ~60 fps the two grids are alike.
const FINE_GRID_FRAMES: u64 = 16;
const FINE_BELOW: u64 = 256;
/// A view (or window) that needed its next hold sooner than this after the last one ended has relapsed.
pub(super) const RELAPSE: u64 = 300;
/// The most a hold doubles; the caller's `max` caps it first with the shipped numbers.
const MAX_SHIFT: u32 = 8;
/// How long a page touched right after its making sits out the first time.
pub(super) const PROBATION: u64 = 600;
/// The first of the two probations (`first_probation`).
const FIRST_PROBATION: u64 = 120;
/// `30 << 5` = 960 frames: the longest an importer's demotions cool a page.
const SOFT_SHIFT: u32 = 5;

static PROBATIONS: AtomicU64 = AtomicU64::new(0);
static PROBATION_SECONDS: AtomicU64 = AtomicU64::new(0);
static PROBATION_BANS: AtomicU64 = AtomicU64::new(0);
static FORGIVEN: AtomicU64 = AtomicU64::new(0);
pub(super) static COLLATERAL_VIEWS: AtomicU64 = AtomicU64::new(0);
pub(super) static VIEW_RESETS: AtomicU64 = AtomicU64::new(0);

pub(super) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    switch(&ON, "VICTORY_COOLING_BACKOFF")
}

/// A default-on switch, read once.
fn switch(cell: &AtomicU8, var: &str) -> bool {
    match cell.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = std::env::var(var).map_or(true, |v| v.trim() != "0");
            cell.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// Untouched frames as a tile that take one strike back (`VICTORY_VRAM_TILES_STRIKE_FORGIVE`, default 600, `0` = never).
fn forgive_frames() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_STRIKE_FORGIVE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(600))
}

/// Frames of the first probation; `None` = there is only the long one (`VICTORY_COOLING_PROBATION=0`).
fn first_probation() -> Option<u64> {
    static N: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *N.get_or_init(|| first_probation_for(std::env::var("VICTORY_COOLING_PROBATION").ok().as_deref()))
}

fn first_probation_for(v: Option<&str>) -> Option<u64> {
    let n = v.and_then(|v| v.trim().parse().ok()).unwrap_or(FIRST_PROBATION);
    (n != 0 && n < PROBATION).then_some(n)
}

/// One hold of a view or a window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Episode {
    /// The frame it began.
    pub last: u64,
    /// The frame it ends.
    pub until: u64,
    /// Relapses in a row before it.
    pub repeats: u32,
}

/// The hold for something that must be held at `now` and was last held in `prev`.
pub(super) fn next(prev: Option<Episode>, now: u64, base: u64, max: u64) -> Episode {
    next_on_v3(fine_grid(), super::lease::cooling_lease_v3::enabled(), prev, now, base, max)
}

/// `VICTORY_COOLING_FINE_GRID` (default on, `=0` = off).
fn fine_grid() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    switch(&ON, "VICTORY_COOLING_FINE_GRID")
}

pub(super) fn next_on(fine: bool, prev: Option<Episode>, now: u64, base: u64, max: u64) -> Episode {
    next_on_v3(fine, false, prev, now, base, max)
}

/// Like [`next_on`], with prompt clean-expiry backoff resets when `v3` (`VICTORY_COOLING_LEASE_V3`)
/// is active: a view that survives one clean hold-length (`[64, 240]` frames) after expiry without
/// another fallback resets `repeats` to 0, while relapses inside that window still escalate.
pub(super) fn next_on_v3(fine: bool, v3: bool, prev: Option<Episode>, now: u64, base: u64, max: u64) -> Episode {
    let repeats = match prev {
        None => 0,
        Some(p) if now < p.until => return p,
        Some(p) => {
            let healthy = now - p.until.max(p.last).min(now);
            if v3 {
                let worth = p.until.saturating_sub(p.last).clamp(
                    super::lease::cooling_lease_v3::BACKOFF_RESET_MIN_FRAMES,
                    super::lease::cooling_lease_v3::BACKOFF_RESET_MAX_FRAMES,
                );
                if healthy >= worth { 0 } else { p.repeats.saturating_add(1) }
            } else {
                let worth = p.until.saturating_sub(p.last).max(RELAPSE);
                if healthy >= worth.saturating_mul(4) {
                    0
                } else if healthy >= worth {
                    p.repeats
                } else {
                    p.repeats.saturating_add(1)
                }
            }
        }
    };
    let hold = base.saturating_mul(1 << repeats.min(MAX_SHIFT)).min(max.max(base));
    let fine_below = super::super::pool_promote::cooling_slim_v2::fine_below(FINE_BELOW);
    let grid = if fine && hold < fine_below { FINE_GRID_FRAMES } else { GRID_FRAMES };
    let until = now.saturating_add(hold).checked_next_multiple_of(grid).unwrap_or(u64::MAX);
    Episode { last: now, until, repeats }
}

type Demoted<T> = Option<(TileEntry<T>, Vec<u64>)>;

/// A CPU touch demotes `key`, a tile since `born`. `fast`: it came within the fast-ban age. `(base, strikes)` = `fault_cooldown()`.
pub(super) fn cpu_touch<T>(
    reg: &mut TileRegistry<T>, key: PageKey, born: u64, now: u64, fast: bool, limits: (u64, u32),
) -> Demoted<T> {
    let first = if super::super::pool_promote::enabled() {
        super::super::pool_promote::first_probation_for(true, first_probation())
    } else {
        super::smooth::first_probation(first_probation())
    };
    let first = super::async_demote::first_probation(first);
    cpu_touch_with(reg, key, born, now, fast, limits, first)
}

fn cpu_touch_with<T>(
    reg: &mut TileRegistry<T>, key: PageKey, born: u64, now: u64, fast: bool, limits: (u64, u32), first: Option<u64>,
) -> Demoted<T> {
    let (smooth_limits, smooth_forgive) = super::smooth::fault_params(limits, forgive_frames());
    let ((base, strikes), forgive) = super::super::pool_promote::fault_cooling_params(smooth_limits, smooth_forgive);
    let had = reg.strikes_at(key, born, now, 0);
    let had_now = reg.strikes_at(key, born, now, forgive);
    if had_now < had {
        FORGIVEN.fetch_add(1, Relaxed);
    }
    // No strikes allowed at all (`VICTORY_VRAM_TILES_FAULT_STRIKES=0`): the plain rule bans at once.
    if fast && strikes != 0 {
        let long = PROBATION.max(base);
        let (entry, aliases, banned) = match first {
            Some(first) => reg.demote_page_graded(key, born, now, (first.max(base), long), strikes, forgive)?,
            None => reg.demote_page_probation(key, born, now, long, strikes, forgive)?,
        };
        let cell = match banned {
            true => &PROBATION_BANS,
            false if first.is_some() && had_now != 0 => &PROBATION_SECONDS,
            false => &PROBATIONS,
        };
        cell.fetch_add(1, Relaxed);
        return Some((entry, aliases));
    }
    reg.demote_page_backoff(key, born, now, Backoff { base, max_strikes: strikes, max_shift: 16, forgive })
}

/// A host import or a texture maker needs the memory of `key`.
pub(super) fn importer<T>(reg: &mut TileRegistry<T>, key: PageKey, born: u64, now: u64) -> Demoted<T> {
    let b = Backoff { base: 30, max_strikes: u32::MAX, max_shift: SOFT_SHIFT, forgive: forgive_frames() };
    reg.demote_page_soft(key, born, now, b)
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("fine_grid", u64::from(fine_grid())),
        ("probations", PROBATIONS.load(Relaxed)),
        ("probation_seconds", PROBATION_SECONDS.load(Relaxed)),
        ("probation_bans", PROBATION_BANS.load(Relaxed)),
        ("strikes_forgiven", FORGIVEN.load(Relaxed)),
        ("collateral_views", COLLATERAL_VIEWS.load(Relaxed)),
        ("view_resets", VIEW_RESETS.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.backoff.{name}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_backoff_tests.rs"]
mod tests;
