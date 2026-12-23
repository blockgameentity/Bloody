//! Why a view is mixed, and how long its tiles must stay on the host because of it.
//!
//! `keep_whole` demotes every live tile of a view that has a host-banned or cooling page (a shared
//! 64 KiB boundary page the CPU wrote to). Those tiles used to be demoted with `MixedCooldown`: a
//! strike per demotion, cooldown `30 << strike` frames, no limit. A tile that was only collateral
//! then cooled for longer than the page that caused it, and every other view over it became mixed
//! in turn: the cooling spread from view to view and never decayed (w90/w92: 327-346 mixed views,
//! 10-12k demotions, 21-25k promotions; the 6 MiB `CS_Primary_GatherCopy` UAV was one of them,
//! `first_gap` = the boundary page of its unaligned start).
//!
//! With `VICTORY_VRAM_TILES_MIXED_HOLD` (default on, `=0` = old) collateral tiles cool until the
//! causing page's own cooldown ends, so the cooling cannot outlast its cause and does not grow.
//! A page that is banned for good is a cause with no end: its view's tiles hold for
//! [`PERMANENT_HOLD_FRAMES`] frames (no strike), then the view is tried again.

use std::sync::OnceLock;

use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{PageKey, TileRegistry};

use super::REG;

/// How a range stands against the tile books' permanent host bans (`host_pages`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exclusion {
    /// No granule of the range is banned.
    Clear,
    /// Only the range's first and/or last granule is banned, and each is shared with bytes outside the range (`n` of them):
    /// the neighbour's CPU writes put the ban there, not the range's own bytes. Reported only when the caller allows it.
    EdgeOnly(u64),
    /// A granule that is banned for good and lies inside the range (or an edge granule the caller does not allow): its first address.
    Banned(u64),
}

/// The ban census of `[start, start + len)` over `banned(granule address)`. With `edge_ok`, a banned granule that is the range's first
/// or last and is not wholly inside it (`[g, g + 64 KiB)` reaches outside `[start, end)`) is an edge shared with a neighbour: the
/// shadow traps whole 4 KiB pages inside the range and compares the bytes of its two edges, so a CPU neighbour on that granule
/// is not a CPU writer of the range (w226/w228: 12,600,000 bytes at `0x7355100000`, its tail granule `0x7355d00000` shared with the
/// title's per-frame hair constants, banned; the shadow was refused for the whole run as `Excluded`).
pub(crate) fn exclusion_with(start: u64, len: u64, edge_ok: bool, mut banned: impl FnMut(u64) -> bool) -> Exclusion {
    let end = start.saturating_add(len);
    let (lo, hi) = (start & !(GRANULE - 1), end.saturating_add(GRANULE - 1) & !(GRANULE - 1));
    let (mut edges, mut g) = (0, lo / GRANULE);
    while g < hi / GRANULE {
        let va = g * GRANULE;
        if banned(va) {
            let shared = va < start || va + GRANULE > end;
            if edge_ok && shared && (va == lo || g + 1 == hi / GRANULE) {
                edges += 1;
            } else {
                return Exclusion::Banned(va);
            }
        }
        g += 1;
    }
    if edges == 0 { Exclusion::Clear } else { Exclusion::EdgeOnly(edges) }
}

/// [`exclusion_with`] over the live books: a granule is banned when its backing page is in `host_pages`.
pub(crate) fn range_exclusion(start: u64, len: u64, edge_ok: bool) -> Exclusion {
    let _tag = super::reglock::tag(super::reglock::Site::Cause);
    let reg = REG.lock_for(super::remap_fast::Inflight::None);
    exclusion_with(start, len, edge_ok, |va| {
        super::super::run_at(va).is_some_and(|run| reg.is_host((run.backing, (run.offset + (va - run.va)) / GRANULE)))
    })
}


/// Whether the shadow screen counts only pages the CPU struck (default; `VICTORY_VRAM_SHADOW_SCREEN_STRUCK=0` = every
/// cooling page, the old census). A mixed view's collateral demotion cools every tile of the view, so the old census
/// saw a GPU buffer that was only *mixed* as CPU-written (`CpuWritten { granules: 24, hostile: 24 }`, w134).
fn struck_only() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("VICTORY_VRAM_SHADOW_SCREEN_STRUCK").is_none_or(|v| v != "0"))
}

/// What the tile books say the CPU does to the 64 KiB granules of `[start, start + len)`:
/// `(granules, excluded, hostile, collateral)`. `excluded` = never tiles (a root table, a texture source:
/// `exclude_host_range`), `hostile` = host-banned or cooling after a CPU touch (a seam page is neither), `collateral` =
/// cooling only because a mixed view demoted it (counted as hostile when `VICTORY_VRAM_SHADOW_SCREEN_STRUCK=0`). A granule
/// counts once. A shadow screen (`vram_shadow/screen.rs`) refuses a range with too many hostile.
pub(crate) fn cpu_census(start: u64, len: u64) -> (u64, u64, u64, u64) {
    let _tag = super::reglock::tag(super::reglock::Site::Cause);
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    let now = crate::frame::current();
    let struck_only = struck_only();
    let reg = REG.lock_for(super::remap_fast::Inflight::None);
    let (mut granules, mut excluded, mut hostile, mut collateral) = (0, 0, 0, 0);
    let mut va = lo;
    while va < hi {
        granules += 1;
        if reg.is_va_excluded(va) {
            excluded += 1;
        } else if let Some(run) = super::super::run_at(va).filter(|r| r.fd >= 0 && r.va + r.len >= va + GRANULE) {
            let key = (run.backing, (run.offset + (va - run.va)) / GRANULE);
            if reg.is_cpu_hostile(key, now) || !struck_only && reg.is_host_or_cooling(key, now) {
                hostile += 1;
            } else if reg.is_host_or_cooling(key, now) {
                collateral += 1;
            }
        }
        va += GRANULE;
    }
    (granules, excluded, hostile, collateral)
}

/// `[granules, tiles, banned, cooling]` of `[start, start + len)`: how much of a view keeps it on the host (`placement-kernel|`).
pub(crate) fn granule_census(start: u64, len: u64) -> [u64; 4] {
    let _tag = super::reglock::tag(super::reglock::Site::Cause);
    let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    let now = crate::frame::current();
    let reg = REG.lock_for(super::remap_fast::Inflight::None);
    let mut out = [0; 4];
    let mut va = start & !(GRANULE - 1);
    while va < hi {
        out[0] += 1;
        if reg.owner(va).is_some() {
            out[1] += 1;
        } else if let Some(run) = super::super::run_at(va).filter(|r| r.fd >= 0 && r.va + r.len >= va + GRANULE) {
            let key = (run.backing, (run.offset + (va - run.va)) / GRANULE);
            if reg.is_host(key) {
                out[2] += 1;
            } else if reg.is_host_or_cooling(key, now) {
                out[3] += 1;
            }
        }
        va += GRANULE;
    }
    out
}

/// Frames a view's tiles stay on the host when its cause never expires (a permanently banned page).
pub(super) const PERMANENT_HOLD_FRAMES: u64 = 240;

pub(super) fn hold_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_VRAM_TILES_MIXED_HOLD").is_some_and(|v| v == "0"))
}

/// What keeps a view's uncovered pages from being tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Cause {
    /// Nothing the cooldowns explain (excluded, pinned, no memfd run...): the old policy applies.
    Other,
    /// Cooling pages only; the last one ends at this frame.
    Until(u64),
    /// The same, and the CPU is behind none of them: they cool for another view's sake or an importer's (`vram_tiles_backoff.rs`).
    Collateral(u64),
    /// At least one page is banned for good.
    Permanent,
}

/// `cause` and what keeps the uncovered page `key` off the tiles. `split`: tell collateral from the CPU (else all of it is `Until`).
pub(super) fn fold<T>(cause: Cause, reg: &TileRegistry<T>, key: PageKey, now: u64, split: bool) -> Cause {
    if reg.is_host(key) {
        return Cause::Permanent;
    }
    let Some(until) = reg.cooldown_until(key).filter(|&u| now < u) else { return cause };
    let collateral = split && !reg.is_struck_at(key, now);
    match cause {
        Cause::Permanent => cause,
        Cause::Until(u) => Cause::Until(u.max(until)),
        Cause::Collateral(u) if collateral => Cause::Collateral(u.max(until)),
        Cause::Collateral(u) => Cause::Until(u.max(until)),
        Cause::Other if collateral => Cause::Collateral(until),
        Cause::Other => Cause::Until(until),
    }
}

/// The cause of every uncovered page of `[start, start + len)` folded into one.
pub(super) fn of_view(start: u64, len: u64) -> Cause {
    let _tag = super::reglock::tag(super::reglock::Site::Cause);
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    let now = crate::frame::current();
    let reg = REG.lock_for(super::remap_fast::Inflight::None);
    let mut cause = Cause::Other;
    let mut va = lo;
    while va < hi {
        if reg.owner(va).is_none() {
            let Some(run) = super::super::run_at(va).filter(|r| r.fd >= 0 && r.va + r.len >= va + GRANULE) else {
                return Cause::Other;
            };
            let key = (run.backing, (run.offset + (va - run.va)) / GRANULE);
            cause = fold(cause, &reg, key, now, super::backoff::enabled());
            if cause == Cause::Permanent {
                return cause;
            }
        }
        va += GRANULE;
    }
    cause
}

/// The frame until which the tiles of a mixed view with this cause stay on the host.
pub(super) fn hold_until(cause: Cause, now: u64) -> Option<u64> {
    match cause {
        Cause::Other => None,
        Cause::Until(u) | Cause::Collateral(u) => Some(u),
        Cause::Permanent => Some(now.saturating_add(PERMANENT_HOLD_FRAMES)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_census_counts_excluded_granules_once_and_unbacked_ones_as_neither() {
        // An address range nothing else in the test binary touches: 3 of 8 granules are excluded (root tables), none is backed.
        let base = 0x7cc0_0000_0000u64;
        REG.lock().exclude_va_range(base + 2 * GRANULE, 3 * GRANULE);
        assert_eq!(cpu_census(base, 8 * GRANULE), (8, 3, 0, 0));
        // An unaligned view touches one granule more at each end.
        assert_eq!(cpu_census(base + 0x100, 8 * GRANULE), (9, 3, 0, 0));
        assert_eq!(cpu_census(base, 0), (0, 0, 0, 0));
    }

    #[test]
    fn a_page_the_cpu_struck_is_told_from_one_that_cools_for_another() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        let (struck, held, banned, free) = ((1, 0), (1, 1), (1, 2), (1, 3));
        for (k, va) in [(struck, 0x10_0000), (held, 0x20_0000), (banned, 0x30_0000)] {
            reg.insert_tile(k, 0, &[va], false);
        }
        reg.demote_page_cooldown(struck, 10, 30, 3, false);
        reg.mark_cpu_struck(struck); // as `demote_entry` does after a CPU touch
        reg.demote_page_hold(held, 500);
        reg.demote_page_cooldown(banned, 10, 30, 0, false);
        let of = |keys: &[PageKey], now, split| keys.iter().fold(Cause::Other, |c, &k| fold(c, &reg, k, now, split));
        assert_eq!(of(&[held], 20, true), Cause::Collateral(500));
        assert_eq!(of(&[struck], 20, true), Cause::Until(40));
        // One page of the CPU's makes the view the CPU's, in either order, and the longest hold counts.
        assert_eq!(of(&[held, struck], 20, true), Cause::Until(500));
        assert_eq!(of(&[struck, held], 20, true), Cause::Until(500));
        // The strike is over, the page is held on for a view: nobody writes it now.
        assert_eq!(of(&[struck, held], 60, true), Cause::Collateral(500));
        assert_eq!(of(&[held, banned], 20, true), Cause::Permanent);
        assert_eq!(of(&[free], 20, true), Cause::Other);
        // Without the split everything that cools is `Until`, as before.
        assert_eq!(of(&[held], 20, false), Cause::Until(500));
        assert_eq!(hold_until(Cause::Collateral(500), 20), Some(500));
    }

    #[test]
    fn hold_never_outlasts_a_temporary_cause_and_is_bounded_for_a_permanent_one() {
        assert_eq!(hold_until(Cause::Other, 10), None);
        assert_eq!(hold_until(Cause::Until(55), 10), Some(55));
        assert_eq!(hold_until(Cause::Permanent, 10), Some(10 + PERMANENT_HOLD_FRAMES));
        assert_eq!(hold_until(Cause::Permanent, u64::MAX), Some(u64::MAX));
    }
}
