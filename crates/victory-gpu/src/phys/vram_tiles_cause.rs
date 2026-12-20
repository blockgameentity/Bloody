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

use super::REG;

/// Whether a page of `[start, start + len)` is banned from tiles for good (a texture's source memory, a
/// descriptor table: `exclude_host_range`). A shadow never covers one.
pub(crate) fn range_excluded(start: u64, len: u64) -> bool {
    let _tag = super::reglock::tag(super::reglock::Site::Cause);
    let (lo, hi) = (start & !(GRANULE - 1), start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1));
    let reg = REG.lock();
    (lo / GRANULE..hi / GRANULE).any(|g| {
        let va = g * GRANULE;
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
    let reg = REG.lock();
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
    /// At least one page is banned for good.
    Permanent,
}

/// The cause of every uncovered page of `[start, start + len)` folded into one.
pub(super) fn of_view(start: u64, len: u64) -> Cause {
    let _tag = super::reglock::tag(super::reglock::Site::Cause);
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    let now = crate::frame::current();
    let reg = REG.lock();
    let mut cause = Cause::Other;
    let mut va = lo;
    while va < hi {
        if reg.owner(va).is_none() {
            let Some(run) = super::super::run_at(va).filter(|r| r.fd >= 0 && r.va + r.len >= va + GRANULE) else {
                return Cause::Other;
            };
            let key = (run.backing, (run.offset + (va - run.va)) / GRANULE);
            if reg.is_host(key) {
                return Cause::Permanent;
            }
            if let Some(until) = reg.cooldown_until(key).filter(|&u| now < u) {
                cause = match cause {
                    Cause::Until(u) => Cause::Until(u.max(until)),
                    _ => Cause::Until(until),
                };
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
        Cause::Until(u) => Some(u),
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
    fn hold_never_outlasts_a_temporary_cause_and_is_bounded_for_a_permanent_one() {
        assert_eq!(hold_until(Cause::Other, 10), None);
        assert_eq!(hold_until(Cause::Until(55), 10), Some(55));
        assert_eq!(hold_until(Cause::Permanent, 10), Some(10 + PERMANENT_HOLD_FRAMES));
        assert_eq!(hold_until(Cause::Permanent, u64::MAX), Some(u64::MAX));
    }
}
