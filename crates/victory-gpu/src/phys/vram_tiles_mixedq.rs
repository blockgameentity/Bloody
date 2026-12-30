//! Mixed-view quarantine (`VICTORY_MIXED_QUARANTINE`, default on, `=0` = the old behaviour): after `keep_whole` had to demote a view, its pages
//! stay off the tiles for a bounded time, so the promoter does not make them tiles again just for the next stamp to demote them again.
//!
//! **Why (w231, `docs/status/stamp-stalls-2026-12-21.md`).** 707 synchronous fallback demotions cost the job threads 5.97 s; 261 of them were views
//! that had been demoted before (`keep_whole.fallback_repeat_views`), and 77 % of the run's demotions were collateral of a mixed view: promoted
//! (an upload), then taken back (a gate wait, a readback). A view is mixed because one of its pages is cooling or banned (the seam page it shares with
//! a neighbour the CPU writes). The demotion already cools the view's tiles, but only until the cause's own cooldown ends (or 240 frames for a
//! banned page): then the promoter promotes the whole view again, the CPU writes the seam page again, and the view is mixed again.
//! (`vram_tiles_hot_quarantine.rs` is the same idea for the neighbours of a faulted page, but only with `VICTORY_VRAM_PROMOTE_HOT=1`.)
//!
//! **The rule.** The fallback of a view quarantines **all** of its pages (`TileRegistry::quarantine_pages`): until `now + hold`, where `hold` is
//! `base` (`VICTORY_MIXED_QUARANTINE_FRAMES`, 600) for a view not seen before, `base << repeats` (at most `<< 4`, 9600) for a view demoted again, and at least twice
//! the gap since its last demotion (a view that relapses every `g` frames is held through the next relapse), never more than `max`
//! (`VICTORY_MIXED_QUARANTINE_MAX_FRAMES`, 19200) before it is rounded up to a 64-frame grid and never shorter than the cause's own hold. Its tiles are demoted with
//! a hold until then (`MixedHold`, no strike) and its other pages get the same cooldown, **all expiring together**: a cause page that cooled
//! shorter than the rest would be promoted alone and make the view mixed again. Every promotion path already refuses a cooling page.
//!
//! **Since 2026-12-23 that is the rule of `VICTORY_COOLING_BACKOFF=0` only.** By default `vram_tiles_backoff.rs` plans the hold: a first one is
//! 60 frames, only a relapse doubles it, and a view that is mixed for another view's sake waits for that one and is not remembered. In
//! w237 these holds were most of the 235 MB a frame of `cooling` reads: 910 views held 600 frames or more, 153 of them ever mixed again.
//! `VICTORY_MIXED_QUARANTINE_FRAMES` / `_MAX_FRAMES` set the first hold and the cap of either rule.
//! **Since 2026-12-24** a hold also ends when nobody uses the views it is for: `vram_tiles_lease.rs` (`VICTORY_QUARANTINE_LEASE`).
//!
//! **What does not change.** What the GPU reads: a quarantined page is a host page, which is what the demotion made it. The view is the unit:
//! pages of a view never demoted by the fallback are never held (a test proves a never-mixed view loses no promotion). Memory is bounded: a
//! direct-mapped table of [`SLOTS`] views here, at most `VICTORY_MIXED_QUARANTINE_PAGES` (32768) pages in the registry (a page over the cap is
//! not held, i.e. the old behaviour), swept as holds end. No bytes are kept twice. Deterministic: frames, the view and the call order.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::PageKey;

use super::backoff::{self, Episode};
use super::cause::Cause;
use super::reglock::Registry;

/// Views remembered (direct-mapped by hash: a collision forgets the older view).
pub(super) const SLOTS: usize = 1024;
use super::backoff::GRID_FRAMES;
/// The most a hold doubles: `base << 4`.
const MAX_SHIFT: u32 = 4;

static ADDED: AtomicU64 = AtomicU64::new(0);
static WITHHELD: AtomicU64 = AtomicU64::new(0);
static EXPIRED: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicU64 = AtomicU64::new(0);
static VIEWS: AtomicU64 = AtomicU64::new(0);
static RELAPSE_ACTIVE: AtomicU64 = AtomicU64::new(0);
static RELAPSE_EXPIRED: AtomicU64 = AtomicU64::new(0);
static TOO_LARGE: AtomicU64 = AtomicU64::new(0);

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MIXED_QUARANTINE").map_or(true, |v| v.trim() != "0"))
}

/// The first hold with the backoff, and the first hold of a view that can never be whole (and of every view without it).
const FIRST_HOLD: u64 = 60;
const LONG_HOLD: u64 = 600;

fn base_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_u64("VICTORY_MIXED_QUARANTINE_FRAMES", if backoff::enabled() { FIRST_HOLD } else { LONG_HOLD }))
}

fn max_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_u64("VICTORY_MIXED_QUARANTINE_MAX_FRAMES", 19_200).max(base_frames()))
}

fn max_pages() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| env_u64("VICTORY_MIXED_QUARANTINE_PAGES", 32_768) as usize)
}

/// What the table remembers of a view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Seen {
    pub hash: u64,
    /// The frame of its last fallback demotion.
    pub last: u64,
    /// Fallbacks before that one.
    pub repeats: u32,
    /// The frame its last quarantine ends.
    pub until: u64,
}

const EMPTY: Seen = Seen { hash: 0, last: 0, repeats: 0, until: 0 };
static TABLE: Mutex<[Seen; SLOTS]> = Mutex::new([EMPTY; SLOTS]);

pub(super) fn view_hash(start: u64, len: u64) -> u64 {
    (start.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ len.wrapping_mul(0xA076_1D64_78BD_642F)).rotate_left(31) | 1
}

fn slot_of(hash: u64) -> usize {
    (hash >> 24) as usize % SLOTS
}

/// The frame a quarantine begun at `now` ends, and the repeat count after it: `prev` is the view's last entry (`None` = not seen).
pub(super) fn plan(prev: Option<Seen>, now: u64, base: u64, max: u64) -> (u64, u32) {
    let (repeats, gap) = prev.map_or((0, 0), |p| (p.repeats.saturating_add(1), now.saturating_sub(p.last)));
    let hold = (base << repeats.min(MAX_SHIFT)).max(gap.saturating_mul(2)).min(max.max(base));
    (now.saturating_add(hold).checked_next_multiple_of(GRID_FRAMES).unwrap_or(u64::MAX), repeats)
}

/// [`plan`] with the backoff: the view's entry after a fallback at `now`. `permanent`: a page of it is banned, so it will be mixed
/// again whenever its other pages are tiles; it starts at [`LONG_HOLD`] (capped under `VICTORY_COOLING_LEASE_V3`).
pub(super) fn plan_backoff(prev: Option<Seen>, now: u64, base: u64, max: u64, permanent: bool) -> (u64, u64, u32) {
    let prev = prev.map(|p| Episode { last: p.last, until: p.until, repeats: p.repeats });
    let v3 = super::lease::cooling_lease_v3::enabled();
    let eff_base = if permanent && !v3 {
        base.max(LONG_HOLD)
    } else if permanent {
        base.max(super::lease::cooling_lease_v3::PERMANENT_CLEAN_HOLD_FRAMES)
    } else {
        base
    };
    let e = backoff::next(prev, now, eff_base, max);
    if prev.is_some_and(|p| p.repeats != 0) && e.repeats == 0 {
        backoff::VIEW_RESETS.fetch_add(1, Relaxed);
        if v3 {
            super::lease::cooling_lease_v3::note_backoff_reset();
        }
    }
    (e.last, e.until, e.repeats)
}

/// `VICTORY_MIXED_QUARANTINE_REPEAT_ONLY=1` (default off): a view's first fallback is only remembered; its pages are held from the
/// second on. 149 of w232's 607 fallbacks repeated a view, and every first hold lasts `base` frames whether the view comes back or not.
fn repeat_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MIXED_QUARANTINE_REPEAT_ONLY").is_ok_and(|v| v.trim() == "1"))
}

/// Books a fallback of the view `hash` at `now` in its slot: the view's previous entry and, unless the view is only to be
/// remembered (`repeat_only` and not seen), the frame its quarantine ends. `cause`: with the backoff, else `None`.
fn book(
    slot: &mut Seen, hash: u64, now: u64, (base, max): (u64, u64), cause_hold: Option<u64>, repeat_only: bool, cause: Option<Cause>,
) -> (Option<Seen>, Option<u64>) {
    let prev = (slot.hash == hash).then_some(*slot);
    if repeat_only && prev.is_none() {
        *slot = Seen { hash, last: now, repeats: 0, until: 0 };
        return (None, None);
    }
    let (last, until, repeats) = match cause {
        Some(cause) => plan_backoff(prev, now, base, max, cause == Cause::Permanent),
        None => {
            let (until, repeats) = plan(prev, now, base, max);
            (now, until, repeats)
        }
    };
    let until = until.max(cause_hold.unwrap_or(0));
    *slot = Seen { hash, last, repeats, until };
    (prev, Some(until))
}

/// A view's quarantine: its pages' keys and when it ends.
pub(super) struct Quarantine {
    pub until: u64,
    /// When the tiles' own hold would have ended (the cause's, else `now`): what `withheld` counts from.
    pub base: u64,
    pub keys: Vec<PageKey>,
    /// The pages of `keys` that belong to other views, taken along (`vram_tiles_lease.rs`).
    pub joined: Vec<PageKey>,
    /// Under `VICTORY_COOLING_LEASE_V3`: capped hold for clean non-tile, non-faulted pages so they
    /// are never locked into a long collateral quarantine alongside a faulted/banned seam page.
    pub clean_until: Option<u64>,
}

impl Quarantine {
    /// Adds the tiles among the joined pages to `keys`, the tiles the view itself covers.
    pub(super) fn join_into(&self, reg: &Registry, keys: &mut Vec<PageKey>) {
        if !self.joined.is_empty() {
            keys.extend(self.joined.iter().copied().filter(|&k| reg.get(k).is_some()));
            keys.sort_unstable();
            keys.dedup();
        }
    }
}

/// The tile page an address shows whole now, by the XMem books.
pub(super) fn key_at(va: u64) -> Option<PageKey> {
    let run = super::super::run_at(va).filter(|r| r.fd >= 0 && r.va <= va && r.va + r.len >= va + GRANULE)?;
    Some((run.backing, (run.offset + (va - run.va)) / GRANULE))
}

/// The tile pages behind the granules of `[start, start + len)` (`key_of` = the XMem books' answer for a granule address).
pub(super) fn keys_of(start: u64, len: u64, key_of: impl Fn(u64) -> Option<PageKey>) -> Vec<PageKey> {
    let (lo, hi) = (start & !(GRANULE - 1), start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1));
    let mut keys: Vec<PageKey> = (lo / GRANULE..hi / GRANULE).filter_map(|g| key_of(g * GRANULE)).collect();
    keys.sort_unstable();
    keys.dedup();
    keys
}

/// The fallback demotion of `[start, start + len)` at `now`, whose tiles would otherwise hold until `cause_hold`: records the view and
/// returns its quarantine (`None`: off, a view too big for the book, or a first fallback under `REPEAT_ONLY`).
pub(super) fn admit(start: u64, len: u64, cause: Cause, cause_hold: Option<u64>, now: u64) -> Option<Quarantine> {
    if !enabled() || !super::fast::fast_enabled() || len == 0 || len / GRANULE + 2 > max_pages() as u64 {
        if enabled() && super::fast::fast_enabled() && len != 0 {
            TOO_LARGE.fetch_add(1, Relaxed);
        }
        return None;
    }
    let v3 = super::lease::cooling_lease_v3::enabled();
    let until = match cause {
        // Mixed only while a page cools for somebody else: it waits for that page, all its pages together, and is not a view that
        // relapses. A hold of its own would make the next view over its pages mixed, and that one the next.
        Cause::Collateral(until) if backoff::enabled() => {
            backoff::COLLATERAL_VIEWS.fetch_add(1, Relaxed);
            if crate::phys::pcie_slim_v3::enabled() {
                crate::phys::pcie_slim_v3::note_cool_collateral(until.saturating_sub(now));
            }
            let capped = if v3 {
                super::lease::cooling_lease_v3::cap_admit_hold(
                    super::lease::cooling_lease_v3::AdmitKind::Collateral,
                    until,
                    Some(until),
                    now,
                )
            } else {
                until
            };
            let capped = super::async_demote::cap_collateral_hold(capped, now);
            super::super::pool_promote::cooling_slim_v2::cap_collateral(capped, now)
        }
        _ => {
            let hash = view_hash(start, len);
            let split = backoff::enabled().then_some(cause);
            let raw_base = super::async_demote::mixedq_first_hold(super::super::pool_promote::cooling_base_frames(base_frames()));
            let raw_max = if matches!(cause, Cause::Until(_)) {
                super::super::pool_promote::cooling_slim_v2::until_max_frames(max_frames())
            } else {
                max_frames()
            };
            let raw_max = if v3 {
                let cap = match cause {
                    Cause::Other => super::lease::cooling_lease_v3::OTHER_MAX_HOLD_FRAMES,
                    Cause::Until(_) => super::lease::cooling_lease_v3::ROOT_MAX_HOLD_FRAMES,
                    Cause::Permanent => super::lease::cooling_lease_v3::PERMANENT_CLEAN_HOLD_FRAMES,
                    Cause::Collateral(_) => super::lease::cooling_lease_v3::COLLATERAL_MAX_HOLD_FRAMES,
                };
                raw_max.min(cap)
            } else {
                raw_max
            };
            let (base, max, v2_capped) = if super::seam::adapt_v2_active() && matches!(cause, Cause::Until(_)) {
                (super::seam::v2_quarantine_first().min(raw_base), super::seam::v2_quarantine_max().min(raw_max), true)
            } else {
                (raw_base, raw_max, false)
            };
            let mut table = TABLE.lock();
            let slot = &mut table[slot_of(hash)];
            let prev_snapshot = (slot.hash == hash).then_some(*slot);
            let (prev, until) = book(slot, hash, now, (base, max), cause_hold, repeat_only(), split);
            drop(table);
            let mut until = until?;
            if v3 {
                let kind = match cause {
                    Cause::Collateral(_) => super::lease::cooling_lease_v3::AdmitKind::Collateral,
                    Cause::Until(_) => super::lease::cooling_lease_v3::AdmitKind::Until,
                    Cause::Other => super::lease::cooling_lease_v3::AdmitKind::Other,
                    Cause::Permanent => super::lease::cooling_lease_v3::AdmitKind::Permanent,
                };
                let v3_until = super::lease::cooling_lease_v3::cap_admit_hold(kind, until, cause_hold, now);
                if v3_until < until {
                    until = v3_until;
                    let mut table = TABLE.lock();
                    let slot = &mut table[slot_of(hash)];
                    if slot.hash == hash {
                        slot.until = v3_until;
                    }
                }
            }
            if matches!(cause, Cause::Until(_))
                && let Some(ch) = cause_hold
            {
                let slim_until = super::super::pool_promote::cooling_slim_v2::cap_until(until, ch);
                if slim_until < until {
                    until = slim_until;
                    let mut table = TABLE.lock();
                    let slot = &mut table[slot_of(hash)];
                    if slot.hash == hash {
                        slot.until = slim_until;
                    }
                }
            }
            if crate::phys::pcie_slim_v3::enabled()
                && matches!(cause, Cause::Until(_))
                && let Some(ch) = cause_hold
            {
                let (capped, saved) = crate::phys::pcie_slim_v3::cap_until_hold(until, ch);
                if saved != 0 {
                    until = capped;
                    let mut table = TABLE.lock();
                    let slot = &mut table[slot_of(hash)];
                    if slot.hash == hash {
                        slot.until = capped;
                    }
                    drop(table);
                    crate::phys::pcie_slim_v3::note_cool_capped(saved);
                }
            }
            if v2_capped {
                let un_capped = match split {
                    Some(_) => backoff::next(
                        prev_snapshot.map(|p| Episode { last: p.last, until: p.until, repeats: p.repeats }),
                        now,
                        raw_base,
                        raw_max,
                    )
                    .until,
                    None => plan(prev_snapshot, now, raw_base, raw_max).0,
                };
                if un_capped.max(cause_hold.unwrap_or(0)) > until {
                    super::seam::note_v2_cool_cap();
                }
            }
            VIEWS.fetch_add(1, Relaxed);
            if let Some(p) = prev {
                let cell = if p.until > now { &RELAPSE_ACTIVE } else { &RELAPSE_EXPIRED };
                cell.fetch_add(1, Relaxed);
            }
            until
        }
    };
    let clean_until = v3.then(|| super::lease::cooling_lease_v3::clean_sibling_cap(until, now));
    let mut keys = keys_of(start, len, key_at);
    let lease = super::lease::frames();
    if lease == 0 {
        return Some(Quarantine { until, base: cause_hold.unwrap_or(now).min(until), keys, joined: Vec::new(), clean_until });
    }
    // The hold is the view's: a tile of it that is let go early has nothing else to wait for (`base` = now).
    let root = !matches!(cause, Cause::Collateral(_));
    let join_limit = super::super::pool_promote::cooling_slim_v2::join_page_limit_for(
        super::super::pool_promote::cooling_slim_v2::enabled(),
        super::lease::join_enabled(),
        root,
    );
    if !root && super::lease::join_enabled() && super::super::pool_promote::cooling_slim_v2::enabled() {
        super::super::pool_promote::cooling_slim_v2::note_join_collateral_blocked();
    }
    let joined = super::lease::LEASES.admit(start, len, &keys, until, root, now, (lease, join_limit != 0));
    keys.extend_from_slice(&joined);
    Some(Quarantine { until, base: now, keys, joined, clean_until })
}

/// The hold the view's tiles are demoted with: the longer of the cause's and the quarantine's.
pub(super) fn hold(cause_hold: Option<u64>, q: Option<&Quarantine>) -> Option<u64> {
    match q {
        Some(q) => Some(q.until.max(cause_hold.unwrap_or(0))),
        None => cause_hold,
    }
}

/// Generic core of [`record`]: splits clean non-tile, non-faulted pages onto `q.clean_until`
/// while preserving `q.until` for live tiles (matching `demote_mixed_range`'s `MixedHold`) and
/// faulted/struck/own-cooling pages.
pub(super) fn record_with<T>(reg: &mut victory_devmem::vram_tiles::TileRegistry<T>, q: &Quarantine, now: u64, cap: usize) -> usize {
    match q.clean_until {
        Some(cu) if cu < q.until => {
            let saved = q.until - cu;
            let mut n = 0;
            for &k in &q.keys {
                if reg.is_host(k) {
                    continue;
                }
                let keep_full = reg.get(k).is_some() || reg.is_struck_at(k, now) || reg.own_cooldown(k, now) > now;
                let page_until = if keep_full { q.until } else { cu };
                let a = reg.quarantine_pages(&[k], page_until, q.base, now, cap);
                if a != 0 && !keep_full {
                    super::lease::cooling_lease_v3::note_clean_page_rescued(saved);
                }
                n += a;
            }
            n
        }
        _ => reg.quarantine_pages(&q.keys, q.until, q.base, now, cap),
    }
}

/// Records the quarantine in the registry (under the caller's `REG` scope: the demotion's first lookup).
/// Under `VICTORY_COOLING_LEASE_V3`, clean non-tile, non-faulted pages are capped to `q.clean_until`
/// instead of inheriting the full hold of a faulted/banned seam page; live tiles keep `q.until` so
/// `host_cooldowns` stays in sync with `quarantine.pages` for `shorten_quarantine`.
pub(super) fn record(reg: &mut Registry, q: &Quarantine) {
    let added = record_with(reg, q, crate::frame::current(), max_pages());
    ADDED.fetch_add(added as u64, Relaxed);
    ACTIVE.store(reg.quarantine_len() as u64, Relaxed);
}

/// `is_host_or_cooling` for a promotion path, counting a refusal that only the quarantine explains (once per page and episode).
#[inline]
pub(super) fn cooling(reg: &Registry, key: PageKey, now: u64) -> bool {
    let cooling = reg.is_host_or_cooling(key, now);
    if cooling && reg.quarantine_len() != 0 && reg.note_withheld(key, now) {
        WITHHELD.fetch_add(1, Relaxed);
    }
    cooling
}

/// The tick's cooldown sweep: ends the quarantines that are over, then `has_expired_cooldown`. `freed`: [`leases`] gave a page back.
pub(super) fn expire(reg: &mut Registry, now: u64, freed: bool) -> bool {
    let n = reg.sweep_quarantine(now);
    EXPIRED.fetch_add(n as u64, Relaxed);
    if n != 0 || freed {
        ACTIVE.store(reg.quarantine_len() as u64, Relaxed);
    }
    reg.has_expired_cooldown(now) || freed
}

/// The tick's sweep of the view leases, before [`expire`] and outside `REG` (it takes it in short steps).
pub(super) fn leases(now: u64) -> bool {
    let freed = super::lease::tick(now, max_pages());
    super::cooling_stats::probe(now);
    freed
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("added", ADDED.load(Relaxed)),
        ("withheld", WITHHELD.load(Relaxed)),
        ("expired", EXPIRED.load(Relaxed)),
        ("active", ACTIVE.load(Relaxed)),
        ("views", VIEWS.load(Relaxed)),
        ("relapse_active", RELAPSE_ACTIVE.load(Relaxed)),
        ("relapse_expired", RELAPSE_EXPIRED.load(Relaxed)),
        ("too_large", TOO_LARGE.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.quarantine.{name}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_mixedq_tests.rs"]
mod tests;
