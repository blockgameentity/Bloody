//! What keeps a view off the tiles: the check `keep_whole` makes before it promotes a gap, and the breakdown of the census' `cooling`.
//!
//! **Promotions that could not help (`VICTORY_KEEP_WHOLE_PRECHECK`, default on, `=0` = promote first).** `keep_whole` met a mixed view by
//! promoting its gap and demoting the whole view when it was still mixed. The promoter skips a page it must not take (cooling, banned,
//! excluded, no backing) and promotes all the others, so one such page made it upload and protect the rest of the gap only to read back,
//! open and hold all of it a moment later. In w238 613 of 1,233 mixed views ended that way: 10,630 tiles were made on this path, 19,341
//! demoted. A gap with a page the promoter would refuse now cannot close, so nothing is promoted for it. What the GPU reads is the same:
//! such a view is served from the host either way.
//!
//! **What `cooling` means (`vram_tiles.cooling.*`, `VICTORY_COOLING_CENSUS=0` = off).** `placement.*.host.cooling_bytes` charges the *whole
//! stamped length* of a view to the reason of its *first* page that is no tile (238 MB a frame in w238). Neither says how many bytes are
//! cooling, nor whether the view could be a tile view once they stop. For every view so charged, once per census frame and thread (not per
//! reference, so these are smaller than the placement rows):
//! * `view_bytes` = its length; `page.<why>_bytes` = its 64 KiB pages by their own state (`tile`, `cpu` = cools after a CPU touch,
//!   `quarantine` = held for a mixed view, `held` = cools for an importer or another view, `banned`, `never` = excluded, pinned or no backing, `open` =
//!   could be promoted now);
//! * `<verdict>_{views,bytes}`: the most lasting reason in it. `never` and `banned` cannot be whole however long the cooldowns are; `cpu` waits
//!   for a page the CPU wrote; `collateral` waits for nothing but a hold of ours.
//!
//! The first views of [`LARGE`] and more are logged with their pages (`cooling view`).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{PageKey, TileRegistry};

use super::REG;
use super::remap_fast::Inflight;
use super::remap_fast::filter::on;

/// Pages looked at under one hold of `REG`.
const PAGES_PER_SCOPE: usize = 64;
/// A view this long is logged by itself.
const LARGE: u64 = 16 << 20;
const LOGGED_VIEWS: usize = 32;

fn precheck_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    // A seam or host-bound page is one the promoter refuses, and both need the rest of the view promoted.
    on(&ON, "VICTORY_KEEP_WHOLE_PRECHECK") && !super::seam::enabled() && super::hostbind::mode() == super::hostbind::Mode::Off
}

fn seam_v2_precheck_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    on(&ON, "VICTORY_KEEP_WHOLE_PRECHECK")
        && super::seam::adapt_v2_active()
        && super::hostbind::mode() == super::hostbind::Mode::Off
}

fn census_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    on(&ON, "VICTORY_COOLING_CENSUS")
}

static DOOMED: AtomicU64 = AtomicU64::new(0);

/// The 64 KiB pages `[start, start + len)` touches and the physical page each shows whole (`None` = none the tiles can take).
fn pages(start: u64, len: u64, run_at: impl Fn(u64) -> Option<super::super::PhysRun>) -> Vec<(u64, Option<PageKey>)> {
    let end = start.saturating_add(len);
    let mut out = Vec::with_capacity((len / GRANULE) as usize + 2);
    let mut run: Option<super::super::PhysRun> = None;
    let mut va = start & !(GRANULE - 1);
    while va < end {
        if !run.as_ref().is_some_and(|r| r.va <= va && va + GRANULE <= r.va + r.len) {
            run = run_at(va).filter(|r| r.fd >= 0 && r.va <= va && va + GRANULE <= r.va + r.len);
        }
        out.push((va, run.as_ref().map(|r| (r.backing, (r.offset + (va - r.va)) / GRANULE))));
        let Some(next) = va.checked_add(GRANULE) else { break };
        va = next;
    }
    out
}

/// Whether the books refuse to make a tile of the page now.
fn refused<T>(reg: &TileRegistry<T>, va: u64, key: Option<PageKey>, now: u64) -> bool {
    key.is_none_or(|k| reg.is_host_or_cooling(k, now) || reg.is_view_rejected(k)) || reg.is_va_excluded(va)
}

fn gap_refused<T>(reg: &TileRegistry<T>, pages: &[(u64, Option<PageKey>)], now: u64, elsewhere: impl Fn(u64) -> bool) -> bool {
    pages.iter().any(|&(va, key)| reg.owner(va).is_none() && (refused(reg, va, key, now) || elsewhere(va)))
}

/// Seam-aware version of [`gap_refused`] for `VICTORY_SEAM_ADAPT_V2`: a cooling/banned boundary page
/// can still close through `seam::cover_view` unless it is held by `adapt`, vetoed by quarantine,
/// inside the descriptor heap, or refused elsewhere (`indirect_args`, pinned, shadow-excluded).
fn gap_refused_seam_v2<T>(
    reg: &TileRegistry<T>,
    start: u64,
    len: u64,
    pages: &[(u64, Option<PageKey>)],
    now: u64,
    in_heap: impl Fn(u64) -> bool,
    elsewhere: impl Fn(u64) -> bool,
    adapt_held: impl Fn(PageKey) -> bool,
) -> bool {
    pages.iter().any(|&(va, key)| {
        if reg.owner(va).is_some() {
            return false;
        }
        let Some(k) = key else { return true };
        if reg.is_va_excluded(va) || elsewhere(va) {
            return true;
        }
        if !reg.is_host_or_cooling(k, now) && !reg.is_view_rejected(k) {
            return false;
        }
        !(super::hostbind::is_seam(start, len, va)
            && !in_heap(va)
            && !reg.seam_vetoed(k, now)
            && !adapt_held(k))
    })
}

/// The view is mixed and promoting its gap cannot make it whole: a page of the gap is one the promoter refuses now.
pub(super) fn gap_cannot_close(start: u64, len: u64) -> bool {
    if !super::fast::fast_enabled() {
        return false;
    }
    let seam_v2 = seam_v2_precheck_enabled();
    if !seam_v2 && !precheck_enabled() {
        return false;
    }
    let pages = pages(start, len, super::super::run_at);
    let now = crate::frame::current();
    let elsewhere = |va: u64| {
        super::pin::overlaps_va(va) || super::written::reason(va).is_some() || super::super::vram_shadow::keep_off_tiles(va)
    };
    let doomed = if seam_v2 {
        let heap = crate::list::heap_roots::geometry()
            .map(|(s, c, st)| (s, s.saturating_add(u64::from(c).saturating_mul(st))));
        let in_heap = |va: u64| heap.is_some_and(|(s, e)| va < e && va.saturating_add(GRANULE) > s);
        pages.chunks(PAGES_PER_SCOPE).any(|c| {
            gap_refused_seam_v2(
                &REG.lock_for(Inflight::None),
                start,
                len,
                c,
                now,
                in_heap,
                elsewhere,
                |k| super::seam::adapt_is_held(k, now),
            )
        })
    } else {
        pages.chunks(PAGES_PER_SCOPE).any(|c| gap_refused(&REG.lock_for(Inflight::None), c, now, elsewhere))
    };
    if doomed && seam_v2 {
        super::seam::note_v2_precheck_skip();
    }
    DOOMED.fetch_add(u64::from(doomed), Relaxed);
    doomed
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Page {
    Tile,
    Open,
    Held,
    Quarantine,
    Cpu,
    Banned,
    Never,
}

const PAGE_NAMES: [&str; 7] = ["tile", "open", "held", "quarantine", "cpu", "banned", "never"];
const VERDICT_NAMES: [&str; 4] = ["collateral", "cpu", "banned", "never"];

fn page_state<T>(reg: &TileRegistry<T>, va: u64, key: Option<PageKey>, now: u64) -> Page {
    if reg.owner(va).is_some() {
        return Page::Tile;
    }
    let Some(key) = key.filter(|_| !reg.is_va_excluded(va) && !super::pin::overlaps_va(va)) else { return Page::Never };
    if reg.is_host(key) {
        Page::Banned
    } else if !reg.is_host_or_cooling(key, now) {
        Page::Open
    } else if reg.is_struck_at(key, now) {
        Page::Cpu
    } else if reg.is_quarantined(key, now) {
        Page::Quarantine
    } else {
        Page::Held
    }
}

/// Pages of a view by [`Page`].
type Tally = [u64; PAGE_NAMES.len()];

/// Whether every page that keeps the view off for longer than a hold of ours (CPU, banned, never) is one it only partly covers:
/// the first or last page, shared with a neighbour. `None`: no such page.
fn hard_at_edges(states: &[(u64, Page)], start: u64, len: u64) -> Option<(bool, usize)> {
    let end = start.saturating_add(len);
    let hard = states.iter().filter(|s| matches!(s.1, Page::Cpu | Page::Banned | Page::Never));
    let (n, edges) = hard.fold((0, true), |(n, edges), &(va, _)| (n + 1, edges && (va < start || va + GRANULE > end)));
    (n != 0).then_some((edges, n))
}

static EDGE_ONLY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static FEW_HARD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The index in [`VERDICT_NAMES`]: the most lasting reason among the pages.
fn verdict(t: &Tally) -> usize {
    [Page::Never, Page::Banned, Page::Cpu].iter().position(|&p| t[p as usize] != 0).map_or(0, |i| 3 - i)
}

static VIEWS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static PAGE_BYTES: [AtomicU64; PAGE_NAMES.len()] = [const { AtomicU64::new(0) }; PAGE_NAMES.len()];
static LARGE_BYTES: AtomicU64 = AtomicU64::new(0);
static LARGE_SEEN: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());

/// The census charged `[start, start + len)` to `cooling`: what its pages are.
pub(super) fn note_cooling(start: u64, len: u64) {
    if !census_enabled() || len == 0 {
        return;
    }
    let now = crate::frame::current();
    let mut tally = Tally::default();
    let mut states = Vec::new();
    for chunk in pages(start, len, super::super::run_at).chunks(PAGES_PER_SCOPE) {
        let reg = REG.lock_for(Inflight::None);
        for &(va, key) in chunk {
            let state = page_state(&reg, va, key, now);
            tally[state as usize] += 1;
            states.push((va, state));
        }
    }
    let v = verdict(&tally);
    VIEWS[v].fetch_add(1, Relaxed);
    BYTES[v].fetch_add(len, Relaxed);
    if let Some((edges, n)) = hard_at_edges(&states, start, len) {
        for (on, cell) in [(edges, &EDGE_ONLY), (n <= 2, &FEW_HARD)] {
            if on {
                cell[0].fetch_add(1, Relaxed);
                cell[1].fetch_add(len, Relaxed);
            }
        }
    }
    for (cell, n) in PAGE_BYTES.iter().zip(tally) {
        cell.fetch_add(n * GRANULE, Relaxed);
    }
    if len < LARGE {
        return;
    }
    LARGE_BYTES.fetch_add(len, Relaxed);
    let mut seen = LARGE_SEEN.lock();
    if seen.len() < LOGGED_VIEWS && !seen.contains(&(start, len)) {
        seen.push((start, len));
        drop(seen);
        let pages: Vec<String> = PAGE_NAMES.iter().zip(tally).filter(|p| p.1 != 0).map(|(n, c)| format!("{n}={c}")).collect();
        tracing::info!(start = format_args!("{start:#x}"), len, verdict = VERDICT_NAMES[v], pages = pages.join(" "), "vram_tiles: cooling view");
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_tiles.keep_whole.gap_refused".into(), DOOMED.load(Relaxed)));
    let mut total = 0;
    for (i, name) in VERDICT_NAMES.iter().enumerate() {
        total += BYTES[i].load(Relaxed);
        out.push((format!("vram_tiles.cooling.{name}_views"), VIEWS[i].load(Relaxed)));
        out.push((format!("vram_tiles.cooling.{name}_bytes"), BYTES[i].load(Relaxed)));
    }
    out.push(("vram_tiles.cooling.view_bytes".into(), total));
    for (name, cell) in [("edge_only", &EDGE_ONLY), ("few_hard", &FEW_HARD)] {
        out.push((format!("vram_tiles.cooling.{name}_views"), cell[0].load(Relaxed)));
        out.push((format!("vram_tiles.cooling.{name}_bytes"), cell[1].load(Relaxed)));
    }
    out.push(("vram_tiles.cooling.large_view_bytes".into(), LARGE_BYTES.load(Relaxed)));
    for (name, cell) in PAGE_NAMES.iter().zip(&PAGE_BYTES) {
        out.push((format!("vram_tiles.cooling.page.{name}_bytes"), cell.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "vram_tiles_blocker_tests.rs"]
mod tests;
