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
    // Keep precheck on even when seam WT is enabled, while exempting coverable seam edges below so
    // views with a cooling boundary seam + open interior pages still promote instead of fallback-demoting.
    on(&ON, "VICTORY_KEEP_WHOLE_PRECHECK") && super::hostbind::mode() == super::hostbind::Mode::Off
}

fn census_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    on(&ON, "VICTORY_COOLING_CENSUS")
}

static DOOMED: AtomicU64 = AtomicU64::new(0);
static SEAM_SAVED: AtomicU64 = AtomicU64::new(0);

/// The 64 KiB pages `[start, start + len)` touches, their `(backing, page_idx)` when mappable, and
/// whether the backing offset is `GRANULE`-aligned.
fn pages_with_align(
    start: u64,
    len: u64,
    run_at: impl Fn(u64) -> Option<super::super::PhysRun>,
) -> Vec<(u64, Option<(PageKey, bool)>)> {
    let end = start.saturating_add(len);
    let mut out = Vec::with_capacity((len / GRANULE) as usize + 2);
    let mut run: Option<super::super::PhysRun> = None;
    let mut va = start & !(GRANULE - 1);
    while va < end {
        if !run.as_ref().is_some_and(|r| r.va <= va && va + GRANULE <= r.va + r.len) {
            run = run_at(va).filter(|r| r.fd >= 0 && r.va <= va && va + GRANULE <= r.va + r.len);
        }
        out.push((
            va,
            run.as_ref().map(|r| {
                let off = r.offset + (va - r.va);
                ((r.backing, off / GRANULE), off % GRANULE == 0)
            }),
        ));
        let Some(next) = va.checked_add(GRANULE) else { break };
        va = next;
    }
    out
}

/// The 64 KiB pages `[start, start + len)` touches and the physical page each shows whole (`None` = none the tiles can take).
fn pages(start: u64, len: u64, run_at: impl Fn(u64) -> Option<super::super::PhysRun>) -> Vec<(u64, Option<PageKey>)> {
    pages_with_align(start, len, run_at).into_iter().map(|(va, info)| (va, info.map(|(k, _)| k))).collect()
}

/// Whether the books refuse to make a tile of the page now.
fn refused<T>(reg: &TileRegistry<T>, va: u64, key: Option<PageKey>, now: u64) -> bool {
    key.is_none_or(|k| reg.is_host_or_cooling(k, now) || reg.is_view_rejected(k)) || reg.is_va_excluded(va)
}

#[cfg(test)]
fn gap_refused<T>(reg: &TileRegistry<T>, pages: &[(u64, Option<PageKey>)], now: u64, elsewhere: impl Fn(u64) -> bool) -> bool {
    pages.iter().any(|&(va, key)| reg.owner(va).is_none() && (refused(reg, va, key, now) || elsewhere(va)))
}

fn check_gap_chunk<T>(
    reg: &TileRegistry<T>,
    chunk: &[(u64, Option<(PageKey, bool)>)],
    now: u64,
    elsewhere: &impl Fn(u64) -> bool,
    seam_edge_ok: &impl Fn(&TileRegistry<T>, u64, PageKey, bool) -> bool,
) -> (bool, usize, usize) {
    let mut seam_edges = 0usize;
    let mut new_seam_edges = 0usize;
    for &(va, info) in chunk {
        if reg.owner(va).is_some() {
            continue;
        }
        let key = info.map(|(k, _)| k);
        let aligned = info.is_some_and(|(_, a)| a);
        if refused(reg, va, key, now) || elsewhere(va) {
            if let Some(k) = key
                && aligned
                && !elsewhere(va)
                && seam_edge_ok(reg, va, k, aligned)
            {
                seam_edges += 1;
                if !reg.is_seam(k) {
                    new_seam_edges += 1;
                }
                continue;
            }
            return (true, seam_edges, new_seam_edges);
        }
    }
    (false, seam_edges, new_seam_edges)
}

/// The view is mixed and promoting its gap cannot make it whole: a page of the gap is one the promoter refuses now.
pub(super) fn gap_cannot_close(start: u64, len: u64) -> bool {
    if !precheck_enabled() || !super::fast::fast_enabled() {
        return false;
    }
    let pages = pages_with_align(start, len, super::super::run_at);
    let total_pages = pages.len();
    let seam_on = super::seam::enabled();
    let heap = seam_on
        .then(crate::list::heap_roots::geometry)
        .flatten()
        .map(|(s, c, st)| (s, s.saturating_add(u64::from(c).saturating_mul(st))));
    let now = crate::frame::current();
    let elsewhere = |va: u64| {
        super::pin::overlaps_va(va) || super::written::reason(va).is_some() || super::super::vram_shadow::keep_off_tiles(va)
    };
    let mut seam_edges = 0usize;
    let mut new_seam_edges = 0usize;
    let mut seam_room = usize::MAX;
    let mut doomed = false;
    for chunk in pages.chunks(PAGES_PER_SCOPE) {
        let reg = REG.lock_for(Inflight::None);
        if seam_on && seam_room == usize::MAX {
            seam_room = super::seam::cap_limit().saturating_sub(reg.seam_keys().len());
        }
        let (chunk_refused, edges, new_edges) = check_gap_chunk(
            &reg,
            chunk,
            now,
            &elsewhere,
            &|reg, va, key, aligned| {
                let in_heap = heap.is_some_and(|(s, e)| va < e && va.saturating_add(GRANULE) > s);
                seam_on && super::seam::is_coverable_edge(reg, start, len, va, key, aligned, in_heap)
            },
        );
        if chunk_refused {
            doomed = true;
            break;
        }
        seam_edges += edges;
        new_seam_edges += new_edges;
    }
    if !doomed && seam_edges > 0 {
        if total_pages <= seam_edges || new_seam_edges > seam_room {
            doomed = true;
        } else {
            SEAM_SAVED.fetch_add(1, Relaxed);
        }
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
    for chunk in pages(start, len, super::super::run_at).chunks(PAGES_PER_SCOPE) {
        let reg = REG.lock_for(Inflight::None);
        for &(va, key) in chunk {
            tally[page_state(&reg, va, key, now) as usize] += 1;
        }
    }
    let v = verdict(&tally);
    VIEWS[v].fetch_add(1, Relaxed);
    BYTES[v].fetch_add(len, Relaxed);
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
    out.push(("vram_tiles.keep_whole.seam_precheck_saved".into(), SEAM_SAVED.load(Relaxed)));
    let mut total = 0;
    for (i, name) in VERDICT_NAMES.iter().enumerate() {
        total += BYTES[i].load(Relaxed);
        out.push((format!("vram_tiles.cooling.{name}_views"), VIEWS[i].load(Relaxed)));
        out.push((format!("vram_tiles.cooling.{name}_bytes"), BYTES[i].load(Relaxed)));
    }
    out.push(("vram_tiles.cooling.view_bytes".into(), total));
    out.push(("vram_tiles.cooling.large_view_bytes".into(), LARGE_BYTES.load(Relaxed)));
    for (name, cell) in PAGE_NAMES.iter().zip(&PAGE_BYTES) {
        out.push((format!("vram_tiles.cooling.page.{name}_bytes"), cell.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "vram_tiles_blocker_tests.rs"]
mod tests;
