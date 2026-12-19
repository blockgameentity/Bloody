//! `VICTORY_VRAM_TILES_HOSTBIND=seam|all` (default off): a view whose only uncovered pages are CPU-hot
//! boundary pages is still served from the window, those pages bound as host memory.
//!
//! **The case** (w90/w92 `keep_whole` log: 47 of 48 logged mixed views have `first_gap` on the view's
//! first or last page, 23 of 24 cooling-only): `CS_Primary_GatherCopy`'s 6 MiB UAV (`0x739a7a6500`) and
//! the LightClusters UAV start unaligned inside a 2.2 GiB arena. The 64 KiB page that holds the start is
//! shared with an allocation the CPU writes (memset/memcpy of the title), so that page is hit by CPU
//! stores, cools, and the whole view used to be demoted to host: `eed314ce` 27.4 ms in host RAM against
//! 0.007 ms in VRAM (G14).
//!
//! **The rule.** The uncovered boundary page is imported from its memfd (`sparse_window::host_page`)
//! and bound into the window at its title address. The registry books it (`bind_host_va`): never
//! protected, never a tile, excluded from promotion on every alias. The CPU writes it through the
//! title's mapping, the GPU reads and writes the same bytes through the window, one copy, so there is
//! nothing to snapshot or to read back and neither side can see stale data. Only that page's accesses
//! cross PCIe; its neighbours are VRAM tiles and the view is one device-contiguous range.
//!
//! `seam`: only a page where the view starts or ends inside the page. `all`: any uncovered page of a
//! view that has at least one tile (a cooling or banned interior page: the CPU-hot page of an
//! otherwise GPU-owned buffer). A host-bound page lasts until the title remaps or unmaps its VA
//! (`on_remapped`): the page is unbound once the GPU has passed it and its memory freed after the
//! remap margin. `VICTORY_VRAM_TILES_HOSTBIND_TYPE=0` refuses the bind when the sparse buffer does not
//! list the import's memory type (G7 found 595 accepts it out of spec: `=1`, the default once the
//! switch is on); `VICTORY_VRAM_TILES_HOSTBIND_MAX` caps the pinned pages (4096 = 256 MiB).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::PageKey;

use super::{REG, fast, publish};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Seam,
    All,
}

fn parse_mode(v: Option<&str>) -> Mode {
    match v {
        None | Some("" | "0" | "off") => Mode::Off,
        Some("all" | "2") => Mode::All,
        Some(_) => Mode::Seam,
    }
}

pub(super) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("VICTORY_VRAM_TILES_HOSTBIND").ok().as_deref()))
}

fn force_type() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_HOSTBIND_TYPE").map_or(true, |v| v != "0"))
}

fn cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_HOSTBIND_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096))
}

/// What a page of a view is, as the registry sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Page {
    /// A ready VRAM tile.
    Tile,
    /// Already host-bound.
    Bound,
    /// A tile not yet uploaded and bound.
    Pending,
    /// Neither; `true` when it may be host-bound (a whole memfd page the books show, no pin, no heap).
    Free(bool),
}

/// The view's first or last page when the view starts or ends inside it.
pub(super) fn is_seam(start: u64, len: u64, page: u64) -> bool {
    let end = start.saturating_add(len);
    (page == start & !(GRANULE - 1) && start % GRANULE != 0) || (page == (end - 1) & !(GRANULE - 1) && end % GRANULE != 0)
}

/// The pages to host-bind so the view is whole, or `None` when it cannot be made whole this way.
/// `room` is how many more pages may be pinned. The view must keep at least one tile (otherwise a plain
/// host import serves it as well and no VRAM is gained).
pub(super) fn plan(mode: Mode, start: u64, len: u64, pages: &[(u64, Page)], room: usize) -> Option<Vec<u64>> {
    if mode == Mode::Off || len == 0 {
        return None;
    }
    let mut bind = Vec::new();
    let mut tiles = 0usize;
    for &(va, page) in pages {
        match page {
            Page::Tile => tiles += 1,
            Page::Bound => {}
            Page::Pending | Page::Free(false) => return None,
            Page::Free(true) => {
                if mode == Mode::Seam && !is_seam(start, len, va) {
                    return None;
                }
                bind.push(va);
            }
        }
    }
    (tiles > 0 && !bind.is_empty() && bind.len() <= room).then_some(bind)
}

static PAGES: Mutex<Option<HashMap<u64, Arc<victory_vulkan::sparse_window::HostPage>>>> = Mutex::new(None);
static BOUND_NOW: AtomicU64 = AtomicU64::new(0);
static VIEWS: AtomicU64 = AtomicU64::new(0);
static PAGES_BOUND: AtomicU64 = AtomicU64::new(0);
static PAGES_RETIRED: AtomicU64 = AtomicU64::new(0);
static NO_PLAN: AtomicU64 = AtomicU64::new(0);
static IMPORT_FAILED: AtomicU64 = AtomicU64::new(0);
static LOST_RACE: AtomicU64 = AtomicU64::new(0);
static NONCONFORMING: AtomicU64 = AtomicU64::new(0);

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("views_whole", &VIEWS), ("pages_bound", &PAGES_BOUND), ("pages_retired", &PAGES_RETIRED), ("pages_now", &BOUND_NOW),
        ("no_plan", &NO_PLAN), ("import_failed", &IMPORT_FAILED), ("lost_race", &LOST_RACE), ("nonconforming_type", &NONCONFORMING),
    ] {
        out.push((format!("vram_tiles.hostbind_{n}"), v.load(Relaxed)));
    }
}

struct Want {
    va: u64,
    key: PageKey,
    fd: i32,
    offset: u64,
    _keep: Arc<dyn std::any::Any + Send + Sync>,
}

fn page_of(reg: &victory_devmem::vram_tiles::TileRegistry<Arc<super::TileState>>, va: u64) -> (Page, Option<Want>) {
    if let Some(key) = reg.owner(va) {
        return (if reg.get(key).is_some_and(|e| e.pending) { Page::Pending } else { Page::Tile }, None);
    }
    if reg.host_bound_key(va).is_some() {
        return (Page::Bound, None);
    }
    let heap = crate::list::heap_roots::geometry().map(|(s, c, st)| (s, s.saturating_add(u64::from(c).saturating_mul(st))));
    let in_heap = heap.is_some_and(|(s, e)| va < e && va.saturating_add(GRANULE) > s);
    let Some(run) = super::super::run_at(va).filter(|r| r.fd >= 0 && r.va <= va && r.va.saturating_add(r.len) >= va + GRANULE) else {
        return (Page::Free(false), None);
    };
    let off = run.offset + (va - run.va);
    let key = (run.backing, off / GRANULE);
    let ok = off % GRANULE == 0
        && !in_heap
        && !reg.is_va_excluded(va)
        && !super::pin::overlaps_va(va)
        && reg.get(key).is_none()
        && !reg.host_bound_holds(key);
    (Page::Free(ok), ok.then(|| Want { va, key, fd: run.fd, offset: off, _keep: run.keep.clone() }))
}

/// Makes `[start, start + len)` whole by host-binding its CPU-hot boundary pages. `true` = the view is
/// device-contiguous now (the caller re-stamps it); `false` = nothing changed, demote as before.
#[cfg(unix)]
pub(super) fn cover_view(start: u64, len: u64) -> bool {
    use victory_vulkan::sparse_window as sw;
    let m = mode();
    let Some(q) = crate::record::shared() else { return false };
    if m == Mode::Off || len == 0 || len > super::MAX_ENSURE_SPAN {
        return false;
    }
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    let now = BOUND_NOW.load(Relaxed) as usize;
    let (pages, wants): (Vec<(u64, Page)>, Vec<Want>) = {
        let reg = REG.lock();
        let mut pages = Vec::new();
        let mut wants = Vec::new();
        let mut va = lo;
        while va < hi {
            let (p, w) = page_of(&reg, va);
            pages.push((va, p));
            wants.extend(w);
            va += GRANULE;
        }
        (pages, wants)
    };
    let Some(bind) = plan(m, start, len, &pages, cap().saturating_sub(now)) else {
        NO_PLAN.fetch_add(1, Relaxed);
        return false;
    };
    let mut made = Vec::with_capacity(bind.len());
    for va in &bind {
        let Some(w) = wants.iter().find(|w| w.va == *va) else { return false };
        match sw::import_page(q.device(), w.fd, w.offset, GRANULE) {
            Ok(p) => made.push((w.va, w.key, Arc::new(p))),
            Err(why) => {
                IMPORT_FAILED.fetch_add(1, Relaxed);
                tracing::info!(why, va = format_args!("{va:#x}"), "vram_tiles hostbind: import refused");
                return false;
            }
        }
    }
    let mut reg = REG.lock();
    // Counted before the re-check: a remap notification that arrives from here on takes `REG`, so it waits
    // for this registration and then retires it (`on_remapped` returns early only on a zero count).
    BOUND_NOW.fetch_add(made.len() as u64, Relaxed);
    // Re-check under the lock: a tile, a pin, a remap or a rival bind may have come in while importing.
    let still = made.iter().all(|&(va, key, _)| {
        matches!(page_of(&reg, va), (Page::Free(true), Some(w)) if w.key == key)
    });
    let booked: Vec<usize> = if still {
        let mut done = Vec::new();
        for (i, &(va, key, _)) in made.iter().enumerate() {
            if reg.bind_host_va(va, key) { done.push(i) } else { break }
        }
        done
    } else {
        Vec::new()
    };
    if booked.len() != made.len() {
        for &i in &booked {
            reg.take_host_bound_in(made[i].0, made[i].0 + GRANULE);
        }
        BOUND_NOW.fetch_sub(made.len() as u64, Relaxed);
        LOST_RACE.fetch_add(1, Relaxed);
        return false;
    }
    let refs: Vec<(u64, &sw::HostPage)> = made.iter().map(|(va, _, p)| (*va, &**p)).collect();
    NONCONFORMING.fetch_add(made.iter().filter(|(_, _, p)| !p.conforming).count() as u64, Relaxed);
    if sw::enqueue_host_pages(q.device(), &refs, force_type()) != made.len() {
        for &(va, _, _) in &made {
            reg.take_host_bound_in(va, va + GRANULE);
        }
        BOUND_NOW.fetch_sub(made.len() as u64, Relaxed);
        LOST_RACE.fetch_add(1, Relaxed);
        return false;
    }
    PAGES.lock().get_or_insert_with(HashMap::new).extend(made.iter().map(|(va, _, p)| (*va, p.clone())));
    PAGES_BOUND.fetch_add(made.len() as u64, Relaxed);
    VIEWS.fetch_add(1, Relaxed);
    publish(&reg);
    drop(reg);
    if fast::fast_enabled() {
        fast::bump_skip_epoch();
    }
    true
}

#[cfg(not(unix))]
pub(super) fn cover_view(_start: u64, _len: u64) -> bool {
    false
}

/// A title remap or unmap of `[start, start + len)`: its host-bound pages are unbound once the GPU has
/// passed them and freed after the remap margin. Returns the ranges whose stamps must be redone.
pub(super) fn on_remapped(start: u64, len: u64) -> Vec<(u64, u64)> {
    if BOUND_NOW.load(Relaxed) == 0 {
        return Vec::new();
    }
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    let gone = {
        let mut reg = REG.lock();
        let gone = reg.take_host_bound_in(lo, hi);
        if !gone.is_empty() {
            publish(&reg);
        }
        gone
    };
    let mut ranges = Vec::with_capacity(gone.len());
    for (va, _) in gone {
        ranges.push((va, va + GRANULE));
        let page = PAGES.lock().as_mut().and_then(|m| m.remove(&va));
        if let Some(page) = page {
            victory_vulkan::sparse_window::retire_host_page(&page);
            crate::remap::retire(Box::new(page));
            BOUND_NOW.fetch_sub(1, Relaxed);
            PAGES_RETIRED.fetch_add(1, Relaxed);
        }
    }
    if !ranges.is_empty() && fast::fast_enabled() {
        fast::bump_skip_epoch();
    }
    ranges
}

#[cfg(test)]
#[path = "vram_tiles_hostbind_tests.rs"]
mod tests;
