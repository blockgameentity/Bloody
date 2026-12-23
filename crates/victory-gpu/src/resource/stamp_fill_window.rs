//! `VICTORY_STAMP_FILL` step 2, coalesced (b43: 11,279 span imports, 14 GiB of imports whose union
//! is 1.3 GiB, 8,110 of them under 1 MiB, `bind_placed` 2.4 s/frame).
//!
//! Every cut view imported exactly its own range, so the neighbour that starts a few KiB further
//! on overlapped it, missed `device_room` and imported (and coalesced with) it again. Now the
//! import is the view rounded out to a grid cell (`VICTORY_STAMP_FILL_WINDOW_MIB`, default 1, `0` =
//! the exact range as before), clipped to the readable run: every later view inside a cell finds
//! `device_room >= size` and never reaches `import_span`. The pages are the title's own, so a
//! larger window costs device VA and pin bookkeeping, not bytes of RAM.
//!
//! `VICTORY_STAMP_FILL_MAX_MIB` (2048) bounds the **live** bytes of these imports: the registry
//! below remembers `(base, end)` of each, and drops what `IMPORTS` no longer holds (a remap
//! retired it, a bigger import displaced it) before it judges the cap.

use std::collections::BTreeMap;

pub(super) fn grid() -> u64 {
    static G: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *G.get_or_init(|| {
        std::env::var("VICTORY_STAMP_FILL_WINDOW_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1) << 20
    })
}

/// [`window_with`] without the growth tuning: the old rules (doubling, no neighbour clip).
#[cfg(test)]
pub(super) fn window(
    address: u64,
    size: u64,
    grid: u64,
    existing: Option<(u64, u64)>,
    readable: impl Fn(u64) -> Option<u64>,
) -> (u64, u64) {
    window_with(address, size, grid, existing, readable, Tune::OLD)
}

/// What a repeated growth of one base and a crowded region change (`VICTORY_FILL_ADAPT`, `docs/status/reimports-r2-2026-12-20.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Tune {
    /// The continued import grows to `factor` times its length (2 = doubling, the old rule).
    pub factor: u64,
    /// The start of the first import at or after the view's end: growth and rounding never swallow it (`u64::MAX`: none).
    pub next_start: u64,
}

impl Tune {
    pub(super) const OLD: Tune = Tune { factor: 2, next_start: u64::MAX };
}

/// Pure: the range to import for a view `address..address + size`. `readable(a)` is the end of
/// the readable title memory from `a` (`None`: `a` is not readable).
pub(super) fn window_with(
    address: u64,
    size: u64,
    grid: u64,
    existing: Option<(u64, u64)>,
    readable: impl Fn(u64) -> Option<u64>,
    tune: Tune,
) -> (u64, u64) {
    let page = !4095u64;
    let end = address.saturating_add(size).saturating_add(4095) & page;
    let lo_exact = address & page;
    if grid < 4096 {
        return (lo_exact, end);
    }
    let g = grid.next_power_of_two();
    let mut lo = address & !(g - 1);
    let mut hi = end.saturating_add(g - 1) & !(g - 1);
    // Down: only where the memory from `lo` runs readable up to the view.
    if lo < lo_exact && !readable(lo).is_some_and(|e| e >= end) {
        lo = lo_exact;
    }
    let mut addr_end: Option<Option<u64>> = None;
    let mut read_addr = || *addr_end.get_or_insert_with(|| readable(address));
    // Up: never past the readable run (which the caller's own `target_end` clip also enforces).
    hi = match read_addr() {
        Some(e) => hi.min(e & page).max(end),
        None => end,
    };
    // A view that continues an import (a buffer read further on each frame: b43 re-imported the
    // whole union, a page longer each time, 128 times at one base) doubles that import instead, so
    // the bytes made are O(final size), not O(size x steps).
    if let Some((b, e)) = existing
        && e < end
        && e >= lo_exact
    {
        let doubled = b.saturating_add((e - b).saturating_mul(tune.factor.max(2)));
        let cap = read_addr().map_or(end, |r| r & page);
        hi = hi.max(doubled.min(cap).min(b.saturating_add(MAX_GROW)));
    }
    // Never swallow the import that starts where the view ends: that is the re-pin the headroom exists to avoid.
    hi = hi.min(tune.next_start & page).max(end);
    (lo, hi)
}

/// Growth by doubling stops at this span (`MAX_SPAN_IMPORT` is 512 MiB).
const MAX_GROW: u64 = 256 << 20;

static LIVE: parking_lot::Mutex<BTreeMap<u64, u64>> = parking_lot::Mutex::new(BTreeMap::new());

/// Remembers a made import; `held(base)` answers its current `(base, end)` in `IMPORTS`. A base made longer counts a growth
/// step; a new base counts in the heat of its region.
pub(super) fn note(base: u64, end: u64) {
    let old = LIVE.lock().insert(base, end);
    if !adapt_on() {
        return;
    }
    let mut steps = STEPS.lock();
    let mut heat = HEAT.lock();
    if steps.len() > 1 << 14 || heat.len() > 1 << 14 {
        steps.clear();
        heat.clear();
    }
    match old {
        Some(o) if o < end => *steps.entry(base).or_insert(0) += 1,
        Some(_) => {}
        None => *heat.entry(base / REGION).or_insert(0) += 1,
    }
}

/// `VICTORY_FILL_ADAPT=1` (**off**): a grid that grows with a region's heat and a growth factor that grows with a base's steps. The
/// w217 model says it trades imports for bytes pinned and loses on total pin cost (`docs/status/reimports-r2-2026-12-20.md`).
pub(super) fn adapt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_ADAPT").is_some_and(|v| v == "1"))
}

/// `VICTORY_FILL_CLIP_NEXT=1` (off since w218): a window's headroom and grid rounding stop at the next import (never swallow it).
/// On in w218 it made 9,165 fill imports (w217: 1,746) and 27 GB of fill-over-fill re-pins: each clipped window left the next
/// view short, so it was filled again.
pub(super) fn clip_next_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_CLIP_NEXT").is_some_and(|v| v == "1"))
}

/// `VICTORY_FILL_HEAT` (8): window imports made in one 16 MiB region per doubling of its grid cell.
fn heat_step() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("VICTORY_FILL_HEAT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8u32).max(1))
}

const REGION: u64 = 16 << 20;
static STEPS: parking_lot::Mutex<BTreeMap<u64, u32>> = parking_lot::Mutex::new(BTreeMap::new());
static HEAT: parking_lot::Mutex<BTreeMap<u64, u32>> = parking_lot::Mutex::new(BTreeMap::new());

/// Pure: the grid cell of a region that has had `heat` window imports (one doubling per `step`, at most 4: 16 MiB).
pub(super) fn grid_for(base_grid: u64, heat: u32, step: u32) -> u64 {
    if base_grid < 4096 {
        return base_grid;
    }
    base_grid << (heat / step.max(1)).min(4)
}

/// Pure: a continued import that already grew `steps` times grows by 2, 4, 8, 16x its length.
pub(super) fn factor_for(steps: u32) -> u64 {
    2 << steps.min(3)
}

/// The grid and growth for a view at `address`, from what this base and region went through; `base`: the import it continues,
/// `next_start`: where the first other import at or after the view's end starts.
pub(super) fn adapted(address: u64, base: Option<u64>, next_start: u64) -> (u64, Tune) {
    let next_start = if clip_next_on() { next_start } else { u64::MAX };
    if !adapt_on() {
        return (grid(), Tune { next_start, ..Tune::OLD });
    }
    let heat = HEAT.lock().get(&(address / REGION)).copied().unwrap_or(0);
    let steps = base.and_then(|b| STEPS.lock().get(&b).copied()).unwrap_or(0);
    (grid_for(grid(), heat, heat_step()), Tune { factor: factor_for(steps), next_start })
}

/// Live bytes of the fill imports, after dropping those `still(base, end)` no longer holds.
pub(super) fn live_bytes(still: impl Fn(u64, u64) -> bool) -> u64 {
    let mut m = LIVE.lock();
    m.retain(|&b, &mut e| still(b, e));
    m.iter().map(|(b, e)| e - b).sum()
}

#[cfg(test)]
#[path = "stamp_fill_window_tests.rs"]
mod tests;
