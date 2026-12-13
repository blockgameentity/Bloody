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

/// Pure: the range to import for a view `address..address + size`. `readable(a)` is the end of
/// the readable title memory from `a` (`None`: `a` is not readable).
pub(super) fn window(
    address: u64,
    size: u64,
    grid: u64,
    existing: Option<(u64, u64)>,
    readable: impl Fn(u64) -> Option<u64>,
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
    // Up: never past the readable run (which the caller's own `target_end` clip also enforces).
    hi = match readable(address) {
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
        let doubled = b.saturating_add((e - b).saturating_mul(2));
        let cap = readable(address).map_or(end, |r| r & page);
        hi = hi.max(doubled.min(cap).min(b.saturating_add(MAX_GROW)));
    }
    (lo, hi)
}

/// Growth by doubling stops at this span (`MAX_SPAN_IMPORT` is 512 MiB).
const MAX_GROW: u64 = 256 << 20;

static LIVE: parking_lot::Mutex<BTreeMap<u64, u64>> = parking_lot::Mutex::new(BTreeMap::new());

/// Remembers a made import; `held(base)` answers its current `(base, end)` in `IMPORTS`.
pub(super) fn note(base: u64, end: u64) {
    LIVE.lock().insert(base, end);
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
