//! Keeping a view whole: a descriptor has one base address, so a view half in VRAM tiles and half in
//! host memory loses everything past the seam. `keep_whole` promotes the gap pages, host-binds a
//! CPU-hot boundary page (`vram_tiles_hostbind.rs`), or demotes the view's tiles to the host.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_devmem::vram_tiles::TileMap;

use super::{LIVE, MAX_ENSURE_SPAN, PUBLISHED, batch, cause, demote_overlapping_held, hostbind, promotion_off, seam, whole_views};

pub(super) fn mixed(map: &TileMap, start: u64, len: u64) -> bool {
    map.owns_any(start, len) && map.device_room(start).is_none_or(|room| room < len)
}

static MIXED: AtomicU64 = AtomicU64::new(0);
static MIXED_HELD: AtomicU64 = AtomicU64::new(0);
static GAP_PROMOTED: AtomicU64 = AtomicU64::new(0);

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_tiles.mixed_views".into(), MIXED.load(Relaxed)));
    out.push(("vram_tiles.gap_promoted".into(), GAP_PROMOTED.load(Relaxed)));
    out.push(("vram_tiles.mixed_held".into(), MIXED_HELD.load(Relaxed)));
}

fn whole_now(start: u64, len: u64) -> bool {
    !mixed(&PUBLISHED.load(), start, len) || crate::resource::device_room(start).is_some_and(|room| room >= len)
}

/// Keep a mixed view whole: first try eagerly promoting missing gap pages into VRAM tiles; then bind a
/// CPU-hot boundary page as host memory (`VICTORY_VRAM_TILES_HOSTBIND`); if still mixed (e.g. a cooling
/// interior page), demote overlapping tiles with cooldown.
pub(crate) fn keep_whole(start: u64, len: u64) {
    let _site = super::reglock::scope(super::reglock::Site::KeepWhole);
    super::super::vram_shadow::check_view(start, len);
    if !whole_views() || len == 0 || len > MAX_ENSURE_SPAN || LIVE.load(Relaxed) == 0 {
        return;
    }
    if whole_now(start, len) {
        return;
    }
    let range = [(start, start.saturating_add(len))];
    if !promotion_off() {
        batch::ensure_span(start, len);
        if whole_now(start, len) {
            GAP_PROMOTED.fetch_add(1, Relaxed);
            crate::list::heap_roots::on_imports_retired(&range);
            return;
        }
    }
    if seam::cover_view(start, len) && whole_now(start, len) {
        crate::list::heap_roots::on_imports_retired(&range);
        return;
    }
    if hostbind::cover_view(start, len) {
        crate::list::heap_roots::on_imports_retired(&range);
        return;
    }
    let n = MIXED.fetch_add(1, Relaxed);
    if n < 24 {
        let (why, at) = batch::first_uncovered_reason(start, len);
        tracing::info!(
            start = format_args!("{start:#x}"),
            len,
            why,
            first_gap = format_args!("{at:#x}"),
            "vram_tiles: keep_whole cooling mixed view"
        );
    }
    let hold = if cause::hold_enabled() {
        let cause = cause::of_view(start, len);
        MIXED_HELD.fetch_add(u64::from(cause != cause::Cause::Other), Relaxed);
        cause::hold_until(cause, crate::frame::current())
    } else {
        None
    };
    let _ = demote_overlapping_held(start, len, hold);
}
