//! Keeping a view whole: a descriptor has one base address, so a view half in VRAM tiles and half in
//! host memory loses everything past the seam. `keep_whole` promotes the gap pages, host-binds a
//! CPU-hot boundary page (`vram_tiles_hostbind.rs`), or demotes the view's tiles to the host.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_devmem::vram_tiles::TileMap;

use super::{LIVE, MAX_ENSURE_SPAN, PUBLISHED, batch, cause, demote_overlapping_held, hostbind, kw, promotion_off, seam, whole_views};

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

/// `whole_now`, and whether the answer came from the tile map alone (no tile of the view in the map, or the view inside
/// one span) so it holds for as long as the map does: the memo keeps those.
fn whole_now_memoable(start: u64, len: u64) -> (bool, bool) {
    if !mixed(&PUBLISHED.load(), start, len) {
        return (true, true);
    }
    (crate::resource::device_room(start).is_some_and(|room| room >= len), false)
}

/// Keep a mixed view whole: first try eagerly promoting missing gap pages into VRAM tiles; then bind a
/// CPU-hot boundary page as host memory (`VICTORY_VRAM_TILES_HOSTBIND`); if still mixed (e.g. a cooling
/// interior page), demote overlapping tiles with cooldown.
///
/// 7.1 M calls in w217, almost all of them whole already: the common exit takes no `REG` scope (two clocks and shared counters,
/// `VICTORY_KEEP_WHOLE_FAST=0` = the old entry) and asks the per-thread memo before the map (`VICTORY_KEEP_WHOLE_MEMO=0` = no memo).
pub(crate) fn keep_whole(start: u64, len: u64) {
    if !kw::fast_exit() {
        let _site = super::reglock::scope(super::reglock::Site::KeepWhole);
        super::super::vram_shadow::check_view(start, len);
        if !whole_views() || len == 0 || len > MAX_ENSURE_SPAN || LIVE.load(Relaxed) == 0 || whole_now(start, len) {
            return;
        }
        return make_whole(start, len);
    }
    super::super::vram_shadow::check_view(start, len);
    if !whole_views() || len == 0 || len > MAX_ENSURE_SPAN || LIVE.load(Relaxed) == 0 {
        kw::count_exit(kw::Exit::Fast);
        return;
    }
    let generation = super::stamp::generation();
    let memo = kw::memo_enabled();
    if memo && kw::memo_hit(start, len, generation) {
        kw::count_exit(kw::Exit::Memo);
        return;
    }
    let (whole, memoable) = whole_now_memoable(start, len);
    if whole {
        if memo && memoable && super::stamp::generation() == generation {
            kw::memo_put(start, len, generation);
        }
        kw::count_exit(kw::Exit::Fast);
        return;
    }
    kw::count_exit(kw::Exit::Slow);
    let _site = super::reglock::scope(super::reglock::Site::KeepWhole);
    make_whole(start, len);
}

/// The view is mixed: promote its gap, host-bind its boundary, or demote its tiles (`keep_whole`).
fn make_whole(start: u64, len: u64) {
    let range = [(start, start.saturating_add(len))];
    if !promotion_off() {
        batch::ensure_span(start, len);
        if whole_now(start, len) {
            GAP_PROMOTED.fetch_add(1, Relaxed);
            crate::list::heap_roots::on_imports_retired(&range);
            return;
        }
    }
    let clock = std::time::Instant::now();
    let sealed = seam::cover_view(start, len) && whole_now(start, len);
    kw::FALLBACK_SEAM_US.fetch_add(clock.elapsed().as_micros() as u64, Relaxed);
    if sealed {
        kw::FALLBACK_SEAM.fetch_add(1, Relaxed);
        crate::list::heap_roots::on_imports_retired(&range);
        return;
    }
    let clock = std::time::Instant::now();
    let bound = hostbind::cover_view(start, len);
    kw::FALLBACK_HOSTBIND_US.fetch_add(clock.elapsed().as_micros() as u64, Relaxed);
    if bound {
        kw::FALLBACK_HOSTBIND.fetch_add(1, Relaxed);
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
    let clock = std::time::Instant::now();
    let hold = if cause::hold_enabled() {
        let cause = cause::of_view(start, len);
        MIXED_HELD.fetch_add(u64::from(cause != cause::Cause::Other), Relaxed);
        cause::hold_until(cause, crate::frame::current())
    } else {
        None
    };
    kw::FALLBACK_CAUSE_US.fetch_add(clock.elapsed().as_micros() as u64, Relaxed);
    let clock = std::time::Instant::now();
    let tiles = demote_overlapping_held(start, len, hold);
    kw::FALLBACK_DEMOTE_TILES.fetch_add(tiles as u64, Relaxed);
    kw::FALLBACK_DEMOTE.fetch_add(1, Relaxed);
    kw::FALLBACK_DEMOTE_US.fetch_add(clock.elapsed().as_micros() as u64, Relaxed);
}
