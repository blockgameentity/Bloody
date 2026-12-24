//! Keeping a view whole: a descriptor has one base address, so a view half in VRAM tiles and half in
//! host memory loses everything past the seam. `keep_whole` promotes the gap pages, host-binds a
//! CPU-hot boundary page (`vram_tiles_hostbind.rs`), or demotes the view's tiles to the host.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_devmem::vram_tiles::TileMap;

use super::{LIVE, MAX_ENSURE_SPAN, PUBLISHED, batch, blocker, cause, demote_overlapping_held, hostbind, hostview, kw, mixedq, promotion_off, seam, whole_views};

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
    mixedq::counts(out);
    hostview::counts(out);
    super::lease::counts(out);
    super::backoff::counts(out);
    blocker::counts(out);
    super::cooling_stats::counts(out);
}

fn whole_now(start: u64, len: u64) -> bool {
    !mixed(&PUBLISHED.load(), start, len)
        || hostview::serves(start, len)
        || crate::resource::device_room(start).is_some_and(|room| room >= len)
}

const PAGE_MASK: u64 = !(victory_devmem::GRANULE - 1);

#[inline]
fn single_page_base(start: u64, len: u64) -> Option<u64> {
    if len == 0 || len > victory_devmem::GRANULE {
        return None;
    }
    let page = start & PAGE_MASK;
    start.checked_add(len - 1).is_some_and(|last| (last & PAGE_MASK) == page).then_some(page)
}

/// `whole_now`, and whether the answer came from the tile map alone (no tile of the view in the map, the view inside one span, or every
/// tile of it granted a host view: a grant ends only with a publish) so it holds for as long as the map does: the memo keeps those.
/// Returns `(whole, memoable, page_memoable)`.
fn whole_now_memoable(start: u64, len: u64, page: Option<u64>) -> (bool, bool, bool) {
    let map = PUBLISHED.load();
    let owns = map.owns_any(start, len);
    if !owns {
        return (true, true, page.is_some());
    }
    if map.device_room(start).is_some_and(|room| room >= len) {
        let page_ok = page.is_some_and(|p| {
            let win_end = map.window_origin.saturating_add(map.window_size);
            p >= map.window_origin && p.saturating_add(victory_devmem::GRANULE) <= win_end
        });
        return (true, true, page_ok);
    }
    drop(map);
    if hostview::serves(start, len) {
        return (true, true, false);
    }
    (crate::resource::device_room(start).is_some_and(|room| room >= len), false, false)
}

/// Keep a mixed view whole: first try eagerly promoting missing gap pages into VRAM tiles; then bind a
/// CPU-hot boundary page as host memory (`VICTORY_VRAM_TILES_HOSTBIND`); if still mixed (e.g. a cooling
/// interior page), read it whole from the host while its tiles are clean copies (`VICTORY_MIXED_HOST_VIEW`,
/// `vram_tiles_hostview.rs`); else demote overlapping tiles with cooldown.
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
    if len == 0 || len > MAX_ENSURE_SPAN || !whole_views() || LIVE.load(Relaxed) == 0 {
        kw::count_exit(kw::Exit::Fast);
        return;
    }
    super::lease::touch(start, len);
    let generation = super::stamp::generation();
    let gen_even = generation & 1 == 0;
    let memo = gen_even && kw::memo_enabled();
    let page = if memo { single_page_base(start, len) } else { None };
    if memo {
        let hit = match page {
            Some(p) => kw::page_memo_hit(p, generation) || kw::memo_hit(start, len, generation),
            None => kw::memo_hit(start, len, generation),
        };
        if hit {
            kw::count_exit(kw::Exit::Memo);
            return;
        }
    }
    let (whole, memoable, page_memoable) = whole_now_memoable(start, len, page);
    if whole {
        if memo && memoable && super::stamp::generation() == generation {
            if page_memoable {
                if let Some(p) = page {
                    kw::page_memo_put(p, generation);
                }
            } else {
                kw::memo_put(start, len, generation);
            }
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
    if !promotion_off() && !blocker::gap_cannot_close(start, len) {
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
    if hostview::grant(start, len) {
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
    let (cause, hold) = if cause::hold_enabled() {
        let cause = cause::of_view(start, len);
        note_cause(cause, start, len);
        MIXED_HELD.fetch_add(u64::from(cause != cause::Cause::Other), Relaxed);
        (cause, cause::hold_until(cause, crate::frame::current()))
    } else {
        (cause::Cause::Other, None)
    };
    let quarantine = mixedq::admit(start, len, cause, hold, crate::frame::current());
    let hold = mixedq::hold(hold, quarantine.as_ref());
    kw::FALLBACK_CAUSE_US.fetch_add(clock.elapsed().as_micros() as u64, Relaxed);
    let clock = std::time::Instant::now();
    let tiles = demote_overlapping_held(start, len, hold, quarantine.as_ref());
    kw::FALLBACK_DEMOTE_TILES.fetch_add(tiles as u64, Relaxed);
    kw::FALLBACK_DEMOTE.fetch_add(1, Relaxed);
    kw::FALLBACK_DEMOTE_US.fetch_add(clock.elapsed().as_micros() as u64, Relaxed);
}

/// Views this process demoted through the fallback, as 63-bit hashes in a direct-mapped table: a second demotion of the same
/// `(start, len)` is a repeat (`keep_whole.fallback_repeat_views`). A diagnostic for a "mixed view memory" (w229 had none: only
/// 24 of 621 fallbacks were logged, 1 of them a repeat): it names how many of the next load's fallbacks a per-view hold could remove.
const SEEN_SLOTS: usize = 4096;
static SEEN: [AtomicU64; SEEN_SLOTS] = [const { AtomicU64::new(0) }; SEEN_SLOTS];

fn view_hash(start: u64, len: u64) -> u64 {
    (start.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ len.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)).rotate_left(29) | 1
}

/// Counts the cause of a fallback demotion and whether this view was demoted before.
fn note_cause(cause: cause::Cause, start: u64, len: u64) {
    let cell = match cause {
        cause::Cause::Until(_) | cause::Cause::Collateral(_) => &kw::FALLBACK_CAUSE_UNTIL,
        cause::Cause::Permanent => &kw::FALLBACK_CAUSE_PERMANENT,
        cause::Cause::Other => &kw::FALLBACK_CAUSE_OTHER,
    };
    cell.fetch_add(1, Relaxed);
    let h = view_hash(start, len);
    if SEEN[(h >> 20) as usize % SEEN_SLOTS].swap(h, Relaxed) == h {
        kw::FALLBACK_REPEAT_VIEWS.fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_demoted_twice_is_a_repeat_and_a_new_one_is_not() {
        let before = kw::FALLBACK_REPEAT_VIEWS.load(Relaxed);
        let (s, l) = (0x7e11_0000_0000u64, 460_800u64);
        note_cause(cause::Cause::Permanent, s, l);
        assert_eq!(kw::FALLBACK_REPEAT_VIEWS.load(Relaxed), before, "the first time is not a repeat");
        note_cause(cause::Cause::Until(10), s, l);
        assert_eq!(kw::FALLBACK_REPEAT_VIEWS.load(Relaxed), before + 1);
        note_cause(cause::Cause::Other, s + 0x1000, l);
        assert_eq!(kw::FALLBACK_REPEAT_VIEWS.load(Relaxed), before + 1, "another start is another view");
    }

    #[test]
    fn single_page_base_matches_granule_boundaries() {
        let g = victory_devmem::GRANULE;
        let p = 0x10_0000_0000u64;
        assert_eq!(single_page_base(p, 0), None);
        assert_eq!(single_page_base(p, 1), Some(p));
        assert_eq!(single_page_base(p + 0x200, 0x100), Some(p));
        assert_eq!(single_page_base(p, g), Some(p));
        assert_eq!(single_page_base(p + 1, g), None);
        assert_eq!(single_page_base(p + g - 1, 2), None);
        assert_eq!(single_page_base(p, g + 1), None);
        assert_eq!(single_page_base(u64::MAX - 3, 8), None);
    }

    #[test]
    fn page_memo_only_hits_matching_page_and_even_generation() {
        let p = 0x30_0000_0000u64;
        assert!(!kw::page_memo_hit(p, 40));
        kw::page_memo_put(p, 40);
        assert!(kw::page_memo_hit(p, 40));
        assert!(!kw::page_memo_hit(p, 42));
        assert!(!kw::page_memo_hit(p + victory_devmem::GRANULE, 40));
        kw::page_memo_put(p, 41);
        assert!(!kw::page_memo_hit(p, 41));
    }
}
