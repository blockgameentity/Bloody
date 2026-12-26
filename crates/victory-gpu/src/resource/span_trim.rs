//! `VICTORY_SPAN_TRIM` (runtime, default on, `=0` = old): an import widened over its neighbours is trimmed at a page it
//! cannot take, not refused.
//!
//! [`super::coalesce_span_plan`] widens the import of a view to every held import it touches. One page of that union in
//! video memory (a tile, a shadow) or unmapped refused all of it, and the view stayed cut at its neighbour's edge although
//! the view itself was readable: w343 stamped 7,569 such views, one of them cut for the whole run, and what a shader reads
//! behind a cut is zero. Whether it happened hung on the order the imports came in.
//!
//! Trimmed, the import is the largest readable stretch around the view. `register_import` keeps the parts of an older
//! import that are left on both sides.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const PAGE: u64 = 4096;

static TRIMMED: AtomicU64 = AtomicU64::new(0);
static TRIMMED_BYTES: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::counters::register_provider(|out| {
            out.push(("span_plan.trimmed".into(), TRIMMED.load(Relaxed)));
            out.push(("span_plan.trimmed_bytes".into(), TRIMMED_BYTES.load(Relaxed)));
            out.push(("span_plan.refused".into(), REFUSED.load(Relaxed)));
        });
        std::env::var("VICTORY_SPAN_TRIM").map_or(true, |v| v.trim() != "0")
    })
}

/// The part of the union `lo..hi` one import can take around the view `base..target_end`: all of it when it is
/// readable; `None` when the view itself is not.
pub(super) fn readable_part(
    (base, target_end): (u64, u64),
    (lo, hi): (u64, u64),
    readable: impl Fn(u64) -> Option<u64>,
) -> Option<(u64, u64)> {
    let end_of = |from: u64| readable(from).map(|end| end & !(PAGE - 1));
    if end_of(lo).is_some_and(|end| end >= hi) {
        return Some((lo, hi));
    }
    let part = on().then(|| trim(base, target_end, lo, hi, &end_of)).flatten();
    let Some((from, to)) = part else {
        REFUSED.fetch_add(1, Relaxed);
        return None;
    };
    TRIMMED_BYTES.fetch_add((hi - lo) - (to - from), Relaxed);
    if TRIMMED.fetch_add(1, Relaxed) < 32 {
        tracing::info!(
            "span plan: the import of {base:#x}..{target_end:#x} with its neighbours {lo:#x}..{hi:#x} is trimmed to {from:#x}..{to:#x}"
        );
    }
    Some((from, to))
}

fn trim(base: u64, target_end: u64, lo: u64, hi: u64, end_of: impl Fn(u64) -> Option<u64>) -> Option<(u64, u64)> {
    let whole = |from: u64| end_of(from).is_some_and(|end| end >= target_end);
    if !whole(base) {
        return None;
    }
    // The first page from which everything up to the view's end is readable: true from there on, false before.
    let (mut bad, mut good) = (lo / PAGE, base / PAGE);
    while bad < good {
        let mid = bad + (good - bad) / 2;
        if whole(mid * PAGE) { good = mid } else { bad = mid + 1 }
    }
    // A view that does not begin on a page keeps its own start.
    let from = (good * PAGE).max(lo);
    Some((from, end_of(from)?.min(hi)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::{MAX_SPAN_IMPORT, coalesce_span_plan};

    /// Readable up to the next held page; nothing at a held page.
    fn around(held: std::ops::Range<u64>, end: u64) -> impl Fn(u64) -> Option<u64> {
        move |at| match at {
            at if held.contains(&at) => None,
            at if at < held.start => Some(held.start),
            _ => Some(end),
        }
    }

    #[test]
    fn a_page_in_video_memory_beside_the_view_trims_the_import() {
        // The light list of w343: a tile just below it, inside the neighbour's import.
        let (base, end) = (0x73_4dab_6000, 0x73_4e06_e000);
        let held = [0x73_4d50_0000..0x73_4dd2_0000];
        let tile = 0x73_4da9_0000..0x73_4daa_0000;
        let plan = coalesce_span_plan(base, end, MAX_SPAN_IMPORT, &held, around(tile, 0x73_5950_0000));
        assert_eq!(plan, Some((0x73_4daa_0000, end)));
    }

    #[test]
    fn a_page_in_video_memory_far_behind_the_view_trims_the_import() {
        let (base, end) = (0x73_4d40_0000, 0x73_4d60_0000);
        let held = [0x73_4d00_0000..0x73_4d50_0000, 0x73_4d50_0000..0x73_5950_0000];
        let tile = 0x73_55d0_0000..0x73_55d1_0000;
        let plan = coalesce_span_plan(base, end, MAX_SPAN_IMPORT, &held, around(tile, 0x73_5950_0000));
        assert_eq!(plan, Some((0x73_4d00_0000, 0x73_55d0_0000)));
    }

    #[test]
    fn a_page_in_video_memory_inside_the_view_refuses_it() {
        let held = [0x10_0000..0x20_0000];
        let plan = coalesce_span_plan(0x1f_0000, 0x24_0000, MAX_SPAN_IMPORT, &held, around(0x22_0000..0x23_0000, 0x40_0000));
        assert_eq!(plan, None);
    }

    #[test]
    fn a_union_that_is_readable_is_taken_whole() {
        let held = [0x10_0000..0x20_0000, 0x23_0000..0x30_0000];
        let plan = coalesce_span_plan(0x1f_0000, 0x24_0000, MAX_SPAN_IMPORT, &held, |_| Some(0x40_0000));
        assert_eq!(plan, Some((0x10_0000, 0x30_0000)));
    }
}
