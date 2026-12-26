//! `VICTORY_SHADOW_SKIP_TILED=1` (off, runtime, no warm): a small range that VRAM tiles already serve gets no shadow.
//!
//! **The case (result-339, w278..w372).** The title's luminance histograms, 1,024 bytes at `0x734d52f750` and `0x734d52fb50`, are counters of
//! `counters.rs`. Their 64 KiB page was a tile, so they were in video memory. The shadow won nothing and took the page off the tiles for good
//! (`keep_off_tiles`). The same page holds the end of the last of five work queues of 245,520 bytes that lie back to back
//! (`0x734d403c00`..`0x734d52f750`): that queue's view was mixed now, `keep_whole` sent all its tiles home, with them the page it shares with
//! the fourth queue, and so on to the first. `CS_ResetWorkQueue` (`f24fe5c6`) clears the first one every frame with 10,240 stores of 8 bytes:
//! ~18 us in tiles, ~145 in system memory, in every 16:9 run since `VICTORY_SHARED_COUNTERS` (w279). The timestamps charge it to the
//! dispatch before it, `dd820b6c`.
//!
//! **The rule.** Only small plans (nothing trapped), only while every byte lies in ready tiles (a page of ours bound to host memory is none).
//! Such a range is not looked for in the recorded tables either (`cands::watch_starts`), or it would keep the trace armed. When its page stops
//! being a tile, the next sighting proposes it as before.
//!
//! **Not covered.** A shadow made before the page became a tile still keeps the page off.
//!
//! Counters `vram_shadow.tiled.{left,made_over}`: creations left out, and those made over live tiles (counted with the switch off too:
//! the most it can change).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_devmem::vram_tiles::TileMap;

use super::life::{By, plan_for};
use super::plan::Plan;

static LEFT: AtomicU64 = AtomicU64::new(0);
static MADE_OVER: AtomicU64 = AtomicU64::new(0);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADOW_SKIP_TILED").is_ok_and(|v| v.trim() == "1"))
}

/// Whether ready tiles hold every byte of `[start, start + len)`; ranges of at most two 64 KiB pages.
pub(in crate::phys) fn holds(map: &TileMap, start: u64, len: u64) -> bool {
    debug_assert!(len <= victory_devmem::GRANULE);
    len > 0 && map.device_room(start).is_some_and(|room| room >= len) && map.owns_ready(start, 1) && map.owns_ready(start + len - 1, 1)
}

/// Whether the switch leaves the range of `plan` where it is. No counter.
pub(super) fn stays(plan: &Plan) -> bool {
    on() && plan.is_small() && crate::phys::vram_tiles::holds_small(plan.start, plan.len())
}

/// [`stays`] for a range that is only being watched (`cands::watch_starts`). Free with the switch off.
pub(super) fn on_tiles(start: u64, len: u64, wide: bool) -> bool {
    on() && plan_for(start, len, if wide { By::Wide } else { By::Lists }).is_ok_and(|p| stays(&p))
}

/// [`stays`] for a creation under way, counted.
pub(super) fn leaves(plan: &Plan) -> bool {
    if !plan.is_small() || !crate::phys::vram_tiles::holds_small(plan.start, plan.len()) {
        return false;
    }
    (if on() { &LEFT } else { &MADE_OVER }).fetch_add(1, Relaxed);
    on()
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_shadow.tiled.left".into(), LEFT.load(Relaxed)));
    out.push(("vram_shadow.tiled.made_over".into(), MADE_OVER.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    const G: u64 = victory_devmem::GRANULE;
    const ORIGIN: u64 = 0x73_4d00_0000;
    const QUEUES: u64 = 0x73_4d40_3c00;
    const QUEUE: u64 = 245_520;
    const HISTOGRAM: u64 = 0x73_4d52_f750;

    fn map(pages: &BTreeSet<u64>) -> TileMap {
        TileMap::build(pages.iter().map(|p| (p * G, false)), 0x10_0000_0000, ORIGIN, 1 << 30)
    }

    /// `keep_whole` on every view until nothing changes: a view partly on tiles loses them all.
    fn settle(pages: &mut BTreeSet<u64>, views: &[(u64, u64)]) {
        loop {
            let m = map(pages);
            let Some(&(s, n)) = views.iter().find(|&&(s, n)| m.owns_any(s, n) && m.device_room(s).is_none_or(|room| room < n)) else { return };
            pages.retain(|p| *p < s / G || *p > (s + n - 1) / G);
        }
    }

    #[test]
    fn a_histogram_taken_off_its_tile_takes_five_work_queues_with_it() {
        let views: Vec<(u64, u64)> = (0..5).map(|i| (QUEUES + i * QUEUE, QUEUE)).collect();
        assert_eq!(views[4].0 + QUEUE, HISTOGRAM, "back to back, as in w301");
        let all: BTreeSet<u64> = (QUEUES / G..=HISTOGRAM / G).collect();

        let mut kept = all.clone();
        settle(&mut kept, &views);
        assert_eq!(kept, all, "nothing is mixed while the histogram stays in its tile");
        assert!(holds(&map(&kept), HISTOGRAM, 1024) && holds(&map(&kept), HISTOGRAM + 1024, 1024));

        let mut moved = all;
        moved.remove(&(HISTOGRAM / G));
        settle(&mut moved, &views);
        assert!(moved.is_empty(), "the first queue is in system memory too: {moved:x?}");
    }

    #[test]
    fn a_range_is_held_only_with_every_byte_on_a_tile() {
        let m = map(&BTreeSet::from([ORIGIN / G + 1, ORIGIN / G + 2, ORIGIN / G + 4]));
        let at = |page: u64, off: u64| ORIGIN + page * G + off;
        assert!(holds(&m, at(1, 0), 4) && holds(&m, at(2, G - 4), 4));
        assert!(holds(&m, at(1, G - 512), 1024), "over a seam between two tiles");
        assert!(!holds(&m, at(2, G - 512), 1024), "its end is on no tile");
        assert!(!holds(&m, at(3, G - 512), 1024), "its start is on no tile");
        assert!(!holds(&m, at(3, 0), 4) && !holds(&m, at(1, 0), 0));
        assert!(!holds(&TileMap::default(), at(1, 0), 4));
    }

    #[test]
    fn off_by_default_and_only_for_small_plans() {
        assert!(!on());
        let small = Plan::small(HISTOGRAM, 1024, 4, 1024).unwrap();
        assert!(!stays(&small) && !leaves(&small), "no tile is published here");
    }
}
