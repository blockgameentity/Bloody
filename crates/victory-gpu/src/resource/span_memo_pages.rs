//! "No tile on this page at this tile generation", remembered by each thread for the span memo ([`super`])
//! (`VICTORY_SPAN_MEMO_PAGE`, default on, `=0` = the tile map is asked for every range).
//!
//! A range of the span memo comes back once a frame, and the tile map is published ~16 times in between (w309: 67,990
//! publishes in 120 s), so the generation kept beside each range was always an old one: every argument and every
//! count word walked the published map, whose lines the last publish had just written on another core. The ranges
//! are 4..20 bytes and share few pages: `keep_whole`, asked for the same arguments a moment before, answers 83 % of its
//! calls (7.80 M of 9.44 M) from a memo keyed by page and generation.
//!
//! Only "no tile touches the page" is kept. It holds for every range inside the page and for as long as the generation stands
//! (a publish moves it before and after the map); a page with a tile on it is asked about range by range, as before.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_devmem::GRANULE;

const SLOTS: usize = 256;

/// `VICTORY_SPAN_MEMO_PAGE` (default on).
#[inline]
pub(super) fn enabled() -> bool {
    // An override only changes how we answer the next tile query. A cached
    // negative from an earlier arm is usable only at its original generation.
    if let Some(on) = victory_core::ab::live::get(victory_core::ab::live::Live::SpanMemoPage) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_SPAN_MEMO_PAGE").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

#[derive(Clone, Copy)]
struct Slot {
    page: u64,
    /// Odd = empty: only even generations (no publish running) are kept or asked for.
    tiles: u64,
}

/// The pages a thread found without a tile. No allocation until the first one.
pub(super) struct ClearPages(Vec<Slot>);

impl ClearPages {
    pub(super) const fn new() -> Self {
        Self(Vec::new())
    }

    /// `owns(address, size)`, where `tiles` is the tile generation read before this call and `owns` asks the map in force.
    #[inline]
    pub(super) fn owns(&mut self, address: u64, size: u64, tiles: u64, owns: impl Fn(u64, u64) -> bool) -> bool {
        let page = address & !(GRANULE - 1);
        if tiles & 1 != 0 || size == 0 || size > GRANULE - (address - page) {
            return owns(address, size);
        }
        let at = ((page / GRANULE).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SLOTS.trailing_zeros())) as usize;
        if self.0.get(at).is_some_and(|s| s.page == page && s.tiles == tiles) {
            return false;
        }
        if owns(page, GRANULE) {
            return owns(address, size);
        }
        // A map published since `tiles` was read may have answered: the thread that saw it reads a later generation from now
        // on, so the slot is never asked for at `tiles` again.
        if self.0.is_empty() {
            self.0.resize(SLOTS, Slot { page: 0, tiles: 1 });
        }
        self.0[at] = Slot { page, tiles };
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    const BASE: u64 = 0x6c60_0000_0000;

    #[test]
    fn a_clear_page_is_asked_once_a_generation() {
        let mut pages = ClearPages::new();
        let asked = Cell::new(0);
        let none = |_: u64, _: u64| {
            asked.set(asked.get() + 1);
            false
        };
        // 40 argument slots and their count words on one page: one walk of the map.
        for i in 0..40 {
            assert!(!pages.owns(BASE + i * 64, 20, 6, none));
            assert!(!pages.owns(BASE + i * 64 + 32, 4, 6, none));
        }
        assert_eq!(asked.get(), 1);
        // The last bytes of the page are inside it, the next page is another question.
        assert!(!pages.owns(BASE + GRANULE - 4, 4, 6, none));
        assert_eq!(asked.get(), 1);
        assert!(!pages.owns(BASE + GRANULE, 4, 6, none));
        assert_eq!(asked.get(), 2);
        // The next map is asked again.
        assert!(!pages.owns(BASE, 20, 8, none));
        assert_eq!(asked.get(), 3);
    }

    #[test]
    fn a_running_publish_and_a_range_over_a_seam_are_always_asked() {
        let mut pages = ClearPages::new();
        let asked = Cell::new(0);
        let none = |_: u64, _: u64| {
            asked.set(asked.get() + 1);
            false
        };
        for _ in 0..3 {
            pages.owns(BASE, 20, 7, none);
        }
        assert_eq!(asked.get(), 3);
        // Both pages clear, but the range names two of them.
        for _ in 0..3 {
            pages.owns(BASE + GRANULE - 4, 20, 8, none);
        }
        assert_eq!(asked.get(), 6);
        // The first page is empty of slots, and page 0 at generation 0 is no hit.
        pages.owns(BASE, 4, 8, none);
        pages.owns(0, 4, 0, none);
        assert_eq!(asked.get(), 8);
    }

    #[test]
    fn a_tile_that_comes_or_goes_is_seen_at_its_own_generation() {
        let mut pages = ClearPages::new();
        assert!(!pages.owns(BASE + 8, 12, 2, |_, _| false));
        assert!(pages.owns(BASE + 8, 12, 4, |_, _| true));
        assert!(pages.owns(BASE + 8, 12, 4, |_, _| true), "a page with a tile is not kept");
        assert!(!pages.owns(BASE + 8, 12, 6, |_, _| false));
    }

    /// Tiles of any size come and go: the answer is always the map's.
    #[test]
    fn a_random_stream_answers_as_the_map_does() {
        let mut pages = ClearPages::new();
        let mut spans: Vec<(u64, u64)> = Vec::new();
        let (mut tiles, mut x) = (0u64, 0x9e37_79b9_7f4a_7c15u64);
        let (walks, clear) = (Cell::new(0u32), Cell::new(0u32));
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if x % 200 == 0 {
                tiles += 2;
                if spans.len() > 12 || (x & 0x1000 != 0 && !spans.is_empty()) {
                    spans.swap_remove((x >> 20) as usize % spans.len());
                } else {
                    let lo = BASE + (x >> 20) % (600 * GRANULE);
                    spans.push((lo, lo + 1 + (x >> 44) % (3 * GRANULE)));
                }
            }
            let owns = |a: u64, n: u64| {
                walks.set(walks.get() + 1);
                spans.iter().any(|&(lo, hi)| n != 0 && a < hi && lo < a + n)
            };
            let page = (x >> 8) % if x & 0x80 == 0 { 20 } else { 600 };
            let address = BASE + page * GRANULE + (x >> 30) % GRANULE;
            let size = [0, 4, 12, 20, 0x9000, 2 * GRANULE][(x >> 50) as usize % 6];
            let want = spans.iter().any(|&(lo, hi)| size != 0 && address < hi && lo < address + size);
            assert_eq!(pages.owns(address, size, tiles, owns), want, "{address:#x} {size:#x} at {tiles}");
            clear.set(clear.get() + u32::from(!want));
        }
        assert!(walks.get() < clear.get(), "{} walks for {} clear ranges", walks.get(), clear.get());
    }
}
