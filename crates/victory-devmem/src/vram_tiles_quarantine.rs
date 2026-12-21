//! The mixed-view quarantine book (`VICTORY_MIXED_QUARANTINE`, `victory-gpu` `vram_tiles_mixedq.rs`): the pages of a view that
//! `keep_whole` had to demote, kept off the tiles until a given frame.
//!
//! The *effect* is a cooldown, like every other hold: a page that is not a tile gets one through [`TileRegistry::hold_pages`] (never
//! shorter than it has, no strike), a page that is a tile is demoted by the caller with a hold until the same frame. Every promotion path
//! already refuses a cooling page. What this book adds is the *record*: which cooling pages are cooling because of a quarantine, until when,
//! and what their ordinary cooldown would have been (`base`), so the promoter can count what the quarantine withheld
//! (a refusal of a page whose ordinary hold had already ended) and a sweep can count what expired. It is bounded (`max_pages`: a page
//! over the cap is neither recorded nor held) and swept as its holds end.

use std::cell::Cell;
use std::collections::BTreeMap;

use super::{PageKey, TileRegistry};

struct Rec {
    /// The quarantine ends at this frame.
    until: u64,
    /// The frame the page's ordinary cooldown (or the tile's cause hold) would have ended: from then on a refusal is the quarantine's.
    base: u64,
    /// A refusal was counted for this episode.
    withheld: Cell<bool>,
}

pub(super) struct Book {
    pages: BTreeMap<PageKey, Rec>,
    /// The earliest `until` of any record (`u64::MAX` = none), so a sweep with nothing due costs one compare.
    next: u64,
}

impl<T> TileRegistry<T> {
    /// Quarantines `keys` until `until` (seam pages and pages banned for good are left out: neither is blocked by a cooldown). A page that is
    /// not a tile is held now; a tile is only recorded (the caller demotes it with a hold until `until`; `tile_base` is when its ordinary hold
    /// would have ended). New pages past `max_pages` are skipped. Returns the pages newly quarantined or quarantined for longer.
    pub fn quarantine_pages(&mut self, keys: &[PageKey], until: u64, tile_base: u64, now: u64, max_pages: usize) -> usize {
        let mut added = 0;
        for &key in keys {
            if self.seam_keys.contains(&key) || self.host_pages.contains(&key) {
                continue;
            }
            let live = self.quarantine.pages.get(&key).is_some_and(|r| r.until > now);
            if !live && self.quarantine.pages.len() >= max_pages && !self.quarantine.pages.contains_key(&key) {
                continue;
            }
            let tile = self.tiles.contains_key(&key);
            let base = if tile { tile_base } else { self.host_cooldowns.get(&key).map_or(0, |&(u, _)| u) };
            if !tile {
                self.hold_pages(&[key], until);
            }
            let rec = self.quarantine.pages.entry(key).or_insert(Rec { until: 0, base, withheld: Cell::new(false) });
            if !live {
                *rec = Rec { until: 0, base, withheld: Cell::new(false) };
            }
            if until > rec.until {
                rec.until = until;
                added += 1;
            }
        }
        if added != 0 {
            self.quarantine.next = self.quarantine.next.min(until);
        }
        added
    }

    /// Whether `key` is in a quarantine at `now`.
    pub fn is_quarantined(&self, key: PageKey, now: u64) -> bool {
        self.quarantine.pages.get(&key).is_some_and(|r| now < r.until)
    }

    /// A promoter refused `key` at `now`: `true` once per quarantine episode, and only when the page's ordinary hold had ended by then
    /// (so the page would have been promotable without the quarantine).
    pub fn note_withheld(&self, key: PageKey, now: u64) -> bool {
        self.quarantine.pages.get(&key).is_some_and(|r| now >= r.base && now < r.until && !r.withheld.replace(true))
    }

    /// Forgets the quarantines that ended by `now`; returns how many.
    pub fn sweep_quarantine(&mut self, now: u64) -> usize {
        if now < self.quarantine.next {
            return 0;
        }
        let before = self.quarantine.pages.len();
        self.quarantine.pages.retain(|_, r| now < r.until);
        self.quarantine.next = self.quarantine.pages.values().map(|r| r.until).min().unwrap_or(u64::MAX);
        before - self.quarantine.pages.len()
    }

    /// Pages in a quarantine book now (expired ones count until the next sweep).
    pub fn quarantine_len(&self) -> usize {
        self.quarantine.pages.len()
    }
}

impl Book {
    pub(super) fn new() -> Self {
        Self { pages: BTreeMap::new(), next: u64::MAX }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const P: u64 = crate::GRANULE;

    fn reg() -> TileRegistry<u32> {
        TileRegistry::default()
    }

    #[test]
    fn a_quarantined_page_cools_until_the_end_and_a_tile_is_recorded_only() {
        let mut r = reg();
        r.insert_tile((1, 1), 0, &[P], false);
        assert_eq!(r.quarantine_pages(&[(1, 0), (1, 1), (1, 2)], 500, 100, 10, 64), 3);
        assert!(r.is_host_or_cooling((1, 0), 499) && !r.is_host_or_cooling((1, 0), 500));
        assert!(!r.is_host_or_cooling((1, 1), 10), "a tile is demoted by the caller, not held here");
        assert!(r.is_quarantined((1, 1), 499) && !r.is_quarantined((1, 1), 500));
        assert_eq!(r.quarantine_len(), 3);
    }

    #[test]
    fn seam_and_banned_pages_are_left_out_and_the_book_is_bounded() {
        let mut r = reg();
        r.mark_host((1, 0));
        r.mark_seam((1, 1));
        assert_eq!(r.quarantine_pages(&[(1, 0), (1, 1)], 500, 0, 10, 8), 0);
        assert_eq!(r.quarantine_len(), 0);
        let keys: Vec<PageKey> = (10..20).map(|p| (2, p)).collect();
        assert_eq!(r.quarantine_pages(&keys, 500, 0, 10, 4), 4, "only the first four pages fit");
        assert_eq!(r.quarantine_len(), 4);
        assert!(!r.is_host_or_cooling((2, 15), 11), "a page over the cap is not held either");
    }

    #[test]
    fn a_withheld_page_is_counted_once_and_only_after_its_ordinary_hold() {
        let mut r = reg();
        r.hold_pages(&[(1, 0)], 100); // an ordinary cooldown ending at 100
        r.quarantine_pages(&[(1, 0)], 900, 0, 50, 64);
        assert!(!r.note_withheld((1, 0), 60), "its ordinary cooldown still blocks it: not the quarantine's refusal");
        assert!(r.note_withheld((1, 0), 100));
        assert!(!r.note_withheld((1, 0), 101), "once per episode");
        assert!(!r.note_withheld((1, 0), 900), "over");
        assert!(!r.note_withheld((1, 7), 100), "a page that is not quarantined is never withheld");
    }

    #[test]
    fn a_longer_quarantine_extends_a_shorter_one_and_never_shortens_it() {
        let mut r = reg();
        r.quarantine_pages(&[(1, 0)], 500, 0, 10, 64);
        assert_eq!(r.quarantine_pages(&[(1, 0)], 300, 0, 20, 64), 0);
        assert!(r.is_quarantined((1, 0), 499));
        assert_eq!(r.quarantine_pages(&[(1, 0)], 900, 0, 30, 64), 1);
        assert!(r.is_quarantined((1, 0), 899));
        assert_eq!(r.cooldown_until((1, 0)), Some(900));
    }

    #[test]
    fn a_sweep_forgets_what_ended_and_a_page_may_be_quarantined_again() {
        let mut r = reg();
        r.quarantine_pages(&[(1, 0), (1, 1)], 200, 0, 10, 64);
        r.quarantine_pages(&[(1, 2)], 600, 0, 10, 64);
        assert_eq!(r.sweep_quarantine(199), 0);
        assert_eq!(r.sweep_quarantine(200), 2);
        assert_eq!(r.quarantine_len(), 1);
        assert_eq!(r.sweep_quarantine(300), 0, "nothing due before 600");
        assert!(r.note_withheld((1, 2), 300));
        // Re-admission after the end: a new episode, its refusal counts again.
        assert_eq!(r.quarantine_pages(&[(1, 2)], 1000, 0, 700, 64), 1);
        assert!(r.note_withheld((1, 2), 700));
        assert!(r.has_expired_cooldown(1000) && !r.is_quarantined((1, 2), 1000));
    }
}
