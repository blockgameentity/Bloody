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
    /// A hold binds a seam page too (`VICTORY_VRAM_TILES_SEAM_HOLD`, [`TileRegistry::set_seam_yields`]).
    seam_yields: bool,
    /// Pages a mixed view's hold took from the seam mode without a record above: not marked again until this frame.
    vetoes: BTreeMap<PageKey, u64>,
}

impl<T> TileRegistry<T> {
    /// Quarantines `keys` until `until` (pages banned for good are left out, and so are seam pages unless a hold binds them,
    /// [`Self::set_seam_yields`]: neither is otherwise blocked by a cooldown). A page that is
    /// not a tile is held now; a tile is only recorded (the caller demotes it with a hold until `until`; `tile_base` is when its ordinary hold
    /// would have ended). New pages past `max_pages` are skipped. Returns the pages newly quarantined or quarantined for longer.
    pub fn quarantine_pages(&mut self, keys: &[PageKey], until: u64, tile_base: u64, now: u64, max_pages: usize) -> usize {
        let mut added = 0;
        for &key in keys {
            let seam = self.seam_keys.contains(&key);
            if seam && !self.quarantine.seam_yields || self.host_pages.contains(&key) {
                continue;
            }
            let live = self.quarantine.pages.get(&key).is_some_and(|r| r.until > now);
            if !live && self.quarantine.pages.len() >= max_pages && !self.quarantine.pages.contains_key(&key) {
                continue;
            }
            let tile = self.tiles.contains_key(&key);
            // A live seam tile keeps its mark until it is demoted: CPU bytes not uploaded yet must not be punched away.
            if seam && !tile {
                self.seam_keys.remove(&key);
            }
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

    /// A mixed view's hold binds a seam page too, and no page it holds is marked again until it ends. Without this the seam mode
    /// marks the page a demotion just held (dropping the hold) and the two views over it demote each other for ever (w249).
    pub fn set_seam_yields(&mut self, on: bool) {
        self.quarantine.seam_yields = on;
    }

    /// Whether a hold keeps `key` from becoming a seam page at `now` (only with [`Self::set_seam_yields`]).
    pub fn seam_vetoed(&self, key: PageKey, now: u64) -> bool {
        self.quarantine.seam_yields
            && (self.is_quarantined(key, now) || self.quarantine.vetoes.get(&key).is_some_and(|&u| now < u))
    }

    /// A tile went home with a mixed view's hold until `until`: it gives its seam mark up.
    pub(super) fn yield_seam(&mut self, key: PageKey, until: u64) {
        if !self.quarantine.seam_yields {
            return;
        }
        self.seam_keys.remove(&key);
        // A record lasting as long already says so, and is the better one: it is shortened when its views are gone.
        if self.quarantine.pages.get(&key).is_none_or(|r| r.until < until) {
            self.quarantine.vetoes.insert(key, until);
        }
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

    /// The frame `key`'s cooldown would end without its quarantine (0 = nothing but a quarantine, or nothing at all, holds it at `now`).
    pub fn own_cooldown(&self, key: PageKey, now: u64) -> u64 {
        let until = self.host_cooldowns.get(&key).map_or(0, |&(u, _)| u);
        match self.quarantine.pages.get(&key) {
            Some(r) if r.until > now && until <= r.until => r.base,
            _ => until,
        }
        .max(if self.host_pages.contains(&key) { u64::MAX } else { 0 })
    }

    /// Ends `key`'s quarantine at `want` instead of later (`want <= now` = now), because the views it was held for are gone. The page then
    /// cools as long as it would have without the quarantine (`base`), and keeps its strikes; a longer hold somebody else gave it stays.
    /// `true`: nothing but the quarantine held it, so a promoter may take it from now on.
    pub fn shorten_quarantine(&mut self, key: PageKey, want: u64, now: u64) -> bool {
        let Some(rec) = self.quarantine.pages.get_mut(&key).filter(|r| r.until > now && want < r.until) else { return false };
        let (was, base) = (rec.until, rec.base);
        if want > now {
            rec.until = want;
            self.quarantine.next = self.quarantine.next.min(want);
        } else {
            self.quarantine.pages.remove(&key);
        }
        let Some(&(until, strike)) = self.host_cooldowns.get(&key) else { return false };
        if until != was {
            return false;
        }
        let end = want.max(base);
        if end <= now && strike == 0 {
            self.host_cooldowns.remove(&key);
        } else {
            self.host_cooldowns.insert(key, (end, strike));
            self.next_cooldown_frame = self.next_cooldown_frame.min(end);
        }
        end <= now
    }

    /// Forgets the quarantines that ended by `now`; returns how many.
    pub fn sweep_quarantine(&mut self, now: u64) -> usize {
        if !self.quarantine.vetoes.is_empty() {
            self.quarantine.vetoes.retain(|_, &mut u| now < u);
        }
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
        Self { pages: BTreeMap::new(), next: u64::MAX, seam_yields: false, vetoes: BTreeMap::new() }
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

    #[test]
    fn a_shortened_quarantine_leaves_the_page_its_ordinary_cooldown_its_strikes_and_other_holds() {
        let mut r = reg();
        // Free but for the quarantine: promotable at once, and nothing is left in either book.
        r.quarantine_pages(&[(1, 0)], 900, 0, 10, 64);
        assert!(r.shorten_quarantine((1, 0), 0, 20));
        assert!(!r.is_host_or_cooling((1, 0), 20) && r.quarantine_len() == 0 && r.cooldown_until((1, 0)).is_none());
        // Struck by the CPU until 40: it cools until then, and the strike is remembered after.
        r.insert_tile((1, 1), 0, &[P], false);
        r.demote_page_cooldown((1, 1), 10, 30, 3, false);
        r.quarantine_pages(&[(1, 1)], 900, 0, 10, 64);
        assert_eq!(r.own_cooldown((1, 1), 20), 40);
        assert!(!r.shorten_quarantine((1, 1), 0, 20));
        assert!(r.is_host_or_cooling((1, 1), 39) && !r.is_host_or_cooling((1, 1), 40));
        r.insert_tile((1, 1), 0, &[P], false);
        r.demote_page_cooldown((1, 1), 100, 30, 3, false);
        assert_eq!(r.cooldown_until((1, 1)), Some(160), "strike 2: 60 frames");
        // Another live view still needs it until 300: shorter, not ended.
        r.quarantine_pages(&[(1, 2)], 900, 0, 10, 64);
        assert!(!r.shorten_quarantine((1, 2), 300, 20));
        assert!(r.is_host_or_cooling((1, 2), 299) && !r.is_host_or_cooling((1, 2), 300));
        assert_eq!(r.sweep_quarantine(300), 1);
        // A longer hold from somebody else is not touched; a page in no quarantine is not either.
        r.quarantine_pages(&[(1, 3)], 900, 0, 10, 64);
        r.hold_pages(&[(1, 3), (1, 4)], 2000);
        assert!(!r.shorten_quarantine((1, 3), 0, 20) && !r.shorten_quarantine((1, 4), 0, 20));
        assert!(r.is_host_or_cooling((1, 3), 1999) && r.is_host_or_cooling((1, 4), 1999));
        r.mark_host((1, 5));
        assert_eq!(r.own_cooldown((1, 5), 20), u64::MAX, "banned");
    }

    /// The seam mode's mark on a page, then the fallback of another view over it: without the yield the hold does not bind.
    #[test]
    fn a_hold_binds_a_seam_page_only_when_seam_pages_yield() {
        for yields in [false, true] {
            let mut r = reg();
            r.set_seam_yields(yields);
            r.mark_seam((1, 1));
            r.insert_tile((1, 1), 0, &[P], false);
            r.demote_page_hold((1, 1), 500).unwrap();
            assert_eq!(r.is_host_or_cooling((1, 1), 100), yields);
            assert_eq!(r.is_seam((1, 1)), !yields);
            assert_eq!(r.seam_vetoed((1, 1), 499), yields, "no quarantine book entry: the veto remembers the hold");
            assert!(!r.seam_vetoed((1, 1), 500), "the hold is over");
        }
    }

    /// w249's storm: view A marks the shared page, view B (with a CPU-hot page elsewhere) falls back and demotes it, again and again.
    #[test]
    fn two_views_over_a_seam_page_stop_promoting_it_after_one_fallback() {
        let promotions = |yields: bool| {
            let mut r = reg();
            r.set_seam_yields(yields);
            let (page, mut made) = ((1, 7), 0);
            for now in 0..100u64 {
                // A: `seam::cover_view`.
                if !r.seam_vetoed(page, now) {
                    r.mark_seam(page);
                    if !r.is_host_or_cooling(page, now) && r.get(page).is_none() {
                        r.insert_tile(page, 0, &[7 * P], false);
                        made += 1;
                    }
                }
                // B: `keep_whole`'s fallback, as `mixedq::record` then the demotion.
                if r.get(page).is_some() {
                    r.quarantine_pages(&[page], now + 600, now, now, 64);
                    r.demote_page_hold(page, now + 600);
                }
            }
            made
        };
        assert_eq!(promotions(false), 100, "a promotion and a demotion every frame");
        assert_eq!(promotions(true), 1);
    }

    #[test]
    fn a_live_seam_tile_keeps_its_mark_until_demoted_and_a_shortened_hold_releases_the_veto() {
        let mut r = reg();
        r.set_seam_yields(true);
        r.mark_seam((1, 1));
        r.mark_seam((1, 2));
        r.insert_tile((1, 1), 0, &[P], false);
        assert_eq!(r.quarantine_pages(&[(1, 1), (1, 2)], 500, 10, 10, 64), 2);
        assert!(r.is_seam((1, 1)), "still a tile: its CPU bytes may not be in VRAM yet");
        assert!(!r.is_seam((1, 2)) && r.is_host_or_cooling((1, 2), 499), "not a tile: unmarked and held");
        r.demote_page_hold((1, 1), 500).unwrap();
        assert!(!r.is_seam((1, 1)) && r.seam_vetoed((1, 1), 100) && r.seam_vetoed((1, 2), 100));
        // The views they were held for are gone (`vram_tiles_lease.rs`).
        r.shorten_quarantine((1, 1), 0, 100);
        r.shorten_quarantine((1, 2), 0, 100);
        assert!(!r.seam_vetoed((1, 1), 100) && !r.seam_vetoed((1, 2), 100));
        assert!(!r.is_host_or_cooling((1, 1), 100) && !r.is_host_or_cooling((1, 2), 100));
    }

    #[test]
    fn a_page_over_the_quarantine_cap_is_still_vetoed_after_its_demotion_and_a_sweep_forgets_it() {
        let mut r = reg();
        r.set_seam_yields(true);
        r.mark_seam((1, 1));
        r.insert_tile((1, 1), 0, &[P], false);
        assert_eq!(r.quarantine_pages(&[(1, 1)], 500, 10, 10, 0), 0);
        r.demote_page_hold((1, 1), 500).unwrap();
        assert!(r.seam_vetoed((1, 1), 100) && !r.is_quarantined((1, 1), 100));
        r.quarantine_pages(&[(1, 9)], 50, 0, 10, 64);
        r.sweep_quarantine(500);
        assert!(r.quarantine.vetoes.is_empty());
    }
}
