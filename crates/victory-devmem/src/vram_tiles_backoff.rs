//! Cooldowns that tell a page the CPU keeps touching from one it touched once (`VICTORY_COOLING_BACKOFF`, read by `victory-gpu`
//! `vram_tiles_backoff.rs`; the policy numbers come from there).
//!
//! [`TileRegistry::demote_page_cooldown`] never forgets: a strike stays with its page for the whole run, so a page the title touches once
//! every few thousand frames (streaming, a re-initialised buffer) ends host-banned after its fourth touch, and a page an importer
//! demotes now and then cools `30 << n` frames without end. Here a strike is forgiven for every `forgive` frames the page went untouched
//! **while it was a tile**: a write to a page that is not one faults nobody, so only a tile proves its page is quiet. A page that relapses at once is never forgiven and
//! escalates exactly as before.

use super::{PageKey, TileEntry, TileRegistry};

/// How a demotion cools its page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backoff {
    /// The first strike's cooldown (frames); each further strike doubles it.
    pub base: u64,
    /// Strikes past this ban the page for good (`u32::MAX` = never).
    pub max_strikes: u32,
    /// The most a cooldown doubles: `base << max_shift`.
    pub max_shift: u32,
    /// Quiet frames as a tile that forgive one strike (`0` = strikes never decay).
    pub forgive: u64,
}

impl<T> TileRegistry<T> {
    /// The strikes `key` still has at `now`, after the forgiveness of its quiet time: since `born` (the frame its tile was made), and
    /// never from before its last cooldown ended.
    pub fn strikes_at(&self, key: PageKey, born: u64, now: u64, forgive: u64) -> u32 {
        let Some(&(until, strike)) = self.host_cooldowns.get(&key) else { return 0 };
        let forgiven = now.saturating_sub(until.max(born)).checked_div(forgive).unwrap_or(0);
        strike.saturating_sub(u32::try_from(forgiven).unwrap_or(u32::MAX))
    }

    /// [`Self::demote_page_cooldown`] with a capped cooldown and forgiven strikes.
    pub fn demote_page_backoff(&mut self, key: PageKey, born: u64, now: u64, b: Backoff) -> Option<(TileEntry<T>, Vec<u64>)> {
        let strike = self.strikes_at(key, born, now, b.forgive).saturating_add(1);
        if strike > b.max_strikes {
            self.host_cooldowns.remove(&key);
            return self.demote_page(key, true, false);
        }
        let delay = b.base.saturating_mul(1u64 << (strike - 1).min(b.max_shift).min(32));
        self.demote_page_struck(key, now.saturating_add(delay), strike)
    }

    /// A demotion nobody's CPU write caused (a host import or a texture maker needed the page's memory): an escalating cooldown with
    /// strikes of its own. They used to be the CPU's: a page an importer had demoted three times was host-banned at the first CPU
    /// touch. Never bans (`max_strikes` is not read), never shortens a cooldown, leaves the CPU strikes alone.
    pub fn demote_page_soft(&mut self, key: PageKey, born: u64, now: u64, b: Backoff) -> Option<(TileEntry<T>, Vec<u64>)> {
        let prior = self.soft_strikes.get(&key).map_or(0, |&(until, strike)| {
            let forgiven = now.saturating_sub(until.max(born)).checked_div(b.forgive).unwrap_or(0);
            strike.saturating_sub(u32::try_from(forgiven).unwrap_or(u32::MAX))
        });
        let until = now.saturating_add(b.base.saturating_mul(1u64 << prior.min(b.max_shift).min(32)));
        let out = self.demote_page_hold(key, until)?;
        if self.soft_strikes.len() > 1 << 20 {
            self.soft_strikes.clear();
        }
        self.soft_strikes.insert(key, (until, prior.saturating_add(1)));
        Some(out)
    }

    /// The CPU touched `key` right after it became a tile. The first time that is not yet a page the CPU keeps writing (an
    /// initialisation that was still running looks the same): it sits out `hold` frames with `strikes` strikes. The next touch before
    /// those are forgiven bans it. `true` in the answer = banned.
    pub fn demote_page_probation(
        &mut self, key: PageKey, born: u64, now: u64, hold: u64, strikes: u32, forgive: u64,
    ) -> Option<(TileEntry<T>, Vec<u64>, bool)> {
        if self.strikes_at(key, born, now, forgive) != 0 {
            self.host_cooldowns.remove(&key);
            return self.demote_page(key, true, false).map(|(e, a)| (e, a, true));
        }
        self.demote_page_struck(key, now.saturating_add(hold), strikes.max(1)).map(|(e, a)| (e, a, false))
    }

    /// [`Self::demote_page_probation`] in two steps. A first fast touch sits out `first` frames with one strike; one that finds a strike sits
    /// out `hold` with `strikes`; one that finds two or more is the ban. An initialisation that was over is back after `first` frames
    /// instead of `hold`; a page the title keeps writing costs one more fault before its ban. `true` in the answer = banned.
    pub fn demote_page_graded(
        &mut self, key: PageKey, born: u64, now: u64, (first, hold): (u64, u64), strikes: u32, forgive: u64,
    ) -> Option<(TileEntry<T>, Vec<u64>, bool)> {
        let (delay, strike) = match self.strikes_at(key, born, now, forgive) {
            0 => (first, 1),
            1 => (hold, strikes.max(2)),
            _ => return self.demote_page_probation(key, born, now, hold, strikes, forgive),
        };
        self.demote_page_struck(key, now.saturating_add(delay), strike).map(|(e, a)| (e, a, false))
    }

    fn demote_page_struck(&mut self, key: PageKey, until: u64, strike: u32) -> Option<(TileEntry<T>, Vec<u64>)> {
        let out = self.demote_page(key, false, false)?;
        self.host_cooldowns.insert(key, (until, strike));
        self.next_cooldown_frame = self.next_cooldown_frame.min(until);
        self.cpu_demotions = self.cpu_demotions.saturating_add(1);
        Some(out)
    }

    /// Whether `key` is off the tiles at `now` because of the CPU itself: banned, or inside the cooldown its **own** fault gave it.
    /// Unlike [`Self::is_cpu_hostile`], a page struck once and held later only as collateral is not.
    pub fn is_struck_at(&self, key: PageKey, now: u64) -> bool {
        !self.seam_keys.contains(&key)
            && (self.host_pages.contains(&key) || self.cpu_struck.get(&key).is_some_and(|&until| now < until))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GRANULE as P;

    const FAULT: Backoff = Backoff { base: 30, max_strikes: 3, max_shift: 16, forgive: 600 };

    fn reg() -> TileRegistry<u32> {
        TileRegistry::default()
    }

    fn touch(r: &mut TileRegistry<u32>, key: PageKey, now: u64, b: Backoff) {
        r.insert_tile(key, 0, &[key.1 * P], false);
        r.demote_page_backoff(key, 0, now, b).unwrap();
    }

    #[test]
    fn a_page_the_cpu_keeps_touching_escalates_and_is_banned_as_before() {
        let (mut new, mut old) = (reg(), reg());
        let k = (1, 0);
        for now in [10, 100, 300, 600] {
            touch(&mut new, k, now, FAULT);
            old.insert_tile(k, 0, &[0], false);
            old.demote_page_cooldown(k, now, 30, 3, false).unwrap();
            assert_eq!(new.cooldown_until(k), old.cooldown_until(k), "at {now}");
            assert_eq!(new.is_host(k), old.is_host(k), "at {now}");
        }
        assert!(new.is_host(k), "the fourth touch in a row bans it");
    }

    #[test]
    fn one_off_touches_far_apart_never_add_up_to_a_ban() {
        let mut r = reg();
        let k = (1, 1);
        for i in 0..50u64 {
            let now = 10 + i * 700;
            touch(&mut r, k, now, FAULT);
            assert_eq!(r.cooldown_until(k), Some(now + 30), "strike 1 again, touch {i}");
        }
        assert!(!r.is_host(k));
    }

    #[test]
    fn quiet_time_counts_from_the_end_of_the_cooldown_and_forgives_one_strike_at_a_time() {
        let mut r = reg();
        let k = (1, 2);
        touch(&mut r, k, 0, FAULT); // until 30
        touch(&mut r, k, 40, FAULT); // strike 2, until 100
        assert_eq!(r.strikes_at(k, 0, 100 + 599, 600), 2);
        assert_eq!(r.strikes_at(k, 0, 100 + 600, 600), 1);
        assert_eq!(r.strikes_at(k, 0, 100 + 1200, 600), 0);
        assert_eq!(r.strikes_at(k, 0, u64::MAX, 600), 0, "no wrap");
        assert_eq!(r.strikes_at(k, 0, u64::MAX, 0), 2, "0 = strikes never decay");
        // Not a tile for most of that time: only the frames since it was made prove anything.
        assert_eq!(r.strikes_at(k, 5000, 5599, 600), 2);
        assert_eq!(r.strikes_at(k, 5000, 5600, 600), 1);
        // A collateral hold past the cooldown is not quiet time: the page was not a tile then.
        r.hold_pages(&[k], 5000);
        assert_eq!(r.strikes_at(k, 0, 5000, 600), 2);
    }

    #[test]
    fn an_importers_demotions_are_capped_forgiven_and_never_cpu_strikes() {
        let b = Backoff { base: 30, max_strikes: u32::MAX, max_shift: 5, forgive: 600 };
        let (mut r, k, mut now) = (reg(), (1, 3), 0);
        let soft = |r: &mut TileRegistry<u32>, now: u64| {
            r.insert_tile(k, 0, &[3 * P], false);
            r.demote_page_soft(k, 0, now, b).unwrap();
            r.cooldown_until(k).unwrap() - now
        };
        let holds: Vec<u64> = (0..12).map(|_| {
            let hold = soft(&mut r, now);
            now += hold + 1; // relapses the moment it is a tile again
            hold
        }).collect();
        assert_eq!(holds[..7], [30, 60, 120, 240, 480, 960, 960]);
        assert_eq!(holds[11], 960, "capped");
        assert_eq!(soft(&mut r, now + 12 * 600), 30, "quiet for long: the first cooldown again");
        // The CPU's own count starts at its own first touch.
        now += 12 * 600 + 31;
        assert_eq!(r.strikes_at(k, 0, now, 600), 0);
        touch(&mut r, k, now, FAULT);
        assert!(!r.is_host(k));
        assert_eq!(r.cooldown_until(k), Some(now + 30));
    }

    #[test]
    fn a_fast_touch_is_a_probation_first_and_a_ban_when_it_repeats() {
        let mut r = reg();
        let (ring, init) = ((1, 4), (1, 5));
        for k in [ring, init] {
            r.insert_tile(k, 0, &[k.1 * P], false);
            assert!(!r.demote_page_probation(k, 0, 5, 600, 3, 600).unwrap().2);
            assert!(r.is_host_or_cooling(k, 604) && !r.is_host_or_cooling(k, 605) && !r.is_host(k));
        }
        // The ring is written again as soon as it is a tile again.
        r.insert_tile(ring, 0, &[ring.1 * P], false);
        assert!(r.demote_page_probation(ring, 0, 606, 600, 3, 600).unwrap().2);
        assert!(r.is_host(ring));
        // So does an ordinary (slow) touch soon after.
        let mut slow = reg();
        slow.insert_tile(ring, 0, &[0], false);
        slow.demote_page_probation(ring, 0, 5, 600, 3, 600).unwrap();
        touch(&mut slow, ring, 700, FAULT);
        assert!(slow.is_host(ring));
        // The page that was only being initialised stays a tile; long after, a fast touch is a first one again.
        r.insert_tile(init, 0, &[init.1 * P], false);
        assert!(!r.demote_page_probation(init, 0, 605 + 3 * 600, 600, 3, 600).unwrap().2);
        assert!(!r.is_host(init));
    }

    #[test]
    fn a_graded_probation_is_short_first_long_second_and_a_ban_third() {
        let (mut r, k) = (reg(), (1, 7));
        let mut fast = |r: &mut TileRegistry<u32>, now: u64| {
            r.insert_tile(k, 0, &[k.1 * P], false);
            let banned = r.demote_page_graded(k, now - 1, now, (120, 600), 3, 600).unwrap().2;
            (banned, r.cooldown_until(k).map(|u| u - now))
        };
        assert_eq!(fast(&mut r, 5), (false, Some(120)));
        assert_eq!(fast(&mut r, 126), (false, Some(600)));
        assert_eq!(fast(&mut r, 727), (true, None));
        assert!(r.is_host(k));
        // Quiet for `forgive` frames as a tile after the first: a fast touch is a first one again.
        let mut q = reg();
        q.insert_tile(k, 0, &[0], false);
        q.demote_page_graded(k, 0, 5, (120, 600), 3, 600).unwrap();
        q.insert_tile(k, 0, &[0], false);
        q.demote_page_graded(k, 125, 125 + 600, (120, 600), 3, 600).unwrap();
        assert_eq!(q.cooldown_until(k), Some(725 + 120));
        // A limit of one strike still has a second step, then the ban.
        let mut one = reg();
        for (now, banned) in [(1, false), (200, false), (900, true)] {
            one.insert_tile(k, 0, &[0], false);
            assert_eq!(one.demote_page_graded(k, now, now, (120, 600), 1, 600).unwrap().2, banned, "at {now}");
        }
    }

    #[test]
    fn a_strike_ends_with_its_own_cooldown_not_with_a_later_collateral_hold() {
        let mut r = reg();
        let k = (1, 6);
        touch(&mut r, k, 10, FAULT);
        r.mark_cpu_struck(k);
        assert!(r.is_struck_at(k, 39) && !r.is_struck_at(k, 40));
        r.hold_pages(&[k], 900);
        assert!(r.is_host_or_cooling(k, 500) && !r.is_struck_at(k, 500), "held for a neighbour's sake");
        assert!(r.is_cpu_hostile(k, 500), "the shadow screen's rule is unchanged");
        r.mark_host(k);
        assert!(r.is_struck_at(k, u64::MAX));
        r.mark_seam(k);
        assert!(!r.is_struck_at(k, 20));
    }
}
