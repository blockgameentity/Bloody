//! How often `heap-fresh` may make one texture again, and how much a pass may cost.
//!
//! w421 (180 s): 69,934 remakes, of which binds alone (w419, the same scene) would have made about 3,000, and 2,000 marks waiting at a time.
//! A texture written once is made again in the next pass. One written again and again has [`BURST`] remakes in hand and then one every
//! [`WAIT_MS`], twice as long each time it has none left, up to [`WAIT_MAX_MS`]; a rest gives them back. Another texture at the same
//! address (the streaming pool uses its addresses again) starts anew.

use rustc_hash::FxHashMap;

use crate::resource::ResourceDesc;

pub(super) const BURST: u32 = 4;
const WAIT_MS: u64 = 500;
pub(super) const WAIT_MAX_MS: u64 = 2000;
/// A look lets the texture stand back this long behind others that wait, so that a hot one does not keep a quiet one waiting.
const BEHIND_MS: u64 = 250;
const BEHIND_MAX: u64 = 16;

struct Past {
    desc: ResourceDesc,
    left: u32,
    wait: u64,
    /// Since when `left` counts up.
    since: u64,
    looks: u64,
    looked: u64,
    remakes: u64,
}

#[derive(Default)]
pub(super) struct Pace {
    past: FxHashMap<usize, Past>,
}

impl Pace {
    fn of(&mut self, key: usize, desc: &ResourceDesc, now: u64) -> &mut Past {
        let new = || Past { desc: *desc, left: BURST, wait: WAIT_MS, since: now, looks: 0, looked: now, remakes: 0 };
        let p = self.past.entry(key).or_insert_with(new);
        if p.desc != *desc {
            *p = new();
        }
        let back = now.saturating_sub(p.since) / p.wait;
        if back != 0 {
            p.left = p.left.saturating_add(back.min(u64::from(BURST)) as u32).min(BURST);
            p.since += back * p.wait;
            if p.left == BURST {
                p.wait = WAIT_MS;
            }
        }
        let rest = now.saturating_sub(p.looked) / BEHIND_MS;
        p.looks = p.looks.saturating_sub(rest);
        p.looked += rest * BEHIND_MS;
        p
    }

    /// Its place in the order of the pass (lower first), `None` while it has no remake left. `first_ms`: the oldest write not looked at.
    pub(super) fn turn(&mut self, key: usize, desc: &ResourceDesc, first_ms: u64, now: u64) -> Option<u64> {
        let p = self.of(key, desc, now);
        (p.left != 0).then_some(first_ms + p.looks * BEHIND_MS)
    }

    /// It was compared with its memory, and `remade`. Whether it had been made again before.
    pub(super) fn looked(&mut self, key: usize, desc: &ResourceDesc, remade: bool, now: u64) -> bool {
        let p = self.of(key, desc, now);
        p.looks = (p.looks + 1).min(BEHIND_MAX);
        if !remade {
            return false;
        }
        if p.left == BURST {
            p.since = now;
        }
        p.left = p.left.saturating_sub(1);
        if p.left == 0 {
            (p.wait, p.since) = ((p.wait * 2).min(WAIT_MAX_MS), now);
        }
        p.remakes += 1;
        p.remakes > 1
    }

    /// The textures made again most often since the last time this was asked, which starts the count anew; forgets those at rest.
    pub(super) fn hottest(&mut self, n: usize, now: u64) -> Vec<(usize, ResourceDesc, u64)> {
        let mut all: Vec<_> = self.past.iter().filter(|(_, p)| p.remakes > 1).map(|(&k, p)| (k, p.desc, p.remakes)).collect();
        all.sort_unstable_by_key(|&(k, _, n)| (std::cmp::Reverse(n), k));
        all.truncate(n);
        self.past.retain(|_, p| now.saturating_sub(p.looked) < 2 * BEHIND_MAX * BEHIND_MS || now.saturating_sub(p.since) < 2 * WAIT_MAX_MS);
        for p in self.past.values_mut() {
            p.remakes = 0;
        }
        all
    }
}

/// What the passes may hash and make again: `each` bytes a pass, of which up to `most` are saved up.
pub(super) struct Budget {
    pub(super) left: u64,
    each: u64,
    most: u64,
}

impl Budget {
    pub(super) const fn new(each: u64, most: u64) -> Self {
        Self { left: most - each, each, most }
    }

    pub(super) fn next_pass(&mut self) {
        self.left = (self.left + self.each).min(self.most);
    }

    /// Room for `bytes`; one larger than all that can be saved goes when everything is there.
    pub(super) fn has(&self, bytes: u64) -> bool {
        bytes <= self.left || self.left == self.most
    }

    pub(super) fn take(&mut self, bytes: u64) {
        self.left = self.left.saturating_sub(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: usize = 0x7000;

    fn desc() -> ResourceDesc {
        ResourceDesc::sampled(71, 64, 64)
    }

    #[test]
    fn a_texture_rewritten_for_ever_is_made_again_once_in_two_seconds() {
        let (mut pace, d) = (Pace::default(), desc());
        let at: Vec<u64> = (0..600).map(|i| i * 100).filter(|&t| pace.turn(KEY, &d, t, t).is_some() && { pace.looked(KEY, &d, true, t); true }).collect();
        assert!(at[1] == 100 && at[3] <= 400, "the first come at once: {at:?}");
        let late = at.iter().filter(|&&t| t >= 10_000).count();
        assert!((24..=26).contains(&late), "{late} in 50 s");
        assert!(at.windows(2).all(|w| w[1] - w[0] <= WAIT_MAX_MS + 100), "never forgotten: {at:?}");
    }

    #[test]
    fn a_rest_or_another_texture_at_the_address_starts_anew() {
        let (mut pace, d) = (Pace::default(), desc());
        for t in 0..u64::from(BURST) {
            assert!(pace.turn(KEY, &d, t, t).is_some());
            pace.looked(KEY, &d, true, t);
        }
        assert_eq!(pace.turn(KEY, &d, 10, 10), None);
        assert_eq!(pace.turn(KEY, &ResourceDesc::sampled(71, 128, 64), 10, 10), Some(10));
        assert_eq!(pace.turn(KEY, &d, 11, 11), Some(11), "and back");
        for t in 11..11 + u64::from(BURST) {
            pace.looked(KEY, &d, true, t);
        }
        assert_eq!(pace.turn(KEY, &d, 20, 20), None);
        assert_eq!(pace.turn(KEY, &d, 20_000, 20_000), Some(20_000));
        assert_eq!(pace.past[&KEY].left, BURST);
    }

    #[test]
    fn a_budget_is_saved_up_and_lets_the_largest_through() {
        let mut b = Budget::new(10, 40);
        b.next_pass();
        assert!(b.has(100), "alone");
        b.take(100);
        assert!(!b.has(1));
        b.next_pass();
        assert!(b.has(10) && !b.has(11));
    }
}
