//! `VICTORY_SHADOW_CANDS_EXPIRE=1` (off): a range seen once does not hold a place in the candidates for the run.
//!
//! A range is proposed once two frames wrote it (`_MIN_HITS`), and [`super::ripe`] removes what it tries. A range written in one
//! frame only (the title's transient arenas: thousands) stayed for good, and at 4,096 entries nothing more was taken, *not even
//! another sighting of a range already there*. Every run of w300..w328 that had shadows ended full (`vram_shadow.unripe` 4,102 to
//! 4,389). From then on a range whose ban had ended came back only if it won a place another one had just left: `0x734e651550`,
//! written every frame, was left at `hits=1 of 2` in nine runs, and in w303 and w313 it stayed in host memory to the end
//! (`993228c8` 0.95 ms a frame instead of 0.02).
//!
//! With the switch a sighting of a range already there always counts, and the worker's tick drops a candidate short of its hits that
//! nothing has written for `VICTORY_VRAM_SHADOW_UNRIPE_MS` (8 s). It is only a proposal: a range written again is entered again, and
//! every check of a creation is as before. More ranges will be shadowed than before, the budget and the bans bound them.
//!
//! Counters `vram_shadow.cands.{turned_away,expired}` (the first counts with the switch off too).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use super::{Cand, Cands};

/// Candidates kept at once.
const MAX: usize = 4096;

static TURNED_AWAY: AtomicU64 = AtomicU64::new(0);
static EXPIRED: AtomicU64 = AtomicU64::new(0);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADOW_CANDS_EXPIRE").is_some_and(|v| v == "1"))
}

impl Cands {
    /// Whether a sighting of `range` is taken.
    pub(super) fn takes(&self, range: (u64, u64)) -> bool {
        let takes = self.takes_with(range, on());
        if !takes {
            TURNED_AWAY.fetch_add(1, Relaxed);
        }
        takes
    }

    fn takes_with(&self, range: (u64, u64), on: bool) -> bool {
        self.seen.len() <= MAX || on && self.seen.contains_key(&range)
    }

    /// Drops the candidates short of `hits` that were last written longer ago than `idle`.
    pub(super) fn expire(&mut self, hits: u32, idle: Duration) {
        if on() {
            let before = self.seen.len();
            self.expire_now(hits, idle);
            EXPIRED.fetch_add((before - self.seen.len()) as u64, Relaxed);
        }
    }

    fn expire_now(&mut self, hits: u32, idle: Duration) {
        self.seen
            .retain(|_, e: &mut Cand| e.hits >= hits || e.last.elapsed() < idle);
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push((
        "vram_shadow.cands.turned_away".into(),
        TURNED_AWAY.load(Relaxed),
    ));
    out.push(("vram_shadow.cands.expired".into(), EXPIRED.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: (u64, u64) = (0x73_4e65_1550, 1_536_000);

    fn full() -> Cands {
        let mut c = Cands::default();
        for i in 0..=MAX as u64 {
            let mut e = Cand::new(false);
            e.hit(1);
            c.seen.insert((0x10_0000 + i * 0x1000, 0x1000), e);
        }
        c
    }

    #[test]
    fn a_full_table_keeps_a_range_out_for_good_and_expiry_lets_it_in() {
        let mut c = full();
        assert!(
            !c.takes_with(R, false) && !c.takes_with(R, true),
            "full either way"
        );
        c.expire_now(2, Duration::from_secs(3600));
        assert!(!c.takes_with(R, true), "all of them are fresh");
        c.expire_now(2, Duration::ZERO);
        assert!(c.seen.is_empty() && c.takes_with(R, true));
    }

    #[test]
    fn a_range_already_there_is_counted_on_in_a_full_table_with_the_switch() {
        let mut c = full();
        let mut e = Cand::new(false);
        e.hit(7);
        c.seen.insert(R, e);
        assert!(!c.takes_with(R, false), "stuck at one hit, as in w320");
        assert!(c.takes_with(R, true));
        c.seen.get_mut(&R).unwrap().hit(8);
        assert_eq!(c.seen[&R].hits, 2);
        c.expire_now(2, Duration::ZERO);
        assert_eq!(
            c.seen.keys().collect::<Vec<_>>(),
            vec![&R],
            "a ripe one waits for the worker"
        );
    }
}
