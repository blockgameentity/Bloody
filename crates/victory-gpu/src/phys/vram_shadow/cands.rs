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
//! **What it costs the recording threads, and what stops that (w332).** A sighted range has every table of every dispatch looked at until 2 s
//! after its move is due (`counters::armed`). A full table hid that nothing ended this for a range that never moves. With room, four counters
//! of 20 bytes in a page the CPU writes were sighted, refused (`Excluded`) and sighted again every 1.7 s, and so was every range written in one
//! frame only: armed to the end of the run, `execute_indirect.flush` 1.1 -> 13.2 ms a frame. So with the switch a range is sighted once it
//! is ripe, and only if a creation would not be refused at once ([`watch_starts`]). One that is not sighted cannot move
//! (`counters::begin`): it leaves when it is ripe, and is asked about again at its next hits.
//!
//! Counters `vram_shadow.cands.{turned_away,expired,obstructed}` (the first counts with the switch off too).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use super::{Cand, Cands};

/// Candidates kept at once.
const MAX: usize = 4096;

static TURNED_AWAY: AtomicU64 = AtomicU64::new(0);
static EXPIRED: AtomicU64 = AtomicU64::new(0);
static OBSTRUCTED: AtomicU64 = AtomicU64::new(0);

/// Whether this sighting of a candidate is the one to look at tables from: its first, with the switch the first one that finds it ripe.
pub(super) fn watch_due(first: bool, e: &mut Cand) -> bool {
    if on() { ripe_unasked(e, super::min_hits()) } else { first }
}

/// Not "the hit that makes it ripe": that one may be of `named.rs`, which asks for nothing, and the range would never move.
fn ripe_unasked(e: &mut Cand, hits: u32) -> bool {
    e.hits >= hits && !std::mem::replace(&mut e.asked, true)
}

/// Whether to look at tables for `[start, start + len)` from now on; then its delay starts now too. No lock is held.
pub(super) fn watch_starts(start: u64, len: u64, wide: bool) -> bool {
    if !on() {
        return !super::REG.lock().banned.blocks(start, start + len, super::bans::now_ms());
    }
    if super::life::obstructed(start, len, wide) {
        OBSTRUCTED.fetch_add(1, Relaxed);
        return false;
    }
    if let Some(e) = super::CANDS.lock().seen.get_mut(&(start, len)) {
        e.first = std::time::Instant::now();
    }
    true
}

#[cfg(test)]
thread_local! {
    /// Tests: the switch, on this thread only.
    pub(super) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn on() -> bool {
    #[cfg(test)]
    if TEST_ON.with(std::cell::Cell::get) {
        return true;
    }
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
    out.push(("vram_shadow.cands.obstructed".into(), OBSTRUCTED.load(Relaxed)));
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
    fn a_ripe_range_is_asked_about_once_whoever_made_it_ripe() {
        let mut e = Cand::new(false);
        e.hit(1);
        assert!(!ripe_unasked(&mut e, 2), "one frame only");
        // `named.rs` proposed it in the next frame, before the recording hook saw it.
        e.hit(2);
        e.hit(2);
        assert!(ripe_unasked(&mut e, 2));
        e.hit(3);
        assert!(!ripe_unasked(&mut e, 2));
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

    #[test]
    fn a_served_large_shadow_is_skipped_only_with_cands_expire() {
        let _serial = crate::test_serial::lock();
        let (start, len) = (0x7a90_0001_550u64, 1_536_000u64);
        let old_ticks = super::super::life::TEST_NO_TICKS.swap(true, Relaxed);
        let old_snap = super::super::PUBLISHED.load_full();
        let old_seen = std::mem::take(&mut super::super::CANDS.lock().seen);
        struct Guard {
            old_ticks: bool,
            old_snap: std::sync::Arc<super::super::table::Snapshot>,
            old_seen: Option<std::collections::HashMap<(u64, u64), Cand>>,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                TEST_ON.with(|c| c.set(false));
                if let Some(seen) = self.old_seen.take() {
                    super::super::CANDS.lock().seen = seen;
                }
                let _reg = super::super::REG.lock();
                super::super::publish(self.old_snap.as_ref().clone());
                super::super::life::TEST_NO_TICKS.store(self.old_ticks, Relaxed);
            }
        }
        let _guard = Guard { old_ticks, old_snap: old_snap.clone(), old_seen: Some(old_seen) };
        let plan = super::super::plan::Plan::of(start, len, 4096, 1 << 30, 1).unwrap();
        {
            let _reg = super::super::REG.lock();
            super::super::publish(old_snap.with(plan, 9_999_001).unwrap());
        }
        let cfg = super::super::range_cfg();
        TEST_ON.with(|c| c.set(true));
        crate::frame::test_advance();
        super::super::notes::test_clear_seen();
        super::super::notes::note_ranges_with(0, &[(start, len)], cfg, None);
        assert!(
            !super::super::CANDS.lock().seen.contains_key(&(start, len)),
            "live shadow must not churn CANDS or attempts.overlap under CANDS_EXPIRE"
        );
        TEST_ON.with(|c| c.set(false));
        crate::frame::test_advance();
        super::super::notes::test_clear_seen();
        super::super::notes::note_ranges_with(0, &[(start, len)], cfg, None);
        assert!(
            super::super::CANDS.lock().seen.contains_key(&(start, len)),
            "default behavior is unchanged with CANDS_EXPIRE off"
        );
    }

    #[test]
    fn obstructed_reports_true_when_budget_is_full() {
        let _serial = crate::test_serial::lock();
        let (start, len) = (0x7a91_0001_550u64, 1_536_000u64);
        assert!(
            !super::super::life::obstructed(start, len, false),
            "fresh range should not be obstructed when budget has room"
        );
        let old_bytes = {
            let mut reg = super::super::REG.lock();
            std::mem::replace(&mut reg.bytes, super::super::budget::budget())
        };
        let blocked = super::super::life::obstructed(start, len, false);
        super::super::REG.lock().bytes = old_bytes;
        assert!(
            blocked,
            "full budget must obstruct so ripe candidates do not re-arm the trace"
        );
    }
}
