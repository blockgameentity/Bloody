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
//! **`=home`: only the way back, at no cost to the recording threads.** With `=1` the trace was still armed at the end of w345 (6.2 us a
//! `flush_bind` against 1.3 in w355). So this value changes nothing for a range seen for the first time: a *large* range that an edge
//! write sent home ([`Cands::went_home`]) is taken by a full table, every other one is turned away as before. Large ranges are never watched
//! (`counters::watches_medium`), so nothing is armed for them. w355, w361 and w362 lost `0x734e651550` twice and then for the run,
//! turned away by the full table; its bans (4 s, 16 s, 64 s, then for good) hold as before. A range the CPU stored into is not
//! kept: that is no luck. Best with `VICTORY_SHADOW_WINDOW_HOLD=1`, which removes the cause of these homes.
//!
//! Counters `vram_shadow.cands.{turned_away,expired,obstructed,home_kept,home_taken}` (the first counts with the switch off too; `home_taken` =
//! sightings a full table took for `=home`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use super::coherence::Cause;
use super::{Cand, Cands};

/// Candidates kept at once.
pub(super) const MAX: usize = 4096;
/// Ranges kept by [`Cands::went_home`]; a run has tens of large shadows.
const MAX_HOME: usize = 256;

static TURNED_AWAY: AtomicU64 = AtomicU64::new(0);
static EXPIRED: AtomicU64 = AtomicU64::new(0);
static OBSTRUCTED: AtomicU64 = AtomicU64::new(0);
static HOME_KEPT: AtomicU64 = AtomicU64::new(0);
static HOME_TAKEN: AtomicU64 = AtomicU64::new(0);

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
    if super::tiled::on_tiles(start, len, wide) {
        return false;
    }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Unset,
    Off,
    /// Only large ranges that an edge write sent home.
    Home,
    All,
}

fn parse(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        None => Mode::Unset,
        Some("1") => Mode::All,
        Some("home") => Mode::Home,
        _ => Mode::Off,
    }
}

fn mode() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| parse(std::env::var("VICTORY_SHADOW_CANDS_EXPIRE").ok().as_deref()))
}

/// The whole rule (`=1`, or default under `VICTORY_PROMOTE_V4=1` unless explicitly overridden).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if TEST_ON.with(std::cell::Cell::get) {
        return true;
    }
    match mode() {
        Mode::All => true,
        Mode::Unset => super::knobs::promote_v4::enabled(),
        Mode::Off | Mode::Home => false,
    }
}

/// Whether a shadow of `len` bytes that goes home for `cause` keeps its way back: large (no table is looked at for it), and not the CPU's memory.
fn keeps_way_back(len: u64, cause: Cause) -> bool {
    cause == Cause::EdgeWrite && len >= super::min_bytes() && len >= super::counters::LONGEST
}

/// A shadow over `[start, start + len)` went home for `cause`. No lock is held.
pub(super) fn went_home(start: u64, len: u64, cause: Cause) {
    if mode() == Mode::Home {
        super::CANDS.lock().went_home_for((start, len), cause);
    }
}

impl Cands {
    /// Whether a sighting of `range` is taken.
    pub(super) fn takes(&self, range: (u64, u64)) -> bool {
        if super::cands_large::is(range) {
            return self.takes_large(range);
        }
        let mut takes = self.takes_with(range, on());
        // Empty unless `=home`: a full table costs a turned-away sighting one more look.
        if !takes && self.home.contains(&range) {
            HOME_TAKEN.fetch_add(1, Relaxed);
            takes = true;
        }
        if !takes {
            TURNED_AWAY.fetch_add(1, Relaxed);
        }
        takes
    }

    /// Keeps the way back of `range`, or ends it: a store by the CPU after an earlier edge write shows whose memory it is.
    fn went_home_for(&mut self, range: (u64, u64), cause: Cause) {
        if keeps_way_back(range.1, cause) {
            self.went_home(range);
        } else if matches!(cause, Cause::Cpu { write: true, .. }) {
            self.home.remove(&range);
        }
    }

    /// `range` is taken from now on, however full the table is.
    fn went_home(&mut self, range: (u64, u64)) {
        if self.home.len() < MAX_HOME && self.home.insert(range) {
            HOME_KEPT.fetch_add(1, Relaxed);
        }
    }

    fn takes_with(&self, range: (u64, u64), on: bool) -> bool {
        let used = self.seen.len().saturating_sub(self.large_counted());
        let cap = super::knobs::promote_v4::max_cands(MAX);
        if used <= cap {
            if used > MAX {
                super::knobs::promote_v4::note_cands_headroom_taken();
            }
            return true;
        }
        on && self.seen.contains_key(&range)
    }

    /// Drops the candidates short of `hits` that were last written longer ago than `idle`.
    pub(super) fn expire(&mut self, hits: u32, idle: Duration) {
        if on() {
            let before = self.seen.len();
            let v4 = super::knobs::promote_v4::enabled();
            let effective_idle = if v4 { idle.min(super::knobs::promote_v4::UNRIPE_IDLE) } else { idle };
            self.expire_now(hits, effective_idle);
            let dropped = (before - self.seen.len()) as u64;
            EXPIRED.fetch_add(dropped, Relaxed);
            if v4 {
                super::knobs::promote_v4::note_cands_fast_expired(dropped);
            }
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
    out.push(("vram_shadow.cands.home_kept".into(), HOME_KEPT.load(Relaxed)));
    out.push(("vram_shadow.cands.home_taken".into(), HOME_TAKEN.load(Relaxed)));
    super::cands_large::counts(out);
    super::knobs::promote_v4::counts(out);
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: (u64, u64) = (0x73_4e65_1550, 1_536_000);

    /// The rules below are those of a table without room of its own for large ranges.
    fn full() -> Cands {
        super::super::cands_large::TEST_OFF.with(|c| c.set(true));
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
        super::super::cands_large::TEST_OFF.with(|c| c.set(true));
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
            "unchanged with both CANDS_EXPIRE and CANDS_LARGE off"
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

    #[test]
    fn a_range_an_edge_write_sent_home_gets_through_a_full_table_and_no_other_does() {
        let mut c = full();
        let other = (R.0 + 0x100_0000, R.1);
        // Stuck at one hit as in w360, or not there at all as after a second home.
        for there in [true, false] {
            c.seen.remove(&R);
            c.home.clear();
            if there {
                let mut e = Cand::new(false);
                e.hit(7);
                c.seen.insert(R, e);
            }
            assert!(!c.takes(R));
            c.went_home(R);
            assert!(c.takes(R) && !c.takes(other));
        }
        for i in 0..2 * MAX_HOME as u64 {
            c.went_home((i << 24, R.1));
        }
        assert_eq!(c.home.len(), MAX_HOME);
    }

    /// The whole way through the recording hook: hits count, the worker finds it ripe, and no table is looked at for it.
    #[test]
    fn the_way_back_ripens_in_a_full_table_and_arms_nothing() {
        let cfg = super::super::range_cfg();
        if mode() != Mode::Off || cfg.small_only || !cfg.is_candidate_len(R.1) || !cfg.hits_by_frame {
            return; // switches of the environment
        }
        super::super::life::TEST_NO_TICKS.store(true, Relaxed);
        super::super::CANDS.lock().seen = full().seen;
        let program = std::sync::Arc::<str>::from("993228c80de75c41");
        let frames = |n: u32| {
            for _ in 0..n {
                crate::frame::test_advance();
                super::super::note_dispatch_now(0x5c4a_9336, &[R], Some(Some(&program)));
            }
            super::super::CANDS.lock().seen.get(&R).map_or(0, |e| e.hits)
        };
        assert_eq!(frames(3), 0, "turned away");
        super::super::CANDS.lock().went_home(R);
        assert!(frames(3) >= super::super::min_hits());
        assert!(!super::super::counters::armed(), "a large range is not watched");
        std::thread::sleep(Duration::from_millis(super::super::delay_ms() + 50));
        assert!(super::super::ripe().contains(&(R.0, R.1, false)));
        // Tried while its ban lasts (it left the table): the next frames bring it back.
        assert_eq!(super::super::CANDS.lock().seen.get(&R).map(|e| e.hits), None);
        assert!(frames(3) >= super::super::min_hits());
    }

    #[test]
    fn only_a_large_range_and_only_an_edge_write_keeps_the_way_back() {
        assert!(keeps_way_back(R.1, Cause::EdgeWrite));
        assert!(!keeps_way_back(32_768, Cause::EdgeWrite), "watched: its sightings would arm the trace");
        for cause in [Cause::Cpu { write: true, ours: false }, Cause::Cpu { write: false, ours: false }, Cause::Straddle, Cause::Remap] {
            assert!(!keeps_way_back(R.1, cause));
        }
    }

    #[test]
    fn a_store_by_the_cpu_ends_the_way_back_an_edge_write_gave() {
        let mut c = full();
        c.went_home_for(R, Cause::EdgeWrite);
        for cause in [Cause::Cpu { write: false, ours: false }, Cause::Straddle, Cause::Remap] {
            c.went_home_for(R, cause);
            assert!(c.takes(R), "{cause:?} says nothing of who writes it");
        }
        c.went_home_for(R, Cause::Cpu { write: true, ours: false });
        assert!(!c.takes(R));
        c.went_home_for(R, Cause::EdgeWrite);
        assert!(c.takes(R));
    }

    #[test]
    fn the_values_of_the_switch() {
        assert_eq!([None, Some("0"), Some("home"), Some("1"), Some("x")].map(parse), [Mode::Unset, Mode::Off, Mode::Home, Mode::All, Mode::Off]);
    }
}
