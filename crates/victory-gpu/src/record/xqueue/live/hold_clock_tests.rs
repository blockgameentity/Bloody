//! The hold limit on a clock of the test's own: the model and [`State::settle`], no thread, no memory.

use super::*;
use crate::record::submit2::QueueLane::Graphics;

const LIMIT: Duration = Duration::from_millis(2000);
/// The labels of two title queues (any value that is no live address: nothing reads them here).
const A: FenceId = 0x7000;
const B: FenceId = 0x7008;

struct Rig {
    st: State<u32>,
    began: Instant,
    ms: u64,
    per_hold: bool,
    /// What the fences hold.
    fences: FxHashMap<FenceId, u64>,
}

impl Rig {
    fn new(per_hold: bool) -> Self {
        Rig { st: State::new(Model::new()), began: Instant::now(), ms: 0, per_hold, fences: FxHashMap::default() }
    }

    fn at(&self, ms: u64) -> Instant {
        self.began + Duration::from_millis(ms)
    }

    fn read(&self) -> Vec<Read> {
        let m = &self.st.model;
        m.holds()
            .into_iter()
            .map(|(queue, fence, value)| {
                let now = Some(self.fences.get(&fence).copied().unwrap_or(0));
                Read { queue, fence, value, hold: m.hold_id(queue), now }
            })
            .collect()
    }

    fn judge(&mut self, read: &[Read], read_ms: u64) -> bool {
        let j = Judge { read_at: self.at(read_ms), now: self.at(self.ms), limit: LIMIT, per_hold: self.per_hold, precise: false };
        self.st.settle(read, j)
    }

    /// A poll that takes no time.
    fn poll(&mut self) -> bool {
        let read = self.read();
        self.judge(&read, self.ms)
    }

    fn forced(&self) -> u64 {
        self.st.model.stats.resolved_by_force
    }

    /// Polls every ms until something is forced: at which ms.
    fn until_forced(&mut self, stop: u64) -> Option<u64> {
        while self.ms < stop {
            self.ms += 1;
            if self.poll() {
                return Some(self.ms);
            }
        }
        None
    }

    /// Runs what is ready; a held signal reaches its fence at once.
    fn drain(&mut self) -> Vec<u32> {
        let mut ran = Vec::new();
        while let Some(n) = self.st.model.next() {
            match n {
                Next::Issue(t) => {
                    ran.push(t.payload);
                    self.st.model.issued(t.queue, t.lane, t.epoch, t.waits, Some(u64::from(t.payload)));
                }
                Next::Tell { fence, value, .. } => {
                    self.fences.insert(fence, value);
                }
                Next::Run(..) => unreachable!("no callbacks here"),
            }
        }
        ran
    }
}

/// 100 holds of 40 ms each on one queue. Each ends and the next begins between two polls.
fn chained(per_hold: bool) -> u64 {
    let mut r = Rig::new(per_hold);
    assert!(r.st.model.wait(1, A, 1, 0, true));
    for v in 1..=100u64 {
        for _ in 0..40 {
            r.ms += 1;
            r.poll();
        }
        r.fences.insert(A, v);
        r.st.model.cpu_reached(A, v);
        r.st.model.wait(1, A, v + 1, v, true);
        assert!(r.st.model.is_held(1), "the next hold is open before the poll looks");
    }
    r.forced()
}

#[test]
fn short_holds_in_a_row_are_never_forced() {
    assert_eq!(chained(true), 0);
    assert!(chained(false) > 0, "the old age per queue forces them: the test shows the fault");
}

/// The next hold may come from the backlog, which passes no `Live::wait`.
#[test]
fn a_hold_the_backlog_opens_has_a_clock_of_its_own() {
    let mut r = Rig::new(true);
    assert!(r.st.model.wait(1, A, 1, 0, true));
    assert!(r.st.model.wait(1, B, 1, 0, true));
    r.poll();
    r.ms = 1900;
    assert!(!r.poll());
    r.st.model.cpu_reached(A, 1);
    assert!(r.drain().is_empty());
    assert_eq!(r.st.model.holds()[..], [(1, B, 1)]);
    assert_eq!(r.until_forced(10_000), Some(1901 + 2001), "the limit runs from this hold's first poll");
}

#[test]
fn a_stuck_hold_is_forced_at_the_limit_as_before() {
    let at = |per_hold| {
        let mut r = Rig::new(per_hold);
        assert!(r.st.model.wait(1, A, 5, 4, true));
        assert!(matches!(r.st.model.submit(1, Graphics, false, 9), Admit::Held));
        r.fences.insert(A, 4);
        assert!(!r.poll());
        let at = r.until_forced(10_000);
        assert_eq!(r.drain(), [9]);
        assert_eq!(r.forced(), 1);
        at
    };
    assert_eq!(at(true), Some(2001));
    assert_eq!(at(false), Some(2001));
}

/// Queue 1 waits for what queue 2 signals behind its own wait, and the other way round.
#[test]
fn a_two_queue_cycle_is_still_broken() {
    for per_hold in [true, false] {
        let mut r = Rig::new(per_hold);
        let m = &mut r.st.model;
        assert!(m.wait(1, A, 1, 0, true));
        assert_eq!(m.signal(1, B, 1), Told::Held);
        let _ = m.submit(1, Graphics, false, 1);
        assert!(m.wait(2, B, 1, 0, true));
        assert_eq!(m.signal(2, A, 1), Told::Held);
        let _ = m.submit(2, Graphics, false, 2);
        assert!(!r.poll());
        assert_eq!(r.until_forced(10_000), Some(2001), "per_hold {per_hold}");
        let mut ran = r.drain();
        ran.sort_unstable();
        assert_eq!(ran, [1, 2]);
        assert!(!r.st.model.has_holds());
    }
}

/// A cycle met again every frame: each round is broken at the limit, none is taken for progress.
#[test]
fn a_cycle_that_comes_back_is_broken_each_time_at_the_limit() {
    let mut r = Rig::new(true);
    for round in 1..=3u64 {
        let m = &mut r.st.model;
        assert!(m.wait(1, A, round, round - 1, true));
        m.signal(1, B, round);
        assert!(m.wait(2, B, round, round - 1, true));
        m.signal(2, A, round);
        assert!(!r.poll());
        let began = r.ms;
        assert_eq!(r.until_forced(100_000), Some(began + 2001));
        r.drain();
        assert!(!r.st.model.has_holds());
        r.poll();
    }
}

/// A queue held by something real is not kept alive by another one that moves.
#[test]
fn progress_of_another_queue_does_not_restart_a_stuck_hold() {
    let mut r = Rig::new(true);
    assert!(r.st.model.wait(1, A, 1, 0, true));
    assert!(r.st.model.wait(2, B, 1, 0, true));
    r.poll();
    for v in 1..=20u64 {
        r.ms += 99;
        assert!(!r.poll());
        r.st.model.cpu_reached(B, v);
        r.st.model.wait(2, B, v + 1, v, true);
        r.fences.insert(B, v);
    }
    assert_eq!(r.until_forced(10_000), Some(2001));
    assert!(!r.st.model.is_held(1) && r.st.model.is_held(2));
}

/// A poll stuck for 5 s between its read and the lock: the hold it read ended long ago, and the one the
/// queue is in now is new. The old rule ended that one (w321: `held_ms=5850`).
#[test]
fn a_late_poll_does_not_end_a_hold_it_did_not_read() {
    for (per_hold, forced) in [(true, 0), (false, 1)] {
        let mut r = Rig::new(per_hold);
        assert!(r.st.model.wait(1, A, 1, 0, true));
        r.poll();
        let read = r.read();
        r.ms = 5000;
        r.st.model.cpu_reached(A, 1);
        assert!(r.st.model.wait(1, A, 2, 1, true));
        r.judge(&read, 1);
        assert_eq!(r.forced(), forced, "per_hold {per_hold}");
    }
}

/// The same hold after a late poll: its value is from before the limit, so it is read once more; then it ends.
#[test]
fn a_late_poll_reads_again_before_it_ends_a_hold() {
    let mut r = Rig::new(true);
    assert!(r.st.model.wait(1, A, 1, 0, true));
    r.poll();
    let read = r.read();
    r.ms = 5000;
    assert!(!r.judge(&read, 1));
    assert!(r.st.model.is_held(1));
    assert_eq!(r.until_forced(10_000), Some(5001), "the next poll, not another limit");
}

/// The counters are the process's and tests may share it, so this looks at growth only.
#[test]
fn the_counters_tell_false_timeouts_from_real_ones() {
    let get = || (TIMEOUT_REAL.load(Relaxed), TIMEOUT_FALSE.load(Relaxed));
    let (r0, f0) = get();
    chained(true);
    let (_, f1) = get();
    assert!(f1 > f0, "the old rule would have ended a hold here");
    let mut r = Rig::new(true);
    r.st.model.wait(1, A, 1, 0, true);
    r.poll();
    r.until_forced(10_000);
    assert!(get().0 > r0);
}
