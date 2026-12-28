use super::*;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

struct Flag(Arc<AtomicBool>);
impl Drop for Flag {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

/// A retired thing outlives the submissions in flight when it was
/// retired, and goes once the queue is past them.
#[test]
fn a_retired_thing_waits_for_the_queue() {
    let _serial = crate::test_serial::lock();
    reset_for_test();
    note_issued(100);
    let dropped_a = Arc::new(AtomicBool::new(false));
    let dropped_b = Arc::new(AtomicBool::new(false));
    retire(Box::new(Flag(Arc::clone(&dropped_a))));
    note_issued(150);
    retire(Box::new(Flag(Arc::clone(&dropped_b))));
    release(100 + margin() - 1);
    assert!(!dropped_a.load(Relaxed), "a still in flight");
    assert!(!dropped_b.load(Relaxed), "b still in flight");
    release(100 + margin());
    assert!(dropped_a.load(Relaxed), "a released");
    assert!(!dropped_b.load(Relaxed), "b waits for its own margin");
    release(150 + margin());
    assert!(dropped_b.load(Relaxed), "b released");
}

/// What the issue path now does (`VICTORY_ISSUE_UNLOCKED`): the same things are due as with
/// `release_when`, nothing is dropped until `free`, and the counters read the same afterwards.
#[test]
fn taking_the_due_things_frees_nothing_until_free_and_frees_what_release_would() {
    let _serial = crate::test_serial::lock();
    let scenario = |take: bool| {
        reset_for_test();
        note_issued(100);
        let flags: Vec<Arc<AtomicBool>> = (0..3).map(|_| Arc::new(AtomicBool::new(false))).collect();
        retire(Box::new(Flag(Arc::clone(&flags[0]))));
        retire(Box::new(Flag(Arc::clone(&flags[1]))));
        note_issued(500);
        retire(Box::new(Flag(Arc::clone(&flags[2]))));
        let before = counts().2;
        // The queue is past the first two (issued 100 + margin) but not the third (500 + margin).
        let past = 100 + margin();
        if take {
            let gone = Gone(take_due(past, u64::MAX, true));
            assert_eq!(gone.len(), 2);
            assert!(flags.iter().all(|f| !f.load(Relaxed)), "nothing is dropped while the caller holds its locks");
            assert_eq!(counts().2, before, "and nothing is counted as released yet");
            gone.free();
        } else {
            release_when(past, u64::MAX, true);
        }
        (flags.iter().map(|f| f.load(Relaxed)).collect::<Vec<_>>(), counts().2 - before, deferred())
    };
    let old = scenario(false);
    let new = scenario(true);
    assert_eq!(old, new);
    assert_eq!(new.0, [true, true, false]);
    assert_eq!(new.1, 2);
}

/// A test double for an import: logs `unlist` and `free` in order.
struct Import {
    log: Arc<Mutex<Vec<&'static str>>>,
    frees: Arc<AtomicU64>,
    shared: bool,
}
impl Unlist for Import {
    fn unlist(&self) -> bool {
        if self.shared {
            return false;
        }
        self.log.lock().push("unlist");
        true
    }
}
impl Drop for Import {
    fn drop(&mut self) {
        self.log.lock().push("free");
        self.frees.fetch_add(1, Relaxed);
    }
}

fn import(log: &Arc<Mutex<Vec<&'static str>>>, frees: &Arc<AtomicU64>) -> Import {
    Import { log: Arc::clone(log), frees: Arc::clone(frees), shared: false }
}

/// (a) The range stays listed while pre-retirement work is in flight, then
/// leaves the table before the memory is freed on a subsequent published release.
#[test]
fn the_range_leaves_the_table_after_in_flight_work_and_before_free() {
    let _serial = crate::test_serial::lock();
    reset_for_test();
    let (log, frees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
    retire_unlisted(import(&log, &frees), 4096);
    assert!(log.lock().is_empty(), "stays listed at retire while in-flight work may name it");
    assert_eq!(deferred().0, 4096);
    release_when(u64::MAX, u64::MAX, true);
    assert_eq!(*log.lock(), ["unlist"], "unlisted once pre-retirement work completes, not freed yet");
    assert_eq!(deferred().0, 4096);
    release_when(u64::MAX, u64::MAX, true);
    assert_eq!(*log.lock(), ["unlist", "free"]);
    assert_eq!(deferred().0, 0);
    assert_eq!(deferred().1, 4096, "peak kept");
}

/// (b) Unlist waits for both pre-retirement timelines; free then waits for
/// the published table and any post-unlist timelines.
#[test]
fn a_free_waits_for_both_timelines_and_the_published_table() {
    let _serial = crate::test_serial::lock();
    reset_for_test();
    let (log, frees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
    note_issued(10);
    note_compute_issued(7);
    retire_unlisted(import(&log, &frees), 1);
    release_when(10 + margin() - 1, 7, true);
    assert!(log.lock().is_empty(), "graphics lane not past retire margin");
    release_when(10 + margin(), 6, true);
    assert!(log.lock().is_empty(), "compute lane not past retire value");
    // Pre-retirement work is now done: unlist happens here, even before publish.
    note_issued(10 + margin() + 5);
    note_compute_issued(9);
    release_when(10 + margin(), 7, true);
    assert_eq!(*log.lock(), ["unlist"]);
    assert_eq!(frees.load(Relaxed), 0, "must wait for publish + post-unlist drain");
    // Post-unlist: must wait for both the new issued timelines and published == true.
    release_when(10 + margin() + 4, 9, true);
    assert_eq!(frees.load(Relaxed), 0, "graphics lane not past post-unlist submission");
    release_when(10 + margin() + 5, 8, true);
    assert_eq!(frees.load(Relaxed), 0, "compute lane not past post-unlist submission");
    release_when(10 + margin() + 5, 9, false);
    assert_eq!(frees.load(Relaxed), 0, "table still admits the range");
    release_when(10 + margin() + 5, 9, true);
    assert_eq!(frees.load(Relaxed), 1);
    assert_eq!(*log.lock(), ["unlist", "free"]);
}

/// (c) Releasing again frees nothing twice; a shared owner skips unlist and drops once due.
#[test]
fn no_double_free_and_shared_owner_skips_unlist() {
    let _serial = crate::test_serial::lock();
    reset_for_test();
    let (log, frees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
    retire_unlisted(import(&log, &frees), 1);
    release_when(u64::MAX, u64::MAX, true);
    release_when(u64::MAX, u64::MAX, true);
    release_when(u64::MAX, u64::MAX, true);
    release_all();
    assert_eq!(frees.load(Relaxed), 1);

    let (slog, sfrees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
    retire_unlisted(Import { log: Arc::clone(&slog), frees: Arc::clone(&sfrees), shared: true }, 16);
    release_when(u64::MAX, u64::MAX, false);
    assert_eq!(*slog.lock(), ["free"], "shared owner drops immediately without waiting for publish");
    assert_eq!(sfrees.load(Relaxed), 1);
    assert_eq!(deferred().0, 0);
}

/// (d) Shutdown frees everything, due or not.
#[test]
fn shutdown_frees_everything() {
    let _serial = crate::test_serial::lock();
    reset_for_test();
    let (log, frees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
    note_issued(1_000);
    for _ in 0..3 {
        retire_unlisted(import(&log, &frees), 8);
    }
    release_when(0, 0, false);
    assert_eq!(frees.load(Relaxed), 0);
    release_all();
    assert_eq!(frees.load(Relaxed), 3);
    assert_eq!(deferred(), (0, 24, 0));
}

/// (e) A live `SubmitGuard` on compute blocks `PendingUnlist -> Unlisted`
/// until `finish_issued` records the compute timeline value, and free waits
/// for that value.
#[test]
fn pending_unlist_waits_for_concurrent_guard_submit_and_its_timeline() {
    let _serial = crate::test_serial::lock();
    reset_for_test();
    let (log, frees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
    retire_unlisted(import(&log, &frees), 64);

    let guard = begin_guard_submit(true);
    let gone = take_due(u64::MAX, u64::MAX, true);
    assert!(gone.is_empty());
    assert!(log.lock().is_empty(), "must not unlist while compute is between flush and issue");
    assert!(matches!(RETIRED.lock()[0].thing, Deferred::PendingUnlist(_)));

    guard.finish_issued(42);
    let gone = take_due(u64::MAX, u64::MAX, true);
    assert!(gone.is_empty());
    assert_eq!(*log.lock(), ["unlist"]);
    assert_eq!(RETIRED.lock()[0].due_compute, 42);

    release_when(u64::MAX, 41, true);
    assert_eq!(frees.load(Relaxed), 0, "must wait for compute submission 42");
    release_when(u64::MAX, 42, true);
    assert_eq!(frees.load(Relaxed), 1);
    assert_eq!(*log.lock(), ["unlist", "free"]);
}

/// (f) Dropping a `SubmitGuard` on submit failure clears the pre-issue count
/// so retirement does not stall.
#[test]
fn dropped_guard_submit_does_not_stall_retirement() {
    let _serial = crate::test_serial::lock();
    reset_for_test();
    let (log, frees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
    retire_unlisted(import(&log, &frees), 32);

    let guard = begin_guard_submit(true);
    assert!(take_due(u64::MAX, u64::MAX, true).is_empty());
    assert!(log.lock().is_empty());
    drop(guard);

    release_when(u64::MAX, u64::MAX, true);
    assert_eq!(*log.lock(), ["unlist"]);
    release_when(u64::MAX, u64::MAX, true);
    assert_eq!(*log.lock(), ["unlist", "free"]);
}


/// (g) Retired while a compute submission is past its guard begin and has no value yet: compute has no
/// margin, so the thing waits for the value that submission is about to get.
#[test]
fn a_retire_during_a_compute_issue_waits_for_that_submission() {
    let _serial = crate::test_serial::lock();
    reset_for_test();
    note_compute_issued(5);
    let dropped = Arc::new(AtomicBool::new(false));
    let guard = begin_guard_submit(true);
    retire(Box::new(Flag(Arc::clone(&dropped))));
    guard.finish_issued(6);
    release_with_compute(margin(), 5);
    assert!(!dropped.load(Relaxed), "compute submission 6 may name it");
    release_with_compute(margin(), 6);
    assert!(dropped.load(Relaxed));
}

/// (h) An async compute lane that stands still after work it finished holds nothing: what a steady stream of
/// retires keeps is bounded by the graphics margin, and all of it goes at the end.
#[test]
fn an_idle_compute_lane_never_makes_retired_things_pile_up() {
    let _serial = crate::test_serial::lock();
    reset_for_test();
    note_compute_issued(7);
    let frees = Arc::new(AtomicU64::new(0));
    struct Count(Arc<AtomicU64>);
    impl Drop for Count {
        fn drop(&mut self) {
            self.0.fetch_add(1, Relaxed);
        }
    }
    let total = 4 * margin();
    for submission in 1..=total {
        note_issued(submission);
        retire(Box::new(Count(Arc::clone(&frees))));
        release_with_compute(submission, 7);
        assert!(submission - frees.load(Relaxed) <= margin(), "at submission {submission}");
    }
    release_with_compute(total + margin(), 7);
    assert_eq!(frees.load(Relaxed), total);
    assert_eq!(deferred().2, 0);
}
