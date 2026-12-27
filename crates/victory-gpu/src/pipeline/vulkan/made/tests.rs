use super::*;

/// w289: 905 used graphics pipelines were dropped while idle; the draws of their next use were lost.
#[test]
fn a_pipeline_a_draw_used_is_never_evicted() {
    let _serial = crate::test_serial::lock();
    let policy = super::super::super::cold_evict::Policy::build(1_000_000, 600, 10_000_000, true, 0, 0, 1, 1);
    // No pipeline object in either slot: an eviction shows as "empty again".
    let slot = |bound: bool| {
        let s = Slot::default();
        s.store_backed.store(true, Ordering::Release);
        s.started.store(true, Ordering::Release);
        s.last_used_frame.store(1, Ordering::Release);
        s.last_used_ms.store(1, Ordering::Release);
        s.ever_bound.store(bound, Ordering::Release);
        s.state.store(STATE_READY, Ordering::Release);
        assert!(s.evict_if_cold(policy).is_none());
        s
    };
    assert!(slot(true).is_finished(), "used once: kept");
    assert!(slot(false).is_empty(), "never used: goes");
}

#[test]
fn an_unstarted_slot_never_waits() {
    let _serial = crate::test_serial::lock();
    Slot::default().wait();
}

/// A compile that never finishes costs one submission the limit, and
/// later ones nothing: the title's thread is never parked behind it.
#[test]
fn a_slow_compile_is_waited_for_once_and_boundedly() {
    let _serial = crate::test_serial::lock();
    let slot = Slot::default();
    slot.started.store(true, Ordering::Release);
    slot.set_running(true);
    let first = std::time::Instant::now();
    slot.wait();
    let took = first.elapsed();
    assert!(took >= wait_limit(), "waited {took:?}");
    assert!(took < wait_limit() + std::time::Duration::from_secs(2), "waited {took:?}");
    let again = std::time::Instant::now();
    slot.wait();
    assert!(again.elapsed() < std::time::Duration::from_millis(5), "a given-up slot is not waited for");
}

/// A compile no worker has taken up costs a submission the grace, once;
/// `queued_ok` (VICTORY_PIPE_WAIT_QUEUED=1) restores the full wait.
#[test]
fn a_queued_compile_is_not_waited_for() {
    let _serial = crate::test_serial::lock();
    let limit = std::time::Duration::from_millis(200);
    let slot = Slot::default();
    slot.started.store(true, Ordering::Release);
    let at = std::time::Instant::now();
    slot.wait_for_mode(limit, false);
    assert!(at.elapsed() < limit / 2, "queued: only the grace, took {:?}", at.elapsed());
    assert!(!slot.gave_up.load(Ordering::Acquire), "not a give-up: a worker may still take it up");
    let again = std::time::Instant::now();
    slot.wait_for_mode(limit, false);
    assert!(again.elapsed() < std::time::Duration::from_micros(300), "the skip is remembered");
    let old = std::time::Instant::now();
    slot.wait_for_mode(std::time::Duration::from_millis(40), true);
    assert!(old.elapsed() >= std::time::Duration::from_millis(40), "the old policy waits for a queued job");
}

/// A queued compile a worker takes up inside the grace is waited for.
#[test]
fn a_compile_that_starts_during_the_grace_is_waited_for_to_its_end() {
    let _serial = crate::test_serial::lock();
    let slot = Arc::new(Slot::default());
    slot.started.store(true, Ordering::Release);
    let worker_slot = Arc::clone(&slot);
    let (started, starts) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let complete = worker_slot.completion();
        worker_slot.set_running(true);
        started.send(std::time::Instant::now()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(60));
        drop(complete);
    });
    // Wait for the worker's start: a loaded machine may schedule it after the grace is over.
    let at: std::time::Instant = starts.recv().unwrap();
    slot.wait_for_mode(std::time::Duration::from_millis(500), false);
    assert!(at.elapsed() >= std::time::Duration::from_millis(60), "waited to the end: {:?}", at.elapsed());
    assert!(*slot.done.lock());
    worker.join().unwrap();
}

/// A job put back in a queue (a re-queue onto another lane) is queued again.
#[test]
fn a_requeued_compile_stops_counting_as_running() {
    let slot = Slot::default();
    slot.set_running(true);
    slot.set_running(false);
    assert!(!slot.running.load(Ordering::Acquire));
    assert!(slot.begin(), "restart");
    assert!(!slot.running.load(Ordering::Acquire));
}

#[test]
fn completion_releases_a_waiter_even_when_the_build_unwinds() {
    let _serial = crate::test_serial::lock();
    let slot = Arc::new(Slot::default());
    slot.started.store(true, Ordering::Release);
    let waiting = Arc::clone(&slot);
    let waiter = std::thread::spawn(move || waiting.wait());
    std::thread::yield_now();
    let worker_slot = Arc::clone(&slot);
    let worker = std::thread::spawn(move || {
        let _complete = worker_slot.completion();
        panic!("synthetic pipeline build panic");
    });
    assert!(worker.join().is_err());
    waiter.join().expect("panic completion releases the submission");
}

const UNKNOWN: &str =
    "vkCreateGraphicsPipelines: An unknown error has occurred, due to an implementation or application bug";

/// A transient refusal puts the slot back to "not started" for the
/// backoff: no bind restarts it before, the first one after does, and the
/// restart makes a submission wait for the new build.
#[test]
fn a_transient_refusal_is_restarted_by_the_first_bind_after_its_backoff() {
    let _serial = crate::test_serial::lock();
    if super::super::super::driver_retry::max_attempts() == 0 {
        return;
    }
    let slot = Arc::new(Slot::default());
    assert!(slot.begin(), "the first bind starts the build");
    assert!(!slot.begin(), "and only the first");
    let complete = slot.completion();
    super::super::super::driver_retry::clear();
    assert!(super::super::super::driver_retry::note(UNKNOWN));
    COUNTS[1].fetch_add(1, Ordering::Relaxed);
    let refused_before = COUNTS[1].load(Ordering::Relaxed);
    let mut released = false;
    assert!(retry_after_refusal(&slot, &[], || {
        drop(complete);
        released = true;
    }));
    assert!(released, "waiters are released before the slot reopens");
    assert_eq!(COUNTS[1].load(Ordering::Relaxed), refused_before - 1, "a retried key is not refused");
    assert_eq!(slot.attempts(), 1);
    assert!(!slot.started.load(Ordering::Acquire));
    assert!(!slot.begin(), "no restart inside the 1 s backoff");
    slot.retry_at_ms.store(1, Ordering::Release);
    assert!(slot.begin(), "the first bind after the backoff restarts it");
    assert!(!*slot.done.lock(), "a submission waits for the restarted build");
    super::super::super::driver_gate::reset_for_tests();
}

#[test]
fn a_refusal_that_is_not_transient_is_final() {
    let _serial = crate::test_serial::lock();
    let slot = Slot::default();
    assert!(slot.begin());
    super::super::super::driver_retry::clear();
    assert!(!super::super::super::driver_retry::note("pixel 0123 is not a module: bad"));
    assert!(!retry_after_refusal(&slot, &[], || panic!("not released here")));
    assert!(slot.started.load(Ordering::Acquire), "stays started: the caller records the refusal");
    assert_eq!(slot.attempts(), 0);
}

#[test]
fn the_last_attempt_is_final() {
    let _serial = crate::test_serial::lock();
    let max = super::super::super::driver_retry::max_attempts();
    let slot = Slot::default();
    slot.attempts.store(max, Ordering::Release);
    assert!(slot.begin());
    super::super::super::driver_retry::clear();
    super::super::super::driver_retry::note(UNKNOWN);
    assert!(!retry_after_refusal(&slot, &[], || panic!("no retry left")));
    assert!(!super::super::super::driver_retry::pending(), "the flag is consumed");
    super::super::super::driver_gate::reset_for_tests();
}

/// w355: a cached make stood in a queue longer than the grace of 0.5 ms and its draws were dropped.
#[test]
fn a_queued_cached_make_is_waited_for_out_of_the_frames_share() {
    let _serial = crate::test_serial::lock();
    let share = super::draw_wait::Share::new(std::time::Duration::from_secs(20));
    let slot = Arc::new(Slot::default());
    slot.started.store(true, Ordering::Release);
    let complete = slot.completion();
    let worker = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(30));
        drop(complete);
    });
    let at = std::time::Instant::now();
    assert!(slot.wait_shared(&share));
    assert!(*slot.done.lock() && at.elapsed() < std::time::Duration::from_secs(10));
    assert!(slot.blocked.load(Ordering::Relaxed) >= super::super::super::async_queue::MAX_URGENCY, "it goes to the front of its queue");
    worker.join().unwrap();
}

#[test]
fn a_cached_make_that_does_not_come_costs_one_share_and_no_more() {
    let _serial = crate::test_serial::lock();
    let limit = std::time::Duration::from_millis(20);
    let share = super::draw_wait::Share::new(limit);
    let slot = Slot::default();
    slot.started.store(true, Ordering::Release);
    assert!(slot.wait_shared(&share));
    assert!(!slot.gave_up.load(Ordering::Acquire));
    crate::frame::test_advance();
    let again = std::time::Instant::now();
    assert!(slot.wait_shared(&share), "it had its time: not the old wait either");
    assert!(again.elapsed() < limit / 2, "took {:?}", again.elapsed());
}

/// w405: the first world frame and a cut ask for many cached pipelines at once.
#[test]
fn many_cached_makes_under_way_are_a_burst_until_they_are_done() {
    let _serial = crate::test_serial::lock();
    let slots: Vec<Arc<Slot>> = (0..8).map(|_| Arc::default()).collect();
    for slot in &slots {
        assert!(!super::draw_wait::burst());
        slot.set_known(false);
        slot.set_known(true);
        slot.set_known(true);
    }
    assert!(super::draw_wait::burst());
    drop(slots[0].completion());
    assert!(!super::draw_wait::burst(), "seven are left");
    for slot in &slots {
        drop(slot.completion());
        drop(slot.completion());
    }
    slots[0].set_known(true);
    assert!(!super::draw_wait::burst(), "each was counted once and left once");
    drop(slots[0].completion());
}
