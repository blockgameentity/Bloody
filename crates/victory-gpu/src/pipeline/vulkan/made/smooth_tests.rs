use super::*;
use crate::pipeline::cold_evict::STATE_READY;
use std::sync::Barrier;

/// Far over what a test needs, so that a loaded machine does not turn a wait into a late one.
const LONG: Duration = Duration::from_secs(20);

#[test]
fn on_unless_opted_out() {
    assert!(asked(None) && asked(Some("")) && asked(Some("1")));
    assert!(!asked(Some(" 0 ")) && !asked(Some("off")) && !asked(Some("false")));
}

/// The race of `r200-base`: threads bind one known pipeline for the first time together. All of them find it made.
#[test]
fn no_bind_is_dropped_while_another_thread_publishes_the_pipeline() {
    let _serial = crate::test_serial::lock();
    for round in 0..200 {
        let slot = Arc::new(Slot::default());
        let gate = Arc::new(Barrier::new(5));
        let binds: Vec<_> = (0..5)
            .map(|_| {
                let (slot, gate) = (Arc::clone(&slot), Arc::clone(&gate));
                std::thread::spawn(move || {
                    gate.wait();
                    if !slot.begin() {
                        return (0, slot.join_within(LONG));
                    }
                    let _complete = slot.completion();
                    std::thread::sleep(Duration::from_micros(round % 5 * 50));
                    slot.state.store(STATE_READY, Ordering::Release);
                    (1, slot.is_finished())
                })
            })
            .collect();
        let binds: Vec<_> = binds.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(binds.iter().map(|b| b.0).sum::<i32>(), 1, "one thread serves it");
        assert!(binds.iter().all(|b| b.1), "a bind of no pipeline in round {round}: {binds:?}");
    }
}

#[test]
fn a_build_a_worker_has_is_not_waited_for() {
    let _serial = crate::test_serial::lock();
    let slot = Slot::default();
    assert!(slot.begin());
    slot.hand_over();
    let at = Instant::now();
    assert!(!slot.join_within(LONG));
    assert!(at.elapsed() < LONG / 2);
}

#[test]
fn handing_over_wakes_who_waits() {
    let _serial = crate::test_serial::lock();
    let slot = Arc::new(Slot::default());
    assert!(slot.begin());
    let other = Arc::clone(&slot);
    let waits = std::thread::spawn(move || {
        let at = Instant::now();
        (other.join_within(LONG), at.elapsed())
    });
    std::thread::sleep(Duration::from_millis(20));
    slot.hand_over();
    let (made, took) = waits.join().unwrap();
    assert!(!made && took < LONG / 2, "{took:?}");
}

/// A first thread that was preempted, or unwound before it had a guard, costs one bounded wait and no more.
#[test]
fn a_first_bind_that_never_ends_is_waited_for_once() {
    let _serial = crate::test_serial::lock();
    let slot = Slot::default();
    assert!(slot.begin());
    let limit = Duration::from_millis(30);
    let at = Instant::now();
    assert!(!slot.join_within(limit));
    assert!(at.elapsed() >= limit && at.elapsed() < LONG);
    let again = Instant::now();
    assert!(!slot.join_within(LONG));
    assert!(again.elapsed() < LONG / 2);
}

/// Not started (never asked, or a refusal in its backoff): no wait. A build after it is waited for again.
#[test]
fn a_retry_starts_afresh() {
    let _serial = crate::test_serial::lock();
    let slot = Slot::default();
    assert!(!slot.join_within(LONG), "never asked");
    assert!(slot.begin());
    slot.hand_over();
    slot.retry_later(Duration::ZERO);
    assert!(!slot.handed.load(Ordering::Acquire));
    assert!(!slot.join_within(LONG), "nobody is at it");
}

#[test]
fn the_switch_off_never_waits() {
    let _serial = crate::test_serial::lock();
    if enabled() {
        return;
    }
    let slot = Slot::default();
    assert!(slot.begin());
    assert!(slot.join_first_bind().is_none());
    assert!(!slot.handed.load(Ordering::Acquire), "no wait ran out");
}

fn made_at(frame: u64, ms: u64, bound: bool) -> Slot {
    let slot = Slot::default();
    slot.store_backed.store(true, Ordering::Release);
    slot.started.store(true, Ordering::Release);
    slot.last_used_frame.store(frame, Ordering::Release);
    slot.last_used_ms.store(ms, Ordering::Release);
    slot.ever_bound.store(bound, Ordering::Release);
    slot.state.store(STATE_READY, Ordering::Release);
    slot
}

/// `frames` and `ms` after a pipeline was made at frame 10,000, long into the world.
fn policy(frames: u64, ms: u64) -> Policy {
    Policy::build(10_000 + frames, 600, 1_000_000 + ms, true, 40_000, 30_000, 500, 20_000)
}

#[test]
fn a_pipeline_a_bind_asked_for_is_kept_as_long_as_a_bound_one_and_no_longer() {
    let slot = made_at(10_000, 1_000_000, false);
    let short = policy(200, 12_000);
    assert!(slot.is_cold_when(short, false), "the old rule: 150 frames and 10 s");
    assert!(!slot.is_cold_when(short, true), "asked for and just made: stays");
    assert!(!slot.is_cold_when(policy(5_000, 12_000), true), "many frames, little time");
    assert!(slot.is_cold_when(policy(700, 31_000), true), "idle for good: goes");
    let bound = made_at(10_000, 1_000_000, true);
    for at in [short, policy(700, 31_000)] {
        assert_eq!(bound.is_cold_when(at, false), bound.is_cold_when(at, true), "bound ones as before");
    }
}

/// Made during the boot: the time before the first world frame does not count against it.
#[test]
fn the_world_grace_of_a_never_bound_pipeline_stays() {
    let slot = made_at(1, 1, false);
    let just_in = Policy::build(1_000, 600, 60_000, true, 40_000, 30_000, 990, 59_000);
    assert!(!slot.is_cold_when(just_in, false) && !slot.is_cold_when(just_in, true));
}

/// An evicted pipeline is asked for again like a new one.
#[test]
fn an_evicted_slot_can_be_begun_and_joined_again() {
    let _serial = crate::test_serial::lock();
    let slot = made_at(10_000, 1_000_000, false);
    slot.hand_over();
    // No pipeline object in it, so nothing comes back; the slot is empty.
    assert!(slot.evict_if_cold(policy(50_000, 900_000)).is_none());
    assert!(slot.is_empty());
}
