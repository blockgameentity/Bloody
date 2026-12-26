//! w401: a full table of small ranges, then a large range written every frame.

use super::*;

/// The second skinning ring of w401.
const RING: (u64, u64) = (0x70_92e0_0000, 50 << 20);

/// Whether the environment leaves the defaults these tests are about.
fn defaults() -> bool {
    let cfg = super::super::range_cfg();
    on() && !super::super::cands::on() && !cfg.small_only && cfg.hits_by_frame && super::super::min_hits() == 2 && cfg.is_candidate_len(RING.1)
}

fn full_of_small() -> Cands {
    let mut c = Cands::default();
    for i in 0..=MAX as u64 {
        let r = (0x10_0000 + i * 0x1000, 0x1000);
        assert!(c.takes(r));
        c.enter(r, || Cand::new(false)).hit(1);
    }
    c
}

#[test]
fn a_full_table_takes_a_large_range_and_still_no_small_one() {
    if !defaults() {
        return;
    }
    let mut c = full_of_small();
    let small = (0x7000_0000u64, 0x1000u64);
    assert!(c.takes(RING) && !c.takes(small));
    c.enter(RING, || Cand::new(false)).hit(2);
    assert!(!c.takes(small));
    // Large ranges that come and go make no room for small ones: those would arm the trace.
    c.settle_large(2, Duration::ZERO);
    assert!(!c.seen.contains_key(&RING) && !c.takes(small));
    TEST_OFF.with(|t| t.set(true));
    let old = c.takes(RING);
    TEST_OFF.with(|t| t.set(false));
    assert!(!old, "=0 is the old rule");
}

#[test]
fn a_late_range_needs_eight_frames_and_an_early_one_two() {
    if !defaults() {
        return;
    }
    let mut early = Cands::default();
    early.enter(RING, || Cand::new(false)).hit(1);
    assert_eq!(early.seen[&RING].need(2), 2);
    let mut c = full_of_small();
    for frame in 0..u64::from(LATE_HITS) {
        assert!(c.seen.get(&RING).is_none_or(|e| e.hits < e.need(2)), "{frame}");
        c.enter(RING, || Cand::new(false)).hit(frame);
    }
    assert!(c.seen[&RING].hits >= c.seen[&RING].need(2));
    // One that was ripe before the table filled up stays ripe.
    let other = (RING.0 + (1 << 30), RING.1);
    let mut e = Cand::new(false);
    e.hit(1);
    e.hit(2);
    c.seen.insert(other, e);
    c.enter(other, || unreachable!()).hit(3);
    assert!(!c.seen[&other].late);
}

#[test]
fn the_large_ones_are_bounded_and_make_room_again() {
    if !defaults() {
        return;
    }
    let mut c = Cands::default();
    let at = |i: usize| ((i as u64 + 1) << 32, 1u64 << 20);
    for i in 0..MAX_LARGE {
        assert!(c.takes(at(i)));
        c.enter(at(i), || Cand::new(false)).hit(1);
    }
    assert!(!c.takes(RING) && c.takes(at(3)), "one that is there still counts");
    c.enter(at(3), || unreachable!()).hit(2);
    c.settle_large(2, Duration::from_secs(3600));
    assert_eq!(c.large, MAX_LARGE, "all of them fresh");
    c.settle_large(2, Duration::ZERO);
    assert_eq!(c.seen.keys().collect::<Vec<_>>(), [&at(3)], "the ripe one waits for the worker");
    assert!(c.takes(RING));
}

/// The way of w401 through the recording hook: every dispatch noted, the worker finds the ring ripe, no table is looked at.
#[test]
fn a_ring_first_written_after_the_table_filled_ripens_and_a_served_one_is_not_proposed() {
    let _serial = crate::test_serial::lock();
    if !defaults() {
        return;
    }
    super::super::life::TEST_NO_TICKS.store(true, Relaxed);
    *super::super::CANDS.lock() = full_of_small();
    let armed = super::super::counters::armed();
    let program = std::sync::Arc::<str>::from("8df13f178f238e11");
    let r = (0x7a_b400_0000u64, 26_214_400u64);
    let frames = |n: u32| {
        for _ in 0..n {
            crate::frame::test_advance();
            super::super::note_dispatch_now(0x5c4a_9401, &[r], Some(Some(&program)));
        }
        super::super::CANDS.lock().seen.get(&r).map_or(0, |e| e.hits)
    };
    assert!(frames(LATE_HITS) >= LATE_HITS);
    assert_eq!(super::super::counters::armed(), armed, "a large range is not watched");
    std::thread::sleep(Duration::from_millis(super::super::delay_ms() + 50));
    assert!(super::super::ripe().contains(&(r.0, r.1, false)));

    let before = super::super::PUBLISHED.load_full();
    super::super::publish_for_test(r.0, r.1);
    let served = frames(3);
    {
        let _reg = super::super::REG.lock();
        super::super::publish(before.as_ref().clone());
    }
    let home = frames(1);
    *super::super::CANDS.lock() = Cands::default();
    assert_eq!((served, home), (0, 1), "quiet while served, proposed again once it went home");
}
