use super::*;

const MS: fn(u64) -> Duration = Duration::from_millis;

#[test]
fn a_batch_ends_at_its_members_its_bytes_and_its_time() {
    let b = Bounds::halved(64, 0, SHORT.aim, (0, 0));
    assert!(b.takes(63, 0, BYTES, MS(0)) && !b.takes(64, 0, 4, MS(0)));
    assert!(!b.takes(1, BYTES - 4, 8, MS(0)) && !b.takes(1, 0, 4, PREPARE));
    assert!(b.takes(0, 0, 4 * BYTES, PREPARE), "a range over the limit moves by itself");
}

#[test]
fn breaks_end_at_a_batch_of_one() {
    let last = Bounds::halved(64, HALVED_MOST, SHORT.aim, (0, 0));
    assert_eq!((last.members, last.bytes), (1, BYTES >> HALVED_MOST));
    assert_eq!(Bounds::halved(8, HALVED_MOST, SHORT.aim, (0, 0)).members, 1);
    assert!(last.takes(0, 0, BYTES, MS(0)) && !last.takes(1, 4, 4, MS(0)));
}

#[test]
fn only_a_watched_range_whose_seal_holds_shares_a_wait() {
    if !counters::enabled() || !wide::sealed(true) {
        return; // switches of the environment
    }
    let _serial = crate::test_serial::lock();
    let at = 0x6c80_0000_0000;
    let _on = large_move::tests::Off::new(false);
    assert!(may_share((at, 1 << 20, false)) && may_share((at, 2048, true)));
    {
        let _off = large_move::tests::Off::new(true);
        assert!(!may_share((at, 1 << 20, false)), "nobody looks at its lists");
    }
    let _on = large_move::tests::Off::new(false);
    wide::broke(at);
    assert!(may_share((at, 1 << 20, false)));
    wide::broke(at);
    assert!(!may_share((at, 1 << 20, false)), "it broke twice by itself");
    wide::test_reset();
}

#[test]
fn a_broken_batch_keeps_its_ranges_as_candidates_and_halves_the_next() {
    let _serial = crate::test_serial::lock();
    super::super::life::TEST_NO_TICKS.store(true, Relaxed);
    let before = HALVED.swap(0, Relaxed);
    let ranges = [(0x6c90_0000_0000, 2048, true), (0x6c90_0010_0000, 1 << 20, false)];
    broke(&ranges, false);
    assert_eq!(HALVED.load(Relaxed), 0, "one ahead of it was stuck: not its size");
    broke(&ranges, true);
    assert_eq!(HALVED.load(Relaxed), 1);
    assert!(ranges.iter().all(|r| !wide::gave_up(r.0)), "the batch broke, not a range");
    let ripe = super::super::ripe();
    assert!(ranges.iter().all(|r| ripe.contains(r)), "{ripe:x?}");
    broke(&ranges[..1], true);
    broke(&ranges[..1], true);
    assert!(wide::gave_up(ranges[0].0) && !wide::gave_up(ranges[1].0));
    super::super::ripe();
    wide::test_reset();
    HALVED.store(before, Relaxed);
    super::super::life::TEST_NO_TICKS.store(false, Relaxed);
}

#[test]
fn a_batch_is_as_large_as_the_measured_rate_allows() {
    let at = |bytes, us| Bounds::halved(64, 0, SHORT.aim, (bytes, us)).bytes;
    assert_eq!(at(100, 90_000), BYTES, "nothing worth measuring was copied yet");
    assert_eq!(at(100 << 20, 100_000), 40 << 20, "1 MiB a ms");
    assert_eq!(at(100 << 20, 1_000), BYTES);
    assert_eq!(at(4 << 20, 4_000_000), BYTES_LEAST);
}

#[test]
fn few_small_ranges_wait_for_company_but_not_for_long() {
    let (t, mut since) = (Instant::now(), None);
    assert!(!waits_for_more(&mut since, 0, false, t) && since.is_none());
    assert!(!waits_for_more(&mut since, FEW, false, t) && !waits_for_more(&mut since, 1, true, t));
    assert!(waits_for_more(&mut since, 2, false, t) && waits_for_more(&mut since, 3, false, t + GATHER / 2));
    assert!(!waits_for_more(&mut since, 3, false, t + GATHER));
    assert!(waits_for_more(&mut since, 1, false, t + GATHER), "the next few wait anew");
}

#[test]
fn ranges_behind_a_long_batch_stay_looked_at() {
    if !counters::enabled() {
        return; // a switch of the environment
    }
    let _serial = crate::test_serial::lock();
    let _on = large_move::tests::Off::new(false);
    let (first, second) = (0x6ca0_0000_0000, 0x6ca1_0000_0000);
    let rest = VecDeque::from([(first, 1 << 20, false), (second, 1 << 20, false)]);
    keep_looked(rest.iter());
    let before = [first, second].map(|r| counters::asked_last(r, 1 << 20).expect("in the watch"));
    std::thread::sleep(MS(5));
    keep_looked(rest.iter());
    let after = [first, second].map(|r| counters::asked_last(r, 1 << 20).expect("in the watch"));
    assert!(after[0] > before[0] && after[1] > before[1], "{before:?} {after:?}");
}

/// 600 MB at the start of the world at the rate measured there: a handful of batches, each within what a submission waits for one.
#[test]
fn a_long_queue_goes_in_long_batches() {
    let rate = (460_000_000, 1_000_000);
    let batches = |mut left: u64| {
        let mut n = 0;
        while left > 0 {
            let pace = Pace::of(left);
            assert!(pace.aim < pace.most && pace.most < pace.hold && pace.hold <= seal::HOLD);
            left = left.saturating_sub(Bounds::halved(64, 0, pace.aim, rate).bytes);
            n += 1;
        }
        n
    };
    assert!(batches(600 << 20) <= 14, "{}", batches(600 << 20));
    assert_eq!((Pace::of(LONG_FROM - 1), Pace::of(LONG_FROM)), (SHORT, LONG));
}

#[test]
fn the_many_short_ranges_come_before_the_few_long_ones() {
    let mut r = vec![(0x100, 37 << 20, false), (0x900, 4 << 20, false), (0x200, 4 << 20, true), (0x300, 1 << 10, false)];
    in_turn(&mut r);
    assert_eq!(r.iter().map(|r| r.0).collect::<Vec<_>>(), [0x300, 0x200, 0x900, 0x100]);
}
