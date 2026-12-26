use super::*;

const MS: fn(u64) -> Duration = Duration::from_millis;

#[test]
fn a_batch_ends_at_its_members_its_bytes_and_its_time() {
    let b = Bounds::halved(64, 0);
    assert!(b.takes(63, 0, BYTES, MS(0)) && !b.takes(64, 0, 4, MS(0)));
    assert!(!b.takes(1, BYTES - 4, 8, MS(0)) && !b.takes(1, 0, 4, PREPARE));
    assert!(b.takes(0, 0, 4 * BYTES, PREPARE), "a range over the limit moves by itself");
}

#[test]
fn breaks_end_at_a_batch_of_one() {
    let last = Bounds::halved(64, HALVED_MOST);
    assert_eq!((last.members, last.bytes), (1, BYTES >> HALVED_MOST));
    assert_eq!(Bounds::halved(8, HALVED_MOST).members, 1);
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
    broke(&ranges);
    assert_eq!(HALVED.load(Relaxed), 1);
    assert!(ranges.iter().all(|r| !wide::gave_up(r.0)), "the batch broke, not a range");
    let ripe = super::super::ripe();
    assert!(ranges.iter().all(|r| ripe.contains(r)), "{ripe:x?}");
    broke(&ranges[..1]);
    broke(&ranges[..1]);
    assert!(wide::gave_up(ranges[0].0) && !wide::gave_up(ranges[1].0));
    super::super::ripe();
    wide::test_reset();
    HALVED.store(before, Relaxed);
    super::super::life::TEST_NO_TICKS.store(false, Relaxed);
}
