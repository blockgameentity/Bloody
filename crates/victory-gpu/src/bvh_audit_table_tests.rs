use super::*;

const FRAME: u64 = 160;

fn r(start: u64, end: u64, seen: u64) -> Range {
    Range { start, end, seen, seq: 0 }
}

/// The 36 MiB position buffer the three `bvh_skinning` kernels write in every run (w138-w140).
const OUT: (u64, u64) = (0x70f2_1200_00, 37_748_736);

fn precise() -> Audit {
    Audit::new(true, 1, 2)
}

#[test]
fn touching_and_overlapping_writes_merge_into_one_range() {
    let mut v = Vec::new();
    add_range(&mut v, 0x1000_0000, 0x100, 1, 1);
    add_range(&mut v, 0x1000_0100, 0x100, 2, 2); // adjacent
    add_range(&mut v, 0x1000_0080, 0x400, 3, 3); // inside + beyond
    assert_eq!(v, vec![Range { start: 0x1000_0000, end: 0x1000_0480, seen: 3, seq: 3 }]);
    add_range(&mut v, 0x2000_0000, 16, 3, 4);
    assert_eq!(v.len(), 2);
}

#[test]
fn a_range_not_written_for_a_long_time_is_forgotten() {
    let mut v = vec![r(0x1000_0000, 0x1000_1000, 5)];
    add_range(&mut v, 0x2000_0000, 16, 5 + STALE_FRAMES, 1);
    assert_eq!(v, vec![Range { start: 0x2000_0000, end: 0x2000_0010, seen: 5 + STALE_FRAMES, seq: 1 }]);
}

#[test]
fn the_oldest_range_goes_when_the_table_is_full() {
    let mut v = Vec::new();
    for i in 0..=KEEP as u64 {
        add_range(&mut v, 0x1_0000_0000 + i * 0x1_0000, 16, i, i);
    }
    assert_eq!(v.len(), KEEP);
    assert!(!v.iter().any(|x| x.seen == 0));
}

#[test]
fn overlap_is_half_open_and_ignores_empty_and_null_views() {
    let v = [r(0x1000_0000, 0x1000_1000, 1)];
    assert!(first_overlap(&v, &[(0x1000_1000, 16)]).is_none(), "starts at the end");
    assert!(first_overlap(&v, &[(0x0fff_fff0, 16)]).is_none(), "ends at the start");
    assert!(first_overlap(&v, &[(0x0fff_fff0, 17)]).is_some());
    assert!(first_overlap(&v, &[(0x1000_0800, 0)]).is_none(), "empty view");
    assert!(first_overlap(&v, &[(0x100, 0x2000_0000)]).is_none(), "address below 64 KiB is no view");
    assert_eq!(first_overlap(&v, &[(0x2000_0000, 8), (0x1000_0ff8, 8)]).map(|(view, _)| view), Some((0x1000_0ff8, 8)));
}

#[test]
fn subtracting_a_write_trims_splits_and_removes_ranges() {
    let mut v = vec![r(100_000, 200_000, 1)];
    assert!(subtract(&mut v, 300_000, 10).is_none(), "no overlap");
    assert_eq!(v.len(), 1);
    assert!(subtract(&mut v, 140_000, 10_000).is_some());
    assert_eq!(v, vec![r(100_000, 140_000, 1), r(150_000, 200_000, 1)], "split in two");
    subtract(&mut v, 90_000, 55_000); // eats the first and the front of the second
    assert_eq!(v, vec![r(150_000, 200_000, 1)], "front trimmed");
    subtract(&mut v, 0, u64::MAX);
    assert!(v.is_empty());
}

#[test]
fn a_producer_write_then_a_read_in_the_same_frame_is_a_sighting_and_trips_on_the_second_frame() {
    let mut a = precise();
    a.produce(&[OUT], FRAME);
    let first = a.draw(&[(OUT.0 + 4096, 4096)], FRAME);
    assert!(matches!(first.read, Read::Live { frames: 1, .. }));
    assert!(!first.trip, "one frame is not confirmed");
    let again = a.dispatch(&[], &[(OUT.0, 64)], FRAME);
    assert!(!again.trip, "the same frame again is still one frame");
    a.produce(&[OUT], FRAME + 16);
    let second = a.draw(&[(OUT.0, 64)], FRAME + 16);
    assert!(matches!(second.read, Read::Live { frames: 2, .. }));
    assert!(second.trip, "a real consumer repeats every frame");
}

#[test]
fn a_writer_after_the_producer_is_reuse_and_the_reader_behind_it_sees_nothing() {
    // w140: CS_ClearCulledMeshletOffsets / CS_InitBatchCullDispatchArgs recycle the memory a producer listed.
    let mut a = Audit::new(true, 1, 1);
    a.produce(&[(0x73aa_a64c_00, 55_808)], FRAME);
    let clear = a.dispatch(&[(0x73aa_a64c_00, 55_808)], &[], FRAME);
    assert!(clear.reuse.is_some());
    assert!(!clear.trip);
    let reader = a.dispatch(&[], &[(0x73aa_a64c_00, 4096)], FRAME);
    assert_eq!(reader.read, Read::None);
    assert!(!reader.trip);
    assert!(a.ranges.is_empty());
}

#[test]
fn a_writer_trims_only_what_it_covers_so_a_reader_of_the_rest_still_trips() {
    let mut a = Audit::new(true, 1, 1);
    a.produce(&[OUT], FRAME);
    let w = a.dispatch(&[(OUT.0, 1 << 20)], &[], FRAME); // a 1 MiB writer at the front
    assert!(w.reuse.is_some());
    let front = a.draw(&[(OUT.0, 4096)], FRAME);
    assert_eq!(front.read, Read::None, "the front was overwritten");
    let rest = a.draw(&[(OUT.0 + (8 << 20), 4096)], FRAME);
    assert!(rest.trip, "the untouched rest is still the skinning output");
}

#[test]
fn reads_judge_before_the_same_dispatch_writes() {
    let mut a = Audit::new(true, 1, 1);
    a.produce(&[OUT], FRAME);
    let rmw = a.dispatch(&[(OUT.0, 4096)], &[(OUT.0, 4096)], FRAME);
    assert!(rmw.trip, "a dispatch reads before it writes");
    assert!(rmw.reuse.is_some());
}

#[test]
fn a_read_of_a_range_written_many_frames_ago_is_stale() {
    // The producer's last write is frames old: the memory has been recycled since, the audit only forgot to say so.
    let mut a = Audit::new(true, 1, 1);
    a.produce(&[OUT], FRAME);
    let late = a.dispatch(&[], &[(OUT.0, 64)], FRAME + 16);
    assert!(matches!(late.read, Read::Stale { .. }));
    assert!(!late.trip);
    // With a window of 16 it was live.
    let mut wide = Audit::new(true, 16, 1);
    wide.produce(&[OUT], FRAME);
    assert!(wide.dispatch(&[], &[(OUT.0, 64)], FRAME + 16).trip);
}

#[test]
fn a_live_range_beats_a_stale_one_in_the_same_read() {
    let mut a = Audit::new(true, 1, 1);
    a.produce(&[(0x1000_0000, 0x1000)], FRAME - 160);
    a.produce(&[(0x2000_0000, 0x1000)], FRAME);
    let both = a.draw(&[(0x1000_0000, 16), (0x2000_0000, 16)], FRAME);
    assert!(matches!(both.read, Read::Live { range, .. } if range.start == 0x2000_0000));
}

#[test]
fn a_producer_of_the_next_frame_recorded_ahead_is_live_for_a_reader_one_frame_back() {
    let mut a = Audit::new(true, 1, 1);
    a.produce(&[OUT], FRAME + 1);
    assert!(a.draw(&[(OUT.0, 64)], FRAME).trip);
}

#[test]
fn views_below_the_null_page_and_empty_ones_are_ignored() {
    let mut a = precise();
    a.produce(&[(0x100, 4096), (OUT.0, 0)], FRAME);
    assert!(a.ranges.is_empty());
}

#[test]
fn the_first_audit_trips_on_any_overlap_of_a_write_or_a_read() {
    let mut a = Audit::new(false, 1, 2);
    a.produce(&[OUT], FRAME);
    // A clear of the memory, 100 frames later: the old audit called it a consumer.
    let clear = a.dispatch(&[(OUT.0, 4096)], &[], FRAME + 100);
    assert!(clear.trip);
    assert!(a.draw(&[(OUT.0, 4096)], FRAME + 100).trip);
    assert!(!Audit::new(false, 1, 2).draw(&[(OUT.0, 4096)], FRAME).trip, "nothing registered");
}

#[test]
fn a_range_survives_its_own_producers_frame_counter_wrapping_nothing() {
    // seq grows with every event, so a producer after a reuse is a new live range.
    let mut a = Audit::new(true, 1, 1);
    a.produce(&[OUT], FRAME);
    a.dispatch(&[OUT], &[], FRAME);
    assert!(a.ranges.is_empty());
    a.produce(&[OUT], FRAME);
    assert_eq!(a.ranges.len(), 1);
    assert!(a.ranges[0].seq > 1);
}
