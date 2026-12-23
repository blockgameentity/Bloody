//! The life of a tally block, with host memory for the card's.

use std::collections::VecDeque;
use std::sync::Arc;

use super::*;
use crate::dxr_record::submit::life::due;

/// A range of a slab: what one tenant leaves, the next finds.
#[derive(Clone)]
struct Range(Arc<Mutex<Vec<u8>>>);

impl Range {
    fn new() -> Self {
        Range(Arc::new(Mutex::new(vec![0xee; BYTES])))
    }
    /// What the pass writes.
    fn card(&self, words: &[(usize, u32)]) {
        let mut bytes = self.0.lock();
        for &(at, v) in words {
            bytes[4 * at..4 * at + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

impl Block for Range {
    fn write(&mut self, data: &[u8]) -> Option<()> {
        self.0.lock()[..data.len()].copy_from_slice(data);
        Some(())
    }
    fn read(&self, out: &mut [u8]) -> Option<()> {
        out.copy_from_slice(&self.0.lock()[..out.len()]);
        Some(())
    }
}

fn tally(range: &Range, instances: u32, frame: u64) -> Tally<Range> {
    let t = Tally::new(range.clone(), instances, frame).unwrap();
    t.recorded();
    t
}

#[test]
fn a_retired_top_level_is_counted_once_and_a_frame_once() {
    let (a, b, c) = (Range::new(), Range::new(), Range::new());
    let mut totals = Totals::default();
    let first = tally(&a, 10, 7);
    a.card(&[(0, 10), (1, 2), (2, 1), (3, 3), (4, 5), (12, 0x500), (13, 1)]);
    assert_eq!(totals.add(&first), vec![0x1_0000_0500]);
    let second = tally(&b, 4, 7);
    b.card(&[(0, 4)]);
    totals.add(&second);
    let third = tally(&c, 1, 8);
    c.card(&[(0, 1), (3, 1)]);
    totals.add(&third);
    assert_eq!(
        totals,
        Totals { resolved: 8, missed: 2, degenerate: 1, empty: 4, builds: 3, frames: 2, bad: 0, last: Some(8) }
    );
}

/// The submission failed: the flight is dropped and nothing is read.
#[test]
fn an_abandoned_submission_counts_nothing_and_its_range_starts_clean() {
    let range = Range::new();
    let totals = Totals::default();
    let lost = tally(&range, 3, 1);
    range.card(&[(0, 3), (1, 3), (4, 9)]);
    drop(lost);
    assert_eq!(totals, Totals::default());
    // The range's next tenant: nothing of the last one, so a pass that did not
    // run is told apart from one that resolved everything.
    let mut totals = Totals::default();
    let next = tally(&range, 3, 2);
    assert_eq!(totals.add(&next), Vec::<u64>::new());
    assert_eq!((totals.bad, totals.builds, totals.missed, totals.resolved), (1, 0, 0, 0));
}

#[test]
fn a_pass_that_was_not_recorded_is_not_read() {
    let mut totals = Totals::default();
    totals.add(&Tally::new(Range::new(), 3, 1).unwrap());
    assert_eq!(totals, Totals::default());
}

#[test]
fn a_flight_that_never_finishes_is_never_read() {
    let range = Range::new();
    let mut flights = VecDeque::from([(5u64, tally(&range, 2, 1)), (9, tally(&Range::new(), 2, 2))]);
    let mut totals = Totals::default();
    for t in due(&mut flights, 4) {
        totals.add(&t);
    }
    assert_eq!((totals, flights.len()), (Totals::default(), 2));
    // It still holds its range: no one else is given it.
    assert_eq!(Arc::strong_count(&range.0), 2);
}

#[test]
fn a_miss_says_what_is_known_of_its_address() {
    let mut r = Reasons::default();
    assert_eq!(r.explain(0x100, Holds::Nothing), "never built");
    r.refused(0x100, "over budget");
    assert_eq!(r.explain(0x100, Holds::Nothing), "over budget");
    r.released(0x100);
    r.released(0x100);
    assert_eq!(r.explain(0x100, Holds::Nothing), "released: over budget");
    r.built(0x100);
    assert_eq!(r.explain(0x100, Holds::Nothing), "never built");
    r.released(0x100);
    assert_eq!(r.explain(0x100, Holds::Nothing), "released: its replacement was not built");
    assert_eq!(r.explain(0x100, Holds::Top), "a top level is there");
    assert!(r.line(0x200, Holds::Nothing).is_some_and(|l| l.ends_with("0x200: never built")));
    assert_eq!(r.line(0x200, Holds::Nothing), None);
    let more = (0..2 * LOGGED as u64).filter_map(|k| r.line(0x1000 + k, Holds::Bottom)).count();
    assert_eq!(more, LOGGED - 1);
}
