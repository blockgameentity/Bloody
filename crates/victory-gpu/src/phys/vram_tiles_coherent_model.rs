//! A CPU model of "which copy does a command name" over promote, demote, record and execute.
//!
//! It has the two stores of a page (host import, VRAM tile), a promotion that snapshots host into
//! the tile, a demotion that reads the tile back, commands that fix their copy when they are
//! *recorded*, and an `execute` that runs them later, in recording order. The policy is the only
//! thing that differs: `Baseline` resolves from whatever is published (today's behaviour without
//! `VICTORY_VRAM_TILES_COHERENT`), `Gated` consults the real [`Refs`] before it promotes a written
//! page (`defer_new`, what `promote_batch` calls). The invariant: a consumer reads what the
//! producer ordered before it wrote.

use std::collections::HashMap;

use super::{Refs, Side, split};

const P: u64 = victory_devmem::GRANULE;
const QUIET: u64 = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Policy {
    Baseline,
    Gated,
    /// Pages an indirect read names are kept host from then on (`vram_tiles_args.rs`).
    Args,
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Write(u64),
    Read,
}

#[derive(Default)]
struct Model {
    host: HashMap<u64, u64>,
    tile: HashMap<u64, u64>,
    /// Pages with a published tile.
    live: Vec<u64>,
    /// Recorded, not executed: (page, copy, op).
    list: Vec<(u64, Side, Op)>,
    refs: Option<Refs>,
    policy: Option<Policy>,
    frame: u64,
    /// What each executed `Read` saw.
    reads: Vec<u64>,
    /// Pages the GPU writes (`written::marked`).
    written: Vec<u64>,
    /// (tile?, frame, generation) of each page's last resolution, for `split`.
    ledger: HashMap<u64, (bool, u64, u64)>,
    publishes: u64,
    splits: Vec<bool>,
    deferred: u64,
    /// Pages read as indirect arguments (`args::note`).
    args: Vec<u64>,
}

impl Model {
    fn new(policy: Policy) -> Self {
        Self { refs: Some(Refs::new()), policy: Some(policy), written: vec![0, 1, 2], ..Default::default() }
    }

    /// `record`: the copy is chosen now, from the published map; a host answer is a host reference.
    fn record(&mut self, page: u64, op: Op) {
        if self.policy == Some(Policy::Args) && matches!(op, Op::Read) && !self.args.contains(&page) {
            // `list.rs` notes the range before `device_span_for` answers: a live tile is read back first.
            self.args.push(page);
            self.demote(page);
        }
        let side = if self.live.contains(&page) { Side::Tile } else { Side::Host };
        if side == Side::Host && self.policy == Some(Policy::Gated) {
            self.refs.as_ref().unwrap().mark(page * P, page * P + 1, self.frame);
        }
        let prev = self.ledger.insert(page, (side == Side::Tile, self.frame, self.publishes));
        if let Some(flip) = split(prev, side == Side::Tile, self.frame, self.publishes) {
            self.splits.push(flip);
        }
        self.list.push((page, side, op));
    }

    /// The promoter asks to turn `page` into a tile: snapshot host into the tile, publish.
    fn promote(&mut self, page: u64) -> bool {
        if self.args.contains(&page) {
            return false;
        }
        if self.live.contains(&page) {
            return true;
        }
        let hot = self.policy == Some(Policy::Gated)
            && self.written.contains(&page)
            && self.refs.as_ref().unwrap().hot(page * P, self.frame, QUIET);
        if hot {
            self.deferred += 1;
            return false;
        }
        self.tile.insert(page, self.host.get(&page).copied().unwrap_or(0));
        self.live.push(page);
        self.publishes += 2;
        true
    }

    /// A forced demotion: read the tile back to host, unpublish.
    fn demote(&mut self, page: u64) {
        if let Some(at) = self.live.iter().position(|&p| p == page) {
            self.live.swap_remove(at);
            let v = self.tile.get(&page).copied().unwrap_or(0);
            self.host.insert(page, v);
            self.publishes += 2;
        }
    }

    /// The GPU runs what was recorded.
    fn execute(&mut self) {
        for (page, side, op) in std::mem::take(&mut self.list) {
            let store = if side == Side::Tile { &mut self.tile } else { &mut self.host };
            match op {
                Op::Write(v) => {
                    store.insert(page, v);
                }
                Op::Read => self.reads.push(store.get(&page).copied().unwrap_or(0)),
            }
        }
    }
}

/// The reported defect: the producer is recorded while the page is on the host, the page is promoted
/// (snapshot: zero), the consumer is recorded after: it reads the tile and sees no work.
#[test]
fn baseline_a_promotion_between_producer_and_consumer_loses_the_write() {
    let mut m = Model::new(Policy::Baseline);
    m.record(1, Op::Write(3332));
    assert!(m.promote(1));
    m.record(1, Op::Read);
    m.execute();
    assert_eq!(m.reads, [0], "the consumer read the stale tile: an empty indirect grid");
    assert_eq!(m.splits, [true], "the check counts it as a split brain with a publish in between");
}

/// The mirror: a tile that is read back before a producer recorded against it has run.
#[test]
fn baseline_a_demotion_between_producer_and_consumer_loses_the_write() {
    let mut m = Model::new(Policy::Baseline);
    assert!(m.promote(1));
    m.record(1, Op::Write(7));
    m.demote(1);
    m.record(1, Op::Read);
    m.execute();
    assert_eq!(m.reads, [0]);
    assert_eq!(m.splits, [true]);
}

/// The same events under the gate: the producer's host answer made the page hot, the promoter
/// declines, both commands name the host copy.
#[test]
fn gated_the_same_events_keep_one_copy() {
    let mut m = Model::new(Policy::Gated);
    m.record(1, Op::Write(3332));
    assert!(!m.promote(1));
    m.record(1, Op::Read);
    m.execute();
    assert_eq!(m.reads, [3332]);
    assert!(m.splits.is_empty());
    assert_eq!(m.deferred, 1);
}

/// A page used every frame never flips under the gate; the baseline flips it as soon as the
/// promoter gets to it, and the frame it flips in loses the data.
#[test]
fn a_page_used_every_frame_stays_coherent_over_many_frames() {
    for (policy, lost) in [(Policy::Baseline, true), (Policy::Gated, false)] {
        let mut m = Model::new(policy);
        for frame in 0..200u64 {
            m.frame = frame;
            m.record(1, Op::Write(100 + frame));
            // The promoter tries once in a while, in the middle of recording.
            if frame % 7 == 3 {
                m.promote(1);
            }
            m.record(1, Op::Read);
            m.execute();
        }
        let wrong = m.reads.iter().enumerate().filter(|&(f, &v)| v != 100 + f as u64).count();
        assert_eq!(wrong > 0, lost, "{policy:?}: {wrong} frames read the wrong copy");
        assert_eq!(!m.splits.is_empty(), lost, "{policy:?}");
    }
}

/// The gate does not pin a page for ever: after `QUIET` frames with no host answer it promotes,
/// the tile is a snapshot of a host copy nobody writes any more, and later commands agree.
#[test]
fn a_page_that_goes_quiet_is_promoted_and_stays_coherent() {
    let mut m = Model::new(Policy::Gated);
    m.record(2, Op::Write(5));
    m.execute();
    m.frame = 3;
    assert!(!m.promote(2), "referenced 3 frames ago");
    m.frame = 3 + QUIET;
    assert!(m.promote(2), "quiet for {QUIET} frames");
    m.record(2, Op::Read);
    m.record(2, Op::Write(9));
    m.record(2, Op::Read);
    m.execute();
    assert_eq!(m.reads, [5, 9], "the snapshot carried the host bytes, later writes land in the tile");
    assert!(m.splits.is_empty(), "no host answer after the flip");
}

/// Pages no GPU command writes have identical bytes on both copies and are never held back.
#[test]
fn a_page_the_gpu_does_not_write_is_promoted_at_once() {
    let mut m = Model::new(Policy::Gated);
    m.record(9, Op::Read);
    assert!(m.promote(9));
    m.record(9, Op::Read);
    m.execute();
    assert_eq!(m.reads, [0, 0]);
    assert_eq!(m.deferred, 0);
}

#[test]
fn refs_expire_and_big_ranges_cover_every_page_they_overlap() {
    let r = Refs::new();
    r.mark(5 * P + 10, 5 * P + 20, 100);
    assert!(r.hot(5 * P, 100 + QUIET - 1, QUIET));
    assert!(!r.hot(5 * P, 100 + QUIET, QUIET));
    assert!(!r.hot(6 * P, 100, QUIET), "only the page it touched");
    // A range of 1000 pages is one entry, hot through its whole length.
    r.mark(10 * P, 1010 * P, 200);
    assert!(r.hot(10 * P, 201, QUIET) && r.hot(1009 * P + 5, 201, QUIET));
    assert!(!r.hot(1010 * P, 201, QUIET));
    r.sweep(10_000, QUIET);
    assert!(r.last(5 * P).is_none() && r.last(500 * P).is_none());
}

#[test]
fn the_ledger_flags_only_a_differing_answer_inside_the_frames_in_flight() {
    // Same copy twice: fine. Another copy two frames later, map republished: the race.
    assert_eq!(split(Some((false, 10, 4)), false, 11, 4), None);
    assert_eq!(split(Some((false, 10, 4)), true, 12, 6), Some(true));
    // Another copy with no publish between: two paths that disagree on one page.
    assert_eq!(split(Some((true, 10, 4)), false, 11, 4), Some(false));
    // Too long ago to be in flight, and a first answer.
    assert_eq!(split(Some((false, 10, 4)), true, 10 + super::FLIGHT + 1, 6), None);
    assert_eq!(split(None, true, 11, 6), None);
}

/// The narrow fix (`args::note`): once a page has been read as indirect arguments the promoter never
/// makes it a tile, so the producer and the dispatch always name the host copy.
#[test]
fn args_host_the_reported_sequence_reads_the_write_once_the_page_is_noted() {
    let mut m = Model::new(Policy::Args);
    // First frame: the dispatch notes the page, the page is host, the promoter is refused afterwards.
    m.record(1, Op::Write(3332));
    m.record(1, Op::Read);
    assert!(!m.promote(1), "the arguments page is never promoted");
    m.record(1, Op::Write(3333));
    m.record(1, Op::Read);
    m.execute();
    assert_eq!(m.reads, [3332, 3333]);
    assert!(m.splits.is_empty());
}

/// A page that is already a tile at the first read: the producer recorded against the tile window loses that
/// one frame (named in `vram_tiles_args.rs`), the read-back makes it host, and every later frame agrees.
#[test]
fn args_host_loses_at_most_the_first_frame_of_a_page_that_was_already_a_tile() {
    let mut m = Model::new(Policy::Args);
    assert!(m.promote(1));
    m.record(1, Op::Write(100));
    m.record(1, Op::Read);
    m.execute();
    assert_eq!(m.reads, [0], "frame 0: the write went to the tile that was read back before it ran");
    for frame in 1..200u64 {
        m.frame = frame;
        m.record(1, Op::Write(100 + frame));
        if frame % 7 == 3 {
            assert!(!m.promote(1), "promotion attempts are refused for the run");
        }
        m.record(1, Op::Read);
        m.execute();
    }
    let wrong = m.reads.iter().enumerate().skip(1).filter(|&(f, &v)| v != 100 + f as u64).count();
    assert_eq!(wrong, 0, "every frame after the first read the producer's bytes");
    assert_eq!(m.live, Vec::<u64>::new());
}

/// The same 200 frames under the baseline: the promoter flips the page and frames are lost; the narrow
/// fix loses none after the first (see above), the broad gate none at all.
#[test]
fn args_host_beats_the_baseline_on_the_frame_loop() {
    let run = |policy| {
        let mut m = Model::new(policy);
        for frame in 0..200u64 {
            m.frame = frame;
            m.record(1, Op::Write(100 + frame));
            if frame % 7 == 3 {
                m.promote(1);
            }
            m.record(1, Op::Read);
            m.execute();
        }
        m.reads.iter().enumerate().filter(|&(f, &v)| v != 100 + f as u64).count()
    };
    assert!(run(Policy::Baseline) > 0);
    assert_eq!(run(Policy::Args), 0, "the first read marks the page before any promotion can happen here");
}

/// A page nothing reads as arguments is promoted as before: the fix costs nothing elsewhere.
#[test]
fn args_host_leaves_other_pages_to_the_promoter() {
    let mut m = Model::new(Policy::Args);
    m.record(1, Op::Write(5));
    m.record(1, Op::Read);
    assert!(m.promote(2), "page 2 is not an arguments page");
    assert!(!m.promote(1));
}
