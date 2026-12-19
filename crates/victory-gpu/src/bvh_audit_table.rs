//! The state machine of the `bvh_skinning` audit (`bvh_audit.rs` owns the globals, logging and counters).
//!
//! w138-w140 (`docs/status/bvh-audit-2026-12-19.md`): the first audit tripped in every run within seconds on
//! programs that cannot read skinned positions (clears, argument initialisers, hair and terrain solvers sharing one
//! 2.8 MB view), because it counted *any* overlap of any view with a range a `bvh_skinning` dispatch listed, for
//! 2400 frames, with no regard to who wrote the memory since. The title recycles transient memory: the same
//! address is a BVH output at one point of the frame and a cull buffer at the next.
//!
//! The precise rules, in recording order (the title's dispatch order is the order of the calls here; a producer
//! dropped by the policy still names its output):
//! 1. A `bvh_skinning` dispatch **produces**: its written ranges join the table at `(frame, seq)`.
//! 2. Any other dispatch that **writes** a range after that overwrote it: the overlap leaves the table (**reuse**).
//!    Reads of the dispatch are judged first (a dispatch reads before it writes).
//! 3. A **read** (SRV, CBV, a draw's table views) that overlaps what is left counts only when the producer wrote it
//!    in the same frame or within `window` frames (**live**); an older range is **stale** (the memory was last
//!    written by a producer many frames ago, so what the reader sees is not this frame's skinning).
//! 4. A live read is a **sighting** of its frame; the audit trips on `confirm` distinct frames (a reuse that slipped
//!    past rule 2 would have to repeat in several frames).
//!
//! With `precise = false` the old behaviour stays: any overlap of a write or read view trips at once.

/// Producer ranges kept (merged when they touch).
pub(crate) const KEEP: usize = 256;
/// A range not written for this many frames is dropped (the title reuses the memory for something else).
pub(crate) const STALE_FRAMES: u64 = 2400;
/// Distinct sighting frames remembered.
const SIGHTED_KEEP: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Range {
    pub start: u64,
    pub end: u64,
    /// Frame of the last producer write.
    pub seen: u64,
    /// Order of that write among the audit's events.
    pub seq: u64,
}

/// A view that matters: a real address with bytes.
fn valid((a, n): (u64, u64)) -> bool {
    n != 0 && a >= 0x10000
}

/// Adds `[start, start + len)` written at `frame`/`seq`, merging what it touches; the oldest is dropped past [`KEEP`].
pub(crate) fn add_range(ranges: &mut Vec<Range>, start: u64, len: u64, frame: u64, seq: u64) {
    let (mut lo, mut hi) = (start, start.saturating_add(len));
    ranges.retain_mut(|r| {
        if r.start <= hi && lo <= r.end {
            lo = lo.min(r.start);
            hi = hi.max(r.end);
            false
        } else {
            frame.saturating_sub(r.seen) < STALE_FRAMES
        }
    });
    ranges.push(Range { start: lo, end: hi, seen: frame, seq });
    if ranges.len() > KEEP {
        if let Some(old) = ranges.iter().enumerate().min_by_key(|(_, r)| r.seen).map(|(i, _)| i) {
            ranges.swap_remove(old);
        }
    }
}

/// The first view of `views` (address, bytes) that overlaps a range, with that range.
pub(crate) fn first_overlap(ranges: &[Range], views: &[(u64, u64)]) -> Option<((u64, u64), Range)> {
    views.iter().copied().filter(|&v| valid(v)).find_map(|(a, n)| {
        let end = a.saturating_add(n);
        ranges.iter().find(|r| a < r.end && r.start < end).map(|r| ((a, n), *r))
    })
}

/// Removes `[start, start + len)` from every range it overlaps (a range may split in two); returns the first range
/// that was touched, as it was.
pub(crate) fn subtract(ranges: &mut Vec<Range>, start: u64, len: u64) -> Option<Range> {
    let end = start.saturating_add(len);
    let mut first = None;
    let mut out = Vec::with_capacity(ranges.len() + 1);
    for r in ranges.drain(..) {
        if start >= r.end || r.start >= end {
            out.push(r);
            continue;
        }
        first.get_or_insert(r);
        if r.start < start {
            out.push(Range { end: start, ..r });
        }
        if end < r.end {
            out.push(Range { start: end, ..r });
        }
    }
    *ranges = out;
    first
}

/// What a read of the table's ranges is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Read {
    /// No range overlaps.
    None,
    /// Overlaps only ranges whose producer wrote them more than `window` frames ago.
    Stale { view: (u64, u64), range: Range },
    /// Overlaps a range a producer wrote within `window` frames; `frames` = distinct sighting frames now.
    Live { view: (u64, u64), range: Range, frames: usize },
}

/// What the audit made of one dispatch or draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Outcome {
    pub read: Read,
    /// The first range a write of this dispatch overwrote (view, range as it was), if any.
    pub reuse: Option<((u64, u64), Range)>,
    /// The audit trips on this event.
    pub trip: bool,
}

impl Outcome {
    const NOTHING: Outcome = Outcome { read: Read::None, reuse: None, trip: false };
}

#[derive(Debug)]
pub(crate) struct Audit {
    pub ranges: Vec<Range>,
    sighted: Vec<u64>,
    seq: u64,
    precise: bool,
    window: u64,
    confirm: usize,
}

impl Audit {
    /// Distinct frames with a live read so far.
    pub(crate) fn sighted_frames(&self) -> usize {
        self.sighted.len()
    }

    pub(crate) const fn new(precise: bool, window: u64, confirm: usize) -> Audit {
        Audit { ranges: Vec::new(), sighted: Vec::new(), seq: 0, precise, window, confirm }
    }

    /// A `bvh_skinning` dispatch of `frame` wrote (or, dropped, would have written) these views.
    pub(crate) fn produce(&mut self, writes: &[(u64, u64)], frame: u64) {
        self.seq += 1;
        for &(a, n) in writes.iter().filter(|&&v| valid(v)) {
            add_range(&mut self.ranges, a, n, frame, self.seq);
        }
    }

    /// Another compute dispatch of `frame`.
    pub(crate) fn dispatch(&mut self, writes: &[(u64, u64)], reads: &[(u64, u64)], frame: u64) -> Outcome {
        if !self.precise {
            let hit = first_overlap(&self.ranges, writes).or_else(|| first_overlap(&self.ranges, reads));
            return match hit {
                Some((view, range)) => Outcome { read: Read::Live { view, range, frames: 1 }, reuse: None, trip: true },
                None => Outcome::NOTHING,
            };
        }
        self.seq += 1;
        let mut out = self.reads(reads, frame);
        for &(a, n) in writes.iter().filter(|&&v| valid(v)) {
            if let Some(range) = subtract(&mut self.ranges, a, n) {
                out.reuse.get_or_insert(((a, n), range));
            }
        }
        out
    }

    /// A sampled draw of `frame` reading these views (a draw's writes are images).
    pub(crate) fn draw(&mut self, reads: &[(u64, u64)], frame: u64) -> Outcome {
        if !self.precise {
            return match first_overlap(&self.ranges, reads) {
                Some((view, range)) => Outcome { read: Read::Live { view, range, frames: 1 }, reuse: None, trip: true },
                None => Outcome::NOTHING,
            };
        }
        self.seq += 1;
        self.reads(reads, frame)
    }

    fn reads(&mut self, reads: &[(u64, u64)], frame: u64) -> Outcome {
        let mut stale = None;
        let mut live = None;
        for &(a, n) in reads.iter().filter(|&&v| valid(v)) {
            let end = a.saturating_add(n);
            for r in self.ranges.iter().filter(|r| a < r.end && r.start < end) {
                // A producer of a later frame than the reader recorded first (the title records ahead) is live too.
                if frame.abs_diff(r.seen) <= self.window {
                    live.get_or_insert(((a, n), *r));
                } else {
                    stale.get_or_insert(((a, n), *r));
                }
            }
        }
        if let Some((view, range)) = live {
            if !self.sighted.contains(&frame) {
                if self.sighted.len() >= SIGHTED_KEEP {
                    self.sighted.remove(0);
                }
                self.sighted.push(frame);
            }
            let frames = self.sighted.len();
            return Outcome { read: Read::Live { view, range, frames }, reuse: None, trip: frames >= self.confirm };
        }
        match stale {
            Some((view, range)) => Outcome { read: Read::Stale { view, range }, reuse: None, trip: false },
            None => Outcome::NOTHING,
        }
    }
}

#[cfg(test)]
#[path = "bvh_audit_table_tests.rs"]
mod tests;
