//! `VICTORY_DISPATCH_BARRIERS=precise`: [`Barriers::Exact`](super::Barriers::Exact) with the write
//! sets the recorder knows.
//!
//! `exact` ends a span in front of any indirect dispatch behind a pipeline that *may* write
//! memory, because the stream crate sees no addresses. The recorder (`victory-gpu`) does: it
//! knows which buffers a dispatch's root tables and root UAVs name and where an indirect
//! dispatch's record lives. It puts a [`DispatchHint`] in the stream right before each dispatch
//! (a no-op command), and the planner then ends a span only when the union of the earlier
//! dispatches' write ranges overlaps the later dispatch's record. Anything the recorder could
//! not resolve (heap-indexed UAVs, an unmapped root address, a dispatch with no hint) is
//! "unknown" and behaves as in `exact`.

use std::sync::Arc;

/// A byte range of title memory: `(start, length)`, in the address space of the title.
pub type Range = (u64, u64);

/// More ranges than this in one span and the span's writes count as unknown.
const MAX_RANGES: usize = 96;

/// What one dispatch may write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WriteSet {
    /// Everything: the recorder could not resolve it.
    Unknown,
    /// Exactly these ranges (empty: no buffer memory at all).
    Known(Arc<[Range]>),
    /// These ranges, plus whatever a UAV descriptor of the title (resource heap, or a table slot
    /// the root scan does not read) may name: a heap-indexed UAV can only write memory some UAV
    /// descriptor points at, so it conflicts with a record only if [`DispatchHint::args_in_uav`].
    Heap(Arc<[Range]>),
    /// Exactly these ranges, as [`WriteSet::Known`], of a program that would be a [`WriteSet::Heap`]
    /// writer without `VICTORY_PRECISE_DEEP`. Its own name only so the planner can count what it saves
    /// ([`Writers::spared`]).
    Deep(Arc<[Range]>),
}

/// Recorded in front of a dispatch (`Command::DispatchHint`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchHint {
    /// What the dispatch may write.
    pub writes: WriteSet,
    /// Where an indirect dispatch's record is (`None` for a direct dispatch or an unresolved one).
    pub args: Option<Range>,
    /// The record lies in memory some UAV descriptor ever made names (`true` when not known,
    /// the conservative answer). Only a [`WriteSet::Heap`] writer is judged by it.
    pub args_in_uav: bool,
    /// Everything the dispatch reads and writes, when the recorder resolved all of it
    /// (`VICTORY_BARRIER_RANGES`, [`crate::barrier_ranges`]); `None`: not resolved.
    pub access: Option<crate::barrier_ranges::Access>,
}

pub(crate) fn overlap(a: Range, b: Range) -> bool {
    a.1 != 0 && b.1 != 0 && a.0 < b.0.saturating_add(b.1) && b.0 < a.0.saturating_add(a.1)
}

/// Where an indirect record lies, as its dispatch's hint says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub at: Range,
    /// [`DispatchHint::args_in_uav`].
    pub in_uav: bool,
}

impl DispatchHint {
    /// The record of the dispatch, when it is known.
    pub fn record(&self) -> Option<Record> {
        self.args.map(|at| Record { at, in_uav: self.args_in_uav })
    }
}

/// What the dispatches of the open span may have written.
#[derive(Default)]
pub struct Writers {
    unknown: bool,
    /// A dispatch of the span writes through heap-indexed UAVs.
    heap: bool,
    /// A dispatch of the span is a [`WriteSet::Deep`] writer, and no batch was counted as spared since.
    deep: bool,
    ranges: Vec<Range>,
}

impl Writers {
    /// A new span.
    pub fn clear(&mut self) {
        self.unknown = false;
        self.heap = false;
        self.deep = false;
        self.ranges.clear();
    }

    /// Whether an indirect dispatch whose record is at `args` may read something an earlier
    /// dispatch of the span wrote. An unresolved record conflicts with any write at all.
    pub fn conflicts(&self, hint: Option<&DispatchHint>) -> bool {
        self.may_hold(hint.and_then(DispatchHint::record).as_ref())
    }

    /// Whether `record` (`None`: anywhere) may have been written.
    pub fn may_hold(&self, record: Option<&Record>) -> bool {
        if self.unknown {
            return true;
        }
        match record {
            Some(r) => (self.heap && r.in_uav) || self.ranges.iter().any(|&w| overlap(w, r.at)),
            None => !self.is_empty(),
        }
    }

    /// Whether a batch for `record` is saved only because a writer is [`WriteSet::Deep`]: as a heap writer it would
    /// have conflicted. True once until the next such writer, as that conflict would have begun a new span.
    pub fn spared(&mut self, record: Option<&Record>) -> bool {
        let spared = self.deep && record.is_some_and(|r| r.in_uav) && !self.may_hold(record);
        self.deep &= !spared;
        spared
    }

    /// Whether nothing was written.
    pub fn is_empty(&self) -> bool {
        !self.unknown && !self.heap && self.ranges.is_empty()
    }

    /// A dispatch joined the span. `may_write`: its pipeline's module can write memory at all
    /// (the SPIR-V scan); `hint`: what the recorder said about this dispatch, if anything.
    pub fn note(&mut self, may_write: bool, hint: Option<&DispatchHint>) {
        if !may_write || self.unknown {
            return;
        }
        match hint.map(|h| &h.writes) {
            Some(WriteSet::Known(ranges) | WriteSet::Heap(ranges) | WriteSet::Deep(ranges)) => {
                self.heap |= matches!(hint.map(|h| &h.writes), Some(WriteSet::Heap(_)));
                self.deep |= matches!(hint.map(|h| &h.writes), Some(WriteSet::Deep(_)));
                for &range in ranges.iter().filter(|r| r.1 != 0) {
                    // Repeated indirect dispatches often share a whole UAV
                    // table. Count its coverage once, even across heap hints.
                    if self.ranges.contains(&range) {
                        continue;
                    }
                    if self.ranges.len() == MAX_RANGES {
                        self.unknown = true;
                        break;
                    }
                    self.ranges.push(range);
                }
            }
            _ => self.unknown = true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known(r: &[Range]) -> DispatchHint {
        DispatchHint { writes: WriteSet::Known(r.into()), args: None, access: None, args_in_uav: true }
    }

    #[test]
    fn repeated_tables_keep_precise_conflicts_and_heap_hazards() {
        let mut w = Writers::default();
        let mut hint = known(&[(0x1000, 64), (0x2000, 64), (0x3000, 64), (0x4000, 64)]);
        for _ in 0..100 {
            w.note(true, Some(&hint));
        }
        hint.args = Some((0x4040, 12));
        assert!(!w.conflicts(Some(&hint)));
        let WriteSet::Known(ref ranges) = hint.writes else { unreachable!() };
        hint.writes = WriteSet::Heap(ranges.clone());
        w.note(true, Some(&hint));
        assert_eq!(w.ranges.len(), 4);
        assert!(w.conflicts(Some(&hint)));
        hint.args_in_uav = false;
        assert!(!w.conflicts(Some(&hint)));
        hint.args = Some((0x403f, 12));
        assert!(w.conflicts(Some(&hint)));
        assert!(w.conflicts(None));
    }

    #[test]
    fn disjoint_ranges_do_not_conflict_and_overlapping_ones_do() {
        let mut w = Writers::default();
        w.note(true, Some(&known(&[(0x1000, 0x100)])));
        let at = |a: u64| DispatchHint { writes: WriteSet::Unknown, args: Some((a, 12)), access: None, args_in_uav: true };
        assert!(!w.conflicts(Some(&at(0x2000))));
        assert!(!w.conflicts(Some(&at(0x1100))), "one past the end");
        assert!(w.conflicts(Some(&at(0x10f4))));
        assert!(w.conflicts(None), "an unresolved record may be anywhere");
    }

    #[test]
    fn unknown_and_missing_hints_conflict_with_everything_a_pipeline_may_write() {
        let mut w = Writers::default();
        w.note(false, None);
        let at = DispatchHint { writes: WriteSet::Unknown, args: Some((8, 12)), access: None, args_in_uav: true };
        assert!(!w.conflicts(Some(&at)), "a pipeline that cannot write is ignored");
        w.note(true, None);
        assert!(w.conflicts(Some(&at)));
        w.clear();
        w.note(true, Some(&DispatchHint { writes: WriteSet::Unknown, args: None, access: None, args_in_uav: true }));
        assert!(w.conflicts(Some(&at)));
        w.clear();
        assert!(!w.conflicts(None));
    }

    #[test]
    fn too_many_ranges_become_unknown() {
        let mut w = Writers::default();
        let many: Vec<Range> = (0..=MAX_RANGES as u64).map(|i| (i * 0x1000, 8)).collect();
        w.note(true, Some(&known(&many)));
        assert!(w.conflicts(Some(&DispatchHint { writes: WriteSet::Unknown, args: Some((0xdead_0000, 12)), access: None, args_in_uav: true })));
    }

    #[test]
    fn a_heap_writer_conflicts_only_with_a_record_inside_uav_memory() {
        let rec = |a: u64, in_uav: bool| DispatchHint { writes: WriteSet::Unknown, args: Some((a, 12)), access: None, args_in_uav: in_uav };
        let mut w = Writers::default();
        w.note(true, Some(&DispatchHint { writes: WriteSet::Heap(vec![(0x1000, 0x100)].into()), args: None, access: None, args_in_uav: true }));
        assert!(!w.conflicts(Some(&rec(0x9000, false))), "no UAV descriptor names the record");
        assert!(w.conflicts(Some(&rec(0x9000, true))), "some UAV may be over it");
        assert!(w.conflicts(Some(&rec(0x1010, false))), "its own known range still counts");
        assert!(w.conflicts(None), "no hint on the reader: conservative");
        let mut unresolved = rec(0x9000, false);
        unresolved.args = None;
        assert!(w.conflicts(Some(&unresolved)), "an unresolved record may be anywhere");
    }
}
