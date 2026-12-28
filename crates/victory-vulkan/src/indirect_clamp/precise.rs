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

use victory_blood::indirect_plan as bp;

use super::blood;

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
pub struct Writers {
    unknown: bool,
    /// A dispatch of the span writes through heap-indexed UAVs.
    heap: bool,
    /// A dispatch of the span is a [`WriteSet::Deep`] writer, and no batch was counted as spared since.
    deep: bool,
    /// Flat SoA `(starts[0..96], ends[96..192])` used when Blood acceleration is enabled (zero alloc).
    use_blood: bool,
    n_flags: u64,
    soa: [u64; bp::W_LEN],
    /// Original AoS storage used when `VICTORY_BLOOD_INDIRECT_PLAN=0`.
    ranges: Vec<Range>,
}

impl Default for Writers {
    fn default() -> Self {
        Self {
            unknown: false,
            heap: false,
            deep: false,
            use_blood: blood::enabled(),
            n_flags: 0,
            soa: [0; bp::W_LEN],
            ranges: Vec::new(),
        }
    }
}

impl Writers {
    #[inline]
    fn soa_len(&self) -> usize {
        (self.n_flags & 0x3fff_ffff_ffff_ffff) as usize
    }

    #[inline]
    fn soa_has_hi(&self) -> bool {
        (self.n_flags >> 63) != 0
    }

    #[inline]
    fn overlap_soa(&self, qs: u64, qe: u64) -> bool {
        let n = self.soa_len();
        if n == 0 || qs >= qe {
            return false;
        }
        // For tiny sets (<= 4), inline check beats the FFI + vzeroupper boundary.
        if n <= 4 {
            for i in 0..n {
                if self.soa[i] < qe && qs < self.soa[bp::W_ENDS + i] {
                    return true;
                }
            }
            return false;
        }
        bp::writers_overlap_1(&self.soa, self.n_flags, qs, qe)
    }

    #[cfg(test)]
    fn range_count(&self) -> usize {
        if self.use_blood { self.soa_len() } else { self.ranges.len() }
    }

    /// A new span.
    pub fn clear(&mut self) {
        self.unknown = false;
        self.heap = false;
        self.deep = false;
        self.n_flags = 0;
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
            Some(r) => {
                if self.heap && r.in_uav {
                    return true;
                }
                if self.use_blood {
                    if r.at.1 == 0 {
                        return false;
                    }
                    let qe = r.at.0.saturating_add(r.at.1);
                    self.overlap_soa(r.at.0, qe)
                } else {
                    self.ranges.iter().any(|&w| overlap(w, r.at))
                }
            }
            None => !self.is_empty(),
        }
    }

    /// Whether any record in `records` may have been written (batched Blood scan when enabled).
    pub(crate) fn may_hold_all(&self, records: &[Record]) -> bool {
        if self.unknown {
            return true;
        }
        if records.is_empty() {
            return false;
        }
        if self.use_blood && self.soa_len() > 4 && records.len() >= 2 {
            let n = self.soa_len();
            let has_hi = self.soa_has_hi();
            let heap = self.heap;
            return blood::with_records(records, |flat| {
                bp::writers_may_hold_records(&self.soa, n, has_hi, heap, flat, records.len())
            });
        }
        records.iter().any(|r| self.may_hold(Some(r)))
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
        let empty_ranges = if self.use_blood { self.soa_len() == 0 } else { self.ranges.is_empty() };
        !self.unknown && !self.heap && empty_ranges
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
                if self.use_blood {
                    if ranges.is_empty() {
                        return;
                    }
                    let res = blood::with_pairs(ranges, |pairs| {
                        bp::writers_note_pairs(&mut self.soa, self.n_flags, pairs, ranges.len())
                    });
                    match res {
                        Some(nf) => self.n_flags = nf,
                        None => self.unknown = true,
                    }
                } else {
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
        assert_eq!(w.range_count(), 4);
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
