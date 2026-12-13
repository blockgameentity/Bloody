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
}

/// Recorded in front of a dispatch (`Command::DispatchHint`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchHint {
    /// What the dispatch may write.
    pub writes: WriteSet,
    /// Where an indirect dispatch's record is (`None` for a direct dispatch or an unresolved one).
    pub args: Option<Range>,
}

fn overlap(a: Range, b: Range) -> bool {
    a.1 != 0 && b.1 != 0 && a.0 < b.0.saturating_add(b.1) && b.0 < a.0.saturating_add(a.1)
}

/// What the dispatches of the open span may have written.
#[derive(Default)]
pub struct Writers {
    unknown: bool,
    ranges: Vec<Range>,
}

impl Writers {
    /// A new span.
    pub fn clear(&mut self) {
        self.unknown = false;
        self.ranges.clear();
    }

    /// Whether an indirect dispatch whose record is at `args` may read something an earlier
    /// dispatch of the span wrote. An unresolved record conflicts with any write at all.
    pub fn conflicts(&self, args: Option<Range>) -> bool {
        if self.unknown {
            return true;
        }
        match args {
            Some(a) => self.ranges.iter().any(|&r| overlap(r, a)),
            None => !self.ranges.is_empty(),
        }
    }

    /// A dispatch joined the span. `may_write`: its pipeline's module can write memory at all
    /// (the SPIR-V scan); `hint`: what the recorder said about this dispatch, if anything.
    pub fn note(&mut self, may_write: bool, hint: Option<&DispatchHint>) {
        if !may_write || self.unknown {
            return;
        }
        match hint.map(|h| &h.writes) {
            Some(WriteSet::Known(ranges)) => {
                self.ranges.extend(ranges.iter().copied().filter(|r| r.1 != 0));
                if self.ranges.len() > MAX_RANGES {
                    self.unknown = true;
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
        DispatchHint { writes: WriteSet::Known(r.into()), args: None }
    }

    #[test]
    fn disjoint_ranges_do_not_conflict_and_overlapping_ones_do() {
        let mut w = Writers::default();
        w.note(true, Some(&known(&[(0x1000, 0x100)])));
        assert!(!w.conflicts(Some((0x2000, 12))));
        assert!(!w.conflicts(Some((0x1100, 12))), "one past the end");
        assert!(w.conflicts(Some((0x10f4, 12))));
        assert!(w.conflicts(None), "an unresolved record may be anywhere");
    }

    #[test]
    fn unknown_and_missing_hints_conflict_with_everything_a_pipeline_may_write() {
        let mut w = Writers::default();
        w.note(false, None);
        assert!(!w.conflicts(Some((8, 12))), "a pipeline that cannot write is ignored");
        w.note(true, None);
        assert!(w.conflicts(Some((8, 12))));
        w.clear();
        w.note(true, Some(&DispatchHint { writes: WriteSet::Unknown, args: None }));
        assert!(w.conflicts(Some((8, 12))));
        w.clear();
        assert!(!w.conflicts(None));
    }

    #[test]
    fn too_many_ranges_become_unknown() {
        let mut w = Writers::default();
        let many: Vec<Range> = (0..=MAX_RANGES as u64).map(|i| (i * 0x1000, 8)).collect();
        w.note(true, Some(&known(&many)));
        assert!(w.conflicts(Some((0xdead_0000, 12))));
    }
}
