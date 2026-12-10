//! What may move to VRAM, and how much: budgets are hard (BAR1 exhaustion is a
//! card-level failure here, and VRAM is shared with the title's images).

use std::ops::Range;

use crate::GRANULE;
use crate::ledger::{Kind, Ledger};

#[derive(Clone, Debug)]
pub struct Policy {
    /// Total bytes ever placed live at once (`VICTORY_DEVMEM_MAX_MIB`, default 4096).
    pub budget: u64,
    /// GPU writes a granule needs before it is a candidate.
    pub min_gpu_writes: u32,
    /// Frames without a CPU touch.
    pub quiet_frames: u64,
    /// A run shorter than this (bytes) is not worth a rebind.
    pub min_run: u64,
    /// A granule demoted this many times stays on the host for the run.
    pub max_demotions: u32,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { budget: 4 << 30, min_gpu_writes: 8, quiet_frames: 120, min_run: 4 * GRANULE, max_demotions: 2 }
    }
}

/// Candidate runs (granule-aligned byte ranges), coalesced, longest first,
/// cut to `budget_left`. `banned` says whether a granule may never move
/// (demoted too often, descriptor heap, ring).
pub fn candidates(l: &Ledger, p: &Policy, now: u64, budget_left: u64, banned: &dyn Fn(u64) -> bool) -> Vec<Range<u64>> {
    let mut runs: Vec<Range<u64>> = Vec::new();
    for (n, g) in l.iter() {
        if g.gpu_writes < p.min_gpu_writes || banned(n) || l.kind(n, now, p.quiet_frames) != Kind::GpuOnly {
            continue;
        }
        let (s, e) = (n * GRANULE, (n + 1) * GRANULE);
        match runs.last_mut() {
            Some(r) if r.end == s => r.end = e,
            _ => runs.push(s..e),
        }
    }
    runs.retain(|r| r.end - r.start >= p.min_run);
    runs.sort_by_key(|r| std::cmp::Reverse(r.end - r.start));
    let mut left = budget_left;
    let mut out = Vec::new();
    for r in runs {
        let len = r.end - r.start;
        if len <= left {
            left -= len;
            out.push(r);
        } else if left >= p.min_run {
            let cut = left / GRANULE * GRANULE;
            out.push(r.start..r.start + cut);
            break;
        }
    }
    out.sort_by_key(|r| r.start);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::Class;

    fn fill(l: &mut Ledger, first: u64, n: u64, writes: u32) {
        for _ in 0..writes {
            l.note_gpu(first * GRANULE, n * GRANULE, true, 1, Class::Cached);
        }
    }

    #[test]
    fn coalesces_filters_and_respects_budget() {
        let mut l = Ledger::default();
        fill(&mut l, 0, 10, 9); // run of 10
        fill(&mut l, 20, 2, 9); // too short
        fill(&mut l, 30, 5, 3); // too few writes
        fill(&mut l, 40, 6, 9);
        let p = Policy::default();
        let c = candidates(&l, &p, 10, u64::MAX, &|_| false);
        assert_eq!(c, vec![0..10 * GRANULE, 40 * GRANULE..46 * GRANULE]);
        let c = candidates(&l, &p, 10, 12 * GRANULE, &|_| false);
        assert_eq!(c.iter().map(|r| r.end - r.start).sum::<u64>(), 10 * GRANULE, "the 2 granules left are under min_run");
        let c = candidates(&l, &p, 10, 12 * GRANULE, &|n| n == 5);
        assert!(c.iter().all(|r| !(r.start <= 5 * GRANULE && 5 * GRANULE < r.end)));
    }

    #[test]
    fn a_cpu_touched_granule_splits_the_run() {
        let mut l = Ledger::default();
        fill(&mut l, 0, 10, 9);
        l.note_cpu(5 * GRANULE, 1, 9);
        let c = candidates(&l, &Policy::default(), 10, u64::MAX, &|_| false);
        assert_eq!(c, vec![0..5 * GRANULE, 6 * GRANULE..10 * GRANULE]);
    }
}
