//! What may move to VRAM, and how much: budgets are hard (BAR1 exhaustion is a
//! card-level failure here, and VRAM is shared with the title's images).

use std::ops::Range;

use crate::GRANULE;
use crate::ledger::{Class, Kind, Ledger};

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
    /// Hot-read promotion: reads per frame (x16) a never-GPU-written granule needs; 0 = off.
    pub hot_heat16: u32,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { budget: 4 << 30, min_gpu_writes: 8, quiet_frames: 120, min_run: 4 * GRANULE, max_demotions: 2, hot_heat16: 0 }
    }
}

/// Read-hot candidates (`hot_heat16 > 0`): granules the GPU only reads, the CPU has been quiet
/// on, read at least `hot_heat16 / 16` times per frame. Hottest first until `budget_left` is
/// spent (a small hot constant buffer beats a big warm one), then coalesced. No minimum run:
/// the point is the many small buffers. A granule the GPU writes goes through `candidates`.
pub fn hot_candidates(l: &Ledger, p: &Policy, now: u64, budget_left: u64, banned: &dyn Fn(u64) -> bool) -> Vec<Range<u64>> {
    if p.hot_heat16 == 0 {
        return Vec::new();
    }
    let mut hot: Vec<(u64, u32)> = l
        .iter()
        .filter(|(n, g)| g.gpu_writes == 0 && !banned(*n) && l.kind(*n, now, p.quiet_frames) == Kind::ReadMostly)
        .map(|(n, g)| (n, g.heat16(now)))
        .filter(|&(_, h)| h >= p.hot_heat16)
        .collect();
    hot.sort_by_key(|&(n, h)| (std::cmp::Reverse(h), n));
    hot.truncate((budget_left / GRANULE) as usize);
    let mut ns: Vec<u64> = hot.into_iter().map(|(n, _)| n).collect();
    ns.sort_unstable();
    let mut out: Vec<Range<u64>> = Vec::new();
    for n in ns {
        let (s, e) = (n * GRANULE, (n + 1) * GRANULE);
        match out.last_mut() {
            Some(r) if r.end == s => r.end = e,
            _ => out.push(s..e),
        }
    }
    out
}

/// Candidate runs (granule-aligned byte ranges), coalesced, longest first,
/// cut to `budget_left`. `banned` says whether a granule may never move
/// (demoted too often, descriptor heap, ring).
pub fn candidates(l: &Ledger, p: &Policy, now: u64, budget_left: u64, banned: &dyn Fn(u64) -> bool) -> Vec<Range<u64>> {
    // `(run, pool)`: the title's alias pool (`Class::GpuPool`) is declared GPU-only, so it needs no
    // write count, no minimum run and goes first; it never joins a run of another class.
    let mut runs: Vec<(Range<u64>, bool)> = Vec::new();
    for (n, g) in l.iter() {
        let pool = g.class == Class::GpuPool;
        if (!pool && g.gpu_writes < p.min_gpu_writes) || banned(n) || l.kind(n, now, p.quiet_frames) != Kind::GpuOnly {
            continue;
        }
        let (s, e) = (n * GRANULE, (n + 1) * GRANULE);
        match runs.last_mut() {
            Some((r, was)) if r.end == s && *was == pool => r.end = e,
            _ => runs.push((s..e, pool)),
        }
    }
    runs.retain(|(r, pool)| *pool || r.end - r.start >= p.min_run);
    runs.sort_by_key(|(r, pool)| (!*pool, std::cmp::Reverse(r.end - r.start)));
    let runs = runs.into_iter().map(|(r, _)| r);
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

    fn heat(l: &mut Ledger, first: u64, n: u64, per_frame: u32) {
        for f in 1..=30 {
            l.note_read_heat(first * GRANULE, n * GRANULE, f, per_frame);
        }
    }

    #[test]
    fn hot_reads_are_off_by_default_and_pick_the_hottest_within_budget() {
        let mut l = Ledger::default();
        heat(&mut l, 0, 3, 5); // hot, coalesced
        heat(&mut l, 10, 1, 40); // hottest, single granule
        heat(&mut l, 20, 2, 1); // warm: under N
        let mut p = Policy::default();
        assert!(hot_candidates(&l, &p, 31, u64::MAX, &|_| false).is_empty());
        p.hot_heat16 = 4 * 16;
        let c = hot_candidates(&l, &p, 31, u64::MAX, &|_| false);
        assert_eq!(c, vec![0..3 * GRANULE, 10 * GRANULE..11 * GRANULE]);
        let c = hot_candidates(&l, &p, 31, 2 * GRANULE, &|_| false);
        assert_eq!(c.iter().map(|r| r.end - r.start).sum::<u64>(), 2 * GRANULE);
        assert!(c.contains(&(10 * GRANULE..11 * GRANULE)), "the hottest is kept when the budget cuts");
        let c = hot_candidates(&l, &p, 31, u64::MAX, &|n| n == 1);
        assert_eq!(c, vec![0..GRANULE, 2 * GRANULE..3 * GRANULE, 10 * GRANULE..11 * GRANULE]);
    }

    #[test]
    fn a_granule_the_cpu_writes_or_the_gpu_writes_is_not_a_hot_read() {
        let mut l = Ledger::default();
        heat(&mut l, 0, 3, 5);
        l.note_cpu(GRANULE, 1, 30);
        l.note_gpu(2 * GRANULE, 1, true, 30, Class::Cached);
        let p = Policy { hot_heat16: 64, ..Policy::default() };
        assert_eq!(hot_candidates(&l, &p, 31, u64::MAX, &|_| false), vec![0..GRANULE]);
    }

    #[test]
    fn a_cooled_granule_leaves_the_plan() {
        let mut l = Ledger::default();
        heat(&mut l, 0, 1, 5);
        let p = Policy { hot_heat16: 64, ..Policy::default() };
        assert_eq!(hot_candidates(&l, &p, 31, u64::MAX, &|_| false).len(), 1);
        assert!(hot_candidates(&l, &p, 90, u64::MAX, &|_| false).is_empty());
    }
}

/// Bytes the read-hot path may still place while device memory use stays under `pct` percent of
/// the driver's budget (`VK_EXT_memory_budget`: the budget already accounts for other processes,
/// and our own arena is inside `usage`). No sample = the policy budget alone .
pub fn hot_room(budget: u64, usage: u64, pct: u64) -> u64 {
    ((budget as u128 * pct.min(100) as u128 / 100) as u64).saturating_sub(usage)
}

#[cfg(test)]
mod room_tests {
    use super::*;

    #[test]
    fn room_is_what_is_left_under_the_share_of_the_budget() {
        let gib = 1u64 << 30;
        assert_eq!(hot_room(6 * gib, 2 * gib, 50), gib, "Pascal: 3 GiB share minus 2 GiB used");
        assert_eq!(hot_room(6 * gib, 4 * gib, 50), 0, "already over the share: nothing is added");
        assert_eq!(hot_room(0, 0, 50), 0);
        assert_eq!(hot_room(24 * gib, 0, 500), 24 * gib, "a share over 100 is 100");
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    fn note(l: &mut Ledger, first: u64, n: u64, write: bool, times: u32, class: Class) {
        for _ in 0..times {
            l.note_gpu(first * GRANULE, n * GRANULE, write, 1, class);
        }
    }

    #[test]
    fn a_pool_granule_is_gpu_only_on_its_first_access_and_a_wc_heap_never_is() {
        let mut l = Ledger::default();
        note(&mut l, 0, 1, false, 1, Class::GpuPool); // one read, one granule
        note(&mut l, 10, 8, true, 20, Class::WriteCombined); // an upload heap the GPU also writes
        let c = candidates(&l, &Policy::default(), 2, u64::MAX, &|_| false);
        assert_eq!(c, vec![0..GRANULE], "the pool needs no write count and no minimum run; WC stays home");
    }

    #[test]
    fn the_pool_goes_first_when_the_budget_is_short_and_never_merges_with_a_cached_neighbour() {
        let mut l = Ledger::default();
        note(&mut l, 0, 16, true, 9, Class::Cached); // a long cached GPU-only run
        note(&mut l, 16, 2, true, 1, Class::GpuPool); // a short pool run right after it
        let p = Policy::default();
        let c = candidates(&l, &p, 2, 6 * GRANULE, &|_| false);
        assert_eq!(c, vec![0..4 * GRANULE, 16 * GRANULE..18 * GRANULE], "pool first, then what is left of the cached run");
    }

    #[test]
    fn a_pool_granule_the_cpu_touched_recently_stays_home() {
        let mut l = Ledger::default();
        note(&mut l, 0, 1, true, 1, Class::GpuPool);
        l.note_cpu(0, 1, 5);
        let p = Policy::default();
        assert!(candidates(&l, &p, 6, u64::MAX, &|_| false).is_empty());
        assert_eq!(candidates(&l, &p, 6 + p.quiet_frames, u64::MAX, &|_| false), vec![0..GRANULE], "forgiven after the quiet frames");
    }
}
