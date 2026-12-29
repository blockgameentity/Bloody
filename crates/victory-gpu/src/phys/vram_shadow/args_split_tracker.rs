//! Per-64 KiB granule indexed tracker and 4 KiB sub-page classifier for `VICTORY_ARGS_SHADOW_SPLIT`.
//!
//! Replaces the O(N) linear scan over `Vec<ArgsRange>` (which hit `3,990 / 4,096` and ran billions
//! of iterations across `869,335` `args::note` calls in `r200-w8-shaders-14`) with a per-granule
//! hash index (`O(ranges on that 64 KiB granule)`), opportunistic stale-entry pruning aligned with
//! `args.rs::KEEP_MS` (`10,000 ms`), and exact 4 KiB sub-page masks for `args_arena` granules such
//! as `0xf6730000` (`0xffc0+32`) and `0xf5550000` (`0xc520+480`).

use rustc_hash::FxHashMap;

use super::{GRANULE, KEEP_MS, MAX_RANGES, Overlap, PRUNE_EVERY_MS, SUBPAGE_BYTES};

/// Minimum buffer size exempt from `args_arena` misclassification when no exact `indirect_args`
/// record overlaps its bytes (e.g. `eed314ce`'s `0x734b250000+1835008` grazing a 2 MiB arena).
pub(crate) const LARGE_BUFFER_EXEMPT_BYTES: u64 = 256 << 10;

/// Fine-grained 4 KiB sub-page classification within a 64 KiB `args_arena` granule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GranuleSplit {
    /// No tracked indirect-args span touches any overlapping 64 KiB granule.
    Clear,
    /// Indirect-args spans exist on the granule, but neither bytes nor 4 KiB sub-pages overlap.
    PageMateDisjoint,
    /// Shares a 4 KiB sub-page with an indirect-args span, while exact bytes remain disjoint.
    SubpageMateDisjoint,
    /// Overlaps exact indirect-args bytes.
    ExactArgs,
}

impl GranuleSplit {
    /// Short diagnostic label for a [`GranuleSplit`] value.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::PageMateDisjoint => "page_mate_disjoint",
            Self::SubpageMateDisjoint => "subpage_mate_disjoint",
            Self::ExactArgs => "exact_args",
        }
    }
}

/// Decision for admitting `[start, start + len)` past `indirect_args` checks under split mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AdmitDecision {
    /// No fresh `indirect_args` span touches any overlapping 64 KiB granule.
    AdmitClear,
    /// Shares a 64 KiB granule with `indirect_args`, on disjoint 4 KiB sub-pages.
    AdmitPageMateDisjoint,
    /// Shares a 4 KiB sub-page with `indirect_args`, on strictly disjoint byte ranges.
    AdmitSubpageMateDisjoint,
    /// Large buffer (`>= LARGE_BUFFER_EXEMPT_BYTES`) with no exact `indirect_args` overlap.
    AdmitLargeArenaEdge,
    /// Overlaps exact live `indirect_args` bytes: must stay strictly coherent.
    BlockExactArgs,
}

impl AdmitDecision {
    #[inline]
    pub(crate) fn allows_shadow(self) -> bool {
        !matches!(self, Self::BlockExactArgs)
    }

    #[inline]
    pub(crate) fn args_arena_flag(self) -> u8 {
        u8::from(matches!(self, Self::BlockExactArgs))
    }

    #[inline]
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::AdmitClear => "clear",
            Self::AdmitPageMateDisjoint => "page_mate_disjoint",
            Self::AdmitSubpageMateDisjoint => "subpage_mate_disjoint",
            Self::AdmitLargeArenaEdge => "large_arena_edge",
            Self::BlockExactArgs => "exact_args",
        }
    }
}

/// Whether `[start, start + len)` is a large buffer exempt from `args_arena` misclassification
/// under `VICTORY_ARGS_SHADOW_SPLIT=1` (no exact overlapping `indirect_args` record).
#[inline]
pub(crate) fn is_args_arena_exempt_classified(len: u64, gs: GranuleSplit) -> bool {
    len >= LARGE_BUFFER_EXEMPT_BYTES && gs != GranuleSplit::ExactArgs
}

#[derive(Clone, Copy, Debug)]
struct ArgsRange {
    start: u64,
    end: u64,
    last_ms: u64,
    cpu_touched: bool,
}

/// Computes the 16-bit 4 KiB sub-page mask touched by `[start, end)` within `page * GRANULE`.
#[inline]
pub(crate) fn subpage_mask_in_granule(page: u64, start: u64, end: u64) -> u16 {
    let base = page.saturating_mul(GRANULE);
    let top = base.saturating_add(GRANULE);
    let lo = start.max(base);
    let hi = end.min(top);
    if lo >= hi {
        return 0;
    }
    let s0 = ((lo - base) / SUBPAGE_BYTES) as u32;
    let s1 = ((hi - 1 - base) / SUBPAGE_BYTES) as u32;
    let mut mask = 0u16;
    for b in s0..=s1.min(15) {
        mask |= 1u16 << b;
    }
    mask
}

/// Per-64 KiB granule indexed set of exact `indirect_args` byte spans.
#[derive(Default)]
pub(super) struct Tracker {
    by_page: Option<FxHashMap<u64, Vec<ArgsRange>>>,
    pub(super) count: usize,
    pub(super) evicted: u64,
    last_prune_ms: u64,
}

impl Tracker {
    pub(super) const fn new() -> Self {
        Self { by_page: None, count: 0, evicted: 0, last_prune_ms: 0 }
    }

    #[inline]
    pub(super) fn contains_fresh(&self, start: u64, end: u64, now_ms: u64) -> bool {
        let Some(map) = self.by_page.as_ref() else {
            return false;
        };
        let lo_page = start / GRANULE;
        let hi_page = end.saturating_sub(1) / GRANULE;
        for p in lo_page..=hi_page {
            let Some(list) = map.get(&p) else {
                return false;
            };
            let p_lo = start.max(p.saturating_mul(GRANULE));
            let p_hi = end.min(p.saturating_add(1).saturating_mul(GRANULE));
            if !list.iter().any(|r| r.start <= p_lo && p_hi <= r.end && now_ms.saturating_sub(r.last_ms) <= 1000) {
                return false;
            }
        }
        true
    }

    pub(super) fn prune_expired(&mut self, now_ms: u64) -> u64 {
        let Some(map) = self.by_page.as_mut() else {
            return 0;
        };
        self.last_prune_ms = now_ms;
        let mut removed = 0usize;
        map.retain(|_, list| {
            let before = list.len();
            list.retain(|r| now_ms.saturating_sub(r.last_ms) <= KEEP_MS);
            removed += before - list.len();
            !list.is_empty()
        });
        self.count = self.count.saturating_sub(removed);
        removed as u64
    }

    pub(super) fn insert(&mut self, start: u64, end: u64, now_ms: u64) -> (bool, u64, u64) {
        if start >= end {
            return (false, 0, 0);
        }
        let mut expired = 0u64;
        if self.count >= 512 && now_ms.saturating_sub(self.last_prune_ms) >= PRUNE_EVERY_MS {
            expired += self.prune_expired(now_ms);
        }
        let mut evicted = 0u64;
        if self.count >= MAX_RANGES {
            expired += self.prune_expired(now_ms);
            if self.count >= MAX_RANGES
                && let Some(map) = self.by_page.as_mut()
            {
                // Keep the most recent half so active ring slots remain classified.
                let mut cutoff: Vec<u64> = map.values().flat_map(|v| v.iter().map(|r| r.last_ms)).collect();
                cutoff.sort_unstable();
                let mid = cutoff[cutoff.len() / 2];
                let before = self.count;
                let mut removed = 0usize;
                map.retain(|_, list| {
                    let b = list.len();
                    list.retain(|r| r.last_ms >= mid);
                    removed += b - list.len();
                    !list.is_empty()
                });
                self.count = before.saturating_sub(removed);
                if self.count >= MAX_RANGES {
                    evicted += self.count as u64;
                    map.clear();
                    self.count = 0;
                } else {
                    evicted += removed as u64;
                }
                self.evicted = self.evicted.saturating_add(evicted);
            }
        }
        let map = self.by_page.get_or_insert_with(FxHashMap::default);
        let lo_page = start / GRANULE;
        let hi_page = end.saturating_sub(1) / GRANULE;
        let mut added = false;
        for p in lo_page..=hi_page {
            let p_lo = start.max(p.saturating_mul(GRANULE));
            let p_hi = end.min(p.saturating_add(1).saturating_mul(GRANULE));
            let list = map.entry(p).or_default();
            if let Some(r) = list.iter_mut().find(|r| r.start <= p_lo && p_hi <= r.end) {
                r.last_ms = r.last_ms.max(now_ms);
                continue;
            }
            // Coalesce only actually overlapping entries that are not yet CPU-touched.
            if let Some(r) = list.iter_mut().find(|r| r.start < p_hi && p_lo < r.end && !r.cpu_touched) {
                r.start = r.start.min(p_lo);
                r.end = r.end.max(p_hi);
                r.last_ms = r.last_ms.max(now_ms);
                added = true;
                continue;
            }
            list.push(ArgsRange { start: p_lo, end: p_hi, last_ms: now_ms, cpu_touched: false });
            self.count += 1;
            added = true;
        }
        (added, expired, evicted)
    }

    pub(super) fn classify(&self, start: u64, end: u64, now_ms: u64) -> Overlap {
        match self.classify_granule(start, end, now_ms) {
            GranuleSplit::Clear => Overlap::Clear,
            GranuleSplit::PageMateDisjoint | GranuleSplit::SubpageMateDisjoint => Overlap::PageMateDisjoint,
            GranuleSplit::ExactArgs => Overlap::ExactArgs,
        }
    }

    pub(super) fn classify_granule(&self, start: u64, end: u64, now_ms: u64) -> GranuleSplit {
        if start >= end || self.count == 0 {
            return GranuleSplit::Clear;
        }
        let Some(map) = self.by_page.as_ref() else {
            return GranuleSplit::Clear;
        };
        let lo_page = start / GRANULE;
        let hi_page = end.saturating_sub(1) / GRANULE;
        let mut mate = false;
        let mut sub_mate = false;
        let mut visit = |p: u64, list: &[ArgsRange]| -> bool {
            let q_mask = subpage_mask_in_granule(p, start, end);
            for r in list {
                if now_ms.saturating_sub(r.last_ms) > KEEP_MS {
                    continue;
                }
                mate = true;
                if r.start < end && start < r.end {
                    return true;
                }
                if (subpage_mask_in_granule(p, r.start, r.end) & q_mask) != 0 {
                    sub_mate = true;
                }
            }
            false
        };
        let span_pages = hi_page.saturating_sub(lo_page);
        if span_pages > 64 && (map.len() as u64) < span_pages {
            for (&p, list) in map {
                if p >= lo_page && p <= hi_page && visit(p, list) {
                    return GranuleSplit::ExactArgs;
                }
            }
        } else {
            for p in lo_page..=hi_page {
                if let Some(list) = map.get(&p)
                    && visit(p, list)
                {
                    return GranuleSplit::ExactArgs;
                }
            }
        }
        if sub_mate {
            GranuleSplit::SubpageMateDisjoint
        } else if mate {
            GranuleSplit::PageMateDisjoint
        } else {
            GranuleSplit::Clear
        }
    }

    pub(super) fn subpage_mask(&self, granule_va: u64, now_ms: u64) -> u16 {
        let Some(map) = self.by_page.as_ref() else {
            return 0;
        };
        let p = granule_va / GRANULE;
        let Some(list) = map.get(&p) else {
            return 0;
        };
        list.iter()
            .filter(|r| now_ms.saturating_sub(r.last_ms) <= KEEP_MS)
            .fold(0u16, |acc, r| acc | subpage_mask_in_granule(p, r.start, r.end))
    }

    /// Whether any fresh tracked `indirect_args` span shares a 2 MiB arena (`ARENA_BYTES`)
    /// with `[start, end)`.
    pub(super) fn has_arena_mate(&self, start: u64, end: u64, now_ms: u64) -> bool {
        if start >= end || self.count == 0 {
            return false;
        }
        let Some(map) = self.by_page.as_ref() else {
            return false;
        };
        const ARENA_BYTES: u64 = 2 << 20;
        let lo_arena = start / ARENA_BYTES;
        let hi_arena = end.saturating_sub(1) / ARENA_BYTES;
        map.iter().any(|(&p, list)| {
            let arena = p.saturating_mul(GRANULE) / ARENA_BYTES;
            arena >= lo_arena
                && arena <= hi_arena
                && list.iter().any(|r| now_ms.saturating_sub(r.last_ms) <= KEEP_MS)
        })
    }

    pub(super) fn is_gpu_only_args(&self, start: u64, end: u64, now_ms: u64) -> bool {
        if start >= end || self.count == 0 {
            return false;
        }
        let Some(map) = self.by_page.as_ref() else {
            return false;
        };
        let lo_page = start / GRANULE;
        let hi_page = end.saturating_sub(1) / GRANULE;
        let mut matched = false;
        for p in lo_page..=hi_page {
            let Some(list) = map.get(&p) else { continue };
            for r in list {
                if r.start < end && start < r.end && now_ms.saturating_sub(r.last_ms) <= KEEP_MS {
                    if r.cpu_touched {
                        return false;
                    }
                    matched = true;
                }
            }
        }
        matched
    }

    pub(super) fn mark_cpu_touched(&mut self, start: u64, end: u64) -> u64 {
        let Some(map) = self.by_page.as_mut() else {
            return 0;
        };
        let lo_page = start / GRANULE;
        let hi_page = end.saturating_sub(1) / GRANULE;
        let mut touched = 0u64;
        for p in lo_page..=hi_page {
            let Some(list) = map.get_mut(&p) else { continue };
            for r in list {
                if r.start < end && start < r.end && !r.cpu_touched {
                    r.cpu_touched = true;
                    touched += 1;
                }
            }
        }
        touched
    }

    pub(super) fn granules(&self) -> u64 {
        self.by_page.as_ref().map_or(0, |m| m.len() as u64)
    }

    pub(super) fn clear(&mut self) {
        self.by_page = None;
        self.count = 0;
        self.evicted = 0;
        self.last_prune_ms = 0;
    }
}
