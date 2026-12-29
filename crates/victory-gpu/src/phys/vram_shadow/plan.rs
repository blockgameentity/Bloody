//! The geometry of one shadow: which bytes are trapped, which are edge bytes, and whether a range is
//! worth one. Pure arithmetic (no device, no books), so every rule has a unit test.
//!
//! A shadow serves the title bytes `[start, end)` from a device-local buffer. The CPU must never see
//! different bytes than the GPU, so the pages that lie *entirely* inside the range (`[lo, hi)`, 4 KiB
//! pages) are `PROT_NONE` while the shadow lives: any CPU touch faults and sends the shadow home. The
//! bytes before the first and after the last whole page (`[start, lo)`, `[hi, end)`, each under 4 KiB:
//! the *edge*) share a page with whatever the CPU writes next to the view, so that page stays
//! accessible and the edge bytes are checked instead (`vram_shadow/life.rs`: compared with their
//! creation-time copy once a tick).

/// The protection and import granularity: `mprotect` and host imports work on 4 KiB pages.
pub(super) const PAGE: u64 = 4096;

/// The pages of a shadowed range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Plan {
    /// First title byte served from the shadow.
    pub start: u64,
    /// One past the last.
    pub end: u64,
    /// First byte of the first whole page (trapped from here).
    pub lo: u64,
    /// One past the last byte of the last whole page.
    pub hi: u64,
}

/// Why a range gets no shadow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refuse {
    TooSmall,
    TooBig,
    /// No whole page inside: nothing to trap, the CPU could touch every byte unseen.
    NoWholePage,
    Wraps,
}

/// Number of whole 4 KiB pages strictly inside `[start, start + len)`.
#[inline]
pub(super) fn whole_pages(start: u64, len: u64) -> u64 {
    let Some(end) = start.checked_add(len) else { return 0 };
    let lo = start.div_ceil(PAGE) * PAGE;
    let hi = end / PAGE * PAGE;
    if hi <= lo { 0 } else { (hi - lo) / PAGE }
}

impl Plan {
    /// The plan of `[start, start + len)` for ranges of `min..=max` bytes with at least `min_pages`
    /// whole pages.
    pub(super) fn of(start: u64, len: u64, min: u64, max: u64, min_pages: u64) -> Result<Plan, Refuse> {
        let end = start.checked_add(len).ok_or(Refuse::Wraps)?;
        if len < min {
            return Err(Refuse::TooSmall);
        }
        if len > max {
            return Err(Refuse::TooBig);
        }
        let lo = start.div_ceil(PAGE) * PAGE;
        let hi = end / PAGE * PAGE;
        if whole_pages(start, len) < min_pages.max(1) {
            return Err(Refuse::NoWholePage);
        }
        Ok(Plan { start, end, lo, hi })
    }

    /// The plan of a small range (`VICTORY_VRAM_SHADOW_SMALL`): no whole page to trap, every byte is an edge.
    /// `lo == hi == start`: an empty interior, so nothing is protected and `traps` is never true.
    pub(super) fn small(start: u64, len: u64, min: u64, max: u64) -> Result<Plan, Refuse> {
        let end = start.checked_add(len).ok_or(Refuse::Wraps)?;
        if len < min || len == 0 {
            return Err(Refuse::TooSmall);
        }
        if len > max {
            return Err(Refuse::TooBig);
        }
        Ok(Plan { start, end, lo: start, hi: start })
    }

    /// Whether the plan has no trapped page (built by [`Plan::small`]).
    pub(super) fn is_small(&self) -> bool {
        self.lo == self.hi
    }

    pub(super) fn len(&self) -> u64 {
        self.end - self.start
    }

    /// The trapped bytes.
    pub(super) fn interior(&self) -> (u64, u64) {
        (self.lo, self.hi - self.lo)
    }

    /// The untrapped bytes before and after the whole pages, `(start, len)`, empty ones left out.
    pub(super) fn edges(&self) -> Vec<(u64, u64)> {
        let mut out = Vec::with_capacity(2);
        if self.lo > self.start {
            out.push((self.start, self.lo - self.start));
        }
        if self.end > self.hi {
            out.push((self.hi, self.end - self.hi));
        }
        out
    }

    /// Whether `address` lies in a trapped page.
    pub(super) fn traps(&self, address: u64) -> bool {
        self.lo <= address && address < self.hi
    }

    /// How `[address, address + len)` lies against the shadow's bytes.
    pub(super) fn cover(&self, address: u64, len: u64) -> Cover {
        let end = address.saturating_add(len.max(1));
        if end <= self.start || address >= self.end {
            Cover::Outside
        } else if address >= self.start && end <= self.end {
            Cover::Inside
        } else {
            Cover::Straddles
        }
    }
}

/// A view against a shadow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cover {
    /// No byte of the view is a shadow byte: the host answers.
    Outside,
    /// Every byte is: the shadow answers.
    Inside,
    /// Some are: neither placement can serve it whole, the shadow must go home first.
    Straddles,
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn an_unaligned_view_traps_its_whole_pages_and_checks_its_edges() {
        // The GatherCopy UAV: 6 MiB starting 0x500 into a page.
        let p = Plan::of(0x739a7a6500, 6 * MIB, 256 << 10, 256 * MIB, 4).unwrap();
        assert_eq!((p.lo, p.hi), (0x739a7a7000, 0x739a7a6500 + 6 * MIB & !(PAGE - 1)));
        assert_eq!(p.edges(), vec![(0x739a7a6500, 0xb00), (p.hi, p.end - p.hi)]);
        assert_eq!(p.len(), 6 * MIB);
        let (lo, n) = p.interior();
        assert_eq!(lo % PAGE, 0);
        assert_eq!(n % PAGE, 0);
        assert!(p.edges().iter().all(|&(_, l)| l < PAGE));
    }

    #[test]
    fn an_aligned_view_has_no_edge() {
        let p = Plan::of(0x1000_0000, MIB, 4096, 64 * MIB, 1).unwrap();
        assert!(p.edges().is_empty());
        assert_eq!(p.interior(), (0x1000_0000, MIB));
    }

    #[test]
    fn small_big_pageless_and_wrapping_ranges_are_refused() {
        assert_eq!(Plan::of(0, 100, 4096, MIB, 1), Err(Refuse::TooSmall));
        assert_eq!(Plan::of(0, 2 * MIB, 4096, MIB, 1), Err(Refuse::TooBig));
        // 8 KiB across a page edge holds no whole page.
        assert_eq!(Plan::of(0x1800, 0x1400, 4096, MIB, 1), Err(Refuse::NoWholePage));
        assert_eq!(Plan::of(0x1800, 0x2000, 4096, MIB, 2), Err(Refuse::NoWholePage));
        assert!(Plan::of(0x1800, 0x2000, 4096, MIB, 1).is_ok());
        assert_eq!(Plan::of(u64::MAX - 8, 100, 4, MIB, 1), Err(Refuse::Wraps));
    }

    #[test]
    fn a_small_plan_has_no_trapped_page_and_one_edge_over_the_whole_range() {
        // The 3072-byte UAV of `fa264909` inside a 64 KiB page of CPU-written constants.
        let p = Plan::small(0xf34d53f150, 3072, 1024, 32 << 10).unwrap();
        assert!(p.is_small());
        assert_eq!(p.interior().1, 0);
        assert_eq!(p.edges(), vec![(0xf34d53f150, 3072)]);
        assert!(!p.traps(p.start) && !p.traps(p.start + 100) && !p.traps(p.end - 1));
        assert_eq!(p.cover(p.start, 4), Cover::Inside);
        assert_eq!(p.cover(p.start - 1, 2), Cover::Straddles);
        assert!(!Plan::of(0x10500, 0x4000, 4096, MIB, 1).unwrap().is_small());
        assert_eq!(Plan::small(0, 512, 1024, 4096), Err(Refuse::TooSmall));
        assert_eq!(Plan::small(0, 0, 0, 4096), Err(Refuse::TooSmall));
        assert_eq!(Plan::small(0, 8192, 1024, 4096), Err(Refuse::TooBig));
        assert_eq!(Plan::small(u64::MAX - 8, 100, 4, MIB), Err(Refuse::Wraps));
    }


    #[test]
    fn cover_is_exact_at_every_byte_of_both_ends() {
        let p = Plan::of(0x10500, 0x4000, 4096, MIB, 1).unwrap();
        let (s, e) = (p.start, p.end);
        assert_eq!(p.cover(s - 1, 1), Cover::Outside);
        assert_eq!(p.cover(s - 1, 2), Cover::Straddles);
        assert_eq!(p.cover(s, 1), Cover::Inside);
        assert_eq!(p.cover(e - 1, 1), Cover::Inside);
        assert_eq!(p.cover(e - 1, 2), Cover::Straddles);
        assert_eq!(p.cover(e, 1), Cover::Outside);
        assert_eq!(p.cover(s - 100, e - s + 200), Cover::Straddles);
        // A zero-length ask is one byte (a root pointer).
        assert_eq!(p.cover(s, 0), Cover::Inside);
    }

    #[test]
    fn traps_is_page_exact() {
        let p = Plan::of(0x10500, 0x4000, 4096, MIB, 1).unwrap();
        assert!(!p.traps(p.lo - 1) && p.traps(p.lo) && p.traps(p.hi - 1) && !p.traps(p.hi));
    }
}
