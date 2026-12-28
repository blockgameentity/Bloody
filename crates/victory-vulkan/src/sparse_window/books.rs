//! The pure half of the sparse window: where a title address sits in it, and
//! which byte ranges of it are bound to whose memory. No device needed.

use std::ops::Range;

use rangemap::RangeMap;

/// Where the window sits in the title's address space and how it is paged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// The title address window offset 0 stands for.
    pub origin: u64,
    /// Window length in bytes.
    pub size: u64,
    /// Bind granularity (the sparse buffer's alignment, 64 KiB on NVIDIA).
    pub page: u64,
}

impl Geometry {
    /// The window offset of `len` bytes at title address `va`, or `None` when
    /// they are not wholly inside the window or not page aligned at both ends
    /// (a partly bindable range must not claim the window address: its unbound
    /// pages would read zero where the old import read the title's bytes).
    pub fn offset(&self, va: u64, len: u64) -> Option<u64> {
        if len == 0 || self.page == 0 || !va.is_multiple_of(self.page) || !len.is_multiple_of(self.page) {
            return None;
        }
        let off = va.checked_sub(self.origin)?;
        let end = off.checked_add(len)?;
        (end <= self.size).then_some(off)
    }

    /// The device address of title address `va` given the window's base.
    pub fn address(&self, base: u64, va: u64) -> u64 {
        base + (va - self.origin)
    }

    /// Whether `[va, va + len)` lies completely within `[origin, origin + size)`.
    pub fn contains_range(&self, va: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let Some(off) = va.checked_sub(self.origin) else { return false };
        let Some(end) = off.checked_add(len) else { return false };
        end <= self.size
    }

    /// The page-aligned window `(off_lo, aligned_len)` covering all of `[va, va + len)` by
    /// rounding `va` down and `va + len` up to `self.page`, or `None` if outside the window.
    pub fn page_covering(&self, va: u64, len: u64) -> Option<(u64, u64)> {
        if len == 0 || self.page == 0 {
            return None;
        }
        let off = va.checked_sub(self.origin)?;
        let end = off.checked_add(len)?;
        let mask = self.page - 1;
        if !self.page.is_power_of_two() {
            let lo = (off / self.page) * self.page;
            let hi = end.div_ceil(self.page).checked_mul(self.page)?;
            return (hi <= self.size).then_some((lo, hi - lo));
        }
        let lo = off & !mask;
        let hi = end.checked_add(mask)? & !mask;
        (hi <= self.size).then_some((lo, hi - lo))
    }

    /// The largest `self.page`-aligned interior subrange `(off, aligned_len, aligned_mem_off)`
    /// strictly inside `[va, va + len)` and `[memory_offset, memory_offset + len]` so that both
    /// `off` and `aligned_mem_off` are multiples of `self.page`.
    pub fn inward_aligned(&self, va: u64, len: u64, memory_offset: u64) -> Option<(u64, u64, u64)> {
        if len == 0 || self.page == 0 {
            return None;
        }
        let off = va.checked_sub(self.origin)?;
        let end = off.checked_add(len)?;
        if end > self.size {
            return None;
        }
        if off % self.page != memory_offset % self.page {
            return None;
        }
        let rem = off % self.page;
        let pad = if rem == 0 { 0 } else { self.page - rem };
        if pad >= len {
            return None;
        }
        let off_lo = off + pad;
        let mem_lo = memory_offset.checked_add(pad)?;
        let avail = len - pad;
        let aligned_len = (avail / self.page) * self.page;
        (aligned_len > 0).then_some((off_lo, aligned_len, mem_lo))
    }
}

/// Which owner (a `VkDeviceMemory` handle) each bound byte range belongs to.
#[derive(Default)]
pub struct Books {
    /// `(owner, delta)`: `delta = memory_offset - window offset` (wrapping), so equal values merge only
    /// where memory continues too, and a rebind of the same memory at another offset is a change.
    owned: RangeMap<u64, (u64, u64)>,
}

impl Books {
    /// Records `off..off + len` as bound to `owner` (replacing earlier owners
    /// of any part, as a second `vkQueueBindSparse` over it does).
    pub fn bind(&mut self, off: u64, len: u64, owner: u64, memory_offset: u64) {
        self.owned.insert(off..off + len, (owner, memory_offset.wrapping_sub(off)));
    }

    /// Whether all of `off..off + len` is already bound to `owner` at `memory_offset` (a repeated
    /// placement of the same page needs no queue work).
    pub fn is_bound(&self, off: u64, len: u64, owner: u64, memory_offset: u64) -> bool {
        let want = (owner, memory_offset.wrapping_sub(off));
        len > 0 && self.owned.gaps(&(off..off + len)).next().is_none() && self.owned.overlapping(&(off..off + len)).all(|(_, v)| *v == want)
    }

    /// Whether binding `owner` at `memory_offset` over `off..off + len` would replace a live binding
    /// that is something else (another memory, or the same memory at another offset): the GPU may
    /// still be reading the old page, so such a bind is ordered after the submissions in flight.
    /// Unbound gaps and repeats are not hazards.
    pub fn would_replace(&self, off: u64, len: u64, owner: u64, memory_offset: u64) -> bool {
        let want = (owner, memory_offset.wrapping_sub(off));
        self.owned.overlapping(&(off..off + len)).any(|(_, v)| *v != want)
    }

    /// The parts of `off..off + len` still owned by `owner`, forgotten: the
    /// ranges a caller must unbind. A part another memory has since taken over
    /// is not returned, so retiring an old import never unmaps a new one.
    pub fn release(&mut self, off: u64, len: u64, owner: u64) -> Vec<Range<u64>> {
        let want = off..off + len;
        let mine: Vec<Range<u64>> = self
            .owned
            .overlapping(&want)
            .filter(|(_, o)| o.0 == owner)
            .map(|(r, _)| r.start.max(want.start)..r.end.min(want.end))
            .collect();
        for r in &mine {
            self.owned.remove(r.clone());
        }
        mine
    }

    /// Every range `owner` still holds, forgotten (its memory is being freed).
    pub fn release_all(&mut self, owner: u64) -> Vec<Range<u64>> {
        let mine: Vec<Range<u64>> = self
            .owned
            .iter()
            .filter(|(_, o)| o.0 == owner)
            .map(|(r, _)| r.clone())
            .collect();
        for r in &mine {
            self.owned.remove(r.clone());
        }
        mine
    }

    /// Read-only view of the sub-ranges of `off..off + len` owned by `owner`.
    pub fn ranges_in(&self, off: u64, len: u64, owner: u64) -> Vec<Range<u64>> {
        let want = off..off + len;
        self.owned
            .overlapping(&want)
            .filter(|(_, o)| o.0 == owner)
            .map(|(r, _)| r.start.max(want.start)..r.end.min(want.end))
            .collect()
    }

    /// Read-only view of every range `owner` currently holds.
    pub fn ranges_of(&self, owner: u64) -> Vec<Range<u64>> {
        self.owned
            .iter()
            .filter(|(_, o)| o.0 == owner)
            .map(|(r, _)| r.clone())
            .collect()
    }

    /// Removes `range` from the books unconditionally.
    pub fn remove_range(&mut self, range: Range<u64>) {
        self.owned.remove(range);
    }

    pub(super) fn gaps(&self, span: Range<u64>) -> Vec<Range<u64>> {
        self.owned.gaps(&span).collect()
    }

    pub(super) fn bindings(&self, span: Range<u64>) -> Vec<(Range<u64>, u64, u64)> {
        self.owned.overlapping(&span).map(|(r, &(owner, delta))| {
            let start = r.start.max(span.start);
            (start..r.end.min(span.end), owner, start.wrapping_add(delta))
        }).collect()
    }

    /// Bytes currently bound.
    pub fn bound_bytes(&self) -> u64 {
        self.owned.iter().map(|(r, _)| r.end - r.start).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: Geometry = Geometry {
        origin: 0x80_0000_0000,
        size: 0x80_0000_0000,
        page: 0x1_0000,
    };

    #[test]
    fn an_aligned_range_inside_the_window_has_an_offset() {
        assert_eq!(G.offset(0x80_0001_0000, 0x2_0000), Some(0x1_0000));
        assert_eq!(G.offset(G.origin, G.size), Some(0));
    }

    #[test]
    fn ranges_outside_or_unaligned_are_refused() {
        assert_eq!(G.offset(G.origin - G.page, G.page), None, "below");
        assert_eq!(G.offset(G.origin + G.size, G.page), None, "above");
        assert_eq!(
            G.offset(G.origin + G.size - G.page, 2 * G.page),
            None,
            "straddles the end"
        );
        assert_eq!(
            G.offset(G.origin + 0x1000, G.page),
            None,
            "start not on a page"
        );
        assert_eq!(G.offset(G.origin, 0x1000), None, "length not a page");
        assert_eq!(G.offset(G.origin, 0), None, "empty");
        assert_eq!(G.offset(u64::MAX - 0xffff, 0x1_0000), None, "no wrap");
    }

    #[test]
    fn the_device_address_is_base_plus_the_distance_from_the_origin() {
        assert_eq!(
            G.address(0x5e_fdfe_0000, G.origin + 0x3_0000),
            0x5e_fdfe_0000 + 0x3_0000
        );
    }

    #[test]
    fn release_only_returns_what_the_owner_still_holds() {
        let mut b = Books::default();
        b.bind(0, 0x10_0000, 1, 0);
        // Memory 2 takes the middle over (a remap bound new pages there).
        b.bind(0x4_0000, 0x4_0000, 2, 0);
        let gone = b.release(0, 0x10_0000, 1);
        assert_eq!(gone, vec![0..0x4_0000, 0x8_0000..0x10_0000]);
        assert_eq!(b.bound_bytes(), 0x4_0000, "owner 2's bytes stay bound");
        assert_eq!(b.release_all(2), vec![0x4_0000..0x8_0000]);
        assert_eq!(b.bound_bytes(), 0);
    }

    #[test]
    fn a_partial_release_clips_to_the_asked_range() {
        let mut b = Books::default();
        b.bind(0, 0x10_0000, 7, 0);
        assert_eq!(b.release(0x2_0000, 0x1_0000, 7), vec![0x2_0000..0x3_0000]);
        assert_eq!(b.bound_bytes(), 0xf_0000);
    }

    /// The window is registered as an ordinary import; at 512 GiB it is the
    /// widest range, so the guard's branchless hot compare tests it first.
    #[test]
    fn the_window_is_the_guards_first_hot_range() {
        let table = crate::sanitize::ImportTable::of([
            (0x7b0_0000, 0x1000_0000),
            (0x5e_fdfe_0000, 512 << 30),
            (0x2000_0000, 0x1_0000),
        ]);
        let hot = table.hot_ranges();
        assert_eq!(hot[0].map(|r| r.span()), Some(512 << 30));
        assert!(table.contains(0x5e_fdfe_0000 + 0x1234, 16));
    }

    #[test]
    fn a_repeat_bind_is_known_but_another_memory_offset_is_not() {
        let mut b = Books::default();
        b.bind(0x1_0000, 0x2_0000, 5, 0x30_0000);
        assert!(b.is_bound(0x1_0000, 0x2_0000, 5, 0x30_0000));
        assert!(b.is_bound(0x2_0000, 0x1_0000, 5, 0x31_0000), "a part, memory continuing");
        assert!(!b.is_bound(0x1_0000, 0x2_0000, 5, 0x40_0000), "same memory, another offset (a remap)");
        assert!(!b.is_bound(0x1_0000, 0x2_0000, 6, 0x30_0000), "another memory");
        assert!(!b.is_bound(0x1_0000, 0x3_0000, 5, 0x30_0000), "runs past the bound part");
    }

    #[test]
    fn only_a_changed_live_binding_is_a_hazard() {
        let mut b = Books::default();
        b.bind(0x1_0000, 0x2_0000, 5, 0x30_0000);
        assert!(!b.would_replace(0x4_0000, 0x1_0000, 6, 0), "a gap: nothing could read it");
        assert!(!b.would_replace(0x1_0000, 0x2_0000, 5, 0x30_0000), "a repeat");
        assert!(b.would_replace(0x1_0000, 0x2_0000, 5, 0x40_0000), "same memory, moved");
        assert!(b.would_replace(0x2_0000, 0x4_0000, 6, 0), "another memory over part of it");
    }

    #[test]
    fn releasing_an_unbound_range_is_empty() {
        let mut b = Books::default();
        assert!(b.release(0, 0x1_0000, 1).is_empty());
    }

    #[test]
    fn page_covering_and_inward_aligned_handle_unaligned_lengths_like_67166208() {
        let win = Geometry { origin: 0, size: 512 << 30, page: 0x1_0000 };
        // Live RTX 4090 case: va=0x7397a00000 len=67166208 (0x400e000).
        let va = 0x73_97a0_0000u64;
        let len = 67_166_208u64; // 0x400_e000
        assert!(win.contains_range(va, len));
        assert_eq!(win.offset(va, len), None, "strict offset rejects non-64 KiB len");
        assert_eq!(win.page_covering(va, len), Some((va, 0x401_0000)));
        assert_eq!(win.inward_aligned(va, len, 0), Some((va, 0x400_0000, 0)));

        // Unaligned start & end with matching offset phase.
        let un_va = 0x73_97a0_1000u64;
        assert_eq!(win.page_covering(un_va, 0x2_2000), Some((0x73_97a0_0000, 0x3_0000)));
        assert_eq!(win.inward_aligned(un_va, 0x2_2000, 0x1000), Some((0x73_97a1_0000, 0x1_0000, 0x1_0000)));

        // Phase mismatch refuses direct interior bind.
        assert_eq!(win.inward_aligned(un_va, 0x2_2000, 0), None);
        // Outside window is refused cleanly.
        assert!(!win.contains_range(win.size - 0x1000, 0x2000));
        assert_eq!(win.page_covering(win.size - 0x1000, 0x2000), None);
    }
}

