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
        if len == 0 || self.page == 0 || va % self.page != 0 || len % self.page != 0 {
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
}

/// Which owner (a `VkDeviceMemory` handle) each bound byte range belongs to.
#[derive(Default)]
pub struct Books {
    owned: RangeMap<u64, u64>,
}

impl Books {
    /// Records `off..off + len` as bound to `owner` (replacing earlier owners
    /// of any part, as a second `vkQueueBindSparse` over it does).
    pub fn bind(&mut self, off: u64, len: u64, owner: u64) {
        self.owned.insert(off..off + len, owner);
    }

    /// The parts of `off..off + len` still owned by `owner`, forgotten: the
    /// ranges a caller must unbind. A part another memory has since taken over
    /// is not returned, so retiring an old import never unmaps a new one.
    pub fn release(&mut self, off: u64, len: u64, owner: u64) -> Vec<Range<u64>> {
        let want = off..off + len;
        let mine: Vec<Range<u64>> = self
            .owned
            .overlapping(&want)
            .filter(|(_, o)| **o == owner)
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
            .filter(|(_, o)| **o == owner)
            .map(|(r, _)| r.clone())
            .collect();
        for r in &mine {
            self.owned.remove(r.clone());
        }
        mine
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
        b.bind(0, 0x10_0000, 1);
        // Memory 2 takes the middle over (a remap bound new pages there).
        b.bind(0x4_0000, 0x4_0000, 2);
        let gone = b.release(0, 0x10_0000, 1);
        assert_eq!(gone, vec![0..0x4_0000, 0x8_0000..0x10_0000]);
        assert_eq!(b.bound_bytes(), 0x4_0000, "owner 2's bytes stay bound");
        assert_eq!(b.release_all(2), vec![0x4_0000..0x8_0000]);
        assert_eq!(b.bound_bytes(), 0);
    }

    #[test]
    fn a_partial_release_clips_to_the_asked_range() {
        let mut b = Books::default();
        b.bind(0, 0x10_0000, 7);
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
    fn releasing_an_unbound_range_is_empty() {
        let mut b = Books::default();
        assert!(b.release(0, 0x1_0000, 1).is_empty());
    }
}
