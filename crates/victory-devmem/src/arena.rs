//! VRAM placement of title ranges: title address -> (heap, offset). Heaps are
//! fixed-size device-local allocations (not host-visible: no BAR1 charge) made
//! by the host; this is the bookkeeping, first-fit over a free list.

use std::collections::BTreeMap;
use std::ops::Range;

use rangemap::RangeMap;

use crate::GRANULE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub heap: u32,
    pub offset: u64,
}

pub struct Arena {
    heap_bytes: u64,
    max_heaps: u32,
    /// Per heap: free offset -> length (coalesced).
    free: Vec<BTreeMap<u64, u64>>,
    /// Title window -> where its first byte is.
    placed: RangeMap<u64, (Slot, u64)>,
}

impl Arena {
    pub fn new(heap_bytes: u64, budget: u64) -> Arena {
        assert!(heap_bytes % GRANULE == 0 && heap_bytes > 0);
        Arena { heap_bytes, max_heaps: budget.div_ceil(heap_bytes) as u32, free: Vec::new(), placed: RangeMap::new() }
    }

    /// Reserves `len` bytes (granule multiple) in one heap. `None`: over budget
    /// or longer than a heap (callers split at heap size).
    pub fn alloc(&mut self, len: u64) -> Option<Slot> {
        if len == 0 || len % GRANULE != 0 || len > self.heap_bytes {
            return None;
        }
        for (h, f) in self.free.iter_mut().enumerate() {
            if let Some((&off, &l)) = f.iter().find(|(_, l)| **l >= len) {
                f.remove(&off);
                if l > len {
                    f.insert(off + len, l - len);
                }
                return Some(Slot { heap: h as u32, offset: off });
            }
        }
        if self.free.len() as u32 >= self.max_heaps {
            return None;
        }
        let mut f = BTreeMap::new();
        if self.heap_bytes > len {
            f.insert(len, self.heap_bytes - len);
        }
        self.free.push(f);
        Some(Slot { heap: self.free.len() as u32 - 1, offset: 0 })
    }

    fn give_back(&mut self, s: Slot, len: u64) {
        let f = &mut self.free[s.heap as usize];
        let (mut off, mut l) = (s.offset, len);
        if let Some((&po, &pl)) = f.range(..off).next_back() {
            if po + pl == off {
                f.remove(&po);
                off = po;
                l += pl;
            }
        }
        if let Some(&nl) = f.get(&(off + l)) {
            f.remove(&(off + l));
            l += nl;
        }
        f.insert(off, l);
    }

    /// Enters `va..va+len` as living at `slot`.
    pub fn place(&mut self, va: u64, len: u64, slot: Slot) {
        self.placed.insert(va..va + len, (slot, va));
    }

    /// Title address -> (slot of that byte, bytes left in the window).
    pub fn lookup(&self, va: u64) -> Option<(Slot, u64)> {
        let (r, (s, origin)) = self.placed.get_key_value(&va)?;
        Some((Slot { heap: s.heap, offset: s.offset + (va - origin) }, r.end - va))
    }

    /// Removes `va..va+len` from the map and returns what it held as `(slot, len)`
    /// pieces, **not yet free**: the caller frees them once no submission can still read them.
    pub fn unplace(&mut self, va: u64, len: u64) -> Vec<(Slot, u64)> {
        let want = va..va + len;
        let hits: Vec<(Range<u64>, (Slot, u64))> = self.placed.overlapping(&want).map(|(r, s)| (r.clone(), *s)).collect();
        let out = hits
            .into_iter()
            .map(|(r, (s, origin))| {
                let (a, b) = (r.start.max(want.start), r.end.min(want.end));
                (Slot { heap: s.heap, offset: s.offset + (a - origin) }, b - a)
            })
            .collect();
        self.placed.remove(want);
        out
    }

    /// Returns a piece from [`Arena::unplace`] to the free list.
    pub fn free(&mut self, s: Slot, len: u64) {
        self.give_back(s, len);
    }

    /// Removes `va..va+len` (a demotion or a remap) and frees what it held at once.
    pub fn release(&mut self, va: u64, len: u64) -> u64 {
        let want = va..va + len;
        let hits: Vec<(Range<u64>, (Slot, u64))> = self.placed.overlapping(&want).map(|(r, s)| (r.clone(), *s)).collect();
        let mut freed = 0;
        for (r, (s, origin)) in hits {
            let (a, b) = (r.start.max(want.start), r.end.min(want.end));
            self.give_back(Slot { heap: s.heap, offset: s.offset + (a - origin) }, b - a);
            freed += b - a;
        }
        self.placed.remove(want);
        freed
    }

    pub fn heap_bytes(&self) -> u64 {
        self.heap_bytes
    }

    pub fn placed_bytes(&self) -> u64 {
        self.placed.iter().map(|(r, _)| r.end - r.start).sum()
    }

    pub fn heaps(&self) -> usize {
        self.free.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const H: u64 = 16 * GRANULE;

    #[test]
    fn alloc_lookup_release_roundtrip() {
        let mut a = Arena::new(H, 2 * H);
        let s = a.alloc(4 * GRANULE).unwrap();
        a.place(0x1000_0000, 4 * GRANULE, s);
        let (at, left) = a.lookup(0x1000_0000 + GRANULE + 5).unwrap();
        assert_eq!((at.offset, left), (s.offset + GRANULE + 5, 3 * GRANULE - 5));
        assert!(a.lookup(0x1000_0000 + 4 * GRANULE).is_none());
        assert_eq!(a.release(0x1000_0000 + GRANULE, GRANULE), GRANULE);
        assert_eq!(a.placed_bytes(), 3 * GRANULE);
        // the hole is reusable and no placed window overlaps another
        let t = a.alloc(GRANULE).unwrap();
        assert_eq!((t.heap, t.offset), (s.heap, s.offset + GRANULE), "the lowest free offset is the hole");
    }

    #[test]
    fn offsets_survive_a_hole_punched_in_the_front() {
        let mut a = Arena::new(H, H);
        let s = a.alloc(8 * GRANULE).unwrap();
        a.place(0x4000_0000, 8 * GRANULE, s);
        a.release(0x4000_0000, 3 * GRANULE);
        let (at, left) = a.lookup(0x4000_0000 + 5 * GRANULE).unwrap();
        assert_eq!((at.offset, left), (s.offset + 5 * GRANULE, 3 * GRANULE));
        let pieces = a.unplace(0x4000_0000 + 6 * GRANULE, GRANULE);
        assert_eq!(pieces, vec![(Slot { heap: s.heap, offset: s.offset + 6 * GRANULE }, GRANULE)]);
    }

    #[test]
    fn budget_is_hard_and_free_coalesces() {
        let mut a = Arena::new(H, 2 * H);
        let x = a.alloc(H).unwrap();
        let y = a.alloc(H).unwrap();
        assert!(a.alloc(GRANULE).is_none(), "third heap would exceed the budget");
        a.place(0, H, x);
        a.place(H, H, y);
        a.release(0, 2 * H);
        assert_eq!(a.placed_bytes(), 0);
        assert!(a.alloc(H).is_some() && a.alloc(H).is_some(), "whole heaps are free again");
        assert_eq!(a.heaps(), 2);
        assert!(a.alloc(H + GRANULE).is_none() && a.alloc(100).is_none());
    }
}
