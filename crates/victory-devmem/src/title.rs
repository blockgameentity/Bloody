//! What the title itself says about who touches a reservation (`VICTORY_DEVMEM_POOL=1`).
//!
//! The console's `XMemVirtualAlloc` carries, above the host's protection bits, the GPU's access and
//! the CPU cache mode, and its attributes say which processors reach the memory. The title reserves
//! its **alias pool** (render targets and pass-lifetime buffers of its alias groups; the placer maps
//! the same physical pages under resources whose pass ranges do not overlap) with one call no other
//! reservation shares: protection `0x2404` (GPU read-write, write-combined, read-write) and attributes
//! `0x23`. Seen in our runs as `shape.2404.23`: one call, 3,542,286,336 bytes of address space
//! (`target/loop/dl1`, `bs3` at `0xf086c00000`); the physical pages under it are allocated apart
//! (`phys.alloc.280`, 0.94 GB in two calls).
//!
//! vodka (the D3D12 layer for the same title, GPL-3.0; `crates/larp-gpu/src/regions.rs`, `POOL`)
//! found by analysis of the title's code that **no CPU write or read of a pool resource's bytes
//! exists and no resource there gets initial data**, and keeps its copies of pool memory in the
//! card's memory with no CPU side. The ledger's rule "write-combined = CPU-written" is right for
//! the title's upload heaps (`0x2404` with attributes `0x283`, `0x27`) and wrong for this pool, so a
//! pool granule is its own class: GPU-only on its first GPU access, no write-watch warm-up, and the
//! executor's PROT_NONE trap stays as the safety net (a CPU touch is served, then pinned after two).
//!
//! The other shapes in the same runs, for reference (not GPU-only): `0x2004/0x23` 6.54 GB = the
//! pager's streaming pool (DirectStorage writes it), `0x2404/0x283` 2.31 GB and `0x2404/0x27` = the
//! write-combined heap and the graphics heap (CPU-written), `0x22004/0x183` 2.44 GB (cached).

use std::collections::BTreeMap;

/// The alias pool's reservation, as the title asks for it.
pub const POOL_PROTECT: u32 = 0x2404;
pub const POOL_ATTRIBUTES: u64 = 0x23;

/// Whether a reservation asked with `protect` and XMem `attributes` is the title's GPU-only alias pool.
/// Exact match only: a guessed bit pattern that also caught an upload heap would put CPU-written
/// memory in VRAM and fault on every write.
pub fn is_gpu_pool(protect: u32, attributes: u64) -> bool {
    protect == POOL_PROTECT && attributes == POOL_ATTRIBUTES
}

/// Live reservations of one class: start -> end.
#[derive(Default, Debug, Clone)]
pub struct Reservations {
    r: BTreeMap<u64, u64>,
}

impl Reservations {
    pub const fn new() -> Reservations {
        Reservations { r: BTreeMap::new() }
    }

    /// A reservation of `len` bytes at `at` (entries it overlaps were freed unseen: dropped).
    pub fn add(&mut self, at: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        let stale: Vec<u64> = self.r.range(..end).rev().take_while(|(_, e)| **e > at).map(|(s, _)| *s).collect();
        for s in stale {
            self.r.remove(&s);
        }
        self.r.insert(at, end);
    }

    /// The reservation at `at` was released.
    pub fn remove(&mut self, at: u64) -> bool {
        self.r.remove(&at).is_some()
    }

    /// Whether all of `at..at+len` lies in one reservation (`len` 0 asks about the byte at `at`).
    pub fn contains(&self, at: u64, len: u64) -> bool {
        let end = at.saturating_add(len.max(1));
        self.r.range(..=at).next_back().is_some_and(|(_, &e)| end <= e)
    }

    pub fn bytes(&self) -> u64 {
        self.r.iter().map(|(s, e)| e - s).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.r.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.r.iter().map(|(&s, &e)| (s, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_exact_pool_shape_is_gpu_only() {
        assert!(is_gpu_pool(0x2404, 0x23));
        // The pager's pool (cached, DirectStorage writes it), the write-combined and graphics heaps
        // (the CPU writes them), and plain read-write memory are not.
        for (p, a) in [(0x2004, 0x23), (0x2404, 0x283), (0x2404, 0x27), (0x22004, 0x183), (0x4, 0x21), (0x42404, 0x283)] {
            assert!(!is_gpu_pool(p, a), "{p:#x}/{a:#x}");
        }
    }

    #[test]
    fn containment_is_by_whole_range_and_release_forgets() {
        let mut r = Reservations::default();
        r.add(0xf086c00000, 3_542_286_336);
        assert!(r.contains(0xf086c00000, 0));
        assert!(r.contains(0xf086c00000 + 0x1000, 0x10000));
        assert!(!r.contains(0xf086c00000 - 1, 2), "straddles the start");
        assert!(!r.contains(0xf086c00000 + 3_542_286_336 - 1, 2), "straddles the end");
        assert_eq!(r.bytes(), 3_542_286_336);
        assert!(r.remove(0xf086c00000) && r.is_empty());
    }

    #[test]
    fn a_new_reservation_over_a_stale_one_replaces_it() {
        let mut r = Reservations::default();
        r.add(0x1000_0000, 0x100_0000);
        r.add(0x1080_0000, 0x10_0000);
        assert_eq!(r.iter().collect::<Vec<_>>(), vec![(0x1080_0000, 0x1090_0000)]);
    }
}
