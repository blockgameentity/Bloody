//! Active host-import VA range pins preventing concurrent `vram_tiles` promotion/mprotect races.
//!
//! While `resource::import_host_memory` runs `vkAllocateMemory(VK_EXT_external_memory_host)`,
//! the kernel's `pin_user_pages(FOLL_WRITE)` requires every page in `[base, base + span)` to be
//! writable (`PROT_READ | PROT_WRITE`). Holding a [`HostImportPin`] blocks `promote_batch` and
//! `on_remapped` from mprotecting overlapping 64 KiB granules until the import returns.
//!
//! Lock order: `REG -> PINS` (leaf lock; never acquires `REG` or any other mutex).

use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use victory_devmem::GRANULE;

static ACTIVE_PINS: AtomicUsize = AtomicUsize::new(0);
static PINS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

pub(crate) struct HostImportPin {
    lo: u64,
    hi: u64,
}

fn align_range(base: u64, span: u64) -> Option<(u64, u64)> {
    if span == 0 {
        return None;
    }
    let lo = base & !(GRANULE - 1);
    let end = base.saturating_add(span);
    let hi = end
        .checked_add(GRANULE - 1)
        .map_or(u64::MAX, |v| v & !(GRANULE - 1));
    (hi > lo).then_some((lo, hi))
}

pub(super) fn acquire(base: u64, span: u64) -> Option<HostImportPin> {
    let (lo, hi) = align_range(base, span)?;
    {
        let mut pins = PINS.lock();
        pins.push((lo, hi));
        ACTIVE_PINS.fetch_add(1, Ordering::SeqCst);
    }
    Some(HostImportPin { lo, hi })
}

impl Drop for HostImportPin {
    fn drop(&mut self) {
        let mut pins = PINS.lock();
        if let Some(i) = pins.iter().position(|&p| p == (self.lo, self.hi)) {
            pins.swap_remove(i);
            ACTIVE_PINS.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

#[inline]
pub(super) fn overlaps_va(va: u64) -> bool {
    if ACTIVE_PINS.load(Ordering::Acquire) == 0 {
        return false;
    }
    let lo = va & !(GRANULE - 1);
    let hi = lo.saturating_add(GRANULE);
    PINS.lock().iter().any(|&(a, b)| lo < b && hi > a)
}

#[inline]
pub(super) fn overlaps_any(vas: &[u64]) -> bool {
    if vas.is_empty() || ACTIVE_PINS.load(Ordering::Acquire) == 0 {
        return false;
    }
    let pins = PINS.lock();
    vas.iter().any(|&va| {
        let lo = va & !(GRANULE - 1);
        let hi = lo.saturating_add(GRANULE);
        pins.iter().any(|&(a, b)| lo < b && hi > a)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pin_blocks_aligned_range_and_releases_on_drop() {
        // Use a high private VA slice unlikely to collide with concurrent tests.
        let base = 0x7000_1234_1000u64;
        let span = GRANULE + 0x2000;
        let p0 = base & !(GRANULE - 1);
        let p1 = p0 + GRANULE;
        let p2 = p1 + GRANULE;

        assert!(!overlaps_va(p0));
        let pin1 = acquire(base, span).expect("nonempty pin");
        assert!(overlaps_va(p0));
        assert!(overlaps_va(p1));
        assert!(!overlaps_va(p2));
        assert!(!overlaps_va(p0 - GRANULE));
        assert!(overlaps_any(&[p2, p1 + 0x100]));
        assert!(!overlaps_any(&[p0 - GRANULE, p2]));

        // Duplicate nested pin keeps the range pinned after the first drops.
        let pin2 = acquire(base, span).expect("nested pin");
        drop(pin1);
        assert!(overlaps_va(p0));
        assert!(overlaps_va(p1));
        drop(pin2);
        assert!(!overlaps_va(p0));
        assert!(!overlaps_va(p1));
    }

    #[test]
    fn overlaps_any_handles_zero_one_and_multiple_pins() {
        let _serial = crate::test_serial::lock();
        let a = 0x7000_4000_0000u64;
        let b = 0x7000_4010_0000u64;
        let c = 0x7000_4020_0000u64;

        // 0 pins: fast path skips the lock.
        assert_eq!(ACTIVE_PINS.load(Ordering::Acquire), 0);
        assert!(!overlaps_any(&[]));
        assert!(!overlaps_any(&[a, b, c]));

        // 1 pin.
        let p1 = acquire(a + 0x100, 0x200).expect("pin a");
        assert_eq!(ACTIVE_PINS.load(Ordering::Acquire), 1);
        assert!(!overlaps_any(&[]));
        assert!(overlaps_any(&[c, a + 0x10]));
        assert!(!overlaps_any(&[b, c]));

        // Multiple disjoint pins.
        let p2 = acquire(b, GRANULE * 2).expect("pin b");
        assert_eq!(ACTIVE_PINS.load(Ordering::Acquire), 2);
        assert!(overlaps_any(&[a]));
        assert!(overlaps_any(&[b + GRANULE]));
        assert!(!overlaps_any(&[b + GRANULE * 2, c]));

        drop(p1);
        assert_eq!(ACTIVE_PINS.load(Ordering::Acquire), 1);
        assert!(!overlaps_any(&[a]));
        assert!(overlaps_any(&[b]));

        drop(p2);
        assert_eq!(ACTIVE_PINS.load(Ordering::Acquire), 0);
        assert!(!overlaps_any(&[a, b, c]));
    }

    #[test]
    fn zero_span_returns_none() {
        assert!(acquire(0x7000_2000_0000, 0).is_none());
    }
}
