//! Opt-in (`VICTORY_VRAM_TILES_FAST=1`) fast-path helpers for `vram_tiles`:
//! - Lock-free `PN_RANGE` `PROT_NONE` bounds for O(1) `readable_cap` skip.
//! - Epoch-invalidated per-thread `SKIP_CACHE` for `stamp_device_address` unpromotable misses.
//! - Pure range and contiguous-run coalescers to batch `mprotect`, `SEEK_DATA`, and `map_view`.

use std::cell::RefCell;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

use victory_devmem::GRANULE;

const PN_SHIFT: u32 = 24;
const PN_UNIT: u64 = 1u64 << PN_SHIFT;
const EMPTY_PN_RANGE: u64 = (u32::MAX as u64) << 32;
const SKIP_SLOTS: usize = 16;

static SKIP_EPOCH: AtomicU64 = AtomicU64::new(1);
static PN_RANGE: AtomicU64 = AtomicU64::new(EMPTY_PN_RANGE);

#[cfg(test)]
thread_local! {
    static TEST_FAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[derive(Clone, Copy, Default)]
struct SkipEntry {
    lo: u64,
    hi: u64,
    epoch: u64,
}

struct SkipRing {
    entries: [SkipEntry; SKIP_SLOTS],
    next: usize,
}

impl SkipRing {
    const fn new() -> Self {
        Self {
            entries: [SkipEntry { lo: 0, hi: 0, epoch: 0 }; SKIP_SLOTS],
            next: 0,
        }
    }
}

thread_local! {
    static SKIP_CACHE: RefCell<SkipRing> = const { RefCell::new(SkipRing::new()) };
}

#[inline]
pub(super) fn fast_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_FAST.get() {
        return v;
    }
    victory_vulkan::sparse_window::tiles_fast_requested()
}

#[inline]
pub(super) fn skip_epoch() -> u64 {
    SKIP_EPOCH.load(Acquire)
}

#[inline]
pub(super) fn bump_skip_epoch() {
    SKIP_EPOCH.fetch_add(1, Release);
}

#[inline]
pub(super) fn skip_cache_hit(start_page: u64, end_page: u64) -> bool {
    if start_page >= end_page {
        return false;
    }
    let epoch = SKIP_EPOCH.load(Acquire);
    SKIP_CACHE.with(|ring| {
        let r = ring.borrow();
        r.entries
            .iter()
            .any(|e| e.epoch == epoch && start_page >= e.lo && end_page <= e.hi)
    })
}

pub(super) fn skip_cache_insert(lo: u64, hi: u64, epoch: u64) {
    if lo >= hi || SKIP_EPOCH.load(Acquire) != epoch {
        return;
    }
    SKIP_CACHE.with(|ring| {
        let mut r = ring.borrow_mut();
        for e in &mut r.entries {
            if e.epoch == epoch && lo >= e.lo && hi <= e.hi {
                return;
            }
            if e.epoch == epoch && e.lo >= lo && e.hi <= hi {
                *e = SkipEntry { lo, hi, epoch };
                return;
            }
        }
        let idx = r.next % SKIP_SLOTS;
        r.entries[idx] = SkipEntry { lo, hi, epoch };
        r.next = r.next.wrapping_add(1);
    });
}

#[inline]
pub(super) fn pack_pn_bounds(lo: u64, hi: u64) -> u64 {
    if lo >= hi {
        return EMPTY_PN_RANGE;
    }
    let hi_u = hi.div_ceil(PN_UNIT).min(u64::from(u32::MAX)) as u32;
    let lo_u = (lo >> PN_SHIFT).min(u64::from(hi_u.saturating_sub(1))) as u32;
    (u64::from(lo_u) << 32) | u64::from(hi_u)
}

#[inline]
pub(super) fn pn_union(a: u64, b: u64) -> u64 {
    let a_lo = (a >> 32) as u32;
    let a_hi = a as u32;
    let b_lo = (b >> 32) as u32;
    let b_hi = b as u32;
    if a_lo >= a_hi {
        return b;
    }
    if b_lo >= b_hi {
        return a;
    }
    (u64::from(a_lo.min(b_lo)) << 32) | u64::from(a_hi.max(b_hi))
}

#[inline]
pub(super) fn pn_may_overlap(packed: u64, start: u64, end: u64) -> bool {
    if start >= end {
        return false;
    }
    let lo_u = (packed >> 32) as u32;
    let hi_u = packed as u32;
    if lo_u >= hi_u {
        return false;
    }
    let lo = u64::from(lo_u) << PN_SHIFT;
    let hi = if hi_u == u32::MAX {
        u64::MAX
    } else {
        u64::from(hi_u) << PN_SHIFT
    };
    start < hi && end > lo
}

#[inline]
pub(super) fn pn_widen_before_publish(next: u64) {
    let widened = pn_union(PN_RANGE.load(Relaxed), next);
    PN_RANGE.store(widened, Release);
}

#[inline]
pub(super) fn pn_publish_exact(next: u64) {
    PN_RANGE.store(next, Release);
}

#[inline]
pub(super) fn pn_may_overlap_live(start: u64, end: u64) -> bool {
    pn_may_overlap(PN_RANGE.load(Acquire), start, end)
}

/// Sorts and merges `GRANULE`-aligned VA pages into contiguous `(start, len)` spans.
pub(super) fn coalesce_page_ranges(mut vas: Vec<u64>) -> Vec<(u64, u64)> {
    if vas.is_empty() {
        return Vec::new();
    }
    vas.sort_unstable();
    vas.dedup();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for va in vas {
        match out.last_mut() {
            Some((s, l)) if *s + *l == va => *l += GRANULE,
            _ => out.push((va, GRANULE)),
        }
    }
    out
}

/// Partitions `items` into `[lo..hi)` index ranges whose `key_of(&item)` advances strictly by `step`.
pub(super) fn coalesce_contiguous_runs<T>(
    items: &[T],
    step: u64,
    key_of: impl Fn(&T) -> u64,
) -> Vec<(usize, usize)> {
    if items.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut lo = 0;
    let mut prev = key_of(&items[0]);
    for (idx, item) in items.iter().enumerate().skip(1) {
        let cur = key_of(item);
        if prev.checked_add(step) != Some(cur) {
            runs.push((lo, idx));
            lo = idx;
        }
        prev = cur;
    }
    runs.push((lo, items.len()));
    runs
}

pub(super) fn upload_and_init_batch(
    device: &victory_vulkan::device::Device,
    pool: &victory_vulkan::sparse_window::slabs::TileSlabPool,
    fd_raw: i32,
    items: &[(u64, victory_vulkan::sparse_window::slabs::TileSlot)],
) -> Option<u64> {
    use victory_devmem::vram::upload_segments;
    use victory_vulkan::sparse_window::slabs::{BatchTileUpload, TILE_SIZE};

    let mut views_keep = Vec::new();
    let mut uploads: Vec<BatchTileUpload<'_>> = Vec::with_capacity(items.len());
    let mut copied_bytes = 0u64;
    let runs = coalesce_contiguous_runs(items, TILE_SIZE, |&(ps, _)| ps);
    for (r_lo, r_hi) in runs {
        let run_start = items[r_lo].0;
        let run_len = (r_hi - r_lo) as u64 * TILE_SIZE;
        let run_data = super::super::vram_host::data_ranges(fd_raw, run_start, run_len);
        let mut has_data = Vec::with_capacity(r_hi - r_lo);
        for &(page_start, _) in &items[r_lo..r_hi] {
            let segs = upload_segments(&run_data, page_start, TILE_SIZE);
            if segs.is_empty() {
                has_data.push(false);
            } else {
                copied_bytes += segs.iter().map(|&(_, n)| n).sum::<u64>();
                has_data.push(true);
            }
        }
        let mut idx = 0;
        while idx < has_data.len() {
            if !has_data[idx] {
                uploads.push(BatchTileUpload { slot: items[r_lo + idx].1, data: None });
                idx += 1;
                continue;
            }
            let mut end_idx = idx + 1;
            while end_idx < has_data.len() && has_data[end_idx] {
                end_idx += 1;
            }
            let map_start = items[r_lo + idx].0;
            let map_len = (end_idx - idx) as u64 * TILE_SIZE;
            let page = map_start & !4095;
            let view = crate::phys::map_view(fd_raw, page, (map_start - page) + map_len, 4096)?;
            let base_ptr = unsafe { view.ptr.add((map_start - page) as usize) };
            views_keep.push(view);
            for k in idx..end_idx {
                let ptr = unsafe { base_ptr.add((k - idx) * TILE_SIZE as usize) };
                // SAFETY: `views_keep` stays alive until after `init_tiles_batch` waits on its fence.
                let slice = unsafe { std::slice::from_raw_parts(ptr, TILE_SIZE as usize) };
                uploads.push(BatchTileUpload { slot: items[r_lo + k].1, data: Some(slice) });
            }
            idx = end_idx;
        }
    }
    let res = pool.init_tiles_batch(device, &uploads);
    drop(uploads);
    drop(views_keep);
    res.ok().map(|()| copied_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestFastGuard(Option<bool>);

    impl Drop for TestFastGuard {
        fn drop(&mut self) {
            TEST_FAST.set(self.0);
        }
    }

    fn set_test_fast(val: Option<bool>) -> TestFastGuard {
        let prev = TEST_FAST.replace(val);
        TestFastGuard(prev)
    }

    #[test]
    fn fast_enabled_is_opt_in_by_default_and_overridable_in_tests() {
        assert!(!victory_vulkan::sparse_window::tiles_fast_requested());
        let _g = set_test_fast(Some(true));
        assert!(fast_enabled());
        let _g2 = set_test_fast(Some(false));
        assert!(!fast_enabled());
    }

    #[test]
    fn skip_cache_hits_subspans_and_invalidates_on_epoch_bump() {
        let _g = set_test_fast(Some(true));
        bump_skip_epoch();
        let ep = skip_epoch();
        skip_cache_insert(0x2000_0000, 0x2010_0000, ep);

        assert!(skip_cache_hit(0x2000_0000, 0x2001_0000));
        assert!(skip_cache_hit(0x2004_0000, 0x2010_0000));
        assert!(!skip_cache_hit(0x1fff_0000, 0x2001_0000));
        assert!(!skip_cache_hit(0x2004_0000, 0x2011_0000));

        bump_skip_epoch();
        assert!(!skip_cache_hit(0x2000_0000, 0x2001_0000));
    }

    #[test]
    fn pn_bounds_pack_union_and_overlap_cover_empty_and_high_vas() {
        let empty = pack_pn_bounds(u64::MAX, 0);
        assert!(!pn_may_overlap(empty, 0x1000_0000, 0x2000_0000));

        let a = pack_pn_bounds(0x5000_0000, 0x5010_0000);
        assert!(pn_may_overlap(a, 0x5000_0000, 0x5000_1000));
        assert!(!pn_may_overlap(a, 0x1000_0000, 0x4000_0000));
        assert!(!pn_may_overlap(a, 0x5100_0000, 0x5200_0000));

        let high = pack_pn_bounds(0x7fff_1000_0000, 0x7fff_1001_0000);
        assert!(pn_may_overlap(high, 0x7fff_1000_0000, 0x7fff_1000_1000));
        assert!(!pn_may_overlap(high, 0x1000_0000, 0x7ffe_ffff_ffff));

        let u = pn_union(a, high);
        assert!(pn_may_overlap(u, 0x5000_0000, 0x5000_1000));
        assert!(pn_may_overlap(u, 0x7fff_1000_0000, 0x7fff_1000_1000));
        assert_eq!(pn_union(empty, a), a);
        assert_eq!(pn_union(a, empty), a);
    }

    #[test]
    fn coalesce_helpers_merge_contiguous_pages_and_runs() {
        assert_eq!(
            coalesce_page_ranges(vec![
                0x3002_0000,
                0x3000_0000,
                0x3001_0000,
                0x3001_0000,
                0x4000_0000,
            ]),
            vec![(0x3000_0000, 3 * GRANULE), (0x4000_0000, GRANULE)]
        );

        let items = [0x10000u64, 0x20000, 0x30000, 0x80000, 0x90000];
        assert_eq!(
            coalesce_contiguous_runs(&items, GRANULE, |&x| x),
            vec![(0, 3), (3, 5)]
        );
    }
}
