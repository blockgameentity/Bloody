//! Where render target and depth view records can live (`VICTORY_RTV_RANGES`, default on; `=0` = old).
//!
//! `list::roots::words::content_of` asks for every root argument of every draw whether its address holds
//! one of our `vRTV`/`vDSV` records ([`crate::descriptor::RtvRecord`]), and used to answer by reading 16
//! bytes there. Almost every root argument is a constant or structured buffer the GPU reads, so its page
//! is often a promoted VRAM tile: the read trapped and brought the tile home (w116 side 1: 13,232 of
//! ~18k tile faults, `vram_tiles.fault_at.victory+0xcef214`, one GPU readback each).
//!
//! Records are written only by `create_rtv`/`create_dsv` at handles of render-target and depth heaps, which
//! the GPU never reads. So an address outside every such heap, and outside every 64 KiB granule a record
//! was ever written to outside a known heap, holds no record and is not read. The list is copied on write
//! (heaps are made and freed rarely) and read lock-free.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use arc_swap::ArcSwap;
use parking_lot::Mutex;

/// A granule a stray record (written outside every known heap) marks as "may hold records".
const GRANULE: u64 = 64 << 10;

static RANGES: std::sync::LazyLock<ArcSwap<Vec<(u64, u64)>>> =
    std::sync::LazyLock::new(|| ArcSwap::from_pointee(Vec::new()));
/// Conservative monotonic bounds covering every range ever added (never shrunk, so readers
/// can reject addresses outside `[BOUNDS_LO, BOUNDS_HI)` with two atomic loads and no ArcSwap
/// debt slot; removed ranges fall through to `RANGES` for the exact answer).
static BOUNDS_LO: AtomicU64 = AtomicU64::new(u64::MAX);
static BOUNDS_HI: AtomicU64 = AtomicU64::new(0);
/// Serialises writers (a copy-on-write list must not lose a concurrent insert).
static WRITE: Mutex<()> = Mutex::new(());
static STRAY: AtomicU64 = AtomicU64::new(0);

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RTV_RANGES").map_or(true, |v| v.trim() != "0"))
}

fn contains(list: &[(u64, u64)], address: u64) -> bool {
    // Sorted by start, never overlapping: the last range starting at or below `address`.
    let i = list.partition_point(|&(start, _)| start <= address);
    i > 0 && address < list[i - 1].1
}

fn insert(list: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    if start >= end {
        return;
    }
    let (mut start, mut end) = (start, end);
    // Merge every range that touches or overlaps [start, end).
    list.retain(|&(s, e)| {
        let touches = s <= end && start <= e;
        if touches {
            start = start.min(s);
            end = end.max(e);
        }
        !touches
    });
    let at = list.partition_point(|&(s, _)| s < start);
    list.insert(at, (start, end));
}

fn widen_bounds(start: u64, end: u64) {
    BOUNDS_LO.fetch_min(start, std::sync::atomic::Ordering::AcqRel);
    BOUNDS_HI.fetch_max(end, std::sync::atomic::Ordering::AcqRel);
}

fn update(change: impl FnOnce(&mut Vec<(u64, u64)>)) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let _held = WRITE.lock();
    let mut list = Vec::clone(&RANGES.load());
    change(&mut list);
    RANGES.store(Arc::new(list));
}

/// A render-target or depth heap of `bytes` at `start` was made.
pub(crate) fn add_heap(start: u64, bytes: u64) {
    if bytes != 0 {
        let end = start.saturating_add(bytes);
        widen_bounds(start, end);
        update(|list| insert(list, start, end));
    }
}

/// The heap made by [`add_heap`] at `start` is gone. Stray granules inside it are dropped with it: a record
/// written there later adds its granule again.
pub(crate) fn remove_heap(start: u64, bytes: u64) {
    if bytes == 0 {
        return;
    }
    update(|list| cut(list, start, start.saturating_add(bytes)));
}

/// Keeps the parts of each range outside [start, end).
fn cut(list: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    if start >= end {
        return;
    }
    let mut kept = Vec::with_capacity(list.len() + 1);
    for &(s, e) in list.iter() {
        if s < start {
            kept.push((s, e.min(start)));
        }
        if e > end {
            kept.push((s.max(end), e));
        }
    }
    *list = kept;
}

/// The half-open granule range covering a record of at most 112 bytes written at `handle`.
fn stray_granules(handle: u64) -> (u64, u64) {
    let start = handle & !(GRANULE - 1);
    // A record is 112 bytes at most and may cross into the next granule; saturate near u64::MAX.
    let raw_end = handle.saturating_add(112).saturating_add(GRANULE - 1);
    let end = if raw_end == u64::MAX { u64::MAX } else { raw_end & !(GRANULE - 1) };
    (start, end)
}

/// A record was just written at `handle`: make sure [`may_hold_record`] says yes for it.
pub(crate) fn note_record(handle: u64) {
    if !on() || (in_bounds(handle) && contains(&RANGES.load(), handle)) {
        return;
    }
    STRAY.fetch_add(1, Relaxed);
    let (start, end) = stray_granules(handle);
    widen_bounds(start, end);
    update(|list| insert(list, start, end));
}

#[inline]
fn in_bounds(address: u64) -> bool {
    let lo = BOUNDS_LO.load(std::sync::atomic::Ordering::Acquire);
    let hi = BOUNDS_HI.load(std::sync::atomic::Ordering::Acquire);
    address >= lo && address < hi
}

/// Monotonic conservative bounds snapshot: `None` when `VICTORY_RTV_RANGES=0` (every address may
/// hold a record); `Some((lo, hi))` covers every range ever added (`lo == u64::MAX` when empty).
#[inline]
pub(crate) fn bounds_snapshot() -> Option<(u64, u64)> {
    if !on() {
        return None;
    }
    let lo = BOUNDS_LO.load(std::sync::atomic::Ordering::Acquire);
    let hi = BOUNDS_HI.load(std::sync::atomic::Ordering::Acquire);
    Some((lo, hi))
}

/// Checks whether `address` may hold a render-target or depth view record using a pre-fetched
/// [`bounds_snapshot`], skipping `RANGES.load()` when outside `[lo, hi)`.
#[inline]
pub(crate) fn may_hold_record_with_bounds(address: u64, bounds: Option<(u64, u64)>) -> bool {
    let Some((lo, hi)) = bounds else {
        return true;
    };
    if address < lo || address >= hi {
        return false;
    }
    contains(&RANGES.load(), address)
}

/// Whether `address` may hold a render-target or depth view record (always yes with `VICTORY_RTV_RANGES=0`).
#[inline]
pub(crate) fn may_hold_record(address: u64) -> bool {
    may_hold_record_with_bounds(address, bounds_snapshot())
}

/// `rtv_ranges.{stray,ranges}` in the counters file.
fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("rtv_ranges.stray".into(), STRAY.load(Relaxed)));
    out.push(("rtv_ranges.ranges".into(), RANGES.load().len() as u64));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_merge_and_answer_by_containment() {
        let mut list = Vec::new();
        insert(&mut list, 0x1000, 0x2000);
        insert(&mut list, 0x4000, 0x5000);
        insert(&mut list, 0x1800, 0x4100);
        assert_eq!(list, vec![(0x1000, 0x5000)]);
        insert(&mut list, 0x9000, 0xa000);
        assert!(contains(&list, 0x1000) && contains(&list, 0x4fff) && contains(&list, 0x9000));
        assert!(!contains(&list, 0xfff) && !contains(&list, 0x5000) && !contains(&list, 0xa000));
    }

    #[test]
    fn a_heap_is_found_until_removed_and_a_stray_record_adds_its_granule() {
        let (heap, bytes) = (0x7700_0000_0000u64, 128 * 64);
        add_heap(heap, bytes);
        assert!(may_hold_record(heap + 128 * 5));
        assert!(!may_hold_record(heap + bytes));
        let stray = 0x7800_0000_ffa0u64; // record crosses into the next granule
        assert!(!may_hold_record(stray));
        note_record(stray);
        assert!(may_hold_record(stray) && may_hold_record(stray + 100));
        assert!(may_hold_record(0x7800_0001_0000) && !may_hold_record(0x7800_0002_0000));
        remove_heap(heap, bytes);
        assert!(!may_hold_record(heap + 128 * 5));
        assert!(may_hold_record(stray));
    }

    #[test]
    fn removing_a_heap_keeps_the_neighbours_parts() {
        let mut list = vec![(0x1000u64, 0x9000u64)];
        cut(&mut list, 0x3000, 0x4000);
        assert_eq!(list, vec![(0x1000, 0x3000), (0x4000, 0x9000)]);
    }

    #[test]
    fn bounds_snapshot_matches_may_hold_record() {
        // Disabled snapshot (`None`) always returns true.
        assert!(may_hold_record_with_bounds(0x1234, None));
        // Empty bounds (`lo == u64::MAX, hi == 0`) always reject without touching RANGES.
        assert!(!may_hold_record_with_bounds(0x1234, Some((u64::MAX, 0))));
        assert!(!may_hold_record_with_bounds(u64::MAX, Some((u64::MAX, 0))));

        let (heap, bytes) = (0x7900_0000_0000u64, 4096);
        add_heap(heap, bytes);
        let snap = bounds_snapshot();
        for addr in [heap - 1, heap, heap + 256, heap + bytes, 0x7a00_0000_0000] {
            assert_eq!(may_hold_record_with_bounds(addr, snap), may_hold_record(addr), "{addr:#x}");
        }
        remove_heap(heap, bytes);
        let snap2 = bounds_snapshot();
        assert!(!may_hold_record_with_bounds(heap + 256, snap2));
        assert_eq!(may_hold_record_with_bounds(heap + 256, snap2), may_hold_record(heap + 256));
    }

    #[test]
    fn empty_ranges_do_not_insert_or_split_and_stray_granules_saturate() {
        let mut list = vec![(0x1000u64, 0x9000u64)];
        insert(&mut list, 0x5000, 0x5000);
        insert(&mut list, 0x6000, 0x5000);
        assert_eq!(list, vec![(0x1000, 0x9000)]);
        cut(&mut list, 0x3000, 0x3000);
        cut(&mut list, 0x5000, 0x4000);
        assert_eq!(list, vec![(0x1000, 0x9000)]);

        let (start, end) = stray_granules(u64::MAX - 32);
        assert!(start < end);
        assert_eq!(end, u64::MAX);
    }
}
