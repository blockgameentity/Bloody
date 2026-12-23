//! Opt-in Blood 4-way interleaved branchless Eytzinger range resolver for
//! `IMPORTS` (`VICTORY_BLOOD_RANGE_SCAN=1`, default off).
//!
//! Caches a flat SoA Eytzinger snapshot of all import ranges that do not overlap
//! any `MIRRORS` range, validated by `(MIRRORS_GEN, IMPORTS.generation())`. Reads
//! are lock-free via `ArcSwap`; rebuilds run under `parking_lot::Mutex` only when
//! `IMPORTS` or `MIRRORS` changes.

use std::sync::{Arc, LazyLock, OnceLock};
use std::sync::atomic::Ordering;

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use victory_blood::range_scan::{EytzRanges, RANGE_MISS, rust_eytz_lookup};

struct Snapshot {
    mirrors_gen: u64,
    imports_gen: u64,
    eytz: EytzRanges,
}

static SNAP: LazyLock<ArcSwap<Snapshot>> = LazyLock::new(|| {
    ArcSwap::from_pointee(Snapshot {
        mirrors_gen: u64::MAX,
        imports_gen: u64::MAX,
        eytz: EytzRanges::default(),
    })
});
static REBUILD: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

/// Whether the Blood Eytzinger range-scan path is enabled (`VICTORY_BLOOD_RANGE_SCAN=1`).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BLOOD_RANGE_SCAN").is_some_and(|v| v == "1"))
}

#[inline]
fn current_gens() -> (u64, u64) {
    (super::MIRRORS_GEN.load(Ordering::Acquire), super::IMPORTS.generation())
}

fn ensure_snapshot() -> Arc<Snapshot> {
    let (mg, ig) = current_gens();
    let snap = SNAP.load_full();
    if snap.mirrors_gen == mg && snap.imports_gen == ig {
        return snap;
    }
    rebuild_snapshot()
}

#[cold]
fn rebuild_snapshot() -> Arc<Snapshot> {
    let _guard = REBUILD.lock();
    let (mg, ig) = current_gens();
    let snap = SNAP.load_full();
    if snap.mirrors_gen == mg && snap.imports_gen == ig {
        return snap;
    }
    let imports: Vec<(std::ops::Range<u64>, u64)> = {
        let map = super::IMPORTS.read();
        map.iter().map(|(r, &(_, dev, _))| (r.clone(), dev)).collect()
    };
    let mirrors = super::MIRRORS.read();
    let mut rows = Vec::with_capacity(imports.len());
    for (range, dev) in imports {
        if !mirrors.overlaps(&range) {
            rows.push((range.start, range.end, dev));
        }
    }
    drop(mirrors);
    let (mg2, ig2) = current_gens();
    let built = Arc::new(Snapshot {
        mirrors_gen: mg2,
        imports_gen: ig2,
        eytz: EytzRanges::from_tuples(rows),
    });
    if mg2 == mg && ig2 == ig {
        SNAP.store(Arc::clone(&built));
    }
    built
}

/// Lock-free single-address lookup against the flat Eytzinger import snapshot.
#[inline]
pub(super) fn lookup_host(address: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    let snap = ensure_snapshot();
    let dev = rust_eytz_lookup(&snap.eytz, address)?;
    let (mg, ig) = current_gens();
    (snap.mirrors_gen == mg && snap.imports_gen == ig).then_some(dev)
}

/// Batch lookup via Blood's zero-`setjmp` 4-way interleaved branchless Eytzinger kernel.
/// Writes `device_addr` (or [`RANGE_MISS`] on miss / mirror overlap / unimported) to `out_dev`.
#[inline]
#[allow(dead_code)]
pub(crate) fn resolve_batch(addrs: &[u64], out_dev: &mut [u64]) -> bool {
    if !enabled() || out_dev.len() < addrs.len() {
        return false;
    }
    let snap = ensure_snapshot();
    let ok = snap.eytz.lookup_batch(addrs, out_dev);
    let (mg, ig) = current_gens();
    ok && snap.mirrors_gen == mg && snap.imports_gen == ig
}

/// Returns `(range_count, total_bytes, search_bytes)` of the active Eytzinger snapshot.
#[cfg(test)]
pub(crate) fn snapshot_stats() -> (usize, usize, usize) {
    let snap = ensure_snapshot();
    (snap.eytz.len(), snap.eytz.allocated_bytes(), snap.eytz.search_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eytz_snapshot_matches_imports_and_invalidates_on_retire() {
        let _serial = crate::test_serial::lock();
        let base = 0x6b00_0000_0000u64;
        for k in 0..8u64 {
            super::super::hold_import(base + k * 0x20_0000, 0x10_0000, 30 + k, 0xf100_0000_0000 + k * 0x10_0000);
        }
        let snap = ensure_snapshot();
        let mut addrs = Vec::new();
        let mut expected = Vec::new();
        for k in 0..8u64 {
            let a = base + k * 0x20_0000 + 0x1234;
            addrs.push(a);
            expected.push(0xf100_0000_0000 + k * 0x10_0000 + 0x1234);
            // Gap address
            addrs.push(base + k * 0x20_0000 + 0x18_0000);
            expected.push(RANGE_MISS);
        }
        let mut out = vec![0u64; addrs.len()];
        assert!(snap.eytz.lookup_batch(&addrs, &mut out));
        assert_eq!(out, expected);

        let (count, total_b, search_b) = snapshot_stats();
        assert!(count >= 8);
        assert_eq!(total_b, (count + 1) * 24);
        assert_eq!(search_b, (count + 1) * 8);

        super::super::retire_imports(base, base + 8 * 0x20_0000);
        let snap2 = ensure_snapshot();
        assert!(snap2.eytz.lookup_batch(&addrs, &mut out));
        for &v in &out {
            assert_eq!(v, RANGE_MISS);
        }
    }
}
