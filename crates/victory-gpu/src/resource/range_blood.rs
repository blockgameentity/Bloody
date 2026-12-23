//! Blood 4-way interleaved branchless Eytzinger range resolver for
//! `IMPORTS` (default on; `VICTORY_BLOOD_RANGE_SCAN=0` disables).
//!
//! Caches a flat SoA Eytzinger snapshot of all import ranges that do not overlap
//! any `MIRRORS` range, validated by `(MIRRORS_GEN, IMPORTS.generation())`. Reads
//! are lock-free via `ArcSwap`; rebuilds run under `parking_lot::Mutex` only when
//! `IMPORTS` or `MIRRORS` changes.

use std::sync::{Arc, LazyLock, OnceLock};
use std::sync::atomic::Ordering;

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use victory_blood::range_scan::{EytzRanges, RANGE_MISS};

struct Snapshot {
    mirrors_gen: u64,
    imports_gen: u64,
    eytz: EytzRanges,
}

struct SpanSnapshot {
    snap_gen: u64,
    eytz: EytzRanges,
}

type GenFn = fn() -> u64;
type SnapFn = fn() -> (u64, Vec<(u64, u64)>);

struct ReadableProviders {
    maps_snap_gen: GenFn,
    maps_snap: SnapFn,
    holes_snap_gen: GenFn,
    holes_snap: SnapFn,
}

static SNAP: LazyLock<ArcSwap<Snapshot>> = LazyLock::new(|| {
    ArcSwap::from_pointee(Snapshot {
        mirrors_gen: u64::MAX,
        imports_gen: u64::MAX,
        eytz: EytzRanges::default(),
    })
});
static REBUILD: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

static READABLE_PROVIDERS: OnceLock<ReadableProviders> = OnceLock::new();
static READABLE_SNAP: LazyLock<ArcSwap<SpanSnapshot>> = LazyLock::new(|| {
    ArcSwap::from_pointee(SpanSnapshot { snap_gen: u64::MAX, eytz: EytzRanges::default() })
});
static READABLE_REBUILD: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
static HOLES_SNAP: LazyLock<ArcSwap<SpanSnapshot>> = LazyLock::new(|| {
    ArcSwap::from_pointee(SpanSnapshot { snap_gen: u64::MAX, eytz: EytzRanges::default() })
});
static HOLES_REBUILD: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

#[cfg(test)]
static TEST_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Registers snapshot providers for title-memory readable arenas and unreadable holes
/// (used by `maps::readable_end` under `VICTORY_BLOOD_RANGE_SCAN=1`).
pub fn set_readable_snapshot_providers(
    maps_snap_gen: GenFn,
    maps_snap: SnapFn,
    holes_snap_gen: GenFn,
    holes_snap: SnapFn,
) {
    let _ = READABLE_PROVIDERS.set(ReadableProviders { maps_snap_gen, maps_snap, holes_snap_gen, holes_snap });
}

/// Whether the Blood Eytzinger range-scan path is enabled (default on; `VICTORY_BLOOD_RANGE_SCAN=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    {
        match TEST_MODE.load(Ordering::Relaxed) {
            1 => return true,
            2 => return false,
            _ => {}
        }
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_BLOOD_RANGE_SCAN").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

#[cfg(test)]
pub(crate) fn set_test_enabled(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    TEST_MODE.store(v, Ordering::SeqCst);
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

#[inline]
fn with_span_snap<R>(
    slot: &ArcSwap<SpanSnapshot>,
    lock: &Mutex<()>,
    snap_gen_fn: GenFn,
    snap_fn: SnapFn,
    f: impl FnOnce(&SpanSnapshot) -> R,
) -> R {
    let g = snap_gen_fn();
    let guard = slot.load();
    if guard.snap_gen == g {
        return f(&guard);
    }
    drop(guard);
    let rebuilt = rebuild_span_snap(slot, lock, snap_gen_fn, snap_fn);
    f(&rebuilt)
}

#[cold]
fn rebuild_span_snap(
    slot: &ArcSwap<SpanSnapshot>,
    lock: &Mutex<()>,
    snap_gen_fn: GenFn,
    snap_fn: SnapFn,
) -> Arc<SpanSnapshot> {
    let _guard = lock.lock();
    let g = snap_gen_fn();
    let snap = slot.load_full();
    if snap.snap_gen == g {
        return snap;
    }
    let (built_snap_gen, spans) = snap_fn();
    let built = Arc::new(SpanSnapshot { snap_gen: built_snap_gen, eytz: EytzRanges::from_spans(spans) });
    if snap_gen_fn() == built_snap_gen {
        slot.store(Arc::clone(&built));
    }
    built
}

/// Lock-free title-memory `readable_end` probe via Blood single-query Eytzinger kernels.
/// Returns `None` when disabled or snapshot providers are not registered (caller uses Rust probe).
#[inline]
pub(crate) fn probe_readable(address: u64) -> Option<crate::maps::Probe> {
    if !enabled() {
        return None;
    }
    let prov = READABLE_PROVIDERS.get()?;
    Some(probe_readable_with(address, prov))
}

/// Snapshot generations `(maps_snap_gen, holes_snap_gen)` when Blood readable probing is active.
#[inline]
pub(crate) fn readable_gens() -> Option<(u64, u64)> {
    if !enabled() {
        return None;
    }
    let prov = READABLE_PROVIDERS.get()?;
    Some(((prov.maps_snap_gen)(), (prov.holes_snap_gen)()))
}

#[inline]
fn probe_readable_with(address: u64, prov: &ReadableProviders) -> crate::maps::Probe {
    let Some(end) = with_span_snap(&READABLE_SNAP, &READABLE_REBUILD, prov.maps_snap_gen, prov.maps_snap, |maps| {
        maps.eytz.readable_one(address)
    }) else {
        return crate::maps::Probe::Unknown;
    };
    with_span_snap(&HOLES_SNAP, &HOLES_REBUILD, prov.holes_snap_gen, prov.holes_snap, |holes| {
        if holes.eytz.is_empty() {
            return crate::maps::Probe::Readable(end);
        }
        let capped = holes.eytz.cap_one(address, end);
        if capped <= address {
            crate::maps::Probe::Unreadable
        } else {
            crate::maps::Probe::Readable(capped)
        }
    })
}

/// Lock-free single-address lookup against the flat Eytzinger import snapshot.
#[inline]
pub(super) fn lookup_host(address: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    let (mg, ig) = current_gens();
    let guard = SNAP.load();
    let (snap_mg, snap_ig, dev) = if guard.mirrors_gen == mg && guard.imports_gen == ig {
        (guard.mirrors_gen, guard.imports_gen, guard.eytz.lookup_one(address)?)
    } else {
        drop(guard);
        let snap = rebuild_snapshot();
        (snap.mirrors_gen, snap.imports_gen, snap.eytz.lookup_one(address)?)
    };
    let (mg2, ig2) = current_gens();
    (snap_mg == mg2 && snap_ig == ig2).then_some(dev)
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

    #[test]
    fn readable_end_eytz_matches_rust_across_edges() {
        let _serial = crate::test_serial::lock();
        // Merged adjacent arenas + gaps + holes (mirrors portable_readable::probe semantics).
        let maps_gen = 1u64;
        let holes_gen = 1u64;
        let raw_arenas: Vec<(u64, u64)> = vec![
            (0x1000_0000, 0x1001_0000),
            (0x1001_0000, 0x1003_0000), // adjacent to first -> merged to 0x1000_0000..0x1003_0000
            (0x1005_0000, 0x1008_0000),
            (0x2000_0000, 0x2010_0000),
        ];
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (lo, hi) in raw_arenas {
            match merged.last_mut() {
                Some((_, last_hi)) if *last_hi == lo => *last_hi = hi,
                _ => merged.push((lo, hi)),
            }
        }
        let holes: Vec<(u64, u64)> = vec![
            (0x1001_4000, 0x1001_8000),
            (0x1006_0000, 0x1008_0000), // hole reaches arena end
            (0x2000_0000, 0x2000_2000), // hole at arena start
        ];
        let rust_probe = |at: u64| -> crate::maps::Probe {
            let Some(&(lo, hi)) = merged.iter().find(|&&(s, e)| at >= s && at < e) else {
                return crate::maps::Probe::Unknown;
            };
            let _ = lo;
            let mut end = hi;
            if let Some(&(hs, _)) = holes.iter().find(|&&(s, e)| e > at) {
                if hs <= at {
                    return crate::maps::Probe::Unreadable;
                }
                end = end.min(hs);
            }
            crate::maps::Probe::Readable(end)
        };
        let maps_eytz = EytzRanges::from_spans(merged.clone());
        let holes_eytz = EytzRanges::from_spans(holes.clone());
        let blood_probe = |at: u64| -> crate::maps::Probe {
            let Some(end) = maps_eytz.readable_one(at) else {
                return crate::maps::Probe::Unknown;
            };
            if holes_eytz.is_empty() {
                return crate::maps::Probe::Readable(end);
            }
            let capped = holes_eytz.cap_one(at, end);
            if capped <= at {
                crate::maps::Probe::Unreadable
            } else {
                crate::maps::Probe::Readable(capped)
            }
        };
        let _ = (maps_gen, holes_gen);
        let probes = [
            0u64,
            0x0fff_ffff,
            0x1000_0000,
            0x1000_ffff,
            0x1001_0000,
            0x1001_3fff,
            0x1001_4000,
            0x1001_7fff,
            0x1001_8000,
            0x1002_ffff,
            0x1003_0000,
            0x1004_ffff,
            0x1005_0000,
            0x1005_ffff,
            0x1006_0000,
            0x1007_ffff,
            0x1008_0000,
            0x1fff_ffff,
            0x2000_0000,
            0x2000_1fff,
            0x2000_2000,
            0x200f_ffff,
            0x2010_0000,
            0x7fff_0000_0000,
        ];
        for a in probes {
            assert_eq!(blood_probe(a), rust_probe(a), "mismatch at {a:#x}");
        }

        // Also verify TileMap::readable_end parity with cap_one across holes + caps.
        let mut tmap = victory_devmem::vram_tiles::TileMap::default();
        tmap.prot_none_spans = std::sync::Arc::new(holes.clone());
        for a in probes {
            for len in [0x1000u64, 0x10000, 0x100000] {
                let end = a.saturating_add(len);
                assert_eq!(
                    holes_eytz.cap_one(a, end),
                    tmap.readable_end(a, end),
                    "cap mismatch at [{a:#x}, {end:#x})"
                );
            }
        }
        // Remap/unmap check: empty snapshot yields Unknown.
        let empty = EytzRanges::from_spans(Vec::new());
        assert_eq!(empty.readable_one(0x1000_0000), None);
        assert_eq!(empty.cap_one(0x1000_0000, 0x1001_0000), 0x1001_0000);
    }

    #[test]
    #[ignore = "timing: readable_end BTreeMap vs Blood Eytzinger"]
    fn bench_readable_end_blood_vs_rust() {
        use std::collections::BTreeMap;
        use std::time::Instant;

        let n = 1024usize;
        let mut maps_btree: BTreeMap<u64, u64> = BTreeMap::new();
        let mut holes_btree: BTreeMap<u64, u64> = BTreeMap::new();
        let mut maps_spans = Vec::with_capacity(n);
        let mut holes_spans = Vec::with_capacity(n / 4);
        let base = 0x10_0000_0000u64;
        for i in 0..n {
            let lo = base + (i as u64) * 0x20_0000;
            let hi = lo + 0x10_0000;
            maps_btree.insert(lo, hi);
            maps_spans.push((lo, hi));
            if i % 4 == 0 {
                let hs = lo + 0x8_0000;
                let he = lo + 0xa_0000;
                holes_btree.insert(hs, he);
                holes_spans.push((hs, he));
            }
        }
        let maps_eytz = EytzRanges::from_spans(maps_spans);
        let holes_eytz = EytzRanges::from_spans(holes_spans);
        let queries: Vec<u64> = (0..4096u64)
            .map(|k| base + (k % n as u64) * 0x20_0000 + ((k * 4096) & 0xf_ffff))
            .collect();

        let rounds = 100usize;
        let t0 = Instant::now();
        let mut acc_r = 0u64;
        for _ in 0..rounds {
            for &at in &queries {
                if let Some((&lo, &hi)) = maps_btree.range(..=at).next_back()
                    && at < hi
                {
                    let mut end = hi;
                    if let Some((&s, &e)) = holes_btree.range(..=at).next_back()
                        && e > at
                    {
                        acc_r ^= if s <= at { 0 } else { end.min(s) };
                        continue;
                    }
                    if let Some((&s, _)) = holes_btree.range(at..).next() {
                        end = end.min(s);
                    }
                    acc_r ^= end;
                    let _ = lo;
                }
            }
        }
        let rust_ns = t0.elapsed().as_nanos() as f64 / (rounds * queries.len()) as f64;

        let t1 = Instant::now();
        let mut acc_b = 0u64;
        for _ in 0..rounds {
            for &at in &queries {
                if let Some(end) = maps_eytz.readable_one(at) {
                    let capped = holes_eytz.cap_one(at, end);
                    acc_b ^= if capped <= at { 0 } else { capped };
                }
            }
        }
        let blood_ns = t1.elapsed().as_nanos() as f64 / (rounds * queries.len()) as f64;
        assert_eq!(acc_b, acc_r);
        eprintln!(
            "readable_end (1024 arenas, 256 holes): BTreeMap {rust_ns:.1} ns/call vs Blood Eytz {blood_ns:.1} ns/call ({:.2}x) | Eytz mem={} bytes",
            rust_ns / blood_ns,
            maps_eytz.allocated_bytes() + holes_eytz.allocated_bytes(),
        );
    }
}
