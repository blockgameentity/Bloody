//! Lock-free `ArcSwap` sorted snapshot for `MIRRORS` plus a tiny generation-keyed
//! 8-slot direct-mapped TLS cache for `device_span_for` and `device_place_for`.
//!
//! Avoids taking `MIRRORS.read()` and repeating `vram_tiles::owns()` / `same_buffer_import()`
//! walks on repeat spans (e.g. `t.ei.spans` on `ExecuteIndirect`). Every entry is validated
//! against `(MIRRORS_GEN, IMPORTS.generation(), vram_tiles::generation())` with an odd/in-flight
//! generation guard so mutations never serve stale or torn answers.

use std::cell::RefCell;
use std::sync::atomic::Ordering;
use std::sync::{Arc, LazyLock};

use arc_swap::ArcSwap;
use parking_lot::Mutex;

const SLOTS: usize = 8;

struct MirrorsSnapshot {
    mirrors_gen: u64,
    spans: Box<[(u64, u64, u64)]>, // sorted disjoint (start, end, buffer)
}

static MIRRORS_SNAP: LazyLock<ArcSwap<MirrorsSnapshot>> = LazyLock::new(|| {
    ArcSwap::from_pointee(MirrorsSnapshot {
        mirrors_gen: u64::MAX,
        spans: Box::new([]),
    })
});
static MIRRORS_REBUILD: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

#[derive(Clone, Copy)]
struct CacheEntry {
    mirrors_gen: u64,
    imports_gen: u64,
    tiles_gen: u64, // u64::MAX = empty sentinel (live generations are always even)
    address: u64,
    size: u64,
    value: (u64, u64, u64),
}

impl CacheEntry {
    const EMPTY: Self = Self {
        mirrors_gen: 0,
        imports_gen: 0,
        tiles_gen: u64::MAX,
        address: 0,
        size: 0,
        value: (0, 0, 0),
    };
}

thread_local! {
    static SPAN_CACHE: RefCell<[CacheEntry; SLOTS]> = const { RefCell::new([CacheEntry::EMPTY; SLOTS]) };
    static PLACE_CACHE: RefCell<[CacheEntry; SLOTS]> = const { RefCell::new([CacheEntry::EMPTY; SLOTS]) };
}

#[inline]
fn slot_of(address: u64) -> usize {
    (((address >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 61) as usize
}

/// Current `(mirrors_gen, imports_gen, tiles_gen)` when neither `MIRRORS` nor `vram_tiles`
/// is mid-mutation (both even). Returns `None` while a publish or mirror write is in flight.
#[inline]
pub(super) fn current_gens() -> Option<(u64, u64, u64)> {
    let mg = super::MIRRORS_GEN.load(Ordering::Acquire);
    let tg = crate::phys::vram_tiles::generation();
    if ((mg | tg) & 1) != 0 {
        return None;
    }
    let ig = super::IMPORTS.generation();
    Some((mg, ig, tg))
}

#[cold]
fn rebuild_mirrors_snap() -> Arc<MirrorsSnapshot> {
    let _guard = MIRRORS_REBUILD.lock();
    let mg = super::MIRRORS_GEN.load(Ordering::Acquire);
    let snap = MIRRORS_SNAP.load_full();
    if (mg & 1) == 0 && snap.mirrors_gen == mg {
        return snap;
    }
    // Reading under the read lock guarantees `mg_inside` is even and matches `spans`.
    let (mg_inside, spans) = {
        let map = super::MIRRORS_STAT.read(&super::MIRRORS);
        let mg_inside = super::MIRRORS_GEN.load(Ordering::Acquire);
        let mut v: Vec<(u64, u64, u64)> = map
            .iter()
            .map(|(r, &(buffer, _))| (r.start, r.end, buffer))
            .collect();
        v.sort_unstable_by_key(|&(start, _, _)| start);
        (mg_inside, v.into_boxed_slice())
    };
    let built = Arc::new(MirrorsSnapshot { mirrors_gen: mg_inside, spans });
    if (mg_inside & 1) == 0 {
        MIRRORS_SNAP.store(Arc::clone(&built));
    }
    built
}

/// Lock-free lookup of `address` in `MIRRORS`, returning `(buffer, offset, room)`.
/// Falls back to `MIRRORS_STAT.read(&MIRRORS)` only when a mirror write is in flight (odd gen).
#[inline]
pub(super) fn mirrors_lookup(address: u64) -> Option<(u64, u64, u64)> {
    let mg = super::MIRRORS_GEN.load(Ordering::Acquire);
    if (mg & 1) != 0 {
        return super::MIRRORS_STAT
            .read(&super::MIRRORS)
            .get_key_value(&address)
            .map(|(range, &(buffer, _))| (buffer, address - range.start, range.end - address));
    }
    let snap = MIRRORS_SNAP.load();
    let held;
    let spans: &[(u64, u64, u64)] = if snap.mirrors_gen == mg {
        &snap.spans
    } else {
        held = rebuild_mirrors_snap();
        &held.spans
    };
    if spans.is_empty() {
        return None;
    }
    let idx = spans.partition_point(|&(start, _, _)| start <= address);
    if idx == 0 {
        return None;
    }
    let (start, end, buffer) = spans[idx - 1];
    (address < end).then(|| (buffer, address - start, end - address))
}

#[inline]
fn cache_get(
    cache: &'static std::thread::LocalKey<RefCell<[CacheEntry; SLOTS]>>,
    gens: (u64, u64, u64),
    address: u64,
    size: u64,
) -> Option<(u64, u64, u64)> {
    let idx = slot_of(address);
    cache.with(|c| {
        let e = c.borrow()[idx];
        (e.tiles_gen == gens.2
            && e.mirrors_gen == gens.0
            && e.imports_gen == gens.1
            && e.address == address
            && e.size == size)
            .then_some(e.value)
    })
}

#[inline]
fn cache_put(
    cache: &'static std::thread::LocalKey<RefCell<[CacheEntry; SLOTS]>>,
    gens: (u64, u64, u64),
    address: u64,
    size: u64,
    value: (u64, u64, u64),
) {
    let idx = slot_of(address);
    cache.with(|c| {
        c.borrow_mut()[idx] = CacheEntry {
            mirrors_gen: gens.0,
            imports_gen: gens.1,
            tiles_gen: gens.2,
            address,
            size,
            value,
        };
    });
}

#[inline]
pub(super) fn span_get(gens: (u64, u64, u64), address: u64, size: u64) -> Option<(u64, u64, u64)> {
    cache_get(&SPAN_CACHE, gens, address, size)
}

#[inline]
pub(super) fn span_put(gens: (u64, u64, u64), address: u64, size: u64, value: (u64, u64, u64)) {
    cache_put(&SPAN_CACHE, gens, address, size, value);
}

#[inline]
pub(super) fn place_get(gens: (u64, u64, u64), address: u64, size: u64) -> Option<(u64, u64)> {
    cache_get(&PLACE_CACHE, gens, address, size).map(|(b, o, _)| (b, o))
}

#[inline]
pub(super) fn place_put(gens: (u64, u64, u64), address: u64, size: u64, value: (u64, u64)) {
    cache_put(&PLACE_CACHE, gens, address, size, (value.0, value.1, 0));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::{device_place_for, device_span_for, hold_import, mirrors_write, retire_imports};

    #[test]
    fn mirrors_snapshot_and_tls_cache_invalidate_on_add_remove() {
        let _serial = crate::test_serial::lock();
        let base = 0x6c00_0000_0000u64;
        let len = 0x20_0000u64;

        // Prime an import so removing the mirror falls back to the import.
        hold_import(base, len, 77, 0xf200_0000_0000);
        let imp_span = device_span_for(base + 0x100, 0x400);
        assert_eq!(imp_span, Some((77, 0x100, len - 0x100)));
        assert_eq!(device_place_for(base + 0x100, 0x400), Some((77, 0x100)));
        // Repeat hits TLS cache identically.
        assert_eq!(device_span_for(base + 0x100, 0x400), imp_span);
        assert_eq!(device_place_for(base + 0x100, 0x400), Some((77, 0x100)));

        // Insert a mirror covering only [base, base + 0x1000).
        {
            let mut m = mirrors_write(base, base + 0x1000);
            assert_eq!(super::super::MIRRORS_GEN.load(Ordering::Acquire) & 1, 1, "odd while write guard held");
            m.insert(base..base + 0x1000, (999, 0xd000_0000_0000));
        }
        assert_eq!(super::super::MIRRORS_GEN.load(Ordering::Acquire) & 1, 0, "even after write guard drop");

        // Mirror covers base + 0x100 with room 0xf00:
        // - device_span_for returns the mirror even for size 0x1000 > room
        // - device_place_for requires room >= size so falls back to import 77 for size 0x1000
        assert_eq!(mirrors_lookup(base + 0x100), Some((999, 0x100, 0xf00)));
        assert_eq!(device_span_for(base + 0x100, 0x400), Some((999, 0x100, 0xf00)));
        assert_eq!(device_span_for(base + 0x100, 0x1000), Some((999, 0x100, 0xf00)));
        assert_eq!(device_place_for(base + 0x100, 0x400), Some((999, 0x100)));
        assert_eq!(device_place_for(base + 0x100, 0x1000), Some((77, 0x100)));

        // Remove mirror -> invalidates both snapshot and TLS cache.
        mirrors_write(base, base + 0x1000).remove(base..base + 0x1000);
        assert_eq!(mirrors_lookup(base + 0x100), None);
        assert_eq!(device_span_for(base + 0x100, 0x400), Some((77, 0x100, len - 0x100)));
        assert_eq!(device_place_for(base + 0x100, 0x400), Some((77, 0x100)));

        // Retire import -> invalidates TLS cache.
        retire_imports(base, base + len);
        assert_eq!(device_span_for(base + 0x100, 0x400), None);
        assert_eq!(device_place_for(base + 0x100, 0x400), None);
    }

    #[test]
    fn tls_cache_invalidates_on_tile_generation_and_odd_guard() {
        let _serial = crate::test_serial::lock();
        // The 8 slots of `VICTORY_SPAN_MEMO=0`.
        super::super::span_memo::FORCE.store(2, Ordering::Relaxed);
        let base = 0x6c10_0000_0000u64;
        let len = 0x10_0000u64;
        hold_import(base, len, 88, 0xf300_0000_0000);
        let g0 = current_gens().expect("even gens");
        let got = device_span_for(base + 0x200, 0x400).unwrap();
        assert_eq!(span_get(g0, base + 0x200, 0x400), Some(got));

        // Simulate in-flight tile publish (odd gen) -> current_gens() returns None.
        crate::phys::vram_tiles::test_begin_publish();
        assert!(current_gens().is_none());
        // Live call still succeeds without poisoning TLS cache.
        assert_eq!(device_span_for(base + 0x200, 0x400), Some(got));
        crate::phys::vram_tiles::test_end_publish();

        let g1 = current_gens().expect("even gens after publish");
        assert_ne!(g1.2, g0.2);
        // Old entry under g0 is no longer valid under g1.
        assert_eq!(span_get(g1, base + 0x200, 0x400), None);
        assert_eq!(device_span_for(base + 0x200, 0x400), Some(got));
        assert_eq!(span_get(g1, base + 0x200, 0x400), Some(got));

        super::super::span_memo::FORCE.store(0, Ordering::Relaxed);
        retire_imports(base, base + len);
    }

    #[test]
    #[ignore = "timing: device_span_for uncached vs cached/lock-free"]
    fn bench_device_span_for() {
        let _serial = crate::test_serial::lock();
        let base = 0x6c20_0000_0000u64;
        let len = 0x40_0000u64;
        hold_import(base, len, 91, 0xf400_0000_0000);
        let addrs: [u64; 8] = std::array::from_fn(|i| base + (i as u64) * 0x1000);
        let iters = 500_000usize;

        // Warmup snapshot + cache.
        for &a in &addrs {
            let _ = std::hint::black_box(device_span_for(a, 0x200));
        }

        let t0 = std::time::Instant::now();
        let mut acc_u = 0u64;
        for i in 0..iters {
            let a = addrs[i & 7];
            if let Some((b, o, r)) = super::super::device_span_for_uncached_bench(a, 0x200) {
                acc_u ^= b ^ o ^ r;
            }
        }
        let uncached_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = std::time::Instant::now();
        let mut acc_c = 0u64;
        for i in 0..iters {
            let a = addrs[i & 7];
            if let Some((b, o, r)) = device_span_for(a, 0x200) {
                acc_c ^= b ^ o ^ r;
            }
        }
        let cached_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        assert_eq!(acc_u, acc_c);
        eprintln!(
            "device_span_for (8-span working set): uncached {uncached_ns:.2} ns/call vs lock-free+TLS {cached_ns:.2} ns/call ({:.2}x)",
            uncached_ns / cached_ns
        );

        retire_imports(base, base + len);
    }
}
