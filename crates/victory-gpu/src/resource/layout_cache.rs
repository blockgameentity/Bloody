//! Sharded, fast-hashed cache for console texture layouts.
//!
//! `VICTORY_LAYOUT_CACHE=0` rebuilds on every call.
//! `VICTORY_LAYOUT_CACHE_FAST` (default on since 2026-12-27, `=0` = old) replaces the single
//! `RwLock<HashMap<Key, Option<Arc<Texture>>>>` (SipHash-1-3, global `AtomicU64`
//! hit/miss counters, and an `Arc::clone`+`drop` on every `.size` check) with
//! 64 cache-line-aligned `RwLock<FxHashMap<Key, Option<(Arc<Texture>, u64)>>>`
//! shards, [`crate::sharded::Sharded`] hit/miss counters, and a size-only read
//! path ([`texture_layout_size`]) that touches no refcount and chases no heap
//! pointer into `Texture`.
//!
//! Counters remain `layout_cache.{hit,miss}`.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use rustc_hash::{FxHashMap, FxHasher};
use victory_formats::texture;

use super::{ResourceDesc, build_texture_layout};
use crate::sharded::Sharded;

type Key = (ResourceDesc, bool);
type OldCache = parking_lot::RwLock<HashMap<Key, Option<Arc<texture::Texture>>>>;
type FastEntry = Option<(Arc<texture::Texture>, u64)>;

const MAX_ENTRIES: usize = 16_384;
const SHARDS: usize = 64;
const MAX_PER_SHARD: usize = MAX_ENTRIES / SHARDS;

#[repr(align(64))]
struct Shard(parking_lot::RwLock<FxHashMap<Key, FastEntry>>);

struct FastCache([Shard; SHARDS]);

static OLD_CACHE: OnceLock<OldCache> = OnceLock::new();
static FAST_CACHE: OnceLock<FastCache> = OnceLock::new();
static REGISTERED: std::sync::Once = std::sync::Once::new();
static ON: AtomicU8 = AtomicU8::new(0);
static FAST: AtomicU8 = AtomicU8::new(0);
static HIT: AtomicU64 = AtomicU64::new(0);
static MISS: AtomicU64 = AtomicU64::new(0);
static HIT_SHARDED: Sharded = Sharded::new();
static MISS_SHARDED: Sharded = Sharded::new();

#[cfg(test)]
thread_local! {
    static TEST_FAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn cache_enabled() -> bool {
    match ON.load(Relaxed) {
        0 => {
            let v = !std::env::var_os("VICTORY_LAYOUT_CACHE").is_some_and(|v| v == "0");
            ON.store(if v { 2 } else { 1 }, Relaxed);
            v
        }
        2 => true,
        _ => false,
    }
}

fn fast_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_FAST.with(std::cell::Cell::get) {
        return v;
    }
    match FAST.load(Relaxed) {
        0 => {
            let v = std::env::var("VICTORY_LAYOUT_CACHE_FAST").map_or(true, |v| v.trim() != "0");
            FAST.store(if v { 2 } else { 1 }, Relaxed);
            v
        }
        2 => true,
        _ => false,
    }
}

fn ensure_counters() {
    REGISTERED.call_once(|| {
        crate::counters::register_provider(|out| {
            out.push(("layout_cache.hit".to_owned(), HIT.load(Relaxed) + HIT_SHARDED.get()));
            out.push(("layout_cache.miss".to_owned(), MISS.load(Relaxed) + MISS_SHARDED.get()));
        });
    });
}

#[inline]
fn current_key(desc: &ResourceDesc) -> Key {
    (*desc, crate::console::current() == crate::console::Console::SeriesS)
}

#[inline]
fn shard_index(key: &Key) -> usize {
    let mut h = FxHasher::default();
    key.hash(&mut h);
    // Not the low bits (the tables index by them) nor the top seven (their tags).
    (h.finish() >> 40) as usize & (SHARDS - 1)
}

fn fast_cache() -> &'static FastCache {
    FAST_CACHE.get_or_init(|| {
        ensure_counters();
        FastCache(std::array::from_fn(|_| Shard(parking_lot::RwLock::new(FxHashMap::default()))))
    })
}

fn old_cache() -> &'static OldCache {
    OLD_CACHE.get_or_init(|| {
        ensure_counters();
        Default::default()
    })
}

fn old_get(desc: &ResourceDesc) -> Option<Arc<texture::Texture>> {
    let key = current_key(desc);
    let cache = old_cache();
    if let Some(hit) = cache.read().get(&key) {
        HIT.fetch_add(1, Relaxed);
        return hit.clone();
    }
    let built = build_texture_layout(desc).map(Arc::new);
    let mut w = cache.write();
    if w.len() >= MAX_ENTRIES {
        w.clear();
    }
    w.insert(key, built.clone());
    MISS.fetch_add(1, Relaxed);
    built
}

fn fast_get(desc: &ResourceDesc) -> Option<Arc<texture::Texture>> {
    let key = current_key(desc);
    let shard = &fast_cache().0[shard_index(&key)].0;
    if let Some(hit) = shard.read().get(&key) {
        HIT_SHARDED.add(1);
        return hit.as_ref().map(|(arc, _)| Arc::clone(arc));
    }
    let built = build_texture_layout(desc).map(|t| {
        let size = t.size;
        (Arc::new(t), size)
    });
    let out = built.as_ref().map(|(arc, _)| Arc::clone(arc));
    let mut w = shard.write();
    if w.len() >= MAX_PER_SHARD {
        w.clear();
    }
    w.insert(key, built);
    MISS_SHARDED.add(1);
    out
}

fn fast_get_size(desc: &ResourceDesc) -> Option<u64> {
    let key = current_key(desc);
    let shard = &fast_cache().0[shard_index(&key)].0;
    if let Some(hit) = shard.read().get(&key) {
        HIT_SHARDED.add(1);
        return hit.as_ref().map(|(_, size)| *size);
    }
    let built = build_texture_layout(desc).map(|t| {
        let size = t.size;
        (Arc::new(t), size)
    });
    let out = built.as_ref().map(|(_, size)| *size);
    let mut w = shard.write();
    if w.len() >= MAX_PER_SHARD {
        w.clear();
    }
    w.insert(key, built);
    MISS_SHARDED.add(1);
    out
}

pub(crate) fn get(desc: &ResourceDesc) -> Option<Arc<texture::Texture>> {
    if !cache_enabled() {
        return build_texture_layout(desc).map(Arc::new);
    }
    if fast_enabled() { fast_get(desc) } else { old_get(desc) }
}

pub(crate) fn get_size(desc: &ResourceDesc) -> Option<u64> {
    if !cache_enabled() {
        return build_texture_layout(desc).map(|t| t.size);
    }
    if fast_enabled() { fast_get_size(desc) } else { old_get(desc).map(|t| t.size) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn set_fast(v: Option<bool>) {
        TEST_FAST.with(|t| t.set(v));
    }

    fn desc_at(w: u64, h: u32, fmt: u32, layout: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3, // D3D12_RESOURCE_DIMENSION_TEXTURE2D
            alignment: 0,
            width: w,
            height: h,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: fmt,
            sample_count: 1,
            sample_quality: 0,
            layout,
            flags: 0,
        }
    }

    #[test]
    fn fast_matches_old_for_layout_and_size() {
        let descs = [
            desc_at(64, 64, 71, 0),    // BC1 4KB_S
            desc_at(256, 256, 71, 0x100 | 10), // BC1 64KB_R_X / XOR
            desc_at(128, 64, 28, 1),   // RGBA8 linear
            desc_at(32, 32, 9999, 0),  // unknown format -> None
            desc_at(64, 64, 28, 0x999), // unknown layout -> None
        ];
        for d in descs {
            set_fast(Some(false));
            let old_l = get(&d);
            let old_s = get_size(&d);
            set_fast(Some(true));
            let fast_l = get(&d);
            let fast_s = get_size(&d);
            assert_eq!(old_s, fast_s);
            assert_eq!(old_l.as_ref().map(|t| (t.size, t.alignment, t.planes.len())), fast_l.as_ref().map(|t| (t.size, t.alignment, t.planes.len())));
            assert_eq!(fast_s, fast_l.as_ref().map(|t| t.size));
        }
        set_fast(None);
    }

    #[test]
    fn fast_cache_stays_consistent_under_contention_and_eviction() {
        let descs: Vec<_> = (0..400u64).map(|i| desc_at(16 + (i % 16) * 4, (16 + ((i / 16) % 16) * 4) as u32, 71, 0)).collect();
        let expected: Vec<_> = descs.iter().map(|d| build_texture_layout(d).map(|t| t.size)).collect();
        let threads: Vec<_> = (0..6)
            .map(|t| {
                let descs = descs.clone();
                let expected = expected.clone();
                std::thread::spawn(move || {
                    set_fast(Some(true));
                    for round in 0..20 {
                        for i in 0..descs.len() {
                            let idx = (i + t * 17 + round * 31) % descs.len();
                            assert_eq!(get_size(&descs[idx]), expected[idx]);
                        }
                    }
                    set_fast(None);
                })
            })
            .collect();
        threads.into_iter().for_each(|t| t.join().unwrap());
    }

    #[test]
    #[ignore = "timing: prints ns a lookup under concurrent streaming"]
    fn bench_layout_cache_burst() {
        let _serial = crate::test_serial::lock();
        // ~120 distinct descriptors matching a typical frame's placed texture mix.
        let descs: Vec<_> = (0..120u64)
            .map(|i| desc_at(16 + (i % 12) * 16, (16 + ((i / 12) % 10) * 16) as u32, if i % 3 == 0 { 71 } else { 28 }, 0))
            .collect();
        for d in &descs {
            set_fast(Some(false));
            let _ = get_size(d);
            set_fast(Some(true));
            let _ = get_size(d);
        }
        set_fast(None);

        static STREAM: AtomicBool = AtomicBool::new(false);
        static STREAM_FAST: AtomicBool = AtomicBool::new(false);
        static STOP: AtomicBool = AtomicBool::new(false);
        static COPIED: AtomicU64 = AtomicU64::new(0);
        let stream_descs = descs.clone();
        let streamers: Vec<_> = (0..4usize)
            .map(|s| {
                let ds = stream_descs.clone();
                std::thread::spawn(move || {
                    let (from, mut to) = (vec![1u8; 24 << 20], vec![0u8; 24 << 20]);
                    let mut n = s * 13;
                    while !STOP.load(Relaxed) {
                        if !STREAM.load(Relaxed) {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                            continue;
                        }
                        for (a, b) in from.chunks(1 << 20).zip(to.chunks_mut(1 << 20)) {
                            b.copy_from_slice(a);
                            COPIED.fetch_add(a.len() as u64, Relaxed);
                            set_fast(Some(STREAM_FAST.load(Relaxed)));
                            for _ in 0..16 {
                                std::hint::black_box(get(&ds[n % ds.len()]));
                                n += 1;
                            }
                            std::thread::sleep(std::time::Duration::from_micros(500));
                        }
                        std::hint::black_box(&to);
                    }
                    set_fast(None);
                })
            })
            .collect();

        const LOOKUPS: usize = 200_000;
        const THREADS: usize = 5;
        for stream in [false, true] {
            STREAM.store(stream, Relaxed);
            let mut all = [Vec::new(), Vec::new()];
            let (began, copied) = (std::time::Instant::now(), COPIED.load(Relaxed));
            for round in 0..10 {
                let fast = round % 4 == 1 || round % 4 == 2;
                STREAM_FAST.store(fast, Relaxed);
                let workers: Vec<_> = (0..THREADS)
                    .map(|t| {
                        let ds = descs.clone();
                        std::thread::spawn(move || {
                            set_fast(Some(fast));
                            let start = std::time::Instant::now();
                            for i in 0..LOOKUPS {
                                let d = &ds[(i + t * 23) % ds.len()];
                                std::hint::black_box(crate::pipeline::placed_volatile::checked(0x1000_0000, d));
                            }
                            let ns = start.elapsed().as_nanos() as f64 / LOOKUPS as f64;
                            set_fast(None);
                            ns
                        })
                    })
                    .collect();
                let ns: f64 = workers.into_iter().map(|w| w.join().unwrap()).sum::<f64>() / THREADS as f64;
                all[usize::from(fast)].push(ns);
            }
            all.iter_mut().for_each(|v| v.sort_by(f64::total_cmp));
            let rate = (COPIED.load(Relaxed) - copied) as f64 / 1e9 / began.elapsed().as_secs_f64();
            println!(
                "placed_volatile::checked, streaming {stream} ({rate:.1} GB/s): off {:.1} ns [{:.1}..{:.1}] | on {:.1} ns [{:.1}..{:.1}]",
                all[0][2], all[0][0], all[0][4], all[1][2], all[1][0], all[1][4]
            );
        }
        STOP.store(true, Relaxed);
        streamers.into_iter().for_each(|t| t.join().unwrap());
    }
}
