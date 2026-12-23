//! Per-thread Blood 16-way SIMD SwissMap L1 cache for settled
//! `table_shared` entries (default on; `VICTORY_BLOOD_TABLE_SHARED=0` disables).
//!
//! Caches entries with `fill_gen != 0 && tex.len() <= 4` in a flat 260 KiB/thread
//! table (`4096 * 64B` entries + `4112B` control bytes). Same-frame hits validate
//! `fill_gen >> 32`, `meaning_gen`, `frame`, and inline `KEY_EPOCH` buckets inside
//! Blood and verify `write_gen_for(table, len * 32) == digest` right after, avoiding
//! shared `table_store` cache-line traffic and Rust `SmallVec` cloning.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};

use victory_blood::table_shared::{BloodTableShared, DEFAULT_LOG2, SharedEntry};

use super::table_shared::Tex;

static L1_HITS: AtomicU64 = AtomicU64::new(0);
static L1_MISSES: AtomicU64 = AtomicU64::new(0);
static L1_PUTS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
static CLEAR_EPOCH: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
static TEST_MODE: AtomicU8 = AtomicU8::new(0);

#[inline]
fn log2_cap() -> u32 {
    static L: AtomicU32 = AtomicU32::new(0);
    let v = L.load(Ordering::Relaxed);
    if v != 0 {
        return v;
    }
    init_log2_cap(&L)
}

#[cold]
fn init_log2_cap(slot: &AtomicU32) -> u32 {
    let v = std::env::var("VICTORY_BLOOD_TABLE_SHARED_LOG2")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .map_or(DEFAULT_LOG2, |n: u32| n.clamp(6, 16));
    slot.store(v, Ordering::Relaxed);
    v
}

/// Whether the Blood per-thread L1 cache is enabled (default on; `VICTORY_BLOOD_TABLE_SHARED=0` disables).
#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_MODE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_BLOOD_TABLE_SHARED").is_none_or(|v| v != "0");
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

struct ThreadL1 {
    map: BloodTableShared,
    #[cfg(test)]
    clear_epoch: u64,
}

impl ThreadL1 {
    fn new() -> Self {
        Self {
            map: BloodTableShared::with_log2(log2_cap()),
            #[cfg(test)]
            clear_epoch: CLEAR_EPOCH.load(Ordering::Acquire),
        }
    }

    #[inline]
    fn sync_clear(&mut self) {
        #[cfg(test)]
        {
            let cur = CLEAR_EPOCH.load(Ordering::Acquire);
            if self.clear_epoch != cur {
                self.map.clear();
                self.clear_epoch = cur;
            }
        }
    }
}

thread_local! {
    static L1: RefCell<ThreadL1> = RefCell::new(ThreadL1::new());
}

/// Bumps the global clear epoch so every thread drops stale L1 entries after `table_store::clear()`.
#[cfg(test)]
pub(super) fn on_clear() {
    CLEAR_EPOCH.fetch_add(1, Ordering::AcqRel);
    L1.with(|c| {
        let mut t = c.borrow_mut();
        t.map.clear();
        t.clear_epoch = CLEAR_EPOCH.load(Ordering::Acquire);
    });
}

/// Attempts a same-frame L1 hit for `table`. On `true`, caller treats it as a settled
/// `table_shared` hit (`HITS` and `FILL_HITS` are incremented by caller).
#[inline]
pub(super) fn try_hit(table: u64, frame: u64) -> bool {
    if !enabled() {
        return false;
    }
    let Some(fg) = super::table_fill::fill_gen_at(table) else {
        return false;
    };
    let meaning_gen = super::table_cache::meaning_generation();
    let epochs_ptr = super::table_shared::key_epochs_ptr();
    let hit = L1.with(|c| {
        let mut t = c.borrow_mut();
        t.sync_clear();
        // SAFETY: `key_epochs_ptr()` points to the static `[AtomicU32; 65536]` array.
        unsafe { t.map.hit_raw(table, fg << 32, meaning_gen, frame, epochs_ptr) }
    });
    let Some((len, digest)) = hit else {
        L1_MISSES.fetch_add(1, Ordering::Relaxed);
        return false;
    };
    // Verify descriptor bytes under `table..table + len * 32` were not written since `put`.
    if super::table_cache::write_gen_for(table, u64::from(len) * 32) != digest {
        L1.with(|c| c.borrow_mut().map.invalidate(table));
        L1_MISSES.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    L1_HITS.fetch_add(1, Ordering::Relaxed);
    true
}

/// Inserts a settled entry (`fill_gen != 0 && tex.len() <= 4 && len > 0`) into the thread-local L1.
#[inline]
pub(super) fn put(table: u64, fill_gen: u64, meaning_gen: u64, frame: u64, len: u16, tex: &[Tex]) {
    if !enabled() || fill_gen == 0 || len == 0 || tex.len() > 4 {
        return;
    }
    let mut e = SharedEntry {
        table,
        fill_gen,
        meaning_gen,
        frame,
        len,
        tex_cnt: tex.len() as u16,
        digest: fill_gen as u32,
        ..Default::default()
    };
    if let Some(t) = tex.first() {
        e.b0 = super::table_shared::bucket(t.key) as u16;
        e.epoch0 = t.epoch;
    }
    if let Some(t) = tex.get(1) {
        e.b1 = super::table_shared::bucket(t.key) as u16;
        e.epoch1 = t.epoch;
    }
    if let Some(t) = tex.get(2) {
        e.b2 = super::table_shared::bucket(t.key) as u16;
        e.epoch2 = t.epoch;
    }
    if let Some(t) = tex.get(3) {
        e.b3 = super::table_shared::bucket(t.key) as u16;
        e.epoch3 = t.epoch;
    }
    L1.with(|c| {
        let mut t = c.borrow_mut();
        t.sync_clear();
        t.map.put(e);
    });
    L1_PUTS.fetch_add(1, Ordering::Relaxed);
}

/// Invalidates `table` in this thread's L1 cache.
#[inline]
pub(super) fn invalidate(table: u64) {
    if !enabled() {
        return;
    }
    L1.with(|c| {
        let mut t = c.borrow_mut();
        t.sync_clear();
        t.map.invalidate(table);
    });
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    if !enabled() {
        return;
    }
    let bytes = L1.with(|c| c.borrow().map.allocated_bytes() as u64);
    out.push(("table_shared.blood_l1_hit".into(), L1_HITS.load(Ordering::Relaxed)));
    out.push(("table_shared.blood_l1_miss".into(), L1_MISSES.load(Ordering::Relaxed)));
    out.push(("table_shared.blood_l1_put".into(), L1_PUTS.load(Ordering::Relaxed)));
    out.push(("table_shared.blood_l1_bytes_per_thread".into(), bytes));
}

#[cfg(test)]
pub(super) fn allocated_bytes_per_thread() -> usize {
    L1.with(|c| c.borrow().map.allocated_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::View;
    use std::time::Instant;

    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            set_test_enabled(None);
            super::super::table_shared::test_on(false);
        }
    }

    #[test]
    fn blood_l1_matches_table_shared_across_invalidations() {
        let _serial = crate::test_serial::lock();
        let _g = Guard;
        super::super::table_shared::test_on(true);
        super::super::table_store::clear();
        set_test_enabled(Some(true));

        struct LowMap(u64, usize);
        impl Drop for LowMap {
            fn drop(&mut self) {
                // SAFETY: owns this mmap region.
                unsafe { libc::munmap(self.0 as *mut libc::c_void, self.1) };
            }
        }
        let len = 4096usize;
        let base = 0x7a_8000_0000u64;
        // SAFETY: anonymous mapping at a unique low aligned address (< 1 << 40, & 31 == 0).
        let ptr = unsafe {
            libc::mmap(
                base as *mut libc::c_void,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        assert_eq!(ptr as u64, base);
        let _map = LowMap(base, len);
        // Allocate a real SRV descriptor slot with a known texture key.
        let mut tex_buf = vec![0u8; 4096];
        let tex_key = tex_buf.as_mut_ptr() as usize;
        // Make table readable & fill-tracked.
        for k in 0..4usize {
            crate::descriptor::test_record(base + (k as u64) * 32, View::Constant(tex_buf.as_ptr() as u64, 256));
        }
        let frame = 10u64;
        super::super::table_fill::note_count(base, 4);
        assert!(super::super::table_fill::fill_gen_at(base).is_some(), "table_fill must track low aligned base");

        // First lookup misses and stamps; populates L1.
        let miss = match super::super::table_shared::lookup(base, frame) {
            super::super::table_shared::Lookup::Stamp(m) => m,
            super::super::table_shared::Lookup::Done => panic!("first lookup must miss"),
        };
        super::super::table_shared::stamp_miss(base, frame, miss);

        // Same-frame lookup hits L1 directly!
        let before = L1_HITS.load(Ordering::Relaxed);
        assert!(matches!(
            super::super::table_shared::lookup(base, frame),
            super::super::table_shared::Lookup::Done
        ));
        assert!(L1_HITS.load(Ordering::Relaxed) > before, "expected Blood L1 hit");

        // Descriptor write invalidates L1 via write_gen_for check.
        super::super::table_cache::bump_range(base, base + 32);
        assert!(matches!(
            super::super::table_shared::lookup(base, frame),
            super::super::table_shared::Lookup::Stamp(_)
        ));

        // Re-populate with an explicit tex entry to verify key_epoch invalidation.
        let ep = super::super::table_shared::key_epoch(tex_key);
        let fg = super::super::table_fill::fill_gen_at(base).unwrap();
        let wg = super::super::table_cache::write_gen_for(base, 4 * 32);
        let mg = super::super::table_cache::meaning_generation();
        let t = Tex { key: tex_key, epoch: ep, volatile: false };
        put(base, (fg << 32) | u64::from(wg), mg, frame, 4, &[t]);
        assert!(try_hit(base, frame));

        // Key retire invalidates L1 inside Blood.
        super::super::table_shared::bump_key(tex_key);
        assert!(!try_hit(base, frame));

        // Re-put, verify meaning_gen bump invalidates L1.
        let ep2 = super::super::table_shared::key_epoch(tex_key);
        let t2 = Tex { key: tex_key, epoch: ep2, volatile: false };
        put(base, (fg << 32) | u64::from(wg), mg, frame, 4, &[t2]);
        assert!(try_hit(base, frame));
        super::super::table_cache::bump_meaning_range(0, u64::MAX);
        assert!(!try_hit(base, frame));

        // Re-put, verify frame advance misses L1.
        let wg2 = super::super::table_cache::write_gen_for(base, 4 * 32);
        let mg2 = super::super::table_cache::meaning_generation();
        put(base, (fg << 32) | u64::from(wg2), mg2, frame, 4, &[t2]);
        assert!(try_hit(base, frame));
        assert!(!try_hit(base, frame + 1));

        // Re-put, verify clear() invalidates L1.
        put(base, (fg << 32) | u64::from(wg2), mg2, frame, 4, &[t2]);
        assert!(try_hit(base, frame));
        super::super::table_store::clear();
        assert!(!try_hit(base, frame));
    }

    #[test]
    #[ignore = "timing"]
    fn bench_table_shared_l1() {
        let _serial = crate::test_serial::lock();
        let _g = Guard;
        super::super::table_shared::test_on(true);
        super::super::table_store::clear();

        struct LowMap(u64, usize);
        impl Drop for LowMap {
            fn drop(&mut self) {
                // SAFETY: owns this mmap region.
                unsafe { libc::munmap(self.0 as *mut libc::c_void, self.1) };
            }
        }
        let n_tables = 256usize;
        let len = n_tables * 128;
        let map_base = 0x7a_9000_0000u64;
        // SAFETY: anonymous mapping at a unique low aligned address (< 1 << 40, & 31 == 0).
        let ptr = unsafe {
            libc::mmap(
                map_base as *mut libc::c_void,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        assert_eq!(ptr as u64, map_base);
        let _map = LowMap(map_base, len);
        let mut addrs = Vec::with_capacity(n_tables);
        let frame = 42u64;
        for i in 0..n_tables {
            let base = map_base + (i * 128) as u64;
            addrs.push(base);
            super::super::table_fill::note_count(base, 4);
            let fg = super::super::table_fill::fill_gen_at(base).unwrap();
            let wg = super::super::table_cache::write_gen_for(base, 4 * 32);
            let mg = super::super::table_cache::meaning_generation();
            let tex = [Tex { key: 0x1000 + i * 64, epoch: super::super::table_shared::key_epoch(0x1000 + i * 64), volatile: false }; 2];
            let entry = super::super::table_shared::Entry {
                hash: 0x1234 + i as u64,
                len: 4,
                max: 4,
                meaning_gen: mg,
                frame,
                tex: tex.iter().copied().collect(),
            };
            super::super::table_store::put_with_fill(base, entry, (fg << 32) | u64::from(wg));
            set_test_enabled(Some(true));
            put(base, (fg << 32) | u64::from(wg), mg, frame, 4, &tex);
            set_test_enabled(Some(false));
        }

        let iters = 200_000usize;
        for (label, on) in [("rust table_store", false), ("blood L1 SwissMap", true)] {
            set_test_enabled(Some(on));
            // Warmup
            for k in 0..20_000 {
                let _ = std::hint::black_box(super::super::table_shared::lookup(addrs[k & (n_tables - 1)], frame));
            }
            let t0 = Instant::now();
            let mut hits = 0u64;
            for k in 0..iters {
                if matches!(super::super::table_shared::lookup(addrs[k & (n_tables - 1)], frame), super::super::table_shared::Lookup::Done) {
                    hits += 1;
                }
            }
            let el = t0.elapsed();
            eprintln!(
                "table_shared {label}: {:.1} ns/hit ({hits}/{iters} hits, L1={} bytes/thread)",
                el.as_nanos() as f64 / iters as f64,
                allocated_bytes_per_thread()
            );
        }
    }
}
