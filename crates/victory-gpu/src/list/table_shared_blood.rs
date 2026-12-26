//! Per-thread Blood 16-way SIMD SwissMap L1 cache for settled
//! `table_shared` entries (default on; `VICTORY_BLOOD_TABLE_SHARED=0` disables).
//!
//! Caches entries with `fill_gen != 0 && tex.len() <= 4` in a flat 260 KiB/thread
//! table (`4096 * 64B` entries + `4112B` control bytes). A hit validates
//! `fill_gen >> 32`, `meaning_gen`, `frame` (an entry with textures only: they are touched
//! once a frame), and inline `KEY_EPOCH` buckets inside Blood and verifies
//! `write_gen_for(table, len * 32) == digest` right after, avoiding
//! shared `table_store` cache-line traffic and Rust `SmallVec` cloning.
//!
//! **Admission is on proven reuse**: only a table the shared store answered (its second look-up)
//! is put here. w237 put every stamped table: 7.42M puts for 41k hits, because the title writes
//! nearly every table once into a ring buffer, binds it once and moves on, and 3,584 such puts
//! clear the whole table, the reused entries included.
//! `VICTORY_BLOOD_TABLE_SHARED_ADMIT=first` puts on the first stamp again.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

use victory_blood::table_shared::{BloodTableShared, DEFAULT_LOG2, Probe, SharedEntry};

use super::table_shared::Tex;
use crate::sharded::Sharded;
#[cfg(test)]
use std::sync::atomic::AtomicU64;

/// Textures an entry of the Blood map holds (`SharedEntry`).
pub(super) const MOST_TEXTURES: usize = 4;

static L1_HITS: Sharded = Sharded::new();
/// Look-ups of a table that is not here (nearly all: a table seen for the first time)...
static L1_ABSENT: Sharded = Sharded::new();
/// ... and of one whose entry no longer holds.
static L1_STALE: Sharded = Sharded::new();
static L1_PUTS: Sharded = Sharded::new();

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

/// Whether a table is put here when it is first stamped (`VICTORY_BLOOD_TABLE_SHARED_ADMIT=first`, off).
#[inline]
pub(super) fn admit_first() -> bool {
    static FIRST: AtomicU8 = AtomicU8::new(0);
    match FIRST.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_admit_first(&FIRST),
    }
}

#[cold]
fn init_admit_first(slot: &AtomicU8) -> bool {
    let first = std::env::var("VICTORY_BLOOD_TABLE_SHARED_ADMIT").is_ok_and(|v| v.trim() == "first");
    slot.store(if first { 2 } else { 1 }, Ordering::Relaxed);
    first
}

#[cfg(test)]
static TEST_GATE: AtomicU8 = AtomicU8::new(0);

/// Whether the tiny Bloom/empty gate skips absent probes (default on;
/// `VICTORY_BLOOD_TABLE_SHARED_GATE=0` probes the SwissMap every time).
#[inline]
fn gate_enabled() -> bool {
    #[cfg(test)]
    match TEST_GATE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_gate_enabled(&ON),
    }
}

#[cold]
fn init_gate_enabled(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_BLOOD_TABLE_SHARED_GATE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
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

const BLOOM_WORDS: usize = 16; // 1024-bit Bloom filter (128 bytes = 2 cache lines)
const ABSENT_BATCH: u32 = 256;

#[inline]
fn bloom_bits(table: u64) -> (usize, u64, usize, u64) {
    let h1 = (table >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let h2 = h1.rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let b1 = (h1 >> 54) as usize; // 0..1024
    let b2 = (h2 >> 54) as usize;
    (b1 >> 6, 1u64 << (b1 & 63), b2 >> 6, 1u64 << (b2 & 63))
}

struct ThreadL1 {
    map: BloodTableShared,
    bloom: [u64; BLOOM_WORDS],
    #[cfg(test)]
    clear_epoch: u64,
}

impl ThreadL1 {
    fn new() -> Self {
        Self {
            map: BloodTableShared::with_log2(log2_cap()),
            bloom: [0u64; BLOOM_WORDS],
            #[cfg(test)]
            clear_epoch: CLEAR_EPOCH.load(Ordering::Acquire),
        }
    }

    #[inline]
    fn bloom_clear(&mut self) {
        self.bloom = [0u64; BLOOM_WORDS];
    }

    #[inline]
    fn bloom_set(&mut self, table: u64) {
        let (w1, m1, w2, m2) = bloom_bits(table);
        self.bloom[w1] |= m1;
        self.bloom[w2] |= m2;
    }

    #[inline]
    fn bloom_may_contain(&self, table: u64) -> bool {
        let (w1, m1, w2, m2) = bloom_bits(table);
        (self.bloom[w1] & m1) != 0 && (self.bloom[w2] & m2) != 0
    }

    #[inline]
    fn sync_clear(&mut self) {
        #[cfg(test)]
        {
            let cur = CLEAR_EPOCH.load(Ordering::Acquire);
            if self.clear_epoch != cur {
                self.map.clear();
                self.bloom_clear();
                self.clear_epoch = cur;
            }
        }
    }
}

thread_local! {
    /// Heap-boxed lazily so threads with 0 admitted entries keep 8B in PT_TLS and 0B on heap.
    static L1: RefCell<Option<Box<ThreadL1>>> = const { RefCell::new(None) };
    static ABSENT_PENDING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[inline]
fn note_absent() {
    ABSENT_PENDING.with(|p| {
        let n = p.get() + 1;
        if n >= ABSENT_BATCH {
            L1_ABSENT.add(u64::from(n));
            p.set(0);
        } else {
            p.set(n);
        }
    });
}

#[cfg(test)]
fn flush_absent_here() {
    ABSENT_PENDING.with(|p| {
        let n = p.replace(0);
        if n != 0 {
            L1_ABSENT.add(u64::from(n));
        }
    });
}

/// Bumps the global clear epoch so every thread drops stale L1 entries after `table_store::clear()`.
#[cfg(test)]
pub(super) fn on_clear() {
    super::table_shared::clear_wide_here();
    CLEAR_EPOCH.fetch_add(1, Ordering::AcqRel);
    flush_absent_here();
    L1.with(|c| {
        if let Some(t) = c.borrow_mut().as_deref_mut() {
            t.map.clear();
            t.bloom_clear();
            t.clear_epoch = CLEAR_EPOCH.load(Ordering::Acquire);
        }
    });
}

/// Attempts an L1 hit for `table`. On `true`, caller treats it as a settled
/// `table_shared` hit (`HITS` and `FILL_HITS` are incremented by caller).
#[cfg(test)]
#[inline]
pub(super) fn try_hit(table: u64, frame: u64) -> bool {
    if !enabled() {
        return false;
    }
    let Some(fg) = super::table_fill::fill_gen_at(table) else {
        return false;
    };
    try_hit_with_fill(table, fg, frame)
}

/// Attempts an L1 hit for `table` using an already-fetched fill generation `fg`.
#[inline]
pub(super) fn try_hit_with_fill(table: u64, fg: u64, frame: u64) -> bool {
    if !enabled() {
        return false;
    }
    let use_gate = gate_enabled();
    let found = L1.with(|c| {
        let mut guard = c.borrow_mut();
        let Some(t) = guard.as_deref_mut() else {
            return Probe::Absent;
        };
        t.sync_clear();
        if use_gate && (t.map.occupied() == 0 || !t.bloom_may_contain(table)) {
            return Probe::Absent;
        }
        let meaning_gen = super::table_cache::meaning_generation();
        let epochs_ptr = super::table_shared::key_epochs_ptr();
        // SAFETY: `key_epochs_ptr()` points to the static `[AtomicU32; 65536]` array.
        unsafe { t.map.probe_raw(table, fg << 32, meaning_gen, frame, epochs_ptr) }
    });
    let (len, digest) = match found {
        Probe::Hit(len, digest) => (len, digest),
        // A stale entry never holds again (every generation it is checked against only grows); a later
        // put of the table takes its place.
        Probe::Stale => {
            L1_STALE.add(1);
            return false;
        }
        Probe::Absent => {
            note_absent();
            return false;
        }
    };
    // Verify descriptor bytes under `table..table + len * 32` were not written since `put`.
    if super::table_cache::write_gen_for(table, u64::from(len) * 32) != digest {
        L1.with(|c| {
            if let Some(t) = c.borrow_mut().as_deref_mut() {
                t.map.invalidate(table);
            }
        });
        L1_STALE.add(1);
        return false;
    }
    L1_HITS.add(1);
    true
}

/// Inserts a settled entry (`fill_gen != 0 && tex.len() <= 4 && len > 0`) into the thread-local L1.
#[inline]
pub(super) fn put(table: u64, fill_gen: u64, meaning_gen: u64, frame: u64, len: u16, tex: &[Tex]) {
    if !enabled() || fill_gen == 0 || len == 0 || tex.len() > MOST_TEXTURES {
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
        let mut guard = c.borrow_mut();
        let t = guard.get_or_insert_with(|| Box::new(ThreadL1::new()));
        t.sync_clear();
        if t.map.would_clear_on_put() {
            t.bloom_clear();
        }
        t.map.put(e);
        t.bloom_set(table);
    });
    L1_PUTS.add(1);
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    if !enabled() {
        return;
    }
    let bytes = L1.with(|c| {
        c.borrow().as_deref().map_or(0, |t| t.map.allocated_bytes() as u64)
    });
    out.push(("table_shared.blood_l1_hit".into(), L1_HITS.get()));
    out.push(("table_shared.blood_l1_absent".into(), L1_ABSENT.get()));
    out.push(("table_shared.blood_l1_stale".into(), L1_STALE.get()));
    out.push(("table_shared.blood_l1_put".into(), L1_PUTS.get()));
    out.push(("table_shared.blood_l1_bytes_per_thread".into(), bytes));
}

#[cfg(test)]
pub(super) fn allocated_bytes_per_thread() -> usize {
    L1.with(|c| c.borrow().as_deref().map_or(0, |t| t.map.allocated_bytes()))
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
            super::super::table_store::recent::TEST_ON.with(|t| t.set(None));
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
        // (This level is asked only without the array of filled tables.)
        super::super::table_store::recent::TEST_ON.with(|t| t.set(Some(false)));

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

        // First lookup misses and stamps; nothing is put here for a table seen once.
        let puts = L1_PUTS.get();
        let miss = match super::super::table_shared::lookup(base, frame) {
            super::super::table_shared::Lookup::Stamp(m) => m,
            super::super::table_shared::Lookup::Done => panic!("first lookup must miss"),
        };
        super::super::table_shared::stamp_miss(base, frame, miss);
        assert_eq!(L1_PUTS.get(), puts, "a table stamped once is not admitted");

        // The second look-up is the shared store's hit and admits it; from the third on L1 answers.
        assert!(matches!(
            super::super::table_shared::lookup(base, frame),
            super::super::table_shared::Lookup::Done
        ));
        assert_eq!(L1_PUTS.get(), puts + 1);
        let before = L1_HITS.get();
        assert!(matches!(
            super::super::table_shared::lookup(base, frame),
            super::super::table_shared::Lookup::Done
        ));
        assert!(L1_HITS.get() > before, "expected Blood L1 hit");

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

        // A table without textures has nothing to touch in a new frame: it holds while its fill is fresh.
        let wg2 = super::super::table_cache::write_gen_for(base, 4 * 32);
        put(base, (fg << 32) | u64::from(wg2), super::super::table_cache::meaning_generation(), frame, 4, &[]);
        assert!(try_hit(base, frame + 1));

        // Re-put, verify frame advance misses L1 for a table with a texture.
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

    /// The title's ring buffer: tables filled, bound once and never seen again leave no trace here, so a table
    /// that is reused stays however many of them pass.
    #[test]
    fn single_use_tables_are_not_put_and_do_not_push_a_reused_one_out() {
        let _serial = crate::test_serial::lock();
        let _g = Guard;
        super::super::table_shared::test_on(true);
        super::super::table_store::clear();
        set_test_enabled(Some(true));
        // (This level is asked only without the array of filled tables.)
        super::super::table_store::recent::TEST_ON.with(|t| t.set(Some(false)));
        const TABLES: u64 = 5_000;
        let base = 0x7a_a000_0000u64;
        let len = ((TABLES + 1) * 128) as usize;
        // SAFETY: anonymous mapping at a unique low aligned address, unmapped at the end of the test.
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
        let bind = |k: u64, fill: bool| {
            let table = base + k * 128;
            if fill {
                for i in 0..4 {
                    crate::descriptor::test_record(table + i * 32, View::Constant(0x100 * (i + 1), 0x40));
                }
                super::super::table_fill::note_count(table, 4);
            }
            super::super::table_shared::ensure(table);
        };
        // The reused table has a page of its own, so no neighbour's fill steps its write generation.
        let reused = TABLES;
        bind(reused, true);
        bind(reused, false);
        let (puts, hits) = (L1_PUTS.get(), L1_HITS.get());
        (0..TABLES - 64).for_each(|k| bind(k, true));
        assert_eq!(L1_PUTS.get(), puts, "no put for {TABLES} tables bound once");
        bind(reused, false);
        assert_eq!(L1_HITS.get(), hits + 1, "still here after more tables than the level holds");
        // SAFETY: the mapping made above.
        unsafe { libc::munmap(ptr, len) };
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

    #[test]
    #[ignore = "timing: absent lookup cost with Bloom gate off vs on"]
    fn bench_table_shared_absent() {
        let _serial = crate::test_serial::lock();
        let _g = Guard;
        super::super::table_shared::test_on(true);
        super::super::table_store::clear();
        set_test_enabled(Some(true));
        // (This level is asked only without the array of filled tables.)
        super::super::table_store::recent::TEST_ON.with(|t| t.set(Some(false)));

        struct LowMap(u64, usize);
        impl Drop for LowMap {
            fn drop(&mut self) {
                // SAFETY: owns this mmap region.
                unsafe { libc::munmap(self.0 as *mut libc::c_void, self.1) };
            }
        }
        let n_live = 64usize;
        let n_absent = 1024usize;
        let total = n_live + n_absent;
        let len = total * 128;
        let map_base = 0x7a_a000_0000u64;
        // SAFETY: anonymous mapping at a unique low aligned address.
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

        let frame = 77u64;
        let mg = super::super::table_cache::meaning_generation();
        for i in 0..n_live {
            let base = map_base + (i * 128) as u64;
            super::super::table_fill::note_count(base, 4);
            let fg = super::super::table_fill::fill_gen_at(base).unwrap();
            let wg = super::super::table_cache::write_gen_for(base, 4 * 32);
            let tex = [Tex {
                key: 0x2000 + i * 64,
                epoch: super::super::table_shared::key_epoch(0x2000 + i * 64),
                volatile: false,
            }; 1];
            put(base, (fg << 32) | u64::from(wg), mg, frame, 4, &tex);
        }
        let mut absent_addrs = Vec::with_capacity(n_absent);
        for i in 0..n_absent {
            let base = map_base + ((n_live + i) * 128) as u64;
            super::super::table_fill::note_count(base, 4);
            absent_addrs.push((base, super::super::table_fill::fill_gen_at(base).unwrap()));
        }

        let iters = 400_000usize;
        for (label, gate_on) in [("gate=0 (probe + atomic)", false), ("gate=1 (Bloom + batch)", true)] {
            TEST_GATE.store(if gate_on { 1 } else { 2 }, Ordering::SeqCst);
            for k in 0..20_000 {
                let (a, fg) = absent_addrs[k & (n_absent - 1)];
                let _ = std::hint::black_box(try_hit_with_fill(a, fg, frame));
            }
            let t0 = Instant::now();
            let mut hits = 0u64;
            for k in 0..iters {
                let (a, fg) = absent_addrs[k & (n_absent - 1)];
                if try_hit_with_fill(a, fg, frame) {
                    hits += 1;
                }
            }
            let el = t0.elapsed();
            eprintln!(
                "table_shared absent {label}: {:.2} ns/lookup (false_hits={hits}/{iters})",
                el.as_nanos() as f64 / iters as f64,
            );
        }
        TEST_GATE.store(0, Ordering::SeqCst);
    }
}
