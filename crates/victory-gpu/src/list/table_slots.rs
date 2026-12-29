//! The slots of a stamped root table that a refill left as they were (`VICTORY_TABLE_SLOT_SKIP=1`; off by default).
//!
//! Off since 2026-12-22: in the runs w220..w232 it applied to 20-70k tables of ~7.4M misses and left ~10-30k of
//! ~60M slot visits alone, while every miss of a hooked table paid its digests (an xxh3 per slot, a `Vec`, a mutex).
//!
//! `w116`: 1.79M root tables published in 70 s, ~11.6 `stamp_slot` calls each (20.8M), 76 % of the job threads'
//! `table_stamp` time spent in memo hits (~1 us each, cache misses) and not in whole stamps. The title writes its
//! tables into transient pages that come round again, so a table whose bytes differ from its entry's (932k
//! `miss_content`, 921k of them `refill_diff`) often differs in one slot (the per-draw constant buffer view) and
//! carries the same stamped records in the others.
//!
//! [`super::table_shared`] keeps one xxh3 over a table's bytes. Here each stamped table also leaves one digest per
//! slot (xxh3 of its 32 bytes, stamp words included), kept apart from the entry (the entry is a fixed-size
//! seqlocked line) in a direct-mapped array of mutexes, tagged with the entry's whole-table hash. A table that
//! misses on content takes the digests of its old entry when the tag is the entry's hash; the scan then leaves
//! alone every record slot whose digest is the one stamped, and stamps the rest. What the bytes do not show is
//! the entry's, validated as for any hit (`table_shared::validate`: meaning log, texture epochs, once-a-frame
//! rule) before any slot is skipped, and the new entry carries the old entry's textures on top of the ones the
//! restamped slots used. A write the hooks saw during the scan leaves the entry uncached as for any stamp.
//!
//! Counters `table_shared.slot_{tables,skipped,stamped}`: tables stamped with a prior, slots left alone, slots stamped.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::{self, Relaxed}};

use parking_lot::Mutex;

const DEFAULT_LOG2: u32 = 16;

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides the switch on this thread.
    pub(super) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
}

#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_TABLE_SLOT_SKIP").is_some_and(|v| v == "1");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

#[derive(Default)]
struct Side {
    table: u64,
    /// The entry's whole-table hash these digests belong to.
    hash: u64,
    digests: Vec<u64>,
}

static STORE: OnceLock<Box<[Mutex<Side>]>> = OnceLock::new();
static STORE_PTR: std::sync::atomic::AtomicPtr<Mutex<Side>> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
static STORE_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn store() -> &'static [Mutex<Side>] {
    let p = STORE_PTR.load(Ordering::Acquire);
    if !p.is_null() {
        let len = STORE_LEN.load(Ordering::Relaxed);
        // SAFETY: `STORE` lives forever and is initialized before `STORE_PTR` is released.
        return unsafe { std::slice::from_raw_parts(p, len) };
    }
    init_store()
}

#[cold]
fn init_store() -> &'static [Mutex<Side>] {
    let arr = STORE.get_or_init(|| {
        let log2 = std::env::var("VICTORY_TABLE_SLOT_LOG2")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .map_or(DEFAULT_LOG2, |n: u32| n.clamp(8, 22));
        (0..1usize << log2).map(|_| Mutex::new(Side::default())).collect()
    });
    STORE_LEN.store(arr.len(), Ordering::Relaxed);
    STORE_PTR.store(arr.as_ptr().cast_mut(), Ordering::Release);
    arr
}

fn index(table: u64, n: usize) -> usize {
    ((table >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & (n - 1)
}

/// The digest of the 32 bytes of the slot at `slot` (readable: the caller scans a table's slots).
#[inline]
pub(super) fn digest(slot: u64) -> u64 {
    // SAFETY: a 32-byte descriptor slot of a readable table (`max_slots_at`).
    let bytes: &[u8; 32] = unsafe { &*(slot as *const [u8; 32]) };
    if victory_blood::table_scan_v2::enabled() {
        victory_blood::table_scan_v2::digest_slot32_xxh3(bytes)
    } else {
        xxhash_rust::xxh3::xxh3_64(bytes)
    }
}

/// The digests of the first `len` slots of `table` (the bytes `table_shared` hashes).
pub(super) fn digests(table: u64, len: u64) -> Vec<u64> {
    let n = len as usize;
    if n == 0 {
        return Vec::new();
    }
    if victory_blood::table_scan_v2::enabled() {
        let mut out = vec![0u64; n];
        // SAFETY: `n` 32-byte descriptor slots of a readable table (`max_slots_at`).
        let bytes = unsafe { std::slice::from_raw_parts(table as *const u8, n * 32) };
        if victory_blood::table_scan_v2::digest_slots_xxh3(bytes, &mut out) {
            return out;
        }
    }
    (0..len).map(|i| digest(table + i * 32)).collect()
}

/// Remembers the digests of the stamp that left `table`'s bytes hashing to `hash`.
pub(super) fn put(table: u64, hash: u64, digests: Vec<u64>) {
    let s = store();
    let mut side = s[index(table, s.len())].lock();
    *side = Side { table, hash, digests };
}

/// The digests of the entry of `table` whose whole-table hash is `hash` and whose `len` slots they cover
/// (taken: the stamp that follows replaces them).
pub(super) fn take(table: u64, hash: u64, len: usize) -> Option<Vec<u64>> {
    let s = store();
    let mut side = s[index(table, s.len())].lock();
    (side.table == table && side.hash == hash && side.digests.len() == len).then(|| std::mem::take(&mut side.digests))
}

pub(super) static TABLES: AtomicU64 = AtomicU64::new(0);
pub(super) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static STAMPED: AtomicU64 = AtomicU64::new(0);

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [("slot_tables", &TABLES), ("slot_skipped", &SKIPPED), ("slot_stamped", &STAMPED)] {
        out.push((format!("table_shared.{name}"), v.load(Relaxed)));
    }
}

/// Forgets every digest (tests).
#[cfg(test)]
pub(super) fn clear() {
    for s in store() {
        *s.lock() = Side::default();
    }
}
