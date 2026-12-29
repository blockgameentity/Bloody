//! Frame-local & batch coalescing for `table_stamp` (`VICTORY_STAMP_COALESCE_V6=1`, default **OFF**,
//! runtime, no warm, no shader cache key change).
//!
//! Live evidence (`r200-w7-rt-safe`, `VICTORY_STAMP_FAST_V5=1`):
//! - `table_stamp` is #1 CPU hotspot: `4.48 ms/f` crit (`1,084` calls @ `4.14 us`), `32.7 ms/f` total
//!   across `guest-23..27` (`24.0 s` in `table_stamp` vs `3.56 s` in `stamp` = 85% overhead).
//! - `table_shared.miss_new` = `3,176,165` (`table_store.recent_evicted` = `3,121,873`, 98.3% evicted),
//!   `table_shared.miss_content` = `245,209`, `table_shared.wide_hit` = `1,377,455` (97% of `1,420,806`
//!   hits), `table_shared.wide_stale` = `41,201` of `42,471` `wide_put`s.
//! - `stamp_memo.miss_frame` = `668,928`, `frame_refresh` = `198,208`, `frame_shared` = `369,027`,
//!   `retire_scoped` = `4,127,827`, `tile_revalidated` = `526,382`, `host_revalidated` = `220,928`.
//!
//! Five strictly-sound, lock-free thread-local optimizations behind `VICTORY_STAMP_COALESCE_V6=1`:
//! 1. **Frame-local 2-way table-hit cache** (512 entries, 256 sets x 2 ways, lazy Box): caches settled
//!    non-volatile `fill_gen != 0` tables verified in the current frame, skipping `wide`, `table_store`,
//!    `maps` mutex locks, and `SmallVec` clones on repeat binds (including >8-tex tables).
//!    Every hit verifies `(table, fill_gen, frame, meaning_gen, keys_gen, write_gen)`.
//! 2. **`table_fill::record_at` reuse** across `table_shared::lookup` -> `stamp_miss` on inline stamps
//!    (saves ~3.42M redundant 4-way `SETS_ARR` probes per run; deferred/late stamps always re-read).
//! 3. **Frame-local `target::touch` coalescing** (512 entries direct-mapped, lazy Box): avoids repeated
//!    `TARGETS` shard `RwLock::read()` + `last_used_frame` atomic stores for textures already touched
//!    in the same `(frame, epoch)` while **never** skipping `is_dirty`.
//! 4. **Fused `note_texture_pair_known`**: records both placed-texture keys `(k0, k1)` from a
//!    `stamp_memo` hit under one `RECORDING` check and one `USED` borrow, reusing the already-verified
//!    epochs (zero extra `KEY_EPOCH` Acquire loads) with a fast last-key dedup check.
//! 5. **Frame-local `shared::put` coalescing** (256 entries direct-mapped, lazy Box): suppresses
//!    redundant `shared::matches_current` / `shared::put` CAS traffic when this thread already
//!    confirmed a refreshed texture record in the current frame.
//!
//! Counters: `stamp_coalesce_v6.*` in `counters-*.json`.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use super::{KEY_EPOCH, RECORDING, Tex, USED, bucket, keys_generation};
use crate::sharded::Sharded;

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides `VICTORY_STAMP_COALESCE_V6` on this thread.
    pub(in crate::list) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
static TEST_CLEAR_EPOCH: AtomicU64 = AtomicU64::new(0);

const N_COUNTS: usize = 9;
const C_TABLE_HIT: usize = 0;
const C_TABLE_PUT: usize = 1;
const C_TABLE_EVICT: usize = 2;
const C_FILL_REUSED: usize = 3;
const C_TOUCH_HIT: usize = 4;
const C_TOUCH_MISS: usize = 5;
const C_SHARED_SKIP: usize = 6;
const C_SHARED_SENT: usize = 7;
const C_LATE_COALESCED: usize = 8;

const COUNT_NAMES: [&str; N_COUNTS] = [
    "frame_table_hit",
    "frame_table_put",
    "frame_table_evict",
    "fill_rec_reused",
    "touch_hit",
    "touch_miss",
    "shared_put_skipped",
    "shared_put_sent",
    "late_coalesced",
];

static TOTALS: [Sharded; N_COUNTS] = [const { Sharded::new() }; N_COUNTS];

thread_local! {
    /// Per-thread batched counters: zero `LOCK XADD` on the hot path (flushed every 256).
    static LOCAL_COUNTS: [Cell<u32>; N_COUNTS] = const { [const { Cell::new(0) }; N_COUNTS] };
}

#[inline]
fn count_add(idx: usize, delta: u32) {
    LOCAL_COUNTS.with(|c| {
        let cell = &c[idx];
        let next = cell.get() + delta;
        if next >= 256 {
            cell.set(0);
            TOTALS[idx].add(u64::from(next));
        } else {
            cell.set(next);
        }
    });
}

#[cold]
fn register_counters() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in COUNT_NAMES.iter().zip(&TOTALS) {
        out.push((format!("stamp_coalesce_v6.{name}"), v.get()));
    }
}

#[inline]
pub(super) fn parse_on(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true")
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    register_counters();
    let on = std::env::var("VICTORY_STAMP_COALESCE_V6").is_ok_and(|v| parse_on(&v));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_STAMP_COALESCE_V6` is enabled (default **OFF**).
#[inline]
pub(in crate::list) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

// ---------------------------------------------------------------------------
// 1. Frame-local 2-way table-hit cache (256 sets x 2 ways = 512 entries)
// ---------------------------------------------------------------------------

const TABLE_SETS: usize = 256;
const TABLE_WAYS: usize = 2;

#[derive(Clone, Copy)]
struct TableEntry {
    table: u64,
    fill_gen: u64,
    meaning_gen: u64,
    keys_gen: u64,
    frame: u64,
    write_gen: u32,
    len: u16,
    _pad: u16,
}

impl TableEntry {
    const EMPTY: Self = Self {
        table: 0,
        fill_gen: 0,
        meaning_gen: 0,
        keys_gen: 0,
        frame: 0,
        write_gen: 0,
        len: 0,
        _pad: 0,
    };
}

// ---------------------------------------------------------------------------
// 3. Frame-local `target::touch` coalescing (512 direct-mapped entries)
// ---------------------------------------------------------------------------

const TOUCH_ENTRIES: usize = 512;

#[derive(Clone, Copy)]
struct TouchEntry {
    key: usize,
    frame: u64,
    keys_gen: u64,
    epoch: u32,
    _pad: u32,
}

impl TouchEntry {
    const EMPTY: Self = Self { key: 0, frame: 0, keys_gen: u64::MAX, epoch: 0, _pad: 0 };
}

// ---------------------------------------------------------------------------
// 5. Frame-local `shared::put` coalescing (256 direct-mapped entries)
// ---------------------------------------------------------------------------

const SHARED_SENT_ENTRIES: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
struct SharedSent {
    words: [u32; 2],
    frame: u64,
    frees: u32,
    epochs: [u32; 2],
    size: u32,
    full: u32,
    dev: u64,
}

impl SharedSent {
    const EMPTY: Self = Self {
        words: [0; 2],
        frame: 0,
        frees: 0,
        epochs: [0; 2],
        size: 0,
        full: 0,
        dev: 0,
    };
}

/// All V6 per-thread state in one lazy heap box (8 bytes in `PT_TLS` when unused or V6=0).
struct TlsState {
    tables: [TableEntry; TABLE_SETS * TABLE_WAYS],
    touched: [TouchEntry; TOUCH_ENTRIES],
    shared_sent: [SharedSent; SHARED_SENT_ENTRIES],
    #[cfg(test)]
    clear_epoch: u64,
}

impl TlsState {
    fn new() -> Box<Self> {
        Box::new(Self {
            tables: [TableEntry::EMPTY; TABLE_SETS * TABLE_WAYS],
            touched: [TouchEntry::EMPTY; TOUCH_ENTRIES],
            shared_sent: [SharedSent::EMPTY; SHARED_SENT_ENTRIES],
            #[cfg(test)]
            clear_epoch: TEST_CLEAR_EPOCH.load(Relaxed),
        })
    }

    #[inline]
    fn sync_clear(&mut self) {
        #[cfg(test)]
        {
            let cur = TEST_CLEAR_EPOCH.load(Relaxed);
            if self.clear_epoch != cur {
                self.tables = [TableEntry::EMPTY; TABLE_SETS * TABLE_WAYS];
                self.touched = [TouchEntry::EMPTY; TOUCH_ENTRIES];
                self.shared_sent = [SharedSent::EMPTY; SHARED_SENT_ENTRIES];
                self.clear_epoch = cur;
            }
        }
    }
}

thread_local! {
    static TLS: RefCell<Option<Box<TlsState>>> = const { RefCell::new(None) };
}

#[inline]
fn table_set(table: u64) -> usize {
    let x = table >> 5;
    let h = (x ^ (x >> 16)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 56) as usize) * TABLE_WAYS
}

#[inline]
fn touch_idx(key: usize) -> usize {
    let h = (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 55) as usize & (TOUCH_ENTRIES - 1)
}

#[inline]
fn shared_idx(words: [u32; 2]) -> usize {
    let h = (u64::from(words[0]) | (u64::from(words[1]) << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 56) as usize & (SHARED_SENT_ENTRIES - 1)
}

/// Checks whether `(table, fg)` is a proven non-volatile hit in `frame` on this thread.
///
/// Soundness: only non-volatile `fill_gen != 0` entries are admitted. Every hit verifies
/// `fill_gen >> 32 == fg`, `frame`, `meaning_gen`, `keys_gen`, and `write_gen_for(table, len * 32)`.
#[inline]
pub(in crate::list) fn table_hit(table: u64, fg: u64, frame: u64) -> bool {
    if !enabled() || fg == 0 || table < 0x10000 {
        return false;
    }
    let set = table_set(table);
    let candidate = TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let state = guard.as_deref_mut()?;
        state.sync_clear();
        for w in 0..TABLE_WAYS {
            let idx = set + w;
            let e = state.tables[idx];
            if e.table == table && e.fill_gen == fg && e.frame == frame {
                if e.meaning_gen != super::super::table_cache::meaning_generation()
                    || e.keys_gen != keys_generation()
                {
                    return None;
                }
                if w != 0 {
                    state.tables.swap(set, idx);
                }
                return Some((e.len, e.write_gen));
            }
        }
        None
    });
    let Some((len, write_gen)) = candidate else {
        return false;
    };
    if super::super::table_cache::write_gen_for(table, u64::from(len) * 32) != write_gen {
        // Descriptor bytes changed: evict stale entry immediately.
        TLS.with(|cell| {
            if let Some(state) = cell.borrow_mut().as_deref_mut() {
                for w in 0..TABLE_WAYS {
                    let e = &mut state.tables[set + w];
                    if e.table == table {
                        *e = TableEntry::EMPTY;
                    }
                }
            }
        });
        return false;
    }
    count_add(C_TABLE_HIT, 1);
    true
}

/// Inserts a settled, non-volatile `fill_gen != 0` table entry into the thread-local hit cache.
/// Volatile entries, zero-length entries, and untracked (`fill_gen == 0`) entries are refused.
#[inline]
pub(super) fn table_put(
    table: u64,
    fill_gen: u64,
    len: u16,
    meaning_gen: u64,
    keys_gen: u64,
    frame: u64,
    has_volatile: bool,
) {
    if !enabled() || has_volatile || fill_gen == 0 || len == 0 || table < 0x10000 {
        return;
    }
    let entry = TableEntry {
        table,
        fill_gen: fill_gen >> 32,
        meaning_gen,
        keys_gen,
        frame,
        write_gen: fill_gen as u32,
        len,
        _pad: 0,
    };
    let set = table_set(table);
    let evicted = TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let state = guard.get_or_insert_with(TlsState::new);
        state.sync_clear();
        let mut ev = false;
        if state.tables[set].table == table {
            state.tables[set] = entry;
        } else if state.tables[set + 1].table == table {
            state.tables[set + 1] = entry;
            state.tables.swap(set, set + 1);
        } else {
            ev = state.tables[set + 1].table != 0;
            state.tables[set + 1] = state.tables[set];
            state.tables[set] = entry;
        }
        ev
    });
    count_add(C_TABLE_PUT, 1);
    if evicted {
        count_add(C_TABLE_EVICT, 1);
    }
}

/// Records that `stamp_miss` reused the `table_fill::record_at` result from `lookup`.
#[inline]
pub(super) fn note_fill_rec_reused() {
    count_add(C_FILL_REUSED, 1);
}

/// Records that `stamp_late` coalesced a redundant push using a proven `FRAME_TABLES` hit.
#[inline]
pub(in crate::list) fn note_late_coalesced() {
    count_add(C_LATE_COALESCED, 1);
}

/// Coalesced `target::touch(key)` for `(frame, epoch)`.
///
/// Only skips the `TARGETS` shard read lock + `last_used_frame` write when this thread already
/// observed `target::touch(key) == true` in the same `frame` at the same `epoch` (either
/// `keys_gen` is unchanged or `KEY_EPOCH[bucket(key)]` still equals `epoch`).
/// Never skips `is_dirty(key)`.
#[inline]
pub(super) fn touch_coalesced(key: usize, epoch: u32, frame: u64) -> bool {
    if !enabled() {
        return crate::target::touch(key);
    }
    let kg = keys_generation();
    let idx = touch_idx(key);
    let hit = TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let state = guard.as_deref_mut()?;
        state.sync_clear();
        let e = state.touched[idx];
        if e.key == key && e.frame == frame && e.epoch == epoch {
            if e.keys_gen == kg {
                return Some(true);
            }
            if KEY_EPOCH[bucket(key)].load(std::sync::atomic::Ordering::Acquire) == epoch {
                state.touched[idx].keys_gen = kg;
                return Some(true);
            }
        }
        None
    });
    if hit == Some(true) {
        count_add(C_TOUCH_HIT, 1);
        return true;
    }
    count_add(C_TOUCH_MISS, 1);
    let ok = crate::target::touch(key);
    if ok && KEY_EPOCH[bucket(key)].load(std::sync::atomic::Ordering::Acquire) == epoch {
        TLS.with(|cell| {
            let mut guard = cell.borrow_mut();
            let state = guard.get_or_insert_with(TlsState::new);
            state.sync_clear();
            state.touched[idx] = TouchEntry { key, frame, keys_gen: kg, epoch, _pad: 0 };
        });
    }
    ok
}

/// Fused recording of `(k0, e0)` and optional `(k1, e1)` under one `RECORDING` check and one
/// `USED` borrow, reusing epochs already verified by `stamp_memo::hit`.
/// Falls back to exact `super::note_texture` when `V6` is disabled.
#[inline]
pub(in crate::list) fn note_texture_pair_known(k0: usize, e0: u32, k1: usize, e1: u32, volatile: bool) {
    if !enabled() {
        super::note_texture(k0, volatile);
        if k1 != 0 {
            super::note_texture(k1, volatile);
        }
        return;
    }
    if k0 == 0 || !RECORDING.with(Cell::get) {
        if k1 != 0 && RECORDING.with(Cell::get) {
            USED.with(|u| {
                let mut u = u.borrow_mut();
                if !u.items.last().is_some_and(|t| t.key == k1) && u.is_new(k1) {
                    u.push(Tex::new(k1, e1, volatile));
                }
            });
        }
        return;
    }
    USED.with(|u| {
        let mut u = u.borrow_mut();
        if !u.items.last().is_some_and(|t| t.key == k0) && u.is_new(k0) {
            u.push(Tex::new(k0, e0, volatile));
        }
        if k1 != 0 && !u.items.last().is_some_and(|t| t.key == k1) && u.is_new(k1) {
            u.push(Tex::new(k1, e1, volatile));
        }
    });
}

/// Returns `true` if this thread already confirmed that `(words, now, frees, epochs, size, full, dev)`
/// was published to `stamp_memo_shared` in frame `now` — letting the caller skip both
/// `shared::matches_current` and `shared::put`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(in crate::list) fn should_put_shared(
    words: [u32; 2],
    now: u64,
    frees: u32,
    epochs: [u32; 2],
    size: u32,
    full: u32,
    dev: u64,
) -> bool {
    if !enabled() {
        return true;
    }
    let want = SharedSent { words, frame: now, frees, epochs, size, full, dev };
    let idx = shared_idx(words);
    let already = TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(state) = guard.as_deref_mut() else {
            return false;
        };
        state.sync_clear();
        state.shared_sent[idx] == want
    });
    if already {
        count_add(C_SHARED_SKIP, 1);
        return false;
    }
    true
}

/// Records that `(words, now, frees, epochs, size, full, dev)` is now confirmed in `stamp_memo_shared`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(in crate::list) fn note_shared_sent(
    words: [u32; 2],
    now: u64,
    frees: u32,
    epochs: [u32; 2],
    size: u32,
    full: u32,
    dev: u64,
) {
    if !enabled() {
        return;
    }
    let sent = SharedSent { words, frame: now, frees, epochs, size, full, dev };
    let idx = shared_idx(words);
    TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let state = guard.get_or_insert_with(TlsState::new);
        state.sync_clear();
        state.shared_sent[idx] = sent;
    });
    count_add(C_SHARED_SENT, 1);
}

/// Clears all V6 caches across threads (tests).
#[cfg(test)]
pub(in crate::list) fn clear_all() {
    TEST_CLEAR_EPOCH.fetch_add(1, Relaxed);
    clear_here();
}

/// Clears this thread's V6 caches (tests).
#[cfg(test)]
pub(in crate::list) fn clear_here() {
    TLS.with(|cell| {
        if let Some(state) = cell.borrow_mut().as_deref_mut() {
            state.tables = [TableEntry::EMPTY; TABLE_SETS * TABLE_WAYS];
            state.touched = [TouchEntry::EMPTY; TOUCH_ENTRIES];
            state.shared_sent = [SharedSent::EMPTY; SHARED_SENT_ENTRIES];
            state.clear_epoch = TEST_CLEAR_EPOCH.load(Relaxed);
        }
    });
}

#[cfg(test)]
pub(in crate::list) fn counters_snapshot() -> [u64; N_COUNTS] {
    let mut out = [0u64; N_COUNTS];
    LOCAL_COUNTS.with(|c| {
        for i in 0..N_COUNTS {
            out[i] = TOTALS[i].get() + u64::from(c[i].get());
        }
    });
    out
}

#[cfg(test)]
#[path = "stamp_coalesce_v6_tests.rs"]
mod tests;
