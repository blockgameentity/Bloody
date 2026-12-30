//! Frame-local & batch coalescing for `table_stamp` (`VICTORY_STAMP_COALESCE_V6=1`, default **OFF**,
//! runtime, no warm, no shader cache key change).
//!
//! Live audit (`r200-w8-rt-warm`, `r200-w8-shaders-14`):
//! - `table_stamp` is #1 CPU hotspot: `32.8 ms/f` total, `4.85 ms/f` crit (`1,026` calls @ `4.73 us`).
//! - `table_shared.hit` = `1,502,163` (`fill_hit` = `1,863` -> **99.88% are non-hooked `fill_gen == 0`**),
//!   `wide_hit` = `1,457,265` (**97.0%** of all hits), `wide_stale` = `42,801` of `44,033` `wide_put`s.
//! - `table_shared.miss_new` = `3,314,533` (`recent_evicted` = `3,260,658`, 98.4% single-use).
//! - Why V6 had `frame_table_hit = frame_table_put = touch_hit = shared_put_skipped = 0`:
//!   1. `frame_table_*` only admitted/probed hooked `fill_gen != 0` tables (0.12% of hits).
//!   2. `touch_coalesced` was only wired in `table_shared::validate`, bypassed by `wide::unmoved`.
//!   3. `LOCAL_COUNTS` batched at 256 without flushing on thread exit or in `fields()`.
//!   4. `stamp_memo::should_put_shared` runs on `m.frame != now` immediately before `m.frame = now`
//!      is stored locally, so same-thread repeat calls only occur after L1 eviction with an older frame.
//!
//! Six strictly-sound, lock-free thread-local optimizations behind `VICTORY_STAMP_COALESCE_V6=1`:
//! 1. **Frame-local 2-way tag-separated table-hit cache** ([`tables`], 512 entries): covers **both**
//!    hooked (`fill_gen != 0`) and non-hooked (`fill_gen == 0`, validated via `readable_gens` +
//!    `content_hash`) tables, propagating `StaleHash` so descriptor bytes are hashed at most once.
//! 2. **`table_fill::record_at` reuse** across `table_shared::lookup` -> `stamp_miss` (inline stamps).
//! 3. **Frame-local `target::touch` coalescing** (512 direct-mapped): wired in both `table_shared::validate`
//!    and `table_shared_wide::unmoved`; **never** skips `is_dirty`.
//! 4. **Fused `note_texture_pair_known`**: one `RECORDING` check and `USED` borrow, reusing epochs.
//! 5. **Frame-local `shared::put` coalescing** (256 direct-mapped): suppresses redundant CAS traffic.
//! 6. **Zero-copy `recent` slice put** on hooked `<= 8`-tex `miss_new` stamps (skips `SmallVec` copy
//!    and `Entry` construction straight from `USED`), plus `maps::maybe_hooked` shard gate.
//!
//! Counters: `stamp_coalesce_v6.*` in `counters-*.json`.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::{KEY_EPOCH, RECORDING, Tex, USED, bucket, keys_generation};
use crate::sharded::Sharded;

#[path = "stamp_coalesce_v6_tables.rs"]
mod tables;

#[cfg(test)]
use tables::table_put;
pub(super) use tables::max_slots_verified;
#[cfg(test)]
use tables::table_set;
pub(in crate::list) use tables::{TableHit, TablePut, table_hit, table_hit_any, table_put_any};

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides `VICTORY_STAMP_COALESCE_V6` on this thread.
    pub(in crate::list) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
static TEST_CLEAR_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const N_COUNTS: usize = 10;
const C_TABLE_HIT: usize = 0;
const C_TABLE_PUT: usize = 1;
const C_TABLE_EVICT: usize = 2;
const C_FILL_REUSED: usize = 3;
const C_TOUCH_HIT: usize = 4;
const C_TOUCH_MISS: usize = 5;
const C_SHARED_SKIP: usize = 6;
const C_SHARED_SENT: usize = 7;
const C_LATE_COALESCED: usize = 8;
const C_RECENT_FAST_PUT: usize = 9;

const COUNT_FLUSH_AT: u32 = 64;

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
    "recent_fast_put",
];

static TOTALS: [Sharded; N_COUNTS] = [const { Sharded::new() }; N_COUNTS];

struct LocalCounts([Cell<u32>; N_COUNTS]);

impl LocalCounts {
    const fn new() -> Self {
        Self([const { Cell::new(0) }; N_COUNTS])
    }

    #[inline]
    fn flush(&self) {
        for (i, cell) in self.0.iter().enumerate() {
            let n = cell.replace(0);
            if n != 0 {
                TOTALS[i].add(u64::from(n));
            }
        }
    }
}

impl Drop for LocalCounts {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    /// Per-thread batched counters: zero `LOCK XADD` on the hot path; flushed every 64,
    /// on thread exit (`Drop`), and for the reporting thread in [`fields`].
    static LOCAL_COUNTS: LocalCounts = const { LocalCounts::new() };
}

#[inline]
fn count_add(idx: usize, delta: u32) {
    let _ = LOCAL_COUNTS.try_with(|c| {
        let cell = &c.0[idx];
        let next = cell.get() + delta;
        if next >= COUNT_FLUSH_AT {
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
    let _ = LOCAL_COUNTS.try_with(LocalCounts::flush);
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
    wide_tags: [u64; tables::WIDE_TAGS_LEN],
    table_tags: [u64; tables::TABLE_LEN],
    tables: [tables::TableEntry; tables::TABLE_LEN],
    touched: [TouchEntry; TOUCH_ENTRIES],
    shared_sent: [SharedSent; SHARED_SENT_ENTRIES],
    #[cfg(test)]
    clear_epoch: u64,
}

impl TlsState {
    fn new() -> Box<Self> {
        Box::new(Self {
            wide_tags: [0; tables::WIDE_TAGS_LEN],
            table_tags: [0; tables::TABLE_LEN],
            tables: [tables::TableEntry::EMPTY; tables::TABLE_LEN],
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
                self.wide_tags = [0; tables::WIDE_TAGS_LEN];
                self.table_tags = [0; tables::TABLE_LEN];
                self.tables = [tables::TableEntry::EMPTY; tables::TABLE_LEN];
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
fn touch_idx(key: usize) -> usize {
    let h = (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 55) as usize & (TOUCH_ENTRIES - 1)
}

#[inline]
fn shared_idx(words: [u32; 2]) -> usize {
    let h = (u64::from(words[0]) | (u64::from(words[1]) << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 56) as usize & (SHARED_SENT_ENTRIES - 1)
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

/// Zero-copy insert into `table_store::recent` directly from TLS `USED`, bypassing `SmallVec`
/// cloning and `Entry` construction on the 98.4%-evicted hooked ring-buffer `miss_new` path.
/// Returns `true` if `recent` handled the entry (and `USED` was cleared).
#[inline]
pub(super) fn try_put_recent_from_used(
    table: u64,
    len: u16,
    meaning_gen: u64,
    frame: u64,
    fill_gen: u64,
) -> bool {
    let ok = USED.with(|u| {
        let mut u = u.borrow_mut();
        if u.items.len() > super::super::table_store::INLINE_TEX {
            return false;
        }
        if super::super::table_store::try_put_recent_slice(table, len, meaning_gen, frame, &u.items, fill_gen) {
            u.clear();
            return true;
        }
        false
    });
    if ok {
        count_add(C_RECENT_FAST_PUT, 1);
    }
    ok
}

/// Drops any pending `USED` texture list after an uncached/raced stamp exits early.
#[inline]
pub(super) fn clear_used() {
    USED.with(|u| u.borrow_mut().clear());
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

/// Coalesced `stamp_memo::refresh_keys`: returns `None` when V6 is disabled so callers fall back
/// to `policy::refresh_keys` verbatim. When V6 is enabled, preserves the exact `!volatile` and
/// `!is_remake_pending` guards and coalesces `target::touch` across duplicate texture keys within
/// `(frame, epoch)` (unlocking `touch_hit` across `stamp_memo.frame_refresh`).
#[inline]
pub(in crate::list) fn refresh_keys_coalesced(
    volatile: bool,
    keys: [usize; 2],
    epochs: [u32; 2],
    frame: u64,
) -> Option<bool> {
    if !enabled() || volatile {
        return None;
    }
    if keys.iter().any(|&k| k != 0 && crate::target::is_remake_pending(k)) {
        return Some(false);
    }
    if keys[1] != 0 {
        let _ = touch_coalesced(keys[0], epochs[0], frame);
        Some(touch_coalesced(keys[1], epochs[1], frame))
    } else if keys[0] != 0 {
        Some(touch_coalesced(keys[0], epochs[0], frame))
    } else {
        Some(false)
    }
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

/// Records that `(words, now, frees, epochs, size, full, dev)` was actually published via
/// `stamp_memo_shared::put` on this thread.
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
    note_shared_known(words, now, frees, epochs, size, full, dev);
    count_add(C_SHARED_SENT, 1);
}

/// Records that `(words, now, frees, epochs, size, full, dev)` is already confirmed in
/// `stamp_memo_shared` (e.g. `matches_current == true` or `RENEW_FRAME_SHARED`) without
/// incrementing `shared_put_sent`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(in crate::list) fn note_shared_known(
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
            state.wide_tags = [0; tables::WIDE_TAGS_LEN];
            state.table_tags = [0; tables::TABLE_LEN];
            state.tables = [tables::TableEntry::EMPTY; tables::TABLE_LEN];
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
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = TOTALS[i].get() + u64::from(c.0[i].get());
        }
    });
    out
}

#[cfg(test)]
#[path = "stamp_coalesce_v6_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "stamp_coalesce_v6_vol_tests.rs"]
mod vol_tests;
