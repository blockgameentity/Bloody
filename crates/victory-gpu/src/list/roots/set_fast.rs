//! Fast paths for `list/roots/set.rs` behind `VICTORY_RECORD_FAST_V3=1`.
//!
//! Three targeted, strictly conservative wins:
//! 1. **Intra-granule exclude hit** (`exclude_page_hit`/`note_exclude_page`): single `Cell<u64>`
//!    64 KiB page check before `v5` / `host_pages()` / `RefCell` hash caches.
//! 2. **Per-list active graphics slot cache** (`try_dup_hit`/`remember_slot`): skips
//!    `SHARD_LOCK` (`with_list`) when a consecutive/repeated `SetGraphicsRoot*` sets the exact
//!    same `(slot, root, is_real_table)` on the same list and `meta.offset(0).is_some()` (which
//!    guarantees no `reset_list`, `clear_list`, `set_root_signature`, or `clear_kind` occurred on
//!    any thread, since `reset_list` clears offsets and swaps `Arc<ListMeta>` when shared).
//!    Graphics (`w == 0`) only, so `owed`/`compute_dead` state (compute-only) is never stale.
//! 3. **Descriptor-table stamp hit cache** (`ensure_table_stamped`): 64-entry direct-mapped TLS
//!    cache keyed by `(address, fill_gen, write_gen_for(8192), meaning_gen, keys_gen, frame)` —
//!    strictly stronger than `table_shared::check_fast` + `validate`, bypassing `wide` / `blood`
//!    probes and `table_store::find` shard mutex on unchanged tracked tables. Only populated when
//!    `table_fill::fill_gen_at(address)` is `Some(_)` and the table settled.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use super::store::{ListMeta, Root, SLOTS};
use super::table_cache;

const GRANULE: u64 = 65_536;
const GRANULE_MASK: u64 = GRANULE - 1;
const TABLE_BYTES: u64 = 256 * 32;

const STAMP_LEN: usize = 64;
const STAMP_MASK: usize = STAMP_LEN - 1;

struct ActiveList {
    id: usize,
    meta: Arc<ListMeta>,
    valid_mask: u64,
    table_mask: u64,
    addr_mask: u64,
    roots: [Root; SLOTS],
}

#[derive(Clone, Copy, Default)]
struct StampEntry {
    address: u64,
    fill_gen: u64,
    write_gen: u32,
    meaning_gen: u64,
    keys_gen: u64,
    frame: u64,
}

type StampTable = Box<[StampEntry; STAMP_LEN]>;

thread_local! {
    static LAST_EXCLUDED_PAGE: Cell<u64> = const { Cell::new(u64::MAX) };
    /// Heap-boxed active graphics list cache (keeps `PT_TLS` at 8 bytes).
    static ACTIVE_GFX: RefCell<Option<Box<ActiveList>>> = const { RefCell::new(None) };
    /// Heap-boxed active compute list cache (`VICTORY_BLOOD_ROOT_ARGS_V2`, keeps `PT_TLS` at 8 bytes).
    static ACTIVE_CMP: RefCell<Option<Box<ActiveList>>> = const { RefCell::new(None) };
    /// Heap-boxed direct-mapped stamp hit cache (keeps `PT_TLS` at 8 bytes).
    static STAMP_HITS: RefCell<Option<StampTable>> = const { RefCell::new(None) };
}

#[inline]
fn fast_on() -> bool {
    super::fast_v3::enabled() || super::blood::v2_enabled()
}

/// Fast 1-entry intra-64KiB-granule exclude hit for `exclude_table_if_needed`.
#[inline]
pub(super) fn exclude_page_hit(address: u64) -> bool {
    let off = address & GRANULE_MASK;
    if off > GRANULE - TABLE_BYTES {
        return false;
    }
    let page = address & !GRANULE_MASK;
    LAST_EXCLUDED_PAGE.with(|c| c.get() == page)
}

/// Remembers `address`'s 64 KiB page when `[address, address + TABLE_BYTES)` stays inside it.
#[inline]
pub(super) fn note_exclude_page(address: u64) {
    let off = address & GRANULE_MASK;
    if off <= GRANULE - TABLE_BYTES {
        LAST_EXCLUDED_PAGE.with(|c| c.set(address & !GRANULE_MASK));
    }
}

/// Returns `true` if `set_for(id, w != 0, at, root, is_real_table)` is guaranteed to be a no-op
/// on `ListRoots` (caller still calls `store::set_last` and stamps tables as needed).
#[inline]
pub(super) fn try_dup_hit(id: usize, w: usize, at: usize, root: Root, is_real_table: bool) -> bool {
    let v2 = super::blood::v2_enabled();
    let v3 = super::fast_v3::enabled();
    if at >= SLOTS || !(v3 || v2) || (w != 0 && !v2) {
        return false;
    }
    if is_real_table && !crate::list::table_shared::enabled() {
        return false;
    }
    let bit = 1u64 << at;
    let is_addr = !matches!(root, Root::None);
    let tls = if w == 0 { &ACTIVE_GFX } else { &ACTIVE_CMP };
    tls.with(|cell| {
        let borrow = cell.borrow();
        let Some(active) = borrow.as_ref() else {
            return false;
        };
        if active.id != id || active.valid_mask & bit == 0 {
            return false;
        }
        if active.roots[at] != root
            || ((active.table_mask & bit) != 0) != is_real_table
            || ((active.addr_mask & bit) != 0) != is_addr
        {
            return false;
        }
        if active.meta.offset(w).is_none() {
            return false;
        }
        if w == 1 {
            use std::sync::atomic::Ordering::Acquire;
            if active.meta.owes_tables.load(Acquire) || active.meta.compute_dead.load(Acquire) {
                return false;
            }
        }
        true
    })
}

/// Updates the TLS active list slot cache after `set_for` holds `ListRoots`.
/// Only caches a slot when `meta.offset(w).is_some()` so subsequent hits can validate liveness.
#[inline]
pub(super) fn remember_slot(
    id: usize,
    w: usize,
    at: usize,
    root: Root,
    is_real_table: bool,
    meta: &Arc<ListMeta>,
) {
    let v2 = super::blood::v2_enabled();
    let v3 = super::fast_v3::enabled();
    if at >= SLOTS || !(v3 || v2) || (w != 0 && !v2) {
        return;
    }
    if meta.offset(w).is_none() {
        return;
    }
    let bit = 1u64 << at;
    let is_addr = !matches!(root, Root::None);
    let tls = if w == 0 { &ACTIVE_GFX } else { &ACTIVE_CMP };
    tls.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let active = match borrow.as_mut() {
            Some(a) if a.id == id && Arc::ptr_eq(&a.meta, meta) => a,
            Some(a) => {
                a.id = id;
                a.meta = Arc::clone(meta);
                a.valid_mask = 0;
                a.table_mask = 0;
                a.addr_mask = 0;
                a
            }
            None => {
                *borrow = Some(Box::new(ActiveList {
                    id,
                    meta: Arc::clone(meta),
                    valid_mask: 0,
                    table_mask: 0,
                    addr_mask: 0,
                    roots: [Root::None; SLOTS],
                }));
                borrow.as_mut().expect("just inserted")
            }
        };
        active.roots[at] = root;
        if is_real_table {
            active.table_mask |= bit;
        } else {
            active.table_mask &= !bit;
        }
        if is_addr {
            active.addr_mask |= bit;
        } else {
            active.addr_mask &= !bit;
        }
        active.valid_mask |= bit;
    });
}

/// Clears one cached slot after `set_constants_for` mutates it.
#[inline]
pub(super) fn clear_slot(id: usize, w: usize, at: usize) {
    if at >= SLOTS || !fast_on() {
        return;
    }
    let bit = 1u64 << at;
    let tls = if w == 0 { &ACTIVE_GFX } else { &ACTIVE_CMP };
    tls.with(|cell| {
        let mut borrow = cell.borrow_mut();
        if let Some(active) = borrow.as_mut()
            && active.id == id
        {
            active.valid_mask &= !bit;
        }
    });
}

/// Drops the TLS active caches if they name `id` (called on reset/clear/root-sig).
#[inline]
pub(crate) fn invalidate_list(id: usize) {
    if !fast_on() {
        return;
    }
    for tls in [&ACTIVE_GFX, &ACTIVE_CMP] {
        tls.with(|cell| {
            let mut borrow = cell.borrow_mut();
            if let Some(active) = borrow.as_ref()
                && active.id == id
            {
                *borrow = None;
            }
        });
    }
}

/// Clears the TLS stamp hit cache (called on barrier/sync/copy invalidations & tile refreshes).
#[inline]
pub(super) fn invalidate_tables() {
    if !fast_on() {
        return;
    }
    STAMP_HITS.with(|cell| {
        if let Some(tab) = cell.borrow_mut().as_mut() {
            tab.fill(StampEntry::default());
        }
    });
}

#[inline]
fn stamp_slot(address: u64) -> usize {
    let h = address.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 58) ^ (h >> 32)) as usize & STAMP_MASK
}

/// Fast path for `owed::stamp(address)` when `table_shared && !deferred` and
/// `VICTORY_RECORD_FAST_V3=1` or `VICTORY_BLOOD_ROOT_ARGS_V2` is enabled (inline stamping only).
#[inline]
pub(super) fn ensure_table_stamped(address: u64) {
    use crate::list::{stamp_defer, stamp_late, table_fill};

    if !fast_on()
        || stamp_late::enabled()
        || stamp_defer::enabled()
        || crate::desc_trace::enabled()
        || crate::phys::vram_tiles::coherent::observing()
    {
        super::owed::stamp(address);
        return;
    }
    // Only cache tables whose fill generation is tracked by `table_fill`:
    // untracked tables could change via direct CPU writes without bumping `write_gen`.
    let Some(fg) = table_fill::fill_gen_at(address) else {
        super::owed::stamp(address);
        return;
    };
    ensure_table_stamped_with(address, fg);
}

#[inline]
pub(super) fn ensure_table_stamped_with(address: u64, fg: u64) {
    use crate::list::table_shared;

    let write_gen = table_cache::write_gen_for(address, TABLE_BYTES);
    let meaning_gen = table_cache::meaning_generation();
    let keys_gen = table_shared::keys_generation();
    let frame = crate::frame::current();
    let idx = stamp_slot(address);
    let hit = STAMP_HITS.with(|cell| {
        let borrow = cell.borrow();
        let Some(tab) = borrow.as_ref() else {
            return false;
        };
        let e = tab[idx];
        e.address == address
            && e.fill_gen == fg
            && e.write_gen == write_gen
            && e.meaning_gen == meaning_gen
            && e.keys_gen == keys_gen
            && e.frame == frame
    });
    if hit {
        return;
    }
    let settled = match table_shared::lookup(address, frame) {
        table_shared::Lookup::Done => true,
        table_shared::Lookup::Stamp(miss) => table_shared::stamp_miss(address, frame, miss),
    };
    if settled {
        let entry = StampEntry {
            address,
            fill_gen: fg,
            write_gen,
            meaning_gen,
            keys_gen,
            frame,
        };
        STAMP_HITS.with(|cell| {
            let mut borrow = cell.borrow_mut();
            let tab = borrow.get_or_insert_with(|| Box::new([StampEntry::default(); STAMP_LEN]));
            tab[idx] = entry;
        });
    }
}

#[cfg(test)]
pub(super) fn clear_for_test() {
    LAST_EXCLUDED_PAGE.with(|c| c.set(u64::MAX));
    ACTIVE_GFX.with(|c| *c.borrow_mut() = None);
    ACTIVE_CMP.with(|c| *c.borrow_mut() = None);
    STAMP_HITS.with(|c| *c.borrow_mut() = None);
}
