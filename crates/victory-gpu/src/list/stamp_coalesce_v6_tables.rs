//! Frame-local 2-way tag-separated table-hit cache for `stamp_coalesce_v6`.
//!
//! Covers **both** hooked (`fill_gen != 0`, validated via `fg` + `write_gen`) and non-hooked
//! (`fill_gen == 0`, validated via `readable_gens` + `content_hash`) repeated tables.
//! Live audit (`r200-w8-shaders-14`) showed 99.88% (`1,500,300` of `1,502,163`) of
//! `table_shared.hit` are non-hooked tables; caching only `fill_gen != 0` left
//! `frame_table_hit == 0` and `frame_table_put == 0`.
//!
//! Tags live apart from entries (`[u64; 512]`), so an absent probe (ring-buffer `miss_new`)
//! touches only 16 bytes in one cache line. On a non-hooked content mismatch, the computed
//! `(len, hash)` is returned as [`TableHit::StaleHash`] so `wide` and `table_store::check`
//! never re-hash the same table bytes.

use super::{
    C_TABLE_EVICT, C_TABLE_HIT, C_TABLE_PUT, TLS, TlsState, count_add, enabled, keys_generation,
};
use crate::list::indirect_stats;
use crate::list::table_cache;

pub(super) const TABLE_SETS: usize = 256;
pub(super) const TABLE_WAYS: usize = 2;
pub(super) const TABLE_LEN: usize = TABLE_SETS * TABLE_WAYS;

const FLAG_READABLE: u8 = 1;
const FLAG_VOLATILE: u8 = 2;

pub(super) type Gens = (u64, u64, u64, u64);

/// Outcome of probing the V6 frame-local table-hit cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::list) enum TableHit {
    /// Entry proved valid for `frame`.
    Hit,
    /// Absent or invalidated by a non-content check (`fill_gen`, `frame`, `meaning_gen`, `keys_gen`, `max`).
    Miss,
    /// Non-hooked entry whose descriptor bytes were hashed and mismatched `entry.hash`.
    /// Callers pass `(len, hash)` downstream to avoid hashing the same table again.
    StaleHash { len: u16, hash: u64 },
}

/// Metadata to insert a settled, non-volatile entry into the V6 frame-local table cache.
#[derive(Clone, Copy)]
pub(in crate::list) struct TablePut {
    pub(in crate::list) table: u64,
    /// `0` for non-hooked (checked by `hash` + `readable`), else `(fg << 32) | write_gen`.
    pub(in crate::list) fill_gen: u64,
    /// Content hash for non-hooked entries (`fill_gen == 0`).
    pub(in crate::list) hash: u64,
    pub(in crate::list) len: u16,
    pub(in crate::list) max: u16,
    pub(in crate::list) readable: Option<Gens>,
    pub(in crate::list) meaning_gen: u64,
    pub(in crate::list) keys_gen: u64,
    pub(in crate::list) frame: u64,
    pub(in crate::list) has_volatile: bool,
}

#[derive(Clone, Copy)]
pub(super) struct TableEntry {
    pub(super) fill_gen: u64,
    pub(super) hash: u64,
    pub(super) readable: Gens,
    pub(super) meaning_gen: u64,
    pub(super) keys_gen: u64,
    pub(super) frame: u64,
    pub(super) write_gen: u32,
    pub(super) len: u16,
    pub(super) max: u16,
    pub(super) flags: u8,
}

impl TableEntry {
    pub(super) const EMPTY: Self = Self {
        fill_gen: 0,
        hash: 0,
        readable: (0, 0, 0, 0),
        meaning_gen: 0,
        keys_gen: 0,
        frame: 0,
        write_gen: 0,
        len: 0,
        max: 0,
        flags: 0,
    };
}

#[inline]
pub(super) fn table_set(table: u64) -> usize {
    let x = table >> 5;
    let h = (x ^ (x >> 16)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 56) as usize) * TABLE_WAYS
}

/// Reads `max_slots_at(table)` alongside a quiescent `readable_gens` snapshot when V6 is on.
#[inline]
pub(in crate::list::table_shared) fn max_slots_verified(table: u64) -> Option<(u64, Option<Gens>)> {
    let before = indirect_stats::readable_gens_quiescent();
    let max = table_cache::max_slots_at(table)?;
    let readable = before.filter(|_| indirect_stats::readable_gens_quiescent() == before);
    Some((max, readable))
}

#[inline]
fn evict_entry(table: u64, set: usize) {
    TLS.with(|cell| {
        if let Some(state) = cell.borrow_mut().as_deref_mut() {
            for w in 0..TABLE_WAYS {
                let idx = set + w;
                if state.table_tags[idx] == table {
                    state.table_tags[idx] = 0;
                    state.tables[idx] = TableEntry::EMPTY;
                }
            }
        }
    });
}

/// Hooked-only non-volatile convenience check (keeps `stamp_late::ensure` conservative).
#[inline]
pub(in crate::list) fn table_hit(table: u64, fg: u64, frame: u64) -> bool {
    if fg == 0 || !enabled() || table < 0x10000 {
        return false;
    }
    let set = table_set(table);
    let is_volatile = TLS.with(|cell| {
        let guard = cell.borrow();
        let Some(state) = guard.as_deref() else {
            return false;
        };
        (state.table_tags[set] == table && (state.tables[set].flags & FLAG_VOLATILE) != 0)
            || (state.table_tags[set + 1] == table && (state.tables[set + 1].flags & FLAG_VOLATILE) != 0)
    });
    !is_volatile && matches!(table_hit_any(table, Some(fg), frame), TableHit::Hit)
}

/// Probes the V6 frame-local table-hit cache for either a hooked (`fg = Some(fg)`) or
/// non-hooked (`fg = None`) table.
///
/// Soundness:
/// - Volatile entries (`FLAG_VOLATILE`) are admitted ONLY for same-frame hits (`e.frame == frame`),
///   matching `table_shared::validate` and `table_shared_wide::unmoved` verbatim: on `frame + 1`
///   they miss and fall through to the full frame check / restamp.
/// - Every hit verifies `frame`, `meaning_gen`, and `keys_gen`.
/// - Hooked entries (`e.fill_gen != 0`) additionally verify `fg == Some(e.fill_gen)` and
///   `write_gen_for(table, len * 32) == e.write_gen`.
/// - Non-hooked entries (`e.fill_gen == 0`) additionally verify `fg.is_none()`,
///   `readable_gens_quiescent()` (else `max_slots_at(table) == max`), and
///   `content_hash(table, len) == e.hash`.
#[inline]
pub(in crate::list) fn table_hit_any(table: u64, fg: Option<u64>, frame: u64) -> TableHit {
    if !enabled() || table < 0x10000 {
        return TableHit::Miss;
    }
    let set = table_set(table);
    let candidate = TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let state = guard.as_deref_mut()?;
        state.sync_clear();
        let at = if state.table_tags[set] == table {
            set
        } else if state.table_tags[set + 1] == table {
            set + 1
        } else {
            return None;
        };
        let e = state.tables[at];
        // A table that changed hookedness must be evicted immediately.
        if e.fill_gen != 0 {
            if fg != Some(e.fill_gen) {
                state.table_tags[at] = 0;
                state.tables[at] = TableEntry::EMPTY;
                return None;
            }
        } else if fg.is_some() {
            state.table_tags[at] = 0;
            state.tables[at] = TableEntry::EMPTY;
            return None;
        }
        if e.frame != frame
            || e.meaning_gen != table_cache::meaning_generation()
            || e.keys_gen != keys_generation()
        {
            return None;
        }
        if at != set {
            state.table_tags.swap(set, at);
            state.tables.swap(set, at);
        }
        Some(e)
    });
    let Some(e) = candidate else {
        return TableHit::Miss;
    };
    if e.fill_gen != 0 {
        if table_cache::write_gen_for(table, u64::from(e.len) * 32) != e.write_gen {
            evict_entry(table, set);
            return TableHit::Miss;
        }
        count_add(C_TABLE_HIT, 1);
        return TableHit::Hit;
    }
    // Non-hooked entry: verify readable bounds snapshot (or re-query max_slots_at) + content hash.
    let gens = indirect_stats::readable_gens_quiescent();
    let cached_ok = matches!(gens, Some(g) if (e.flags & FLAG_READABLE) != 0 && e.readable == g);
    if !cached_ok {
        if table_cache::max_slots_at(table) != Some(u64::from(e.max)) {
            evict_entry(table, set);
            return TableHit::Miss;
        }
        if let Some(g) = gens
            && indirect_stats::readable_gens_quiescent() == gens
        {
            TLS.with(|cell| {
                if let Some(state) = cell.borrow_mut().as_deref_mut()
                    && state.table_tags[set] == table
                {
                    state.tables[set].readable = g;
                    state.tables[set].flags |= FLAG_READABLE;
                }
            });
        }
    }
    let h = super::super::content_hash(table, u64::from(e.len));
    if h != e.hash {
        evict_entry(table, set);
        return TableHit::StaleHash { len: e.len, hash: h };
    }
    count_add(C_TABLE_HIT, 1);
    TableHit::Hit
}

/// Hooked-only convenience insert (used by unit tests).
#[cfg(test)]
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
    table_put_any(TablePut {
        table,
        fill_gen,
        hash: 0,
        len,
        max: len,
        readable: None,
        meaning_gen,
        keys_gen,
        frame,
        has_volatile,
    });
}

/// Inserts a settled hooked OR non-hooked entry into the V6 frame-local cache.
/// Volatile entries are tagged with `FLAG_VOLATILE` so `table_hit_any` serves same-frame
/// repeat binds (matching `wide::unmoved` / `table_shared::validate`), while `table_hit`
/// (used by `stamp_late`) continues to reject volatile entries.
#[inline]
pub(in crate::list) fn table_put_any(p: TablePut) {
    if !enabled()
        || p.len == 0
        || p.table < 0x10000
        || (p.fill_gen == 0 && p.hash == 0)
        || (p.fill_gen != 0 && (p.fill_gen >> 32) == 0)
    {
        return;
    }
    let (readable, mut flags) = match p.readable {
        Some(g) => (g, FLAG_READABLE),
        None => ((0, 0, 0, 0), 0),
    };
    if p.has_volatile {
        flags |= FLAG_VOLATILE;
    }
    let entry = TableEntry {
        fill_gen: p.fill_gen >> 32,
        hash: p.hash,
        readable,
        meaning_gen: p.meaning_gen,
        keys_gen: p.keys_gen,
        frame: p.frame,
        write_gen: p.fill_gen as u32,
        len: p.len,
        max: p.max,
        flags,
    };
    let set = table_set(p.table);
    let evicted = TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let state = guard.get_or_insert_with(TlsState::new);
        state.sync_clear();
        let mut ev = false;
        if state.table_tags[set] == p.table {
            state.tables[set] = entry;
        } else if state.table_tags[set + 1] == p.table {
            state.tables[set + 1] = entry;
            state.table_tags.swap(set, set + 1);
            state.tables.swap(set, set + 1);
        } else {
            ev = state.table_tags[set + 1] != 0;
            state.table_tags[set + 1] = state.table_tags[set];
            state.tables[set + 1] = state.tables[set];
            state.table_tags[set] = p.table;
            state.tables[set] = entry;
        }
        ev
    });
    count_add(C_TABLE_PUT, 1);
    if evicted {
        count_add(C_TABLE_EVICT, 1);
    }
}
