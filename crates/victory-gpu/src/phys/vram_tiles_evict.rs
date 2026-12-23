//! Budget check, LRU eviction and the "why did it not promote" diagnostic of `vram_tiles::batch`
//! (split out of `vram_tiles_batch.rs` to keep that file under its line cap).

use std::sync::atomic::Ordering::{Relaxed, SeqCst};

use victory_devmem::GRANULE;

use super::super::vram::config;
use super::super::vram_host::unprotect;
use super::super::vram_sparse::unbind_mark;
use super::{EVICTED, POOL, REG, TileLease, fast, publish_prot, tiles_budget};

pub(super) fn ensure_budget_for(want: usize, pool: &victory_vulkan::sparse_window::slabs::TileSlabPool) -> usize {
    let margin = config().map_or(8, |c| c.pressure_margin_pct);
    victory_vulkan::budget::refresh();
    let pressure = victory_vulkan::budget::current()
        .is_some_and(|s| s.exact && victory_devmem::vram::under_pressure(s.budget, s.usage, margin));
    let room = pool.available_tiles(tiles_budget(), pressure);
    if room < want {
        // Do not repeatedly evict a batch for the same outstanding leases.
        let retiring = pool.stats().1.saturating_sub(REG.lock_for(super::remap_fast::Inflight::None).len());
        if retiring < want - room {
            evict_coldest(want - room - retiring);
        }
        return pool.available_tiles(tiles_budget(), pressure);
    }
    room
}

pub(super) fn evict_coldest(count: usize) {
    let Some(pool) = POOL.get().cloned() else { return };
    let fast = fast::fast_enabled();
    let mut reg = REG.lock_for(super::remap_fast::Inflight::None);
    // Only discard clean host-backed copies. Pool tiles can hold unique GPU
    // writes even after a snapshot or removal of every alias.
    let keys = reg.coldest_n(count, &|t| t.ready.is_ready() && !t.gpu_writable.load(SeqCst));
    let mark = unbind_mark();
    let mut retired = Vec::new();
    let mut unprotect_vas = Vec::new();
    for key in keys {
        let Some(e) = reg.get(key) else { continue };
        let tile = e.tile.clone();
        let Some(_gate) = tile.gate.try_lock() else { continue };
        if e.aliases.iter().any(|&va| crate::devmem::pool::is_gpu_writable(va)) {
            tile.gpu_writable.store(true, SeqCst);
            continue;
        }
        if let Some((_, aliases)) = reg.demote_page(key, false, false) {
            tile.dead.store(true, SeqCst);
            for &va in &aliases {
                victory_vulkan::sparse_window::demote_tile(va, GRANULE, tile.slot.memory, mark);
            }
            unprotect_vas.extend(aliases);
            retired.push(TileLease { pool: pool.clone(), slab_id: tile.slot.slab_id, slot_idx: tile.slot.slot_idx });
        }
    }
    let evicted_ranges = if !unprotect_vas.is_empty() {
        let r = fast::coalesce_page_ranges(unprotect_vas);
        unprotect(&r);
        r
    } else {
        Vec::new()
    };
    let clean_evicted = retired.len();
    let writable_keys = if clean_evicted < count {
        let need = count - clean_evicted;
        reg.coldest_n(need, &|t| t.ready.is_ready() && t.gpu_writable.load(SeqCst))
    } else {
        Vec::new()
    };
    if !retired.is_empty() {
        publish_prot(&reg);
        crate::list::stamp_memo::note_import_retired();
    }
    drop(reg);
    if !retired.is_empty() {
        if fast {
            fast::bump_skip_epoch();
        }
        let ranges: Vec<(u64, u64)> = evicted_ranges.into_iter().map(|(va, l)| (va, va + l)).collect();
        if !ranges.is_empty() {
            crate::list::heap_roots::on_imports_retired(&ranges);
        }
    }
    EVICTED.fetch_add(clean_evicted as u64, Relaxed);
    for lease in retired {
        crate::remap::retire(Box::new(lease));
    }
    if !writable_keys.is_empty() {
        let writable_evicted = super::sync::evict_writable_keys(&writable_keys);
        EVICTED.fetch_add(writable_evicted as u64, Relaxed);
    }
}

/// Diagnostic reason why the first uncovered page of `[start, start + len)` did not promote.
pub(super) fn first_uncovered_reason(start: u64, len: u64) -> (&'static str, u64) {
    let _site = super::reglock::scope(super::reglock::Site::Census);
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    let now = crate::frame::current();
    let reg = REG.lock_for(super::remap_fast::Inflight::None);
    let mut va = lo;
    while va < hi {
        if reg.owner(va).is_some() { va += GRANULE; continue; }
        if let Some(why) = super::written::reason(va) { return (why, va); }
        if reg.is_va_excluded(va) { return ("va_excluded", va); }
        if super::pin::overlaps_va(va) { return ("import_pinned", va); }
        let Some(run) = super::super::run_at(va).filter(|r| r.fd >= 0 && r.va + r.len >= va + GRANULE) else {
            return ("no_memfd_run", va);
        };
        let key = (run.backing, (run.offset + (va - run.va)) / GRANULE);
        if reg.is_host(key) { return ("host_banned", va); }
        if reg.is_host_or_cooling(key, now) { return ("cooling", va); }
        if reg.is_view_rejected(key) { return ("view_rejected", va); }
        return ("unpromoted_other", va);
    }
    ("none", lo)
}
