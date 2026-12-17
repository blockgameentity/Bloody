//! Remap, CPU write-back, CPU fault demotion/snapshot, punching, and pressure eviction for `vram_tiles`.

use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};

use victory_devmem::GRANULE;
use victory_devmem::park::Fault;
use victory_devmem::vram::{Mover as _, blocks_to_write};
use victory_devmem::vram_tiles::PageKey;
use victory_vulkan::sparse_window::slabs::TILE_SIZE;

use super::super::vram::config;
use super::super::vram_fault::{place_of, stack_frames, thread_name};
use super::super::vram_host::{
    Mover, forget, is_hole, protect, protect_read, reprotect_read, unprotect,
};
use super::super::vram_sparse::order_mark;
use super::{
    ALIAS_BINDS, DEMOTED, LIVE, LOG_FIRST, LOGGED, POOL, PUNCHED_BYTES, PUNCH_CALLS,
    READBACK_BYTES, REG, SNAPSHOT_READS, TileLease, TileState, UPLOAD_BYTES, enabled, publish,
    win_info,
};

pub(super) fn on_remapped(start: u64, len: u64) {
    if !enabled() || LIVE.load(Relaxed) == 0 {
        return;
    }
    let end = start.saturating_add(len);
    let q = crate::record::shared();
    let Some((_, geom, _)) = win_info() else { return };
    let heap_range = crate::list::heap_roots::geometry()
        .map(|(s, c, st)| (s, s.saturating_add(u64::from(c).saturating_mul(st))));
    let in_heap = |va_p: u64| {
        heap_range.is_some_and(|(s, e)| va_p < e && va_p.saturating_add(GRANULE) > s)
    };

    let mut reg = REG.lock();
    let lo = start & !(GRANULE - 1);
    let hi = end.saturating_add(GRANULE - 1) & !(GRANULE - 1);
    let mark = order_mark();
    let mut va_walk = lo;
    while va_walk < hi {
        if let Some(key) = reg.owner(va_walk)
            && let Some(e) = reg.get(key)
        {
            victory_vulkan::sparse_window::enqueue_unbind_after(va_walk, GRANULE, e.tile.slot.memory, mark);
        }
        va_walk += GRANULE;
    }
    let dropped = reg.drop_views_in(start, end);
    if !dropped.is_empty() {
        let ranges: Vec<(u64, u64)> = dropped.into_iter().map(|va| (va, GRANULE)).collect();
        forget(&ranges);
    }
    let mut at = lo;
    while at < hi {
        if let Some(run) = super::super::run_at(at) {
            let off = run.offset + (at - run.va);
            let key = (run.backing, off / GRANULE);
            if let Some(e) = reg.get(key) {
                let tile = e.tile.clone();
                let is_prot_none = e.prot_none;
                if geom.contains_range(at, GRANULE)
                    && !in_heap(at)
                    && !reg.is_va_excluded(at)
                    && tile.ready.is_ready()
                    && reg.add_alias(key, at)
                {
                    let ok = if is_prot_none {
                        protect(&[(at, GRANULE)]).is_ok()
                    } else {
                        protect_read(&[(at, GRANULE)]).is_ok()
                    };
                    if ok {
                        if let Some(q) = q {
                            let _ = victory_vulkan::sparse_window::enqueue_bind(
                                q.device(),
                                at,
                                GRANULE,
                                tile.slot.memory,
                                Some(tile.slot.memory_type),
                                tile.slot.memory_offset,
                            );
                            ALIAS_BINDS.fetch_add(1, Relaxed);
                        }
                    } else {
                        let _ = reg.drop_views_in(at, at + GRANULE);
                    }
                }
            }
        }
        at += GRANULE;
    }
    publish(&reg);
}

pub(super) fn on_backing_written(backing: u64, offset: u64, len: u64) {
    if !enabled() || LIVE.load(Relaxed) == 0 {
        return;
    }
    let Some(q) = crate::record::shared() else { return };
    let Some(pool) = POOL.get() else { return };
    loop {
        let hits: Vec<(PageKey, u64, u64, Arc<TileState>)> = {
            let reg = REG.lock();
            reg.overlapping(backing, offset, len)
                .into_iter()
                .filter_map(|(k, off, n)| reg.get(k).map(|e| (k, off, n, e.tile.clone())))
                .collect()
        };
        if let Some((_, _, _, t)) = hits.iter().find(|h| h.3.ready.is_pending()) {
            t.ready.wait();
            continue;
        }
        for (key, in_tile_off, n, tile) in hits {
            let _gate = tile.gate.lock();
            if tile.dead.load(SeqCst) || !tile.ready.is_ready() {
                continue;
            }
            tile.punched.store(false, SeqCst);
            let at = key.1 * GRANULE + in_tile_off;
            let page = at & !4095;
            if let Some(view) = crate::phys::map_view(tile.fd.fd(), page, (at - page) + n, 4096) {
                // SAFETY: view covers `(at - page) + n` bytes of the backing memfd.
                let bytes = unsafe { std::slice::from_raw_parts(view.ptr.add((at - page) as usize), n as usize) };
                if pool.upload_range(q.device(), &tile.slot, in_tile_off, bytes).is_ok() {
                    UPLOAD_BYTES.fetch_add(n, Relaxed);
                }
            }
        }
        return;
    }
}

/// Snapshots a `PROT_NONE` tile back to host memfd and downgrades all live views to `PROT_READ`
/// so future CPU reads succeed without trapping (keeping the tile in VRAM until CPU write).
/// Lock order: `tile.gate` -> `REG`.
pub(super) fn snapshot_tile_to_read(key: PageKey, tile: &Arc<TileState>) -> Result<bool, String> {
    let _gate = tile.gate.lock();
    if tile.dead.load(SeqCst) {
        return Ok(false);
    }
    Mover.wait_gpu();
    let written = readback_tile_to_fd(key, tile)?;
    READBACK_BYTES.fetch_add(written, Relaxed);
    tile.punched.store(false, SeqCst);
    let mut reg = REG.lock();
    if tile.dead.load(SeqCst) {
        return Ok(false);
    }
    let Some(entry) = reg.get(key) else {
        return Ok(false);
    };
    if entry.prot_none {
        let ranges: Vec<(u64, u64)> = entry.aliases.iter().map(|&va| (va, GRANULE)).collect();
        if !ranges.is_empty() {
            reprotect_read(&ranges)?;
        }
        reg.set_prot_none(key, false);
        publish(&reg);
        SNAPSHOT_READS.fetch_add(1, Relaxed);
    }
    Ok(true)
}

pub(super) fn prepare_cpu_read(start: u64, len: u64) {
    let keys: Vec<(PageKey, Arc<TileState>)> = {
        let reg = REG.lock();
        reg.prot_none_keys_in(start, len)
            .into_iter()
            .filter_map(|k| reg.get(k).map(|e| (k, e.tile.clone())))
            .collect()
    };
    for (key, tile) in keys {
        if tile.ready.is_pending() {
            let _ = tile.ready.wait();
        }
        let _ = snapshot_tile_to_read(key, &tile);
    }
}

pub(super) fn exclude_host_range(start: u64, len: u64) {
    let live_keys = {
        let mut reg = REG.lock();
        reg.exclude_va_range(start, len)
    };
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    for key in live_keys {
        let _ = demote_key(key, true);
    }
}

/// Demotes `key` back to host memory under `tile.gate` -> `REG` lock ordering.
fn demote_key(key: PageKey, mark_host: bool) -> bool {
    let tile = loop {
        let t = {
            let reg = REG.lock();
            let Some(e) = reg.get(key) else {
                return true;
            };
            e.tile.clone()
        };
        if t.ready.is_pending() {
            let _ = t.ready.wait();
            continue;
        }
        break t;
    };

    let _gate = tile.gate.lock();
    tile.dead.store(true, SeqCst);
    tile.punched.store(false, SeqCst);

    let (aliases, was_prot_none) = {
        let mut reg = REG.lock();
        let Some((entry, aliases)) = reg.demote_page(key, mark_host, false) else {
            return true;
        };
        let mark = order_mark();
        for &alias_va in &aliases {
            victory_vulkan::sparse_window::enqueue_unbind_after(alias_va, GRANULE, entry.tile.slot.memory, mark);
        }
        publish(&reg);
        (aliases, entry.prot_none)
    };
    drop(_gate);

    let needs_readback = was_prot_none || aliases.iter().any(|&va| crate::devmem::pool::contains(va));
    if needs_readback {
        Mover.wait_gpu();
        match readback_tile_to_fd(key, &tile) {
            Ok(written) => {
                READBACK_BYTES.fetch_add(written, Relaxed);
            }
            Err(why) => {
                tracing::error!(why, backing = key.0, page_idx = key.1, "VICTORY_VRAM_TILES: readback failed");
                let ranges: Vec<(u64, u64)> = aliases.into_iter().map(|va| (va, GRANULE)).collect();
                forget(&ranges);
                if let Some(pool) = POOL.get().cloned() {
                    crate::remap::retire(Box::new(TileLease {
                        pool,
                        slab_id: tile.slot.slab_id,
                        slot_idx: tile.slot.slot_idx,
                    }));
                }
                return false;
            }
        }
    }

    if let Some(pool) = POOL.get().cloned() {
        crate::remap::retire(Box::new(TileLease {
            pool,
            slab_id: tile.slot.slab_id,
            slot_idx: tile.slot.slot_idx,
        }));
    }
    let ranges: Vec<(u64, u64)> = aliases.iter().map(|&va| (va, GRANULE)).collect();
    unprotect(&ranges);
    for &(va, l) in &ranges {
        crate::list::heap_roots::on_import_retired(va, va + l);
    }
    DEMOTED.fetch_add(1, Relaxed);
    true
}

pub(super) fn on_fault(addr: u64, _held: bool, f: Fault) -> Option<bool> {
    let (key, tile, prot_none) = {
        let reg = REG.lock();
        let Some(key) = reg.owner(addr) else {
            if reg.was_freed(addr) {
                return Some(true);
            }
            return reg.is_lost(addr).then_some(false);
        };
        let entry = reg.get(key)?;
        (key, entry.tile.clone(), entry.prot_none)
    };
    if tile.ready.is_pending() {
        let _ = tile.ready.wait();
        return on_fault(addr, _held, f);
    }
    let known = f.rip != 0;
    let (ours, at) = if known { place_of(f.rip) } else { (false, None) };

    // A non-writing read on a `PROT_READ` tile raced with protection update -> retry cleanly.
    if !prot_none && !f.write {
        return Some(true);
    }

    // Internal Rust CPU reads (`write=false`) on `PROT_NONE` tiles snapshot to `PROT_READ` and stay
    // in VRAM with zero demotion!
    if prot_none && ours && !f.write {
        match snapshot_tile_to_read(key, &tile) {
            Ok(_) => return Some(true),
            Err(why) => {
                tracing::warn!(why, address = format_args!("{addr:#x}"), "VICTORY_VRAM_TILES: snapshot-to-read failed; demoting");
            }
        }
    }

    if LOGGED.fetch_add(1, Relaxed) < LOG_FIRST {
        tracing::warn!(
            address = format_args!("{addr:#x}"),
            thread = thread_name(f.tid),
            rip = format_args!("{:#x}", f.rip),
            at = at.as_deref().unwrap_or("unknown code"),
            write = f.write,
            ours,
            prot_none,
            backing = key.0,
            page_idx = key.1,
            stack = stack_frames(f.rsp),
            "VICTORY_VRAM_TILES: CPU fault demoting 64 KiB tile"
        );
    }

    Some(demote_key(key, true))
}

pub(super) fn try_punch_tile(key: PageKey, tile: &Arc<TileState>) {
    if !super::super::vram_punch::tiles_punch_enabled() || tile.punched.load(Relaxed) {
        return;
    }
    if super::super::host_chunk(key.0, key.1 * GRANULE / super::super::CHUNK) {
        return;
    }
    let Some(_writers) = super::super::vram_punch::try_write_lock() else {
        return;
    };
    let Some(_gate) = tile.gate.try_lock() else {
        return;
    };
    let reg = REG.lock();
    let Some(e) = reg.get(key) else {
        return;
    };
    if !e.prot_none || e.aliases.is_empty() || !tile.ready.is_ready() || tile.dead.load(SeqCst) || tile.punched.load(Relaxed) {
        return;
    }
    PUNCH_CALLS.fetch_add(1, Relaxed);
    if super::super::os::punch(tile.fd.fd(), key.1 * GRANULE, GRANULE) {
        tile.punched.store(true, SeqCst);
        PUNCHED_BYTES.fetch_add(GRANULE, Relaxed);
    }
}

pub(super) fn tick() {
    super::super::vram_sparse::drain();
    let Ok(cfg) = config() else { return };
    let mut punch_candidates = Vec::new();
    {
        let mut reg = REG.lock();
        reg.tick = crate::frame::current();
        let updates: Vec<_> = reg.keys_and_tiles().into_iter().map(|(k, t)| (k, t.used.load(Relaxed))).collect();
        for (k, u) in updates {
            if let Some(e) = reg.get_mut(k) {
                e.last_use = u;
            }
        }
        let dead = reg.dead(&|t| t.keep.strong_count() == 0 && !t.ready.is_pending());
        let mark = order_mark();
        for key in dead {
            if let Some((entry, aliases)) = reg.demote_page(key, false, false) {
                for &va in &aliases {
                    victory_vulkan::sparse_window::enqueue_unbind_after(va, GRANULE, entry.tile.slot.memory, mark);
                }
                let ranges: Vec<(u64, u64)> = aliases.into_iter().map(|va| (va, GRANULE)).collect();
                forget(&ranges);
                if let Some(pool) = POOL.get().cloned() {
                    crate::remap::retire(Box::new(TileLease {
                        pool,
                        slab_id: entry.tile.slot.slab_id,
                        slot_idx: entry.tile.slot.slot_idx,
                    }));
                }
            }
        }
        if super::super::vram_punch::tiles_punch_enabled() {
            for (k, t) in reg.keys_and_tiles() {
                if reg.get(k).is_some_and(|e| e.prot_none) && !t.punched.load(Relaxed) && t.ready.is_ready() {
                    punch_candidates.push((k, t.clone()));
                }
            }
        }
        publish(&reg);
    }

    for (key, tile) in punch_candidates {
        try_punch_tile(key, &tile);
    }

    victory_vulkan::budget::refresh();
    if victory_vulkan::budget::current()
        .is_some_and(|s| s.exact && victory_devmem::vram::under_pressure(s.budget, s.usage, cfg.pressure_margin_pct))
    {
        super::batch::evict_coldest(16);
    }
}

pub(super) fn readback_tile_to_fd(key: PageKey, tile: &TileState) -> Result<u64, String> {
    let q = crate::record::shared().ok_or("no device")?;
    let pool = POOL.get().ok_or("no slab pool")?;
    let mut buf = vec![0u8; TILE_SIZE as usize];
    pool.readback_tile(q.device(), &tile.slot, &mut buf)?;
    let fd = tile.fd.fd();
    let page_start = key.1 * GRANULE;
    let mut written = 0u64;
    for (b, l) in blocks_to_write(&buf, 0, GRANULE as usize, &|o, l| is_hole(fd, page_start + o, l)) {
        let at = page_start + b as u64;
        let page = at & !4095;
        let view = crate::phys::map_view(fd, page, (at - page) + l as u64, 4096).ok_or("map_view")?;
        // SAFETY: view maps `(at - page) + l` bytes, shared and writable.
        let out = unsafe { std::slice::from_raw_parts_mut(view.ptr.add((at - page) as usize), l) };
        out.copy_from_slice(&buf[b..b + l]);
        written += l as u64;
    }
    Ok(written)
}

