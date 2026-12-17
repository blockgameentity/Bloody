//! Remap, CPU write-back, CPU fault demotion, and pressure eviction for `vram_tiles`.

use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};

use victory_devmem::GRANULE;
use victory_devmem::park::Fault;
use victory_devmem::vram::{Mover as _, blocks_to_write};
use victory_devmem::vram_tiles::PageKey;
use victory_vulkan::sparse_window::slabs::TILE_SIZE;

use super::super::vram::config;
use super::super::vram_fault::{place_of, stack_frames, thread_name};
use super::super::vram_host::{Mover, is_hole, protect, unprotect, forget};
use super::super::vram_sparse::order_mark;
use super::{
    ALIAS_BINDS, DEMOTED, LIVE, LOG_FIRST, LOGGED, POOL, PUBLISHED, READBACK_BYTES, REG,
    TileLease, TileState, UPLOAD_BYTES, enabled, publish, win_info,
};

pub(super) fn on_remapped(start: u64, len: u64) {
    if !enabled() || LIVE.load(Relaxed) == 0 {
        return;
    }
    let end = start.saturating_add(len);
    let q = crate::record::shared();
    let Some((_, geom, _)) = win_info() else { return };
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
                if geom.offset(at, GRANULE).is_some()
                    && crate::devmem::pool::contains_range(at, GRANULE)
                    && reg.add_alias(key, at)
                {
                    if protect(&[(at, GRANULE)]).is_ok() {
                        if tile.ready.is_ready()
                            && let Some(q) = q
                        {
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

pub(super) fn on_fault(addr: u64, _held: bool, f: Fault) -> Option<bool> {
    let mut reg = REG.lock();
    let Some(key) = reg.owner(addr) else {
        if reg.was_freed(addr) {
            return Some(true);
        }
        return reg.is_lost(addr).then_some(false);
    };
    let tile = reg.get(key)?.tile.clone();
    if tile.ready.is_pending() {
        drop(reg);
        tile.ready.wait();
        return on_fault(addr, _held, f);
    }
    let known = f.rip != 0;
    let (ours, at) = if known { place_of(f.rip) } else { (false, None) };
    if LOGGED.fetch_add(1, Relaxed) < LOG_FIRST {
        tracing::warn!(
            address = format_args!("{addr:#x}"),
            thread = thread_name(f.tid),
            rip = format_args!("{:#x}", f.rip),
            at = at.as_deref().unwrap_or("unknown code"),
            write = f.write,
            backing = key.0,
            page_idx = key.1,
            stack = stack_frames(f.rsp),
            "VICTORY_VRAM_TILES: CPU fault demoting 64 KiB tile"
        );
    }
    let _ = ours;
    {
        let _gate = tile.gate.lock();
        tile.dead.store(true, SeqCst);
    }
    let mark = order_mark();
    let Some((entry, aliases)) = reg.demote_page(key, true, false) else {
        return Some(true);
    };
    for &alias_va in &aliases {
        victory_vulkan::sparse_window::enqueue_unbind_after(alias_va, GRANULE, entry.tile.slot.memory, mark);
    }
    publish(&reg);
    drop(reg);

    Mover.wait_gpu();
    let read_ok = readback_tile_to_fd(key, &tile);
    let ranges: Vec<(u64, u64)> = aliases.iter().map(|&va| (va, GRANULE)).collect();
    if let Some(pool) = POOL.get().cloned() {
        crate::remap::retire(Box::new(TileLease {
            pool,
            slab_id: tile.slot.slab_id,
            slot_idx: tile.slot.slot_idx,
        }));
    }
    match read_ok {
        Ok(written) => {
            DEMOTED.fetch_add(1, Relaxed);
            READBACK_BYTES.fetch_add(written, Relaxed);
            unprotect(&ranges);
            Some(true)
        }
        Err(why) => {
            tracing::error!(why, address = format_args!("{addr:#x}"), "VICTORY_VRAM_TILES: readback failed");
            forget(&ranges);
            Some(false)
        }
    }
}

pub(super) fn tick() {
    super::super::vram_sparse::drain();
    let Ok(cfg) = config() else { return };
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
    victory_vulkan::budget::refresh();
    let pressed = victory_vulkan::budget::current()
        .is_some_and(|s| s.exact && victory_devmem::vram::under_pressure(s.budget, s.usage, cfg.pressure_margin_pct));
    let coldest = if pressed {
        reg.coldest().filter(|&k| reg.get(k).is_some_and(|e| e.tile.ready.is_ready()))
    } else {
        None
    };
    let evicted = coldest.and_then(|key| {
        let (entry, aliases) = reg.demote_page(key, false, false)?;
        for &va in &aliases {
            victory_vulkan::sparse_window::enqueue_unbind_after(va, GRANULE, entry.tile.slot.memory, mark);
        }
        Some((key, entry.tile, aliases))
    });
    publish(&reg);
    drop(reg);

    if let Some((key, tile, aliases)) = evicted {
        {
            let _gate = tile.gate.lock();
            tile.dead.store(true, SeqCst);
        }
        Mover.wait_gpu();
        if let Ok(written) = readback_tile_to_fd(key, &tile) {
            READBACK_BYTES.fetch_add(written, Relaxed);
        }
        let ranges: Vec<(u64, u64)> = aliases.into_iter().map(|va| (va, GRANULE)).collect();
        unprotect(&ranges);
        if let Some(pool) = POOL.get().cloned() {
            crate::remap::retire(Box::new(TileLease {
                pool,
                slab_id: tile.slot.slab_id,
                slot_idx: tile.slot.slot_idx,
            }));
        }
    }
}

fn readback_tile_to_fd(key: PageKey, tile: &TileState) -> Result<u64, String> {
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
