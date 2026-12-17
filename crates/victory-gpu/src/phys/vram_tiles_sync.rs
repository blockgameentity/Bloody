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
    ALIAS_BINDS, DEMOTED, LIVE, LOG_FIRST, LOGGED, POOL,
    READBACK_BYTES, REG, SNAPSHOT_READS, TileLease, TileState, UPLOAD_BYTES, enabled, fast,
    publish, win_info,
};

pub(super) fn on_remapped(start: u64, len: u64) {
    let fast = fast::fast_enabled();
    if fast {
        fast::bump_skip_epoch();
    }
    victory_vulkan::sparse_window::forget_host(start, len);
    // A view can be rejected before the first successful tile promotion.
    if !enabled() || (LIVE.load(Relaxed) == 0 && !(fast && REG.lock().has_rejected_views())) {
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

    let dropped_ranges = {
        let mut reg = REG.lock();
        let lo = start & !(GRANULE - 1);
        let hi = end.saturating_add(GRANULE - 1) & !(GRANULE - 1);
        let mark = order_mark();
        // Only the live aliases of the range (a range walk, not one lookup per granule: a
        // title remap of a GiB arena was 16k lookups, `w36-tiles3`).
        for (va, key) in reg.views_in(lo, hi) {
            if let Some(e) = reg.get(key) {
                victory_vulkan::sparse_window::enqueue_unbind_after(va, GRANULE, e.tile.slot.memory, mark);
            }
        }
        let dropped = reg.drop_views_in(start, end);
        // The published snapshot reads only aliases (and their tiles' protection): rebuild it
        // only when one was dropped or added (it was rebuilt on every title remap, `w36-tiles3`).
        let mut changed = !dropped.is_empty();
        let dropped_ranges = if fast && !dropped.is_empty() {
            let r = fast::coalesce_page_ranges(dropped);
            forget(&r);
            r
        } else if !dropped.is_empty() {
            let ranges: Vec<(u64, u64)> = dropped.into_iter().map(|va| (va, GRANULE)).collect();
            forget(&ranges);
            Vec::new()
        } else {
            Vec::new()
        };
        let mut at = lo;
        if fast {
            reg.clear_rejected_views();
        }
        let mut remapped_adds: Vec<(u64, Arc<TileState>, bool)> = Vec::new();
        while at < hi {
            // One books lookup per run, not per granule: granule starts inside the run share it.
            let Some(run) = super::super::run_at(at) else {
                at += GRANULE;
                continue;
            };
            let run_end = run.va.saturating_add(run.len).min(hi);
            let next = (run_end.saturating_add(GRANULE - 1) & !(GRANULE - 1)).max(at + GRANULE);
            let first_page = (run.offset + (at - run.va)) / GRANULE;
            let last_page = (run.offset + (run_end.max(at + 1) - 1 - run.va)) / GRANULE;
            if !reg.has_tiles_in(run.backing, first_page, last_page + 1) {
                at = next;
                continue;
            }
            while at < run_end {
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
                        changed = true;
                        if crate::devmem::pool::contains(at) {
                            tile.gpu_writable.store(true, SeqCst);
                        }
                        if fast {
                            remapped_adds.push((at, tile, is_prot_none));
                        } else {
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
            at = next.max(at);
        }
        if fast && !remapped_adds.is_empty() {
            let mut pn_vas = Vec::new();
            let mut pr_vas = Vec::new();
            for &(alias_va, _, is_pn) in &remapped_adds {
                if is_pn { pn_vas.push(alias_va); } else { pr_vas.push(alias_va); }
            }
            let pn_ok = pn_vas.is_empty() || protect(&fast::coalesce_page_ranges(pn_vas)).is_ok();
            let pr_ok = pr_vas.is_empty() || protect_read(&fast::coalesce_page_ranges(pr_vas)).is_ok();
            let mut binds = Vec::with_capacity(remapped_adds.len());
            for (alias_va, tile, is_prot_none) in remapped_adds {
                let batch_ok = if is_prot_none { pn_ok } else { pr_ok };
                let ok = batch_ok || if is_prot_none {
                    protect(&[(alias_va, GRANULE)]).is_ok()
                } else {
                    protect_read(&[(alias_va, GRANULE)]).is_ok()
                };
                if ok {
                    binds.push((
                        alias_va,
                        GRANULE,
                        tile.slot.memory,
                        Some(tile.slot.memory_type),
                        tile.slot.memory_offset,
                    ));
                    ALIAS_BINDS.fetch_add(1, Relaxed);
                } else {
                    let _ = reg.drop_views_in(alias_va, alias_va + GRANULE);
                }
            }
            if !binds.is_empty()
                && let Some(q) = q
            {
                let _ = victory_vulkan::sparse_window::enqueue_binds(q.device(), &binds);
            }
        }
        if changed {
            publish(&reg);
        }
        dropped_ranges
    };
    if fast {
        // Also invalidate a negative result recorded during the remap.
        fast::bump_skip_epoch();
        for (va, l) in dropped_ranges {
            crate::list::heap_roots::on_import_retired(va, va + l);
        }
    }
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
                    if in_tile_off == 0 && n == GRANULE {
                        tile.upload_failed.store(false, SeqCst);
                    }
                    continue;
                }
            }
            // The backing may now hold newer bytes than VRAM. A partial
            // success later cannot prove that the entire tile is coherent.
            tile.upload_failed.store(true, SeqCst);
            tracing::error!(backing, page = key.1, "tile backing upload failed");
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
        let ranges: Vec<(u64, u64)> = if fast::fast_enabled() {
            fast::coalesce_page_ranges(entry.aliases.iter().copied().collect())
        } else {
            entry.aliases.iter().map(|&va| (va, GRANULE)).collect()
        };
        if !ranges.is_empty() {
            // A partial mprotect failure can leave some aliases readable.
            // Never punch this tile again once the first alias may be exposed.
            tile.snapshot_started.store(true, SeqCst);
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
    if keys.is_empty() {
        return;
    }
    // One GPU wait, one `mprotect` pass and one publish for every tile of the read, not one
    // each per tile: a texture made from tiled memory took ~14 s per heap publish
    // (`w36-tiles7`: heap-scan threads in `sampled::make` -> here, one tile at a time).
    Mover.wait_gpu();
    let mut read = Vec::with_capacity(keys.len());
    for (key, tile) in keys {
        if !tile.ready.wait() {
            continue;
        }
        let _gate = tile.gate.lock();
        if tile.dead.load(SeqCst) {
            continue;
        }
        match readback_tile_to_fd(key, &tile) {
            Ok(written) => {
                READBACK_BYTES.fetch_add(written, Relaxed);
                tile.punched.store(false, SeqCst);
                read.push((key, tile.clone()));
            }
            Err(why) => tracing::warn!(why, backing = key.0, page = key.1, "CPU tile snapshot failed"),
        }
    }
    let mut reg = REG.lock();
    let mut vas = Vec::new();
    let mut flip = Vec::new();
    for (key, tile) in read {
        if tile.dead.load(SeqCst) {
            continue;
        }
        let Some(entry) = reg.get(key) else { continue };
        if !entry.prot_none || !Arc::ptr_eq(&entry.tile, &tile) {
            continue;
        }
        if !entry.aliases.is_empty() {
            // A partial mprotect failure can leave some aliases readable: never punch again.
            tile.snapshot_started.store(true, SeqCst);
            vas.extend(entry.aliases.iter().copied());
        }
        flip.push(key);
    }
    if !vas.is_empty()
        && let Err(why) = reprotect_read(&fast::coalesce_page_ranges(vas))
    {
        // As one tile's failure did: the tiles stay `prot_none` in the books.
        tracing::warn!(why, "CPU tile snapshot: reprotect failed");
        return;
    }
    if !flip.is_empty() {
        for &key in &flip {
            reg.set_prot_none(key, false);
        }
        publish(&reg);
        SNAPSHOT_READS.fetch_add(flip.len() as u64, Relaxed);
    }
}

pub(super) fn exclude_host_range(start: u64, len: u64) {
    if fast::fast_enabled() {
        fast::bump_skip_epoch();
    }
    let live_keys = {
        let mut reg = REG.lock();
        reg.exclude_va_range(start, len)
    };
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    // At most one GPU wait for the whole range rather than one per tile read back: the range is
    // excluded already, so no new promotion binds it (w38-tiles1: 7,621 demotions, each waiting).
    // The retirements go out together at the end: each one bumps the stamp memo's generation,
    // which makes every memoized descriptor miss once.
    let mut batch = DemoteBatch { waited: false, retired: Some(Vec::new()) };
    for key in live_keys {
        let _ = demote_key_waited(key, true, false, &mut batch);
    }
    if let Some(ranges) = batch.retired.filter(|r| !r.is_empty()) {
        crate::list::heap_roots::on_imports_retired(&ranges);
    }
}

/// Demotes `key` back to host memory under `tile.gate` -> `REG` lock ordering.
fn demote_key(key: PageKey, mark_host: bool, cooldown: bool) -> bool {
    demote_key_waited(key, mark_host, cooldown, &mut DemoteBatch { waited: false, retired: None })
}

/// What a caller demoting many tiles shares between them.
struct DemoteBatch {
    /// The GPU work issued before the batch was waited for (set by the first tile that waits).
    waited: bool,
    /// `Some`: the ranges to retire are collected here for one retirement at the end.
    retired: Option<Vec<(u64, u64)>>,
}

/// [`demote_key`] as part of `batch`.
fn demote_key_waited(key: PageKey, mark_host: bool, cooldown: bool, batch: &mut DemoteBatch) -> bool {
    let fast = fast::fast_enabled();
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
    // Keep ownership, protections and the lease intact until every byte is
    // restored. A concurrent remap can change the alias set during the wait.
    let mut restored = false;
    let ranges = loop {
        let mut reg = REG.lock();
        let Some(e) = reg.get(key) else { return true };
        if !Arc::ptr_eq(&tile, &e.tile) || tile.dead.load(SeqCst) {
            return true;
        }
        if !restored && (tile.gpu_writable.load(SeqCst) || e.prot_none
            || e.aliases.iter().any(|&va| crate::devmem::pool::contains(va))) {
            drop(reg);
            if !batch.waited {
                Mover.wait_gpu();
                batch.waited = true;
            }
            match readback_tile_to_fd(key, &tile) {
                Ok(written) => { READBACK_BYTES.fetch_add(written, Relaxed); }
                Err(why) => {
                    tracing::error!(why, backing = key.0, page_idx = key.1, "tile readback failed, retaining VRAM");
                    return false;
                }
            }
            restored = true;
            continue;
        }
        tile.dead.store(true, SeqCst);
        let demoted = if cooldown {
            reg.demote_page_cooldown(key, crate::frame::current(), 30, 3, false)
        } else {
            reg.demote_page(key, mark_host, false)
        };
        let Some((_, aliases)) = demoted else { return true };
        let mark = order_mark();
        for &va in &aliases {
            victory_vulkan::sparse_window::demote_tile(va, GRANULE, tile.slot.memory, mark);
        }
        let ranges: Vec<(u64, u64)> = if fast {
            fast::coalesce_page_ranges(aliases)
        } else {
            aliases.into_iter().map(|va| (va, GRANULE)).collect()
        };
        publish(&reg);
        unprotect(&ranges);
        break ranges;
    };
    drop(_gate);
    if fast {
        fast::bump_skip_epoch();
    }
    if let Some(pool) = POOL.get().cloned() {
        crate::remap::retire(Box::new(TileLease {
            pool,
            slab_id: tile.slot.slab_id,
            slot_idx: tile.slot.slot_idx,
        }));
    }
    match batch.retired.as_mut() {
        Some(all) => all.extend(ranges.iter().map(|&(va, l)| (va, va + l))),
        None => {
            for &(va, l) in &ranges {
                crate::list::heap_roots::on_import_retired(va, va + l);
            }
        }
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

    Some(demote_key(key, true, fast::fast_enabled()))
}

use super::punch::punch_tiles;

pub(super) fn tick() {
    super::super::vram_sparse::drain();
    let Ok(cfg) = config() else { return };
    let fast = fast::fast_enabled();
    let mut punch_candidates = Vec::new();
    let (changed, expired, dead_ranges) = {
        let mut reg = REG.lock();
        let dead = reg.dead(&|t| t.keep.strong_count() == 0 && !t.ready.is_pending());
        let changed = !dead.is_empty();
        let mark = order_mark();
        let mut dead_vas = Vec::new();
        for key in dead {
            let Some(tile) = reg.get(key).map(|e| e.tile.clone()) else { continue };
            let Some(_gate) = tile.gate.try_lock() else { continue };
            tile.dead.store(true, SeqCst);
            if let Some((entry, aliases)) = reg.demote_page(key, false, false) {
                for &va in &aliases {
                    victory_vulkan::sparse_window::enqueue_unbind_after(va, GRANULE, entry.tile.slot.memory, mark);
                }
                if fast {
                    dead_vas.extend(aliases);
                } else {
                    let ranges: Vec<(u64, u64)> = aliases.into_iter().map(|va| (va, GRANULE)).collect();
                    forget(&ranges);
                }
                if let Some(pool) = POOL.get().cloned() {
                    crate::remap::retire(Box::new(TileLease {
                        pool,
                        slab_id: entry.tile.slot.slab_id,
                        slot_idx: entry.tile.slot.slot_idx,
                    }));
                }
            }
        }
        let dead_ranges = if fast && !dead_vas.is_empty() {
            let r = fast::coalesce_page_ranges(dead_vas);
            forget(&r);
            r
        } else {
            Vec::new()
        };
        if super::super::vram_punch::tiles_punch_enabled() {
            for (k, t) in reg.keys_and_tiles() {
                if !t.punched.load(Relaxed) && !t.snapshot_started.load(Relaxed) && t.ready.is_ready()
                    && reg.get(k).is_some_and(|e| e.prot_none) {
                    punch_candidates.push((k, t.clone()));
                }
            }
        }
        let expired = if fast {
            reg.has_expired_cooldown(crate::frame::current())
        } else {
            false
        };
        if changed {
            publish(&reg);
        }
        (changed, expired, dead_ranges)
    };
    if fast && (changed || expired) {
        fast::bump_skip_epoch();
    }
    for (va, l) in dead_ranges {
        crate::list::heap_roots::on_import_retired(va, va + l);
    }

    punch_tiles(&punch_candidates);

    victory_vulkan::budget::refresh();
    if victory_vulkan::budget::current()
        .is_some_and(|s| s.exact && victory_devmem::vram::under_pressure(s.budget, s.usage, cfg.pressure_margin_pct))
    {
        super::batch::evict_coldest(16);
    }
}

pub(super) fn readback_tile_to_fd(key: PageKey, tile: &TileState) -> Result<u64, String> {
    if tile.upload_failed.load(SeqCst) {
        return Err("would overwrite a failed host upload".into());
    }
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
