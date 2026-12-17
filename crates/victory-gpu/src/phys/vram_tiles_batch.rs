//! Batched promotion and synchronous LRU eviction for `vram_tiles`.

use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};
use std::sync::atomic::AtomicBool;

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::vram::upload_segments;
use victory_devmem::vram_tiles::PageKey;
use victory_vulkan::sparse_window::slabs::{BatchTileUpload, TILE_SIZE};

use super::super::vram::{BACKING_VIEWS, config};
use super::super::vram_host::{data_ranges, protect, protect_read, unprotect};
use super::super::vram_sparse::order_mark;
use super::{
    ALIAS_BINDS, EVICTED, MAKE, MAX_ENSURE_SPAN, POOL, PROMOTED, REG,
    TileLease, TileState, UPLOAD_BYTES, publish, slab_pool, start_tick, tiles_budget,
    win_info,
};
use crate::devmem::backing::Held;

/// Maximum tiles uploaded in one GPU command buffer submit (`128 * 64 KiB = 8 MiB`).
const BATCH_TILES: usize = 128;

struct Candidate {
    key: PageKey,
    page_start: u64,
    prot_none: bool,
    alias_vas: Vec<u64>,
    fd_ref: Arc<Held>,
}

pub(super) fn ensure_span(address: u64, byte_size: u64) {
    let Some((_, geom, _)) = win_info() else { return };
    let start_page = address & !(GRANULE - 1);
    let end_page = address
        .saturating_add(byte_size.min(MAX_ENSURE_SPAN))
        .saturating_add(GRANULE - 1)
        & !(GRANULE - 1);
    let mut at = start_page;
    while at < end_page {
        if let Some(room) = super::PUBLISHED.load().device_room(at) {
            let next = at.saturating_add(room) & !(GRANULE - 1);
            at = next.max(at + GRANULE);
            continue;
        }
        let Some(run) = super::super::run_at(at) else { break };
        if run.fd < 0 || !geom.contains_range(at, GRANULE) {
            break;
        }
        let run_end = run.va.saturating_add(run.len) & !(GRANULE - 1);
        let batch_end = end_page
            .min(run_end)
            .min(at.saturating_add((BATCH_TILES as u64) * GRANULE));
        if batch_end <= at {
            break;
        }
        let promoted_or_skipped = promote_batch(&run, at, batch_end);
        at = at.saturating_add(promoted_or_skipped.max(GRANULE));
    }
}

fn promote_batch(run: &super::super::PhysRun, start_va: u64, end_va: u64) -> u64 {
    let Some(q) = crate::record::shared() else { return GRANULE };
    let Some((_, geom, type_bits)) = win_info() else { return GRANULE };
    let Some(pool) = slab_pool() else { return GRANULE };
    let Some(views_of) = BACKING_VIEWS.get().copied() else { return GRANULE };

    let heap_range = crate::list::heap_roots::geometry()
        .map(|(s, c, st)| (s, s.saturating_add(u64::from(c).saturating_mul(st))));
    let in_heap = |va_p: u64| {
        heap_range.is_some_and(|(s, e)| va_p < e && va_p.saturating_add(GRANULE) > s)
    };

    let _making = MAKE.lock();

    let mut cands = Vec::new();
    let mut wait_tile: Option<Arc<TileState>> = None;
    let mut alias_adds: Vec<(PageKey, u64, Arc<TileState>, bool)> = Vec::new();
    let mut va = start_va;
    let Ok(fd_ref) = Held::of(run) else { return GRANULE };
    let now = crate::frame::current();
    {
        let mut reg = REG.lock();
        while va < end_va && cands.len() < BATCH_TILES {
            let off = run.offset + (va - run.va);
            if off % GRANULE != 0 || !geom.contains_range(va, GRANULE) {
                break;
            }
            let page_start = off;
            let key: PageKey = (run.backing, page_start / GRANULE);
            if let Some(e) = reg.get_mut(key) {
                e.last_use = now;
                let existing = e.tile.clone();
                let is_prot_none = e.prot_none;
                if existing.ready.is_pending() {
                    wait_tile = Some(existing);
                    break;
                }
                if reg.owner(va).is_none()
                    && geom.contains_range(va, GRANULE)
                    && !in_heap(va)
                    && !reg.is_va_excluded(va)
                    && reg.add_alias(key, va)
                {
                    if crate::devmem::pool::contains(va) {
                        existing.gpu_writable.store(true, SeqCst);
                    }
                    alias_adds.push((key, va, existing, is_prot_none));
                }
                va += GRANULE;
                continue;
            }
            if reg.is_host(key) || reg.is_va_excluded(va) || in_heap(va) {
                va += GRANULE;
                continue;
            }
            let views = views_of(run.backing, page_start, GRANULE);
            if views.is_empty() {
                va += GRANULE;
                continue;
            }
            let mut alias_vas = Vec::with_capacity(views.len());
            let mut all_valid = true;
            let mut prot_none = false;
            for &(v_va, v_len, v_off) in &views {
                let va_p = v_va & !(GRANULE - 1);
                if v_len != GRANULE || v_va != va_p || v_off != page_start
                    || !geom.contains_range(va_p, GRANULE)
                    || in_heap(va_p)
                    || reg.is_va_excluded(va_p)
                {
                    all_valid = false;
                    break;
                }
                if crate::devmem::pool::contains(v_va) {
                    prot_none = true;
                }
                alias_vas.push(va_p);
            }
            if !all_valid || !alias_vas.contains(&va) {
                reg.mark_host(key);
                va += GRANULE;
                continue;
            }
            cands.push(Candidate {
                key,
                page_start,
                prot_none,
                alias_vas,
                fd_ref: fd_ref.clone(),
            });
            va += GRANULE;
        }
        if !alias_adds.is_empty() {
            let mut any_ok = false;
            for (key, alias_va, tile, is_prot_none) in alias_adds {
                let range = [(alias_va, GRANULE)];
                let ok = if is_prot_none {
                    protect(&range).is_ok()
                } else {
                    protect_read(&range).is_ok()
                };
                if ok && tile.ready.is_ready() {
                    let _ = victory_vulkan::sparse_window::enqueue_bind(
                        q.device(),
                        alias_va,
                        GRANULE,
                        tile.slot.memory,
                        Some(tile.slot.memory_type),
                        tile.slot.memory_offset,
                    );
                    ALIAS_BINDS.fetch_add(1, Relaxed);
                    any_ok = true;
                } else {
                    let _ = reg.drop_views_in(alias_va, alias_va + GRANULE);
                    let _ = key;
                }
            }
            if any_ok {
                publish(&reg);
            }
        }
    }
    if let Some(t) = wait_tile {
        drop(_making);
        let _ = t.ready.wait();
        return va.saturating_sub(start_va);
    }

    let walked = va.saturating_sub(start_va).max(GRANULE);
    if cands.is_empty() {
        return walked;
    }

    // Evict cold tiles synchronously if we would exceed `tiles_budget()` or driver VRAM budget.
    let room = ensure_budget_for(cands.len(), pool);

    // Wait for any already-pending tile we might have skipped? Handled above; allocate slots now.
    let mut created: Vec<(Candidate, Arc<TileState>, Vec<u64>)> = Vec::with_capacity(cands.len());
    let mut failed_protect: Vec<Arc<TileState>> = Vec::new();
    {
        let mut reg = REG.lock();
        reg.tick = now;
        for cand in cands.into_iter().take(room) {
            if reg.get(cand.key).is_some()
                || reg.is_host(cand.key)
                || cand.alias_vas.iter().any(|&v| reg.is_va_excluded(v) || reg.owner(v).is_some())
            {
                continue;
            }
            let Ok(slot) = pool.alloc_tile(q.device(), type_bits) else {
                break;
            };
            let tile = Arc::new(TileState {
                slot,
                keep: Arc::downgrade(&run.keep),
                fd: cand.fd_ref.clone(),
                ready: super::super::vram_ready::Ready::pending(),
                dead: AtomicBool::new(false),
                gpu_writable: AtomicBool::new(cand.prot_none),
                upload_failed: AtomicBool::new(false),
                punched: AtomicBool::new(false),
                gate: Mutex::new(()),
                snapshot_started: AtomicBool::new(false),
            });
            let added = reg.insert_tile(cand.key, tile.clone(), &cand.alias_vas, cand.prot_none);
            let ranges: Vec<(u64, u64)> = added.iter().map(|&a| (a, GRANULE)).collect();
            let prot_res = if cand.prot_none {
                protect(&ranges)
            } else {
                protect_read(&ranges)
            };
            if prot_res.is_err() {
                // Protection helpers already rolled back trap counts.
                reg.demote_page(cand.key, true, false);
                tile.ready.set(false);
                failed_protect.push(tile);
                continue;
            }
            created.push((cand, tile, added));
        }
        // A backing writer must wait for even the first pending upload.
        super::LIVE.store(reg.len() as u64, Relaxed);
    }
    for bad in failed_protect {
        pool.free_tile(bad.slot.slab_id, bad.slot.slot_idx);
    }
    if created.is_empty() {
        return walked;
    }

    // Read backing views and upload in a single batched GPU submit.
    let mut views_keep = Vec::new();
    let mut uploads: Vec<BatchTileUpload<'_>> = Vec::with_capacity(created.len());
    let mut copied_bytes = 0u64;
    let fd_raw = fd_ref.fd();
    for (cand, tile, _) in &created {
        let segs = upload_segments(&data_ranges(fd_raw, cand.page_start, TILE_SIZE), cand.page_start, TILE_SIZE);
        if segs.is_empty() {
            uploads.push(BatchTileUpload { slot: tile.slot, data: None });
            continue;
        }
        let page = cand.page_start & !4095;
        let Some(view) = crate::phys::map_view(fd_raw, page, (cand.page_start - page) + TILE_SIZE, 4096) else {
            // A mapping failure is not proof of a hole. Roll back the batch.
            break;
        };
        let ptr = unsafe { view.ptr.add((cand.page_start - page) as usize) };
        views_keep.push(view);
        // SAFETY: `views_keep` stays alive until after `init_tiles_batch` finishes waiting on its fence.
        let slice = unsafe { std::slice::from_raw_parts(ptr, TILE_SIZE as usize) };
        uploads.push(BatchTileUpload { slot: tile.slot, data: Some(slice) });
        copied_bytes += segs.iter().map(|&(_, n)| n).sum::<u64>();
    }

    let uploaded = uploads.len() == created.len() && pool.init_tiles_batch(q.device(), &uploads).is_ok();
    drop(views_keep);

    if !uploaded {
        let mut to_free = Vec::with_capacity(created.len());
        {
            let mut reg = REG.lock();
            for (cand, tile, _) in created {
                if let Some((_, aliases)) = reg.demote_page(cand.key, true, false) {
                    let ranges: Vec<(u64, u64)> = aliases.into_iter().map(|a| (a, GRANULE)).collect();
                    unprotect(&ranges);
                }
                tile.ready.set(false);
                to_free.push(tile);
            }
            publish(&reg);
        }
        for t in to_free {
            pool.free_tile(t.slot.slab_id, t.slot.slot_idx);
        }
        return walked;
    }

    UPLOAD_BYTES.fetch_add(copied_bytes, Relaxed);
    let mut punch_list = Vec::new();
    {
        let reg = REG.lock();
        for (cand, tile, _) in &created {
            if tile.dead.load(SeqCst) {
                tile.ready.set(false);
                continue;
            }
            if let Some(entry) = reg.get(cand.key) {
                for &alias_va in &entry.aliases {
                    let _ = victory_vulkan::sparse_window::enqueue_bind(
                        q.device(),
                        alias_va,
                        GRANULE,
                        tile.slot.memory,
                        Some(tile.slot.memory_type),
                        tile.slot.memory_offset,
                    );
                    ALIAS_BINDS.fetch_add(1, Relaxed);
                }
                PROMOTED.fetch_add(1, Relaxed);
                if cand.prot_none && super::super::vram_punch::tiles_punch_enabled() {
                    punch_list.push((cand.key, tile.clone()));
                }
            }
        }
        publish(&reg);
        start_tick();
    }
    for (_, tile, _) in created {
        tile.ready.set(true);
    }
    super::punch::punch_tiles(&punch_list);
    walked
}

fn ensure_budget_for(want: usize, pool: &victory_vulkan::sparse_window::slabs::TileSlabPool) -> usize {
    let margin = config().map_or(8, |c| c.pressure_margin_pct);
    victory_vulkan::budget::refresh();
    let pressure = victory_vulkan::budget::current()
        .is_some_and(|s| s.exact && victory_devmem::vram::under_pressure(s.budget, s.usage, margin));
    let room = pool.available_tiles(tiles_budget(), pressure);
    if room < want {
        // Do not repeatedly evict a batch for the same outstanding leases.
        let retiring = pool.stats().1.saturating_sub(REG.lock().len());
        if retiring < want - room {
            evict_coldest(want - room - retiring);
        }
        return pool.available_tiles(tiles_budget(), pressure);
    }
    room
}

pub(super) fn evict_coldest(count: usize) {
    let Some(pool) = POOL.get().cloned() else { return };
    let mut reg = REG.lock();
    // Only discard clean host-backed copies. Pool tiles can hold unique GPU
    // writes even after a snapshot or removal of every alias.
    let keys = reg.coldest_n(count, &|t| t.ready.is_ready() && !t.gpu_writable.load(SeqCst));
    let mark = order_mark();
    let mut retired = Vec::new();
    for key in keys {
        let Some(e) = reg.get(key) else { continue };
        let tile = e.tile.clone();
        let Some(_gate) = tile.gate.try_lock() else { continue };
        if e.aliases.iter().any(|&va| crate::devmem::pool::contains(va)) {
            tile.gpu_writable.store(true, SeqCst);
            continue;
        }
        if let Some((_, aliases)) = reg.demote_page(key, false, false) {
            tile.dead.store(true, SeqCst);
            for &va in &aliases {
                victory_vulkan::sparse_window::enqueue_unbind_after(va, GRANULE, tile.slot.memory, mark);
            }
            let ranges: Vec<_> = aliases.into_iter().map(|va| (va, GRANULE)).collect();
            unprotect(&ranges);
            retired.push(TileLease {
                pool: pool.clone(),
                slab_id: tile.slot.slab_id,
                slot_idx: tile.slot.slot_idx,
            });
        }
    }
    if !retired.is_empty() {
        publish(&reg);
    }
    drop(reg);
    EVICTED.fetch_add(retired.len() as u64, Relaxed);
    for lease in retired {
        crate::remap::retire(Box::new(lease));
    }
}
