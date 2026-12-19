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
use super::super::vram_sparse::unbind_mark;
use super::{
    ALIAS_BINDS, EVICTED, MAKE, MAX_ENSURE_SPAN, POOL, PROMOTED, REG,
    TileLease, TileState, UPLOAD_BYTES, fast, publish, slab_pool, start_tick, tiles_budget,
    win_info,
};
use crate::devmem::backing::Held;

#[path = "vram_tiles_alias.rs"]
pub(super) mod alias;

/// Maximum tiles uploaded in one GPU command buffer submit (`128 * 64 KiB = 8 MiB`).
const BATCH_TILES: usize = 128;

struct Candidate {
    key: PageKey,
    page_start: u64,
    prot_none: bool,
    alias_vas: Vec<u64>,
    fd_ref: Arc<Held>,
}

enum Precheck {
    NeedsMake,
    Wait(Arc<TileState>, u64),
    Skip(u64, bool),
}

pub(super) fn ensure_span(address: u64, byte_size: u64) {
    let Some((_, geom, _)) = win_info() else { return };
    let fast = fast::fast_enabled();
    let epoch0 = if fast { fast::skip_epoch() } else { 0 };
    let want = byte_size.max(1);
    let start_page = address & !(GRANULE - 1);
    let end_page = address
        .saturating_add(want.min(MAX_ENSURE_SPAN))
        .saturating_add(GRANULE - 1)
        & !(GRANULE - 1);
    let mut at = start_page;
    let mut can_cache = fast;
    let mut retries = 0;
    while at < end_page {
        if let Some(room) = super::PUBLISHED.load().device_room(at) {
            can_cache = false;
            let next = at.saturating_add(room) & !(GRANULE - 1);
            at = next.max(at + GRANULE);
            continue;
        }
        if !geom.contains_range(at, GRANULE) {
            break;
        }
        let found = super::super::run_at(at);
        let run = match found {
            Some(r) if r.fd >= 0 && r.va.saturating_add(r.len) >= at + GRANULE => r,
            other => {
                // A coalesced worker request may contain a speculative import
                // window followed by an independently requested, mapped view.
                // Don't cool down that view without visiting it after a hole.
                if !super::promote::enabled() {
                    break;
                }
                can_cache = false;
                // A hole, or a run we cannot serve: cross it in one ask (`vram_tiles_walk`).
                let run_end = other.map(|r| r.va.saturating_add(r.len));
                at = super::walk::resume_in_books(at, run_end, end_page);
                continue;
            }
        };
        let run_end = run.va.saturating_add(run.len) & !(GRANULE - 1);
        let batch_end = end_page
            .min(run_end)
            .min(at.saturating_add((BATCH_TILES as u64) * GRANULE));
        if batch_end <= at {
            break;
        }
        let (promoted_or_skipped, batch_cacheable) = promote_batch(&run, at, batch_end);
        if !batch_cacheable {
            can_cache = false;
        }
        // 0 = `at` itself was a pending tile, now waited for: look at it again (its alias may
        // still need binding) rather than stepping over it.
        if promoted_or_skipped == 0 && retries < 4 {
            retries += 1;
            continue;
        }
        retries = 0;
        at = at.saturating_add(promoted_or_skipped.max(GRANULE));
    }
    // An unmapped gap can end the walk before we inspect later pages.
    // Never use a negative result for a subspan we did not visit.
    if can_cache && at >= end_page && super::PUBLISHED.load().device_room(address).is_none_or(|r| r < want) {
        fast::skip_cache_insert(start_page, end_page, epoch0);
    }
}

fn fast_precheck(
    run: &super::super::PhysRun,
    geom: &victory_vulkan::sparse_window::Geometry,
    in_heap: &impl Fn(u64) -> bool,
    start_va: u64,
    end_va: u64,
    now: u64,
) -> Precheck {
    let mut reg = REG.lock();
    let mut va = start_va;
    let mut saw_live = false;
    while va < end_va {
        let off = run.offset + (va - run.va);
        if off % GRANULE != 0 || !geom.contains_range(va, GRANULE) {
            break;
        }
        let key: PageKey = (run.backing, off / GRANULE);
        if let Some(e) = reg.get_mut(key) {
            saw_live = true;
            e.last_use = now;
            if e.tile.ready.is_pending() {
                return Precheck::Wait(e.tile.clone(), va.saturating_sub(start_va));
            }
            if reg.owner(va).is_none()
                && geom.contains_range(va, GRANULE)
                && !in_heap(va)
                && !reg.is_va_excluded(va)
                && !super::pin::overlaps_va(va)
            {
                return Precheck::NeedsMake;
            }
            va += GRANULE;
            continue;
        }
        if super::pin::overlaps_va(va) {
            saw_live = true;
            va += GRANULE;
            continue;
        }
        if reg.is_host_or_cooling(key, now)
            || reg.is_view_rejected(key)
            || reg.is_va_excluded(va)
            || in_heap(va)
            || super::written::keep_on_host(va)
        {
            va += GRANULE;
            continue;
        }
        if super::coherent::defer_new(va) {
            // Temporary, so never a negative-cache entry: `saw_live` keeps the walk uncacheable.
            saw_live = true;
            va += GRANULE;
            continue;
        }
        return Precheck::NeedsMake;
    }
    Precheck::Skip(va.saturating_sub(start_va).max(GRANULE), !saw_live && va == end_va)
}

fn promote_batch(run: &super::super::PhysRun, start_va: u64, end_va: u64) -> (u64, bool) {
    let Some(q) = crate::record::shared() else { return (GRANULE, false) };
    let Some((_, geom, type_bits)) = win_info() else { return (GRANULE, false) };
    let Some(pool) = slab_pool() else { return (GRANULE, false) };
    let Some(views_of) = BACKING_VIEWS.get().copied() else { return (GRANULE, false) };
    let fast = fast::fast_enabled();
    let heap_range = crate::list::heap_roots::geometry()
        .map(|(s, c, st)| (s, s.saturating_add(u64::from(c).saturating_mul(st))));
    let in_heap = |va_p: u64| heap_range.is_some_and(|(s, e)| va_p < e && va_p.saturating_add(GRANULE) > s);
    let now = crate::frame::current();
    if fast {
        match fast_precheck(run, &geom, &in_heap, start_va, end_va, now) {
            Precheck::NeedsMake => {}
            Precheck::Wait(t, advanced) => {
                let _ = t.ready.wait();
                return (advanced, false);
            }
            Precheck::Skip(advanced, cacheable) => return (advanced, cacheable),
        }
    }

    let making = MAKE.lock();
    let mut cands = Vec::new();
    let mut wait_tile: Option<Arc<TileState>> = None;
    let mut alias_adds: Vec<(PageKey, u64)> = Vec::new();
    let mut written_demotes: Vec<PageKey> = Vec::new();
    let mut va = start_va;
    let Ok(fd_ref) = Held::of(run) else { return (GRANULE, false) };
    let mut saw_live = false;
    let mut missing_views = false;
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
                saw_live = true;
                e.last_use = now;
                let existing = e.tile.clone();
                if existing.ready.is_pending() {
                    wait_tile = Some(existing);
                    break;
                }
                if super::written::keep_on_host(va) {
                    written_demotes.push(key);
                } else if reg.owner(va).is_none()
                    && geom.contains_range(va, GRANULE)
                    && !in_heap(va)
                    && !reg.is_va_excluded(va)
                    && !super::pin::overlaps_va(va)
                    && reg.add_alias(key, va)
                {
                    alias_adds.push((key, va));
                }
                va += GRANULE;
                continue;
            }
            let blocked = if fast {
                reg.is_host_or_cooling(key, now) || reg.is_view_rejected(key)
            } else {
                reg.is_host(key)
            };
            if super::pin::overlaps_va(va) {
                missing_views = true;
                va += GRANULE;
                continue;
            }
            if blocked || reg.is_va_excluded(va) || in_heap(va) || super::written::keep_on_host(va) {
                va += GRANULE;
                continue;
            }
            if super::coherent::defer_new(va) {
                missing_views = true;
                va += GRANULE;
                continue;
            }
            let views = views_of(run.backing, page_start, GRANULE);
            if views.is_empty() {
                missing_views = true;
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
                if crate::devmem::pool::is_gpu_writable(v_va) {
                    prot_none = true;
                }
                alias_vas.push(va_p);
            }
            if !all_valid || !alias_vas.contains(&va) {
                reg.mark_view_rejected(key);
                va += GRANULE;
                continue;
            }
            if super::pin::overlaps_any(&alias_vas) {
                missing_views = true;
                va += GRANULE;
                continue;
            }
            if super::written::any_on_host(&alias_vas) {
                va += GRANULE;
                continue;
            }
            if super::coherent::any_defer(&alias_vas) {
                missing_views = true;
                va += GRANULE;
                continue;
            }
            cands.push(Candidate { key, page_start, prot_none, alias_vas, fd_ref: fd_ref.clone() });
            va += GRANULE;
        }
        if !alias_adds.is_empty() {
            alias::arm_and_bind(&mut reg, &alias_adds);
            publish(&reg);
        }
    }
    if !written_demotes.is_empty() {
        let d = super::sync::demote_written_keys(&written_demotes);
        if d != 0 {
            super::written::DEMOTED.fetch_add(d, Relaxed);
        }
    }
    if let Some(t) = wait_tile {
        drop(making);
        let _ = t.ready.wait();
        return (va.saturating_sub(start_va), false);
    }
    let walked = va.saturating_sub(start_va).max(GRANULE);
    if cands.is_empty() {
        return (walked, fast && !saw_live && !missing_views && va == end_va);
    }

    let room = ensure_budget_for(cands.len(), pool);
    let mut created: Vec<(Candidate, Arc<TileState>, Vec<u64>)> = Vec::with_capacity(cands.len());
    let mut failed_protect: Vec<Arc<TileState>> = Vec::new();
    {
        let mut reg = REG.lock();
        reg.tick = now;
        for cand in cands.into_iter().take(room) {
            let blocked = if fast {
                reg.is_host_or_cooling(cand.key, now) || reg.is_view_rejected(cand.key)
            } else {
                reg.is_host(cand.key)
            };
            if reg.get(cand.key).is_some()
                || blocked
                || super::written::any_on_host(&cand.alias_vas)
                || super::coherent::any_defer(&cand.alias_vas)
                || super::pin::overlaps_any(&cand.alias_vas)
                || cand.alias_vas.iter().any(|&v| reg.is_va_excluded(v) || reg.owner(v).is_some())
                || !alias::views_match(&views_of(run.backing, cand.page_start, GRANULE), cand.page_start, &cand.alias_vas)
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
                guest_snapshots: std::sync::atomic::AtomicU32::new(0), born: crate::devmem::issued(),
            });
            let added = reg.insert_tile(cand.key, tile.clone(), &cand.alias_vas, cand.prot_none);
            reg.set_pending(cand.key, true);
            let ranges = if fast {
                fast::coalesce_page_ranges(added.clone())
            } else {
                added.iter().map(|&a| (a, GRANULE)).collect()
            };
            let prot_res = if cand.prot_none { protect(&ranges) } else { protect_read(&ranges) };
            if prot_res.is_err() {
                if fast {
                    reg.demote_page_cooldown(cand.key, now, 30, 3, false);
                } else {
                    reg.demote_page(cand.key, true, false);
                }
                tile.ready.set(false);
                failed_protect.push(tile);
                continue;
            }
            created.push((cand, tile, added));
        }
        // Publish pending protected tiles under `REG` before dropping lock so writers (`pread`)
        // wait on `ready` instead of hitting `EFAULT` on newly `PROT_NONE`/`PROT_READ` pages.
        if !created.is_empty() {
            publish(&reg);
        } else {
            super::LIVE.store(reg.len() as u64, Relaxed);
        }
    }
    for bad in failed_protect {
        pool.free_tile(bad.slot.slab_id, bad.slot.slot_idx);
    }
    // The tiles are reserved (pending, published): other makers wait on their `ready`, and
    // pages they do not share need not queue behind this batch's upload and fence wait
    // (`MAKE` held across `init_tiles_batch` made a stamp 750 us on average, `w35-fasttiles`).
    drop(making);
    if created.is_empty() {
        return (walked, false);
    }

    // Read backing views and upload in a single batched GPU submit.
    let fd_raw = fd_ref.fd();
    let (uploaded, copied_bytes) = if fast {
        let items: Vec<_> = created.iter().map(|(c, t, _)| (c.page_start, t.slot)).collect();
        match fast::upload_and_init_batch(q.device(), pool, fd_raw, &items) {
            Some(bytes) => (true, bytes),
            None => (false, 0),
        }
    } else {
        let mut views_keep = Vec::new();
        let mut uploads: Vec<BatchTileUpload<'_>> = Vec::with_capacity(created.len());
        let mut copied_bytes = 0u64;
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
        let ok = uploads.len() == created.len() && pool.init_tiles_batch(q.device(), &uploads).is_ok();
        drop(uploads);
        drop(views_keep);
        (ok, copied_bytes)
    };

    if !uploaded {
        let mut to_free = Vec::with_capacity(created.len());
        {
            let mut reg = REG.lock();
            let mut demoted_vas = Vec::new();
            for (cand, tile, _) in created {
                let demoted = if fast {
                    reg.demote_page_cooldown(cand.key, now, 30, 3, false)
                } else {
                    reg.demote_page(cand.key, true, false)
                };
                if let Some((_, aliases)) = demoted {
                    if fast {
                        demoted_vas.extend(aliases);
                    } else {
                        let ranges: Vec<(u64, u64)> = aliases.into_iter().map(|a| (a, GRANULE)).collect();
                        unprotect(&ranges);
                    }
                }
                tile.ready.set(false);
                to_free.push(tile);
            }
            if fast && !demoted_vas.is_empty() {
                unprotect(&fast::coalesce_page_ranges(demoted_vas));
            }
            publish(&reg);
        }
        for t in to_free {
            pool.free_tile(t.slot.slab_id, t.slot.slot_idx);
        }
        return (walked, false);
    }

    UPLOAD_BYTES.fetch_add(copied_bytes, Relaxed);
    let mut punch_list = Vec::new();
    {
        let mut reg = REG.lock();
        let mut batch_binds = if fast { Vec::with_capacity(created.len()) } else { Vec::new() };
        for (cand, tile, _) in &created {
            if tile.dead.load(SeqCst) {
                tile.ready.set(false);
                continue;
            }
            if let Some(entry) = reg.get(cand.key) {
                for &alias_va in &entry.aliases {
                    let s = tile.slot;
                    if fast {
                        batch_binds.push((alias_va, GRANULE, s.memory, Some(s.memory_type), s.memory_offset));
                    } else {
                        let _ = victory_vulkan::sparse_window::enqueue_bind(
                            q.device(), alias_va, GRANULE, s.memory, Some(s.memory_type), s.memory_offset,
                        );
                    }
                    ALIAS_BINDS.fetch_add(1, Relaxed);
                }
                PROMOTED.fetch_add(1, Relaxed);
                if cand.prot_none && super::super::vram_punch::tiles_punch_enabled() {
                    punch_list.push((cand.key, tile.clone()));
                }
            }
        }
        if fast && !batch_binds.is_empty() {
            let accepted = victory_vulkan::sparse_window::enqueue_binds(q.device(), &batch_binds);
            if accepted != batch_binds.len() {
                tracing::error!(accepted, want = batch_binds.len(), "vram_tiles: sparse_window rejected tile binds");
            }
        }
        for (cand, tile, _) in &created {
            if !tile.dead.load(SeqCst) {
                reg.set_pending(cand.key, false);
                tile.ready.set(true);
            }
        }
        publish(&reg);
        start_tick();
    }
    super::punch::punch_tiles(&punch_list);
    (walked, false)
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
    let fast = fast::fast_enabled();
    let mut reg = REG.lock();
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
        publish(&reg);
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
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    let now = crate::frame::current();
    let reg = REG.lock();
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
