//! Batched promotion and synchronous LRU eviction for `vram_tiles`.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::AtomicBool;

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::vram::upload_segments;
use victory_devmem::vram_tiles::PageKey;
use victory_vulkan::sparse_window::slabs::{BatchTileUpload, TILE_SIZE};

use super::super::vram::BACKING_VIEWS;
use super::super::vram_host::data_ranges_paced as data_ranges;
use super::finish::{Made, finish_batch};
use super::phase;
use super::pipe;
use super::{MAKE, MAX_ENSURE_SPAN, REG, TileState, fast, publish_prot, slab_pool, upload, win_info};
use crate::devmem::backing::Held;

#[path = "vram_tiles_alias.rs"]
pub(super) mod alias;
pub(super) use super::evict::{evict_coldest, first_uncovered_reason};
use super::evict::ensure_budget_for;

/// Maximum tiles uploaded in one GPU command buffer submit (`128 * 64 KiB = 8 MiB`).
const BATCH_TILES: usize = 128;

#[path = "vram_tiles_promote.rs"]
mod walk;
use walk::BatchRun;
pub(super) use walk::ensure_span;

struct Candidate {
    key: PageKey,
    page_start: u64,
    prot_none: bool,
    run_idx: usize,
    alias_vas: smallvec::SmallVec<[u64; 4]>,
    fd_ref: Arc<Held>,
}

enum Precheck {
    NeedsMake,
    Wait(Arc<TileState>, u64),
    Skip(u64, bool),
}

/// Sleeps on a tile another thread is making (`Ready`), the time counted when a `keep_whole` thread does it.
fn wait_pending(t: &TileState) {
    let clock = std::time::Instant::now();
    let _span = crate::critspan::WAIT_TILE_READY.span();
    let _ = t.ready.wait();
    if super::kw::job() {
        super::kw::note(&super::kw::PENDING_WAITS, &super::kw::PENDING_WAIT_US, clock);
    }
}

fn fast_precheck(
    batch_runs: &[BatchRun],
    geom: &victory_vulkan::sparse_window::Geometry,
    in_heap: &impl Fn(u64) -> bool,
    now: u64,
) -> Precheck {
    let mut reg = REG.lock_for(super::remap_fast::Inflight::None);
    super::remap_fast::drain_pending_clear_rejected(&mut reg);
    let start_va = batch_runs[0].start_va;
    let mut saw_live = false;
    let mut walked = 0u64;
    let mut all_full = true;
    let mut prev_end: Option<u64> = None;
    for seg in batch_runs {
        if super::smooth::has_va_gap(prev_end, seg.start_va) {
            saw_live = true;
        }
        let mut va = seg.start_va;
        while va < seg.end_va {
            let off = seg.run.offset + (va - seg.run.va);
            if off % GRANULE != 0 || !geom.contains_range(va, GRANULE) {
                all_full = false;
                break;
            }
            let key: PageKey = (seg.run.backing, off / GRANULE);
            if let Some(e) = reg.get_mut(key) {
                saw_live = true;
                e.last_use = now;
                if e.tile.ready.is_pending() {
                    return Precheck::Wait(e.tile.clone(), va.saturating_sub(start_va));
                }
                if reg.owner(va).is_none()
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
            if super::mixedq::cooling(&reg, key, now)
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
        walked = va.saturating_sub(start_va);
        prev_end = Some(seg.end_va);
        if !all_full {
            break;
        }
    }
    Precheck::Skip(walked.max(GRANULE), !saw_live && all_full)
}

fn promote_batch(batch_runs: &[BatchRun]) -> (u64, bool) {
    let first = &batch_runs[0].run;
    let start_va = batch_runs[0].start_va;
    let Some(q) = crate::record::shared() else { return (GRANULE, false) };
    let Some((_, geom, type_bits)) = win_info() else { return (GRANULE, false) };
    let Some(pool) = slab_pool() else { return (GRANULE, false) };
    let Some(views_of) = BACKING_VIEWS.get().copied() else { return (GRANULE, false) };
    let fast = fast::fast_enabled();
    let heap_range = crate::list::heap_roots::geometry()
        .map(|(s, c, st)| (s, s.saturating_add(u64::from(c).saturating_mul(st))));
    let in_heap = |va_p: u64| heap_range.is_some_and(|(s, e)| va_p < e && va_p.saturating_add(GRANULE) > s);
    let now = crate::frame::current();
    let scan = phase::Span::begin();
    if fast {
        match fast_precheck(batch_runs, &geom, &in_heap, now) {
            Precheck::NeedsMake => {}
            Precheck::Wait(t, advanced) => {
                scan.end(&phase::SCAN_WALL, &phase::SCAN_CPU);
                wait_pending(&t);
                return (advanced, false);
            }
            Precheck::Skip(advanced, cacheable) => {
                scan.end(&phase::SCAN_WALL, &phase::SCAN_CPU);
                return (advanced, cacheable);
            }
        }
    }

    let making = phase::timed_lock(&MAKE, &phase::MAKE_WAIT_WALL);
    let mut cands = Vec::new();
    let mut wait_tile: Option<Arc<TileState>> = None;
    let mut alias_adds = smallvec::SmallVec::<[(PageKey, u64); 8]>::new();
    let mut written_demotes = smallvec::SmallVec::<[PageKey; 8]>::new();
    let Ok(fd_ref) = Held::of(first) else { return (GRANULE, false) };
    let mut saw_live = false;
    let mut missing_views = false;
    let mut walked = 0u64;
    let mut all_full = true;
    // The scan is speculative. Recheck each selected view under the VA reservation.
    let epoch_scan = fast::skip_epoch();
    let mut pre_views = Vec::with_capacity(BATCH_TILES);
    let snap = super::PUBLISHED.load();
    for seg in batch_runs {
        for va in (seg.start_va..seg.end_va).step_by(GRANULE as usize) {
            let off = seg.run.offset + (va - seg.run.va);
            pre_views.push((off % GRANULE == 0 && !snap.owns_any(va, GRANULE))
                .then(|| views_of(seg.run.backing, off, GRANULE)));
        }
    }
    drop(snap);
    {
        let mut reg = REG.lock_counting_for(
            Some(&phase::REG_WAIT_WALL),
            super::remap_fast::Inflight::Range {
                va_lo: start_va,
                va_hi: batch_runs.last().map_or(start_va, |r| r.end_va),
                backing: first.backing,
            },
        );
        super::remap_fast::drain_pending_clear_rejected(&mut reg);
        let held = phase::Held::now();
        let mut pre_views = pre_views.into_iter();
        let mut prev_end: Option<u64> = None;
        'runs: for (run_idx, seg) in batch_runs.iter().enumerate() {
            if super::smooth::has_va_gap(prev_end, seg.start_va) {
                saw_live = true;
            }
            let mut va = seg.start_va;
            while va < seg.end_va && cands.len() < BATCH_TILES {
                let off = seg.run.offset + (va - seg.run.va);
                if off % GRANULE != 0 || !geom.contains_range(va, GRANULE) {
                    all_full = false;
                    walked = va.saturating_sub(start_va);
                    break 'runs;
                }
                let page_start = off;
                let key: PageKey = (seg.run.backing, page_start / GRANULE);
                let views = pre_views.next().expect("one view list per scanned page");
                if let Some(e) = reg.get_mut(key) {
                    saw_live = true;
                    e.last_use = now;
                    let existing = e.tile.clone();
                    if existing.ready.is_pending() {
                        wait_tile = Some(existing);
                        all_full = false;
                        walked = va.saturating_sub(start_va);
                        break 'runs;
                    }
                    if super::written::keep_on_host(va) {
                        written_demotes.push(key);
                    } else if reg.owner(va).is_none()
                        && !in_heap(va)
                        && !reg.is_va_excluded(va)
                        && !super::pin::overlaps_va(va)
                        && views.is_some()
                    {
                        alias_adds.push((key, va));
                    }
                    va += GRANULE;
                    continue;
                }
                let blocked = if fast {
                    super::mixedq::cooling(&reg, key, now) || reg.is_view_rejected(key)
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
                let Some(views) = views.filter(|v| !v.is_empty()) else {
                    missing_views = true;
                    va += GRANULE;
                    continue;
                };
                let mut alias_vas = smallvec::SmallVec::<[u64; 4]>::with_capacity(views.len());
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
                    if fast && fast::skip_epoch() == epoch_scan {
                        reg.mark_view_rejected(key);
                    } else {
                        missing_views = true;
                    }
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
                cands.push(Candidate { key, page_start, prot_none, run_idx, alias_vas, fd_ref: fd_ref.clone() });
                va += GRANULE;
            }
            walked = va.saturating_sub(start_va);
            prev_end = Some(seg.end_va);
            if va < seg.end_va {
                all_full = false;
                break 'runs;
            }
        }
        held.end();
    }
    if !alias_adds.is_empty() {
        phase::add_live_aliases(&alias_adds);
    }
    scan.end(&phase::SCAN_WALL, &phase::SCAN_CPU);
    if !written_demotes.is_empty() {
        let d = super::sync::demote_written_keys(&written_demotes);
        if d != 0 {
            super::written::DEMOTED.fetch_add(d, Relaxed);
        }
    }
    if let Some(t) = wait_tile {
        drop(making);
        wait_pending(&t);
        return (walked, false);
    }
    let walked = walked.max(GRANULE);
    if cands.is_empty() {
        return (walked, fast && !saw_live && !missing_views && all_full);
    }

    let budget_span = phase::Span::begin();
    let budget_kw = super::kw::timed(&super::kw::BUDGET_US);
    let room = ensure_budget_for(cands.len(), pool);
    drop(budget_kw);
    budget_span.end(&phase::BUDGET_WALL, &phase::BUDGET_CPU);
    let mut created: Vec<(Candidate, Arc<TileState>, Vec<u64>)> = Vec::with_capacity(cands.len());
    let mut failed_protect = smallvec::SmallVec::<[(PageKey, Arc<TileState>); 4]>::new();
    let batch_protect = phase::batch_protect();
    let make_span = phase::Span::begin();
    let make_kw = super::kw::timed(&super::kw::MAKE_US);
    let mut spare = Vec::with_capacity(room.min(cands.len()));
    for _ in 0..cands.len().min(room) {
        let Ok(slot) = pool.alloc_tile(q.device(), type_bits) else { break };
        spare.push(slot);
    }
    let room = spare.len();
    // Reserve before the final books read, including the first tile (LIVE == 0).
    let protection = phase::Protection::begin(
        cands.iter().take(room).flat_map(|c| c.alias_vas.iter().copied()).collect(),
    );
    let fresh: Vec<_> = cands.iter().take(room)
        .map(|c| views_of(c.key.0, c.page_start, GRANULE)).collect();
    let (make_lo, make_hi) = cands
        .iter()
        .take(room)
        .flat_map(|c| c.alias_vas.iter().copied())
        .fold((u64::MAX, 0u64), |(lo, hi), v| {
            let p = v & !(GRANULE - 1);
            (lo.min(p), hi.max(p.saturating_add(GRANULE)))
        });
    let make_inflight = if make_lo < make_hi {
        super::remap_fast::Inflight::Range { va_lo: make_lo, va_hi: make_hi, backing: first.backing }
    } else {
        super::remap_fast::Inflight::None
    };
    {
        let mut reg = REG.lock_counting_for(Some(&phase::REG_WAIT_WALL), make_inflight);
        super::remap_fast::drain_pending_clear_rejected(&mut reg);
        let held = phase::Held::now();
        reg.tick = now;
        for (i, cand) in cands.into_iter().take(room).enumerate() {
            if reg.get(cand.key).is_some()
                || (if fast {
                    super::mixedq::cooling(&reg, cand.key, now) || reg.is_view_rejected(cand.key)
                } else {
                    reg.is_host(cand.key)
                })
                || super::written::any_on_host(&cand.alias_vas)
                || super::coherent::any_defer(&cand.alias_vas)
                || super::pin::overlaps_any(&cand.alias_vas)
                || cand.alias_vas.iter().any(|&v| reg.is_va_excluded(v) || reg.owner(v).is_some())
                || !alias::views_match(&fresh[i], cand.page_start, &cand.alias_vas)
            {
                continue;
            }
            let Some(slot) = spare.pop() else { break };
            let tile = Arc::new(TileState {
                slot,
                keep: Arc::downgrade(&batch_runs[cand.run_idx].run.keep),
                fd: cand.fd_ref.clone(),
                ready: super::super::vram_ready::Ready::pending(),
                dead: AtomicBool::new(false),
                gpu_writable: AtomicBool::new(cand.prot_none),
                wrote: AtomicBool::new(false),
                upload_failed: AtomicBool::new(false),
                punched: AtomicBool::new(false),
                gate: Mutex::new(()),
                snapshot_started: AtomicBool::new(false),
                guest_snapshots: std::sync::atomic::AtomicU32::new(0), born: crate::devmem::issued(), born_frame: now,
            });
            let added = reg.insert_tile(cand.key, tile.clone(), &cand.alias_vas, cand.prot_none);
            reg.set_pending(cand.key, true);
            created.push((cand, tile, added));
        }
        protection.publish_then(reg, !created.is_empty(), held, || {
            let mut plan = smallvec::SmallVec::<[(&[u64], bool); 32]>::with_capacity(created.len());
            plan.extend(created.iter().map(|(c, _, a)| (a.as_slice(), c.prot_none)));
            let merged = batch_protect && !plan.is_empty() && phase::protect_batch(&plan, fast);
            drop(plan);
            if !merged {
                created.retain(|(cand, tile, added)| {
                    if phase::protect_one(cand.prot_none, added, fast).is_ok() {
                        return true;
                    }
                    failed_protect.push((cand.key, tile.clone()));
                    false
                });
            }
            if !failed_protect.is_empty() {
                let mut reg = REG.lock_for(super::remap_fast::Inflight::None);
                for (key, tile) in &failed_protect {
                    phase::fail_tile(&mut reg, *key, tile, now, fast);
                }
                publish_prot(&reg);
            }
        });
    }
    phase::TILES_MADE.fetch_add(created.len() as u64, Relaxed);
    phase::BATCHES.fetch_add(1, Relaxed);
    make_span.end(&phase::MAKE_WALL, &phase::MAKE_CPU);
    for (_, bad) in failed_protect {
        pool.free_tile(bad.slot.slab_id, bad.slot.slot_idx);
    }
    for unused in spare {
        pool.free_tile(unused.slab_id, unused.slot_idx);
    }
    // The tiles are reserved (pending, published): other makers wait on their `ready`, and
    // pages they do not share need not queue behind this batch's upload and fence wait
    // (`MAKE` held across `init_tiles_batch` made a stamp 750 us on average, `w35-fasttiles`).
    drop(making);
    drop(make_kw);
    if created.is_empty() {
        return (walked, false);
    }

    let made: Vec<Made> =
        created.iter().map(|(c, t, _)| Made { key: c.key, prot_none: c.prot_none, tile: t.clone() }).collect();
    let device = q.device();

    // Read backing views and upload in a single batched GPU submit.
    let upload_span = phase::Span::begin();
    let upload_kw = super::kw::timed(&super::kw::UPLOAD_US);
    let fd_raw = fd_ref.fd();
    if fast && pipe::active() {
        // Pipelined: submit the copies to the tile-copy queue and go on; `vram-finish` binds the tiles
        // once the fence signalled (`vram_tiles_pipe`). The bytes are in staging before this returns.
        let mut items: Vec<_> = created.iter().map(|(c, t, _)| (c.page_start, t.slot)).collect();
        if batch_runs.len() > 1 {
            items.sort_unstable_by_key(|&(ps, _)| ps);
        }
        let sent = upload::upload_and_init_batch_with(device, pool, fd_raw, &items, |dev, uploads| {
            pool.submit_tiles_async(dev, uploads)
        });
        upload_span.end(&phase::UPLOAD_WALL, &phase::UPLOAD_CPU);
        drop(upload_kw);
        drop(created);
        match sent {
            Some((pending, copied)) => {
                let n = made.len();
                if super::kw::job() {
                    super::kw::ASYNC_BATCHES.fetch_add(1, Relaxed);
                }
                super::kw::note_made(made.iter().map(|m| m.tile.clone()));
                let finisher_made = made;
                pipe::submit(n, pipe::Job {
                    wait: Box::new(move || pending.wait().is_ok()),
                    finish: Box::new(move |ok| finish_batch(finisher_made, ok, copied, pool, device, now, fast)),
                });
            }
            None => finish_batch(made, false, 0, pool, device, now, fast),
        }
        return (walked, false);
    }
    let (uploaded, copied_bytes) = if fast {
        let mut items: Vec<_> = created.iter().map(|(c, t, _)| (c.page_start, t.slot)).collect();
        if batch_runs.len() > 1 {
            items.sort_unstable_by_key(|&(ps, _)| ps);
        }
        match upload::upload_and_init_batch(device, pool, fd_raw, &items) {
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
        let ok = uploads.len() == created.len() && pool.init_tiles_batch(device, &uploads).is_ok();
        drop(uploads);
        drop(views_keep);
        (ok, copied_bytes)
    };
    upload_span.end(&phase::UPLOAD_WALL, &phase::UPLOAD_CPU);
    drop(upload_kw);
    drop(created);
    let finish_kw = super::kw::timed(&super::kw::FINISH_US);
    if super::kw::job() {
        super::kw::SYNC_BATCHES.fetch_add(1, Relaxed);
    }
    finish_batch(made, uploaded, copied_bytes, pool, device, now, fast);
    drop(finish_kw);
    (walked, false)
}
