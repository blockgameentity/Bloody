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

/// Maximum consecutive same-backing runs coalesced into one `promote_batch`.
const MAX_COALESCED_RUNS: usize = 32;

struct BatchRun {
    run: super::super::PhysRun,
    start_va: u64,
    end_va: u64,
}

/// Returns how many additional granules from `(backing, fd, off_start, avail_bytes)` may join
/// the current batch (0 when incompatible, overlapping an earlier run's backing range, or full).
fn coalesce_budget(
    existing: &[(u64, i32, u64, u64)],
    backing: u64,
    fd: i32,
    off_start: u64,
    avail_bytes: u64,
    tiles_so_far: usize,
) -> usize {
    if tiles_so_far >= BATCH_TILES || avail_bytes < GRANULE || off_start % GRANULE != 0 {
        return 0;
    }
    let Some(&(b0, fd0, _, _)) = existing.first() else {
        return ((avail_bytes / GRANULE) as usize).min(BATCH_TILES - tiles_so_far);
    };
    if backing != b0 || fd != fd0 || existing.len() >= MAX_COALESCED_RUNS {
        return 0;
    }
    // Every `PageKey` in a batch must be unique: reject/trim against earlier backing offset ranges.
    let mut max_bytes = (avail_bytes / GRANULE) * GRANULE;
    for &(_, _, es, el) in existing {
        let ee = es.saturating_add(el);
        if off_start >= es && off_start < ee {
            return 0;
        }
        if es > off_start && es < off_start.saturating_add(max_bytes) {
            max_bytes = es - off_start;
        }
    }
    ((max_bytes / GRANULE) as usize).min(BATCH_TILES - tiles_so_far)
}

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

pub(super) fn ensure_span(address: u64, byte_size: u64) {
    let Some((_, geom, _)) = win_info() else { return };
    let _site = super::reglock::scope(super::reglock::Site::KeepWhole);
    // A job thread's batches go through the tile pipe and it waits for their tiles once, after the last (`vram_tiles_kw`).
    let async_scope = super::kw::begin_async();
    let fast = fast::fast_enabled();
    let epoch0 = if fast { fast::skip_epoch() } else { 0 };
    let want = byte_size.max(1);
    let start_page = address & !(GRANULE - 1);
    let end_page = address
        .saturating_add(want.min(MAX_ENSURE_SPAN))
        .saturating_add(GRANULE - 1)
        & !(GRANULE - 1);
    let mut snap = super::PUBLISHED.load();
    if fast
        && fast::skip_cache_hit(start_page, end_page)
        && snap.device_room(address).is_none_or(|r| r < want)
    {
        if let Some(scope) = async_scope {
            scope.finish();
        }
        return;
    }
    let mut at = start_page;
    let mut can_cache = fast;
    let mut retries = 0;
    while at < end_page {
        if let Some(room) = snap.device_room(at) {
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
        let mut batch_runs = smallvec::SmallVec::<[BatchRun; 4]>::new();
        let mut seen_ranges = smallvec::SmallVec::<[(u64, i32, u64, u64); 4]>::new();
        let first_off = run.offset + (at - run.va);
        let first_len = batch_end - at;
        seen_ranges.push((run.backing, run.fd, first_off, first_len));
        let mut total_tiles = (first_len / GRANULE) as usize;
        batch_runs.push(BatchRun { run, start_va: at, end_va: batch_end });
        let mut cursor = batch_end;
        // Coalesce consecutive contiguous-VA runs sharing the same backing and fd (non-overlapping
        // offsets) so scattered backing runs from one pool memfd share one `protect_batch` (`mprotect`)
        // and one `REG` lock pair instead of stalling `mmap_lock` per run.
        if first_off % GRANULE == 0 {
            while cursor < end_page && total_tiles < BATCH_TILES && batch_runs.len() < MAX_COALESCED_RUNS {
                if snap.device_room(cursor).is_some() || !geom.contains_range(cursor, GRANULE) {
                    break;
                }
                let Some(next) = super::super::run_at(cursor) else { break };
                let next_end = next.va.saturating_add(next.len) & !(GRANULE - 1);
                if next.fd < 0 || next_end < cursor + GRANULE {
                    break;
                }
                let next_off = next.offset + (cursor - next.va);
                let avail = end_page.min(next_end) - cursor;
                let take_tiles = coalesce_budget(
                    &seen_ranges,
                    next.backing,
                    next.fd,
                    next_off,
                    avail,
                    total_tiles,
                );
                if take_tiles == 0 {
                    break;
                }
                let take_len = (take_tiles as u64) * GRANULE;
                seen_ranges.push((next.backing, next.fd, next_off, take_len));
                total_tiles += take_tiles;
                let seg_end = cursor + take_len;
                batch_runs.push(BatchRun { run: next, start_va: cursor, end_va: seg_end });
                cursor = seg_end;
            }
        }
        let batch_clock = std::time::Instant::now();
        let (promoted_or_skipped, batch_cacheable) = promote_batch(&batch_runs);
        super::reglock::note_batch(batch_clock.elapsed().as_micros() as u64);
        super::kw::pay_pace();
        if !batch_cacheable {
            can_cache = false;
        }
        snap = super::PUBLISHED.load();
        // 0 = `at` itself was a pending tile, now waited for: look at it again (its alias may
        // still need binding) rather than stepping over it.
        if promoted_or_skipped == 0 && retries < 4 {
            retries += 1;
            continue;
        }
        retries = 0;
        at = at.saturating_add(promoted_or_skipped.max(GRANULE));
    }
    if let Some(scope) = async_scope {
        scope.finish();
    }
    // An unmapped gap can end the walk before we inspect later pages.
    // Never use a negative result for a subspan we did not visit.
    if can_cache && at >= end_page && snap.device_room(address).is_none_or(|r| r < want) {
        fast::skip_cache_insert(start_page, end_page, epoch0);
    }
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
    for seg in batch_runs {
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
    // The alias publish is left to the tile-creation publish when candidates follow (`phase`).
    let mut alias_publish_owed = false;
    // The books' views of the pages that are not tiles yet, asked before `REG` (`VICTORY_VRAM_REG_OUT`; the make phase has
    // the full argument): the scan's use of them is a pre-filter that the make phase checks again, and the answers count only
    // while the skip epoch is the one read before asking (a remap bumps it before its own `REG` section). A page whose
    // address a published span already covers needs none (it is a tile, or an alias add of one).
    let epoch_scan = if fast && phase::reg_out() { fast::skip_epoch() } else { 0 };
    let mut pre_views: Vec<Option<Vec<(u64, u64, u64)>>> = Vec::new();
    if fast && phase::reg_out() {
        let snap = super::PUBLISHED.load();
        let cap = BATCH_TILES * 2;
        let est = batch_runs
            .iter()
            .map(|s| (s.end_va.saturating_sub(s.start_va) / GRANULE) as usize)
            .sum::<usize>()
            .min(cap);
        pre_views.reserve(est);
        for seg in batch_runs {
            let pages = (seg.end_va.saturating_sub(seg.start_va) / GRANULE) as usize;
            for i in 0..pages {
                if pre_views.len() >= cap {
                    break;
                }
                let page_va = seg.start_va + (i as u64) * GRANULE;
                let off = seg.run.offset + (page_va - seg.run.va);
                pre_views.push(
                    (off % GRANULE == 0
                        && geom.contains_range(page_va, GRANULE)
                        && !in_heap(page_va)
                        && !snap.owns_any(page_va, GRANULE))
                    .then(|| views_of(seg.run.backing, off, GRANULE)),
                );
            }
        }
    }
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
        let pre_fresh = !pre_views.is_empty() && fast::skip_epoch() == epoch_scan;
        let mut page_idx = 0usize;
        'runs: for (run_idx, seg) in batch_runs.iter().enumerate() {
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
                let idx = page_idx;
                page_idx += 1;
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
                        && reg.add_alias(key, va)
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
                let views = match pre_views.get_mut(idx).and_then(Option::take) {
                    Some(v) if pre_fresh => v,
                    _ => views_of(seg.run.backing, page_start, GRANULE),
                };
                if views.is_empty() {
                    missing_views = true;
                    va += GRANULE;
                    continue;
                }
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
                cands.push(Candidate { key, page_start, prot_none, run_idx, alias_vas, fd_ref: fd_ref.clone() });
                va += GRANULE;
            }
            walked = va.saturating_sub(start_va);
            if va < seg.end_va {
                all_full = false;
                break 'runs;
            }
        }
        if !alias_adds.is_empty() {
            alias::arm_and_bind(&mut reg, &alias_adds);
            if phase::publish_once() && !cands.is_empty() && wait_tile.is_none() {
                alias_publish_owed = true;
            } else {
                publish_prot(&reg);
            }
        }
        held.end();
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
    let mut failed_protect = smallvec::SmallVec::<[Arc<TileState>; 4]>::new();
    let batch_protect = phase::batch_protect();
    let make_span = phase::Span::begin();
    let make_kw = super::kw::timed(&super::kw::MAKE_US);
    // Before `REG` (`VICTORY_VRAM_REG_OUT`, default on, `=0` = both under the lock as before):
    // (1) The tile slots. `alloc_tile` creates a slab (vkCreateBuffer + vkAllocateMemory of 8 MiB) when the pool is
    //     full, which is milliseconds under the registry lock. A slot belongs to no registry state until `insert_tile`
    //     names it, so taking `min(cands, room)` of them first changes nothing; the unused ones are freed after the
    //     lock (a refused candidate leaves its slot in `spare`). The old loop stopped at the first failed allocation:
    //     `spare` running out stops it at the same place.
    // (2) The candidates' views as the books show them now, for the "alias set did not change across the budget
    //     check" test. The books lock is the title's `XMemMapPhysicalPages` lock, and a title thread holds it across
    //     an `mmap` that can wait behind the address-space convoy: asked under `REG` that wait was a `REG` hold.
    //     The test only needs to see a remap that completed before the insert. The books change before
    //     `remap::memory_remapped` reaches `on_remapped`, which bumps the skip epoch before its `REG` section. So:
    //     read the epoch, ask the books, and under `REG` trust the answer only if the epoch is unchanged. Unchanged: no
    //     `on_remapped` has started since the books were read, so any remap after our read still has its `REG` section
    //     ahead of it and drops what we insert (`drop_views_in`). Changed (or not `fast`): ask again under the lock.
    let out_of_reg = phase::reg_out();
    let epoch0 = if fast && out_of_reg { fast::skip_epoch() } else { 0 };
    let mut fresh: Vec<Vec<(u64, u64, u64)>> = if fast && out_of_reg {
        cands.iter().take(room).map(|c| views_of(c.key.0, c.page_start, GRANULE)).collect()
    } else {
        Vec::new()
    };
    let mut spare: Vec<victory_vulkan::sparse_window::slabs::TileSlot> = Vec::new();
    if out_of_reg {
        for _ in 0..cands.len().min(room) {
            match pool.alloc_tile(q.device(), type_bits) {
                Ok(slot) => spare.push(slot),
                Err(_) => break,
            }
        }
    }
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
        let fresh_ok = !fresh.is_empty() && fast::skip_epoch() == epoch0;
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
                || !alias::views_match(
                    &if fresh_ok { std::mem::take(&mut fresh[i]) } else { views_of(cand.key.0, cand.page_start, GRANULE) },
                    cand.page_start,
                    &cand.alias_vas,
                )
            {
                continue;
            }
            let slot = if out_of_reg {
                let Some(slot) = spare.pop() else { break };
                slot
            } else {
                let Ok(slot) = pool.alloc_tile(q.device(), type_bits) else {
                    break;
                };
                slot
            };
            let tile = Arc::new(TileState {
                slot,
                keep: Arc::downgrade(&batch_runs[cand.run_idx].run.keep),
                fd: cand.fd_ref.clone(),
                ready: super::super::vram_ready::Ready::pending(),
                dead: AtomicBool::new(false),
                gpu_writable: AtomicBool::new(cand.prot_none),
                upload_failed: AtomicBool::new(false),
                punched: AtomicBool::new(false),
                gate: Mutex::new(()),
                snapshot_started: AtomicBool::new(false),
                guest_snapshots: std::sync::atomic::AtomicU32::new(0), born: crate::devmem::issued(), born_frame: now,
            });
            let added = reg.insert_tile(cand.key, tile.clone(), &cand.alias_vas, cand.prot_none);
            reg.set_pending(cand.key, true);
            if !batch_protect && phase::protect_one(cand.prot_none, &added, fast).is_err() {
                phase::fail_tile(&mut reg, cand.key, &tile, now, fast);
                failed_protect.push(tile);
                continue;
            }
            created.push((cand, tile, added));
        }
        if batch_protect && !created.is_empty() {
            // One protect for the batch; a refusal undoes it and each tile goes the old way.
            let all = std::mem::take(&mut created);
            let mut plan = smallvec::SmallVec::<[(&[u64], bool); 32]>::with_capacity(all.len());
            plan.extend(all.iter().map(|(c, _, a)| (a.as_slice(), c.prot_none)));
            let protected = phase::protect_batch(&plan, fast);
            drop(plan);
            if protected {
                created = all;
            } else {
                for (cand, tile, added) in all {
                    if phase::protect_one(cand.prot_none, &added, fast).is_err() {
                        phase::fail_tile(&mut reg, cand.key, &tile, now, fast);
                        failed_protect.push(tile);
                    } else {
                        created.push((cand, tile, added));
                    }
                }
            }
        }
        // Publish pending protected tiles under `REG` before dropping lock so writers (`pread`)
        // wait on `ready` instead of hitting `EFAULT` on newly `PROT_NONE`/`PROT_READ` pages.
        if !created.is_empty() || alias_publish_owed {
            publish_prot(&reg);
        } else {
            super::LIVE.store(reg.len() as u64, Relaxed);
        }
        if alias_publish_owed && !created.is_empty() {
            phase::PUBLISH_SKIPPED.fetch_add(1, Relaxed);
        }
        held.end();
    }
    phase::TILES_MADE.fetch_add(created.len() as u64, Relaxed);
    phase::BATCHES.fetch_add(1, Relaxed);
    make_span.end(&phase::MAKE_WALL, &phase::MAKE_CPU);
    for bad in failed_protect {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_budget_merges_disjoint_same_backing_and_rejects_overlap() {
        let g = GRANULE;
        let base = vec![(1u64, 7i32, 4 * g, 2 * g)];
        // Different backing or fd cannot merge.
        assert_eq!(coalesce_budget(&base, 2, 7, 10 * g, 4 * g, 2), 0);
        assert_eq!(coalesce_budget(&base, 1, 8, 10 * g, 4 * g, 2), 0);
        // Unaligned offset or sub-granule length cannot merge.
        assert_eq!(coalesce_budget(&base, 1, 7, 10 * g + 4096, 4 * g, 2), 0);
        assert_eq!(coalesce_budget(&base, 1, 7, 10 * g, g - 1, 2), 0);
        // Disjoint later range merges in full (capped by remaining BATCH_TILES).
        assert_eq!(coalesce_budget(&base, 1, 7, 10 * g, 4 * g, 2), 4);
        assert_eq!(coalesce_budget(&base, 1, 7, 10 * g, 4 * g, BATCH_TILES - 2), 2);
        // Start inside existing range rejected; earlier range running into existing is trimmed.
        assert_eq!(coalesce_budget(&base, 1, 7, 5 * g, 4 * g, 2), 0);
        assert_eq!(coalesce_budget(&base, 1, 7, 2 * g, 5 * g, 2), 2);
        // Full batch stops coalescing.
        assert_eq!(coalesce_budget(&base, 1, 7, 10 * g, g, BATCH_TILES), 0);
    }
}
