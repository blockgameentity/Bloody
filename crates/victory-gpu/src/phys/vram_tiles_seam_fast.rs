//! Fast path for `VICTORY_VRAM_TILES_SEAM_WT=1` behind `VICTORY_VRAM_TILES_SEAM_FAST=1` (default off):
//! 1. Single-gate `enter_write`: one `tile.gate` hold across GPU wait, readback, shadow capture and
//!    direct `PROT_NONE -> PROT_READ|PROT_WRITE` (eliminates the lock-gap double fault and stale miscount).
//! 2. Stay-open write-through for `!tile.gpu_writable` pages: `flush_dirty_fast` captures exact deltas
//!    into a single flat buffer per tile, uploads them, updates `shadow` with the **captured bytes**
//!    (`apply_synced`, never re-reading `mem`), and keeps the page `PROT_READ|PROT_WRITE` until
//!    `VICTORY_VRAM_TILES_SEAM_IDLE_FLUSHES` (64) zero-delta flushes or until `gpu_writable` flips on.
//! 3. Immediate gate release for clean stay-open pages (no blocking fault threads across `upload_deltas`).
//! 4. Optional `VICTORY_VRAM_TILES_SEAM_WT_BUDGET` (default `0` = unlimited): yields a `gpu_writable`
//!    seam page to `FaultCooldown` if it exceeds N trapped write faults in 30 frames (never `rare_writes`).

use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};
use std::time::Duration;

use victory_devmem::vram_tiles::PageKey;

use super::super::super::vram_host::{rearm as protect_none, reprotect_read};
use super::super::fault::{self, Outcome};
use super::super::seam_model::FlatDeltas;
use super::super::{POOL, READBACK_BYTES, REG, SNAPSHOT_READS, TileState, fast, publish_prot, readback};
use super::{
    BUDGET, DELTA_BYTES, DELTA_RANGES, FAST_BUDGET_YIELDS, FAST_FLIP_CLOSES, FAST_IDLE_CLOSES,
    FAST_SINGLE_GATE, FAST_STALE_RETRIES, FAST_STAY_OPEN_HITS, FAST_STAY_OPEN_IDLE, FLUSH_TILES,
    FLUSHES, SEAMS, SKIPPED, UPLOAD_FAILED, WRITE_FAULTS, adapt, fault_budget, idle_limit, open_for_write,
    recount, with_mem,
};
use crate::devmem::svc::{self, Phase};

/// Captures `shadow` (if absent) and opens an already-exposed (`!prot_none`) seam page for CPU writes.
/// Caller holds `tile.gate` and `REG`. Returns `true` on success.
fn open_exposed_locked(key: PageKey, tile: &Arc<TileState>, ranges: &[(u64, u64)], gpu_writable: bool) -> bool {
    let began = {
        let mut m = SEAMS.lock();
        let entry = m.entry(key).or_default();
        let newly = if entry.is_dirty() {
            false
        } else {
            let Some(b) = with_mem(tile, key, |mem| entry.begin_write(mem)) else {
                return false;
            };
            b
        };
        entry.set_open(!gpu_writable);
        entry.reset_idle();
        recount(&m);
        newly
    };
    tile.snapshot_started.store(true, SeqCst);
    if let Err(why) = open_for_write(ranges) {
        tracing::warn!(why, backing = key.0, page = key.1, "seam write-through (fast): cannot open the page for writing");
        if began {
            let mut m = SEAMS.lock();
            m.remove(&key);
            recount(&m);
        }
        return false;
    }
    WRITE_FAULTS.fetch_add(1, Relaxed);
    true
}

/// Handles a CPU write fault on a seam (or `rare_writes`-kept) tile under a **single** `tile.gate` hold.
/// `Some(true)` = handled / retry, `None` = fall through to demotion.
pub(super) fn enter_write(key: PageKey, tile: &Arc<TileState>, keep: bool) -> Option<bool> {
    let Some(_gate) = fault::lock_gate(tile) else {
        fault::outcome(Outcome::Gate);
        return Some(true);
    };
    if tile.dead.load(SeqCst) {
        return Some(true);
    }
    let (rearms, prot_none, ranges, gpu_writable) = {
        let mut reg = REG.lock();
        let Some(e) = reg.get(key) else { return Some(true) };
        if !Arc::ptr_eq(&e.tile, tile) {
            return Some(true);
        }
        let ranges = fast::coalesce_page_ranges(e.aliases.iter().copied().collect());
        let rearms = e.rearms;
        let gpu_writable = tile.gpu_writable.load(SeqCst);
        if !e.prot_none {
            // Under V2, a `gpu_writable` seam page exposed to `PROT_READ` by a snapshot will be closed
            // back to `PROT_NONE` on the next flush, so repeated read->write ping-pongs must count.
            if !keep && gpu_writable && adapt::v2_active() && adapt::trapped_exposed(&mut reg, key) {
                return None;
            }
            return if open_exposed_locked(key, tile, &ranges, gpu_writable) {
                if keep {
                    super::super::rare::kept();
                }
                fault::outcome(Outcome::SeamDirty);
                Some(true)
            } else {
                None
            };
        }
        // Before the GPU wait: a page that yields costs this thread the demotion alone.
        if !keep && adapt::enabled() && adapt::trapped(&mut reg, key, false) {
            return None;
        }
        let budget = if adapt::enabled() { 0 } else { fault_budget() };
        if !keep && budget > 0 && BUDGET.lock().record_trapped_write(key, crate::frame::current(), budget) {
            reg.unmark_seam(key);
            FAST_BUDGET_YIELDS.fetch_add(1, Relaxed);
            return None;
        }
        (rearms, true, ranges, gpu_writable)
    };
    debug_assert!(prot_none);
    let issued = crate::devmem::issued();
    if super::super::async_demote::snapshot_needs_readback(tile, issued) {
        super::super::sync::wait_for_tiles(&[(key, tile)]);
        svc::phase(Phase::Readback);
        let written = super::super::sync::readback_tile_to_fd(key, tile);
        svc::phase(Phase::Answer);
        let written = match written {
            Ok(n) => n,
            Err(why) => {
                tracing::warn!(why, backing = key.0, page = key.1, "seam write-through (fast): snapshot readback failed");
                return None;
            }
        };
        READBACK_BYTES.fetch_add(written, Relaxed);
        tile.punched.store(false, SeqCst);
    }

    let mut reg = REG.lock();
    if tile.dead.load(SeqCst) {
        return Some(true);
    }
    let Some(e) = reg.get(key) else { return Some(true) };
    if !Arc::ptr_eq(&e.tile, tile) {
        return Some(true);
    }
    let ranges = if e.aliases.is_empty() { ranges } else { fast::coalesce_page_ranges(e.aliases.iter().copied().collect()) };
    let gpu_writable = tile.gpu_writable.load(SeqCst) || gpu_writable;
    if !e.prot_none {
        // Exposed by another thread while we waited: finish opening RW under the same gate hold.
        return if open_exposed_locked(key, tile, &ranges, gpu_writable) {
            if keep {
                super::super::rare::kept();
            }
            fault::outcome(Outcome::SeamDirty);
            Some(true)
        } else {
            None
        };
    }
    if e.rearms != rearms || (crate::devmem::issued() != issued && !fault::stale_accept(key)) {
        readback::STALE.fetch_add(1, Relaxed);
        FAST_STALE_RETRIES.fetch_add(1, Relaxed);
        if !keep && gpu_writable && adapt::v2_active() {
            adapt::yield_stale(&mut reg, key);
            return None;
        }
        fault::outcome(Outcome::StaleRetry);
        return Some(true);
    }
    fault::exposed(key);
    if !open_exposed_locked(key, tile, &ranges, gpu_writable) {
        return None;
    }
    // `SEAMS` owns closing this page (on flush or idle close); do not mark it in `exposed` for `rearm`.
    reg.set_prot_none(key, false);
    publish_prot(&reg);
    SNAPSHOT_READS.fetch_add(1, Relaxed);
    FAST_SINGLE_GATE.fetch_add(1, Relaxed);
    if keep {
        super::super::rare::kept();
    }
    fault::outcome(Outcome::SeamDirty);
    Some(true)
}

struct PendingUpload<'a> {
    key: PageKey,
    tile: &'a Arc<TileState>,
    deltas: FlatDeltas,
    closing: bool,
}

/// Fast flush: keeps `!gpu_writable` pages `PROT_READ|PROT_WRITE` with `shadow` updated via
/// `apply_synced`, packs deltas flat per tile, and drops gates immediately for clean stay-open pages.
pub(super) fn flush_dirty_fast() {
    let (Some(q), Some(pool)) = (crate::record::shared(), POOL.get()) else { return };
    // `BTreeMap` iteration keeps keys sorted for lock-ordering across tile gates.
    let keys: Vec<PageKey> = SEAMS.lock().iter().filter(|(_, p)| p.is_dirty()).map(|(k, _)| *k).collect();
    let mut tiles: Vec<(PageKey, Arc<TileState>)> = Vec::with_capacity(keys.len());
    for key in keys {
        let tile = REG.lock().get(key).map(|e| e.tile.clone());
        match tile {
            Some(t) => tiles.push((key, t)),
            None => {
                let mut m = SEAMS.lock();
                m.remove(&key);
                recount(&m);
            }
        }
    }
    let idle_max = idle_limit();
    let mut held = Vec::with_capacity(tiles.len());
    let mut pending: Vec<PendingUpload<'_>> = Vec::new();
    let mut closed = false;

    for (key, tile) in &tiles {
        let Some(gate) = tile.gate.try_lock_for(Duration::from_millis(20)) else {
            SKIPPED.fetch_add(1, Relaxed);
            continue;
        };
        if tile.dead.load(SeqCst) {
            let mut m = SEAMS.lock();
            m.remove(key);
            recount(&m);
            continue;
        }
        let (must_close, was_none) = {
            let reg = REG.lock();
            let Some(e) = reg.get(*key) else {
                drop(reg);
                let mut m = SEAMS.lock();
                m.remove(key);
                recount(&m);
                continue;
            };
            (tile.gpu_writable.load(SeqCst) || e.prot_none, e.prot_none)
        };

        if !must_close {
            let cut = {
                let m = SEAMS.lock();
                let Some(page) = m.get(key) else { continue };
                with_mem(tile, *key, |mem| page.capture_deltas(mem))
            };
            let Some(deltas) = cut else {
                SKIPPED.fetch_add(1, Relaxed);
                continue;
            };
            if deltas.is_empty() {
                let close_now = {
                    let mut m = SEAMS.lock();
                    m.get_mut(key).is_some_and(|p| p.note_idle() >= idle_max)
                };
                if !close_now {
                    // Clean stay-open page: release its gate right away, zero mprotect, zero upload.
                    FAST_STAY_OPEN_IDLE.fetch_add(1, Relaxed);
                    continue;
                }
                // Idle limit reached: close under `REG` (re-checking `gpu_writable`/`prot_none` so we never
                // downgrade a page `arm_and_bind` just trapped), then re-scan to catch any racing write.
                let close_ok = {
                    let mut reg = REG.lock();
                    let Some(e) = reg.get(*key) else {
                        drop(reg);
                        let mut m = SEAMS.lock();
                        m.remove(key);
                        recount(&m);
                        continue;
                    };
                    let ranges = fast::coalesce_page_ranges(e.aliases.iter().copied().collect());
                    let none = tile.gpu_writable.load(SeqCst) || e.prot_none;
                    let was_none = e.prot_none;
                    let res = if none { protect_none(&ranges) } else { reprotect_read(&ranges) };
                    if res.is_ok() && none && !was_none && reg.set_prot_none(*key, true) {
                        if let Some(e) = reg.get_mut(*key) {
                            e.rearms = e.rearms.wrapping_add(1);
                        }
                        closed = true;
                    }
                    res
                };
                if let Err(why) = close_ok {
                    tracing::warn!(why, backing = key.0, page = key.1, "seam write-through (fast): cannot close idle page");
                    SKIPPED.fetch_add(1, Relaxed);
                    continue;
                }
                let final_cut = {
                    let m = SEAMS.lock();
                    let Some(page) = m.get(key) else { continue };
                    with_mem(tile, *key, |mem| page.capture_deltas(mem))
                };
                let Some(final_deltas) = final_cut else {
                    SKIPPED.fetch_add(1, Relaxed);
                    continue;
                };
                FAST_IDLE_CLOSES.fetch_add(1, Relaxed);
                if final_deltas.is_empty() {
                    let mut m = SEAMS.lock();
                    m.remove(key);
                    recount(&m);
                    continue;
                }
                held.push(gate);
                pending.push(PendingUpload { key: *key, tile, deltas: final_deltas, closing: true });
                continue;
            }
            held.push(gate);
            pending.push(PendingUpload { key: *key, tile, deltas, closing: false });
            continue;
        }

        // `gpu_writable` or already `prot_none`: must close to `PROT_NONE` before final delta scan.
        let was_open = {
            let mut reg = REG.lock();
            let Some(e) = reg.get(*key) else { continue };
            let ranges = fast::coalesce_page_ranges(e.aliases.iter().copied().collect());
            if let Err(why) = protect_none(&ranges) {
                tracing::warn!(why, backing = key.0, page = key.1, "seam write-through (fast): cannot close page");
                SKIPPED.fetch_add(1, Relaxed);
                continue;
            }
            if !was_none && reg.set_prot_none(*key, true) {
                if let Some(e) = reg.get_mut(*key) {
                    e.rearms = e.rearms.wrapping_add(1);
                }
                closed = true;
            }
            SEAMS.lock().get(key).is_some_and(|p| p.is_open())
        };
        if was_open {
            FAST_FLIP_CLOSES.fetch_add(1, Relaxed);
        }
        let cut = {
            let m = SEAMS.lock();
            let Some(page) = m.get(key) else { continue };
            with_mem(tile, *key, |mem| page.capture_deltas(mem))
        };
        let Some(deltas) = cut else {
            SKIPPED.fetch_add(1, Relaxed);
            continue;
        };
        if deltas.is_empty() {
            let mut m = SEAMS.lock();
            m.remove(key);
            recount(&m);
            continue;
        }
        held.push(gate);
        pending.push(PendingUpload { key: *key, tile, deltas, closing: true });
    }
    if closed {
        publish_prot(&REG.lock());
    }
    if pending.is_empty() {
        return;
    }

    let items: Vec<_> = pending.iter().map(|p| (p.tile.slot, p.deltas.as_items())).collect();
    let bytes: u64 = pending.iter().map(|p| p.deltas.total_bytes()).sum();
    let ranges: u64 = pending.iter().map(|p| p.deltas.ranges.len() as u64).sum();
    match pool.upload_deltas(q.device(), &items) {
        Ok(()) => {
            let mut stay_open_hits = 0u64;
            {
                let mut m = SEAMS.lock();
                for p in &pending {
                    if p.closing {
                        if let Some(mut page) = m.remove(&p.key) {
                            page.synced();
                        }
                    } else if let Some(page) = m.get_mut(&p.key) {
                        page.apply_synced(&p.deltas);
                        stay_open_hits += 1;
                    }
                }
                recount(&m);
            }
            // If `gpu_writable` flipped on during `upload_deltas`, trap the page now (keep shadow for next flush).
            let mut closed_after = false;
            for p in pending.iter().filter(|p| !p.closing) {
                if !p.tile.gpu_writable.load(SeqCst) {
                    continue;
                }
                let mut reg = REG.lock();
                if let Some(e) = reg.get(p.key) {
                    let ranges = fast::coalesce_page_ranges(e.aliases.iter().copied().collect());
                    if protect_none(&ranges).is_ok() {
                        if !e.prot_none && reg.set_prot_none(p.key, true) {
                            if let Some(e) = reg.get_mut(p.key) {
                                e.rearms = e.rearms.wrapping_add(1);
                            }
                            closed_after = true;
                        }
                        if let Some(page) = SEAMS.lock().get_mut(&p.key) {
                            page.set_open(false);
                        }
                        FAST_FLIP_CLOSES.fetch_add(1, Relaxed);
                    }
                }
            }
            if closed_after {
                publish_prot(&REG.lock());
            }
            FLUSHES.fetch_add(1, Relaxed);
            FLUSH_TILES.fetch_add(pending.len() as u64, Relaxed);
            DELTA_BYTES.fetch_add(bytes, Relaxed);
            DELTA_RANGES.fetch_add(ranges, Relaxed);
            FAST_STAY_OPEN_HITS.fetch_add(stay_open_hits, Relaxed);
            super::super::UPLOAD_BYTES.fetch_add(bytes, Relaxed);
        }
        Err(why) => {
            // Shadows stay untouched: the next flush cuts the same deltas again.
            UPLOAD_FAILED.fetch_add(1, Relaxed);
            tracing::error!(why, tiles = pending.len(), "seam write-through (fast): delta upload failed");
        }
    }
    drop(held);
}
