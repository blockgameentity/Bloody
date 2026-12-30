//! Remap, CPU write-back, CPU fault demotion/snapshot, punching, and pressure eviction for `vram_tiles`.

use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};

use victory_devmem::GRANULE;
use victory_devmem::park::Fault;
use victory_devmem::vram_tiles::PageKey;
use victory_vulkan::sparse_window::slabs::TILE_SIZE;

use super::super::vram::config;
use super::super::vram_fault::{place_of, stack_frames, thread_name};
use super::super::vram_host::{forget, reprotect_read};
use super::super::vram_sparse::unbind_mark;
use super::fault::{self, Outcome};
use crate::devmem::svc::{self, Phase};
use super::demote::{DemotePolicy, demote_key, demote_keys_batch};
use super::readback::{self, readback_tiles_to_fd, write_back};
use super::{
    LIVE, LOG_FIRST, LOGGED, POOL, READBACK_BYTES, REG, SNAPSHOT_READS, TileLease, TileState, UPLOAD_BYTES,
    enabled, fast, publish_prot, win_info,
};

pub(super) fn on_remapped(start: u64, len: u64) {
    let _tag = super::reglock::tag(super::reglock::Site::Remap);
    let fast = fast::fast_enabled();
    if fast {
        fast::bump_skip_epoch();
    }
    victory_vulkan::sparse_window::forget_host(start, len);
    let rebound = super::hostbind::on_remapped(start, len);
    if !rebound.is_empty() {
        crate::list::heap_roots::on_imports_retired(&rebound);
    }
    // A view can be rejected before the first successful tile promotion.
    if !enabled() {
        return;
    }
    let remap = super::phase::remapping(start, len);
    if LIVE.load(Relaxed) == 0 {
        if fast && super::remap_fast::enabled() {
            if super::remap_fast::has_rejected() {
                super::remap_fast::defer_clear_rejected();
            }
            super::remap_fast::ZERO_LIVE_SKIPS.fetch_add(1, Relaxed);
            return;
        }
        if !REG.lock_for(super::remap_fast::Inflight::None).has_rejected_views() {
            return;
        }
    }
    let end = start.saturating_add(len);
    let lo = start & !(GRANULE - 1);
    let hi = end.saturating_add(GRANULE - 1) & !(GRANULE - 1);
    if fast && super::remap_fast::try_skip_remap(lo, hi, super::super::run_at) {
        fast::bump_skip_epoch();
        return;
    }
    let Some((_, geom, _)) = win_info() else { return };
    let heap_range = crate::list::heap_roots::geometry()
        .map(|(s, c, st)| (s, s.saturating_add(u64::from(c).saturating_mul(st))));
    let in_heap = |va: u64| heap_range.is_some_and(|(s, e)| va < e && va.saturating_add(GRANULE) > s);

    // Read the books without REG. A later overlapping notification waits
    // on this reservation and will correct the registry in turn.
    let mut runs = Vec::new();
    let mut at = lo;
    while at < hi {
        let Some(run) = super::super::run_at(at) else {
            at += GRANULE;
            continue;
        };
        let end = run.va.saturating_add(run.len).min(hi);
        runs.push((at, end, run));
        at = (end.saturating_add(GRANULE - 1) & !(GRANULE - 1)).max(at + GRANULE);
    }
    let (dropped_ranges, reopen, written_demotes, viewed_demotes) = {
        let mut reg = REG.lock();
        super::remap_fast::drain_pending_clear_rejected(&mut reg);
        let mark = unbind_mark();
        for (va, key) in reg.views_in(lo, hi) {
            super::hostview::dropping(&reg, va, key);
            if let Some(e) = reg.get(key) {
                victory_vulkan::sparse_window::enqueue_unbind_after(va, GRANULE, e.tile.slot.memory, mark);
            }
        }
        let dropped = reg.drop_views_in(start, end);
        let mut changed = !dropped.is_empty();
        let mut reopen = Vec::new();
        if fast {
            reg.clear_rejected_views();
        }
        let mut remapped_adds: Vec<(PageKey, u64)> = Vec::new();
        let (mut written_demotes, mut viewed_demotes): (Vec<PageKey>, Vec<PageKey>) = (Vec::new(), Vec::new());
        for &(mut at, run_end, ref run) in &runs {
            let first_page = (run.offset + (at - run.va)) / GRANULE;
            let last_page = (run.offset + (run_end.max(at + 1) - 1 - run.va)) / GRANULE;
            if !reg.has_tiles_in(run.backing, first_page, last_page + 1) {
                continue;
            }
            while at < run_end {
                let off = run.offset + (at - run.va);
                let key = (run.backing, off / GRANULE);
                if let Some(e) = reg.get(key) {
                    let tile = e.tile.clone();
                    if super::written::keep_on_host(at) {
                        written_demotes.push(key);
                    } else if super::hostview::alias_refused(&reg, key, at) {
                        viewed_demotes.push(key);
                    } else if geom.contains_range(at, GRANULE)
                        && !in_heap(at)
                        && !reg.is_va_excluded(at)
                        && !super::pin::overlaps_va(at)
                        && tile.ready.is_ready()
                        // Going home: its pages open with `REG` free, and nobody would open a view added now.
                        && !tile.dead.load(SeqCst)
                        && reg.add_alias(key, at)
                    {
                        changed = true;
                        remapped_adds.push((key, at));
                    }
                }
                at += GRANULE;
            }
        }
        if !remapped_adds.is_empty() {
            super::batch::alias::arm_and_bind(&mut reg, &remapped_adds);
        }
        if changed {
            publish_prot(&reg);
        }
        // mmap precedes notification. A protect already in flight could
        // have landed on the replacement. Restore only complete physical
        // pages that weren't rearmed, never a placeholder or a new owner.
        reopen.extend(dropped.iter().copied().filter(|&va| reg.owner(va).is_none()));
        (fast::coalesce_page_ranges(dropped), reopen, written_demotes, viewed_demotes)
    };
    super::phase::reopen_mapped(reopen);
    forget(&dropped_ranges);
    drop(remap);
    super::hostview::alias_demotes(&viewed_demotes);
    super::written::DEMOTED.fetch_add(demote_written_keys(&written_demotes), Relaxed);
    if fast {
        fast::bump_skip_epoch();
    }
    if !dropped_ranges.is_empty() {
        let ranges: Vec<(u64, u64)> = dropped_ranges.into_iter().map(|(va, l)| (va, va + l)).collect();
        crate::list::heap_roots::on_imports_retired(&ranges);
    }
}

pub(super) fn on_backing_written(backing: u64, offset: u64, len: u64) {
    let _tag = super::reglock::tag(super::reglock::Site::BackingWrite);
    if !enabled() || LIVE.load(Relaxed) == 0 {
        return;
    }
    if super::remap_fast::filter::skip_backing_write(backing, offset, len) {
        return;
    }
    let Some(q) = crate::record::shared() else { return };
    let Some(pool) = POOL.get() else { return };
    loop {
        let hits: Vec<(PageKey, u64, u64, Arc<TileState>)> = {
            let reg = REG.lock_for(super::remap_fast::Inflight::None);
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
            let sent = crate::phys::backing_io::read_with(tile.fd.fd(), at, n, |bytes| {
                if pool.upload_range(q.device(), &tile.slot, in_tile_off, bytes).is_ok() {
                    UPLOAD_BYTES.fetch_add(n, Relaxed);
                    super::seam::resync(key, in_tile_off, bytes);
                    if in_tile_off == 0 && n == GRANULE {
                        tile.upload_failed.store(false, SeqCst);
                    }
                    true
                } else {
                    false
                }
            });
            if sent == Some(true) {
                continue;
            }
            // The backing may now hold newer bytes than VRAM. A partial
            // success later cannot prove that the entire tile is coherent.
            tile.upload_failed.store(true, SeqCst);
            tracing::error!(backing, page = key.1, "tile backing upload failed");
        }
        return;
    }
}

/// Waits for the GPU work that may have written the tiles of `items` (`vram_tiles_wait`; a key no longer in
/// the book waits for everything issued since its tile was made).
pub(super) fn wait_for_tiles(items: &[(PageKey, &Arc<TileState>)]) {
    use super::super::vram_tiles_wait::{Tile, wait_tiles};
    let owned: Vec<(super::super::vram_tiles_wait::Lanes, Vec<u64>)> = {
        let reg = REG.lock_for(super::remap_fast::Inflight::None);
        items.iter().map(|(k, t)| (t.born, reg.get(*k).map(|e| e.aliases.iter().copied().collect()).unwrap_or_default())).collect()
    };
    let tiles: Vec<Tile<'_>> = owned.iter().map(|(born, vas)| Tile { born: *born, vas }).collect();
    wait_tiles(&tiles);
}

/// Snapshots a `PROT_NONE` tile back to host memfd and downgrades all live views to `PROT_READ`
/// so future CPU reads succeed without trapping (keeping the tile in VRAM until CPU write).
/// Lock order: `tile.gate` -> `REG`.
pub(super) fn snapshot_tile_to_read(key: PageKey, tile: &Arc<TileState>) -> Result<bool, String> {
    snapshot_tile_to_read_status(key, tile).map(|s| s != super::async_demote::SnapshotOutcome::Skipped)
}

pub(super) fn snapshot_tile_to_read_status(key: PageKey, tile: &Arc<TileState>) -> Result<super::async_demote::SnapshotOutcome, String> {
    use super::async_demote::SnapshotOutcome;
    let fast_v2_on = super::super::vram_tiles_wait::fast_v2_enabled();
    let (v2_vas, v2_needs_readback, issued, _gate) = if fast_v2_on {
        let Some(prep) = super::demote::fast_v2::prepare_snapshot(key, tile) else {
            if !tile.dead.load(SeqCst) {
                fault::outcome(Outcome::Gate);
            }
            return Ok(SnapshotOutcome::Skipped);
        };
        (prep.vas, prep.needs_readback, prep.issued_anchor, prep.gate)
    } else {
        let pre_waited = super::pool_fast::pre_wait_snapshot(key, tile);
        // A service thread waits for the gate only so long (`None`: busy, the access faults again).
        let Some(gate) = fault::lock_gate(tile) else {
            fault::outcome(Outcome::Gate);
            return Ok(SnapshotOutcome::Skipped);
        };
        if tile.dead.load(SeqCst) { return Ok(SnapshotOutcome::Skipped); }
        let issued = crate::devmem::issued();
        if super::async_demote::snapshot_needs_readback(tile, issued)
            && !super::pool_fast::wait_covered(pre_waited, issued)
        {
            wait_for_tiles(&[(key, tile)]);
        }
        (Vec::new(), super::async_demote::snapshot_needs_readback(tile, issued), issued, gate)
    };
    if tile.dead.load(SeqCst) { return Ok(SnapshotOutcome::Skipped); }
    let rearms = REG.lock_for(super::remap_fast::Inflight::None).get(key).map(|e| e.rearms);
    if v2_needs_readback {
        svc::phase(Phase::Readback);
        let written = readback_tile_to_fd(key, tile);
        svc::phase(Phase::Answer);
        let written = written?;
        READBACK_BYTES.fetch_add(written, Relaxed);
        tile.punched.store(false, SeqCst);
    }
    let accept_now = if !v2_needs_readback && fast_v2_on {
        !tile.gpu_writable.load(SeqCst) && !tile.wrote.load(SeqCst) && !tile.punched.load(SeqCst)
    } else if fast_v2_on {
        super::demote::fast_v2::snapshot_accept(key, &v2_vas, issued)
    } else {
        crate::devmem::issued() == issued || fault::stale_accept(key)
    };
    if super::smooth::enabled() {
        let accept = accept_now;
        let fast_on = fast::fast_enabled();
        return super::smooth::run_booked_outside_reg(
            |reg| {
                if tile.dead.load(SeqCst) { return Err(Ok(SnapshotOutcome::Skipped)); }
                let Some(entry) = reg.get(key) else { return Err(Ok(SnapshotOutcome::Skipped)); };
                if !(entry.prot_none && Some(entry.rearms) == rearms && accept) {
                    readback::STALE.fetch_add(1, Relaxed);
                    fault::outcome(Outcome::StaleRetry);
                    return Err(Ok(SnapshotOutcome::StaleRetry));
                }
                let ranges: Vec<(u64, u64)> = if fast_on {
                    fast::coalesce_page_ranges(entry.aliases.iter().copied().collect())
                } else {
                    entry.aliases.iter().map(|&va| (va, GRANULE)).collect()
                };
                if ranges.is_empty() {
                    reg.set_prot_none(key, false);
                    reg.mark_exposed(key);
                    super::snapshots::note();
                    publish_prot(reg);
                    SNAPSHOT_READS.fetch_add(1, Relaxed);
                    fault::exposed(key);
                    fault::outcome(Outcome::Snapshot);
                    return Err(Ok(SnapshotOutcome::Exposed));
                }
                Ok((ranges, ()))
            },
            |_, _| tile.snapshot_started.store(true, SeqCst),
            |ranges| reprotect_read(ranges),
            |reg, _, res| {
                res?;
                if !tile.dead.load(SeqCst)
                    && reg.get(key).is_some_and(|e| Arc::ptr_eq(&e.tile, tile) && e.prot_none && Some(e.rearms) == rearms)
                {
                    reg.set_prot_none(key, false);
                    reg.mark_exposed(key);
                    super::snapshots::note();
                    publish_prot(reg);
                    SNAPSHOT_READS.fetch_add(1, Relaxed);
                    fault::exposed(key);
                    fault::outcome(Outcome::Snapshot);
                    return Ok(SnapshotOutcome::Exposed);
                }
                Ok(SnapshotOutcome::Skipped)
            },
        );
    }
    let mut reg = REG.lock_for(super::remap_fast::Inflight::None);
    if tile.dead.load(SeqCst) { return Ok(SnapshotOutcome::Skipped); }
    let Some(entry) = reg.get(key) else {
        return Ok(SnapshotOutcome::Skipped);
    };
    // Rearmed meanwhile: stay trapped, the faulting read retries with a new snapshot. A submission issued
    // meanwhile makes it stale (`vram_tiles_fault.rs`), unless this tile has gone stale too often in a row.
    if entry.prot_none && Some(entry.rearms) == rearms && accept_now {
        fault::exposed(key);
        fault::outcome(Outcome::Snapshot);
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
        reg.mark_exposed(key);
        super::snapshots::note();
        publish_prot(&reg);
        SNAPSHOT_READS.fetch_add(1, Relaxed);
        Ok(SnapshotOutcome::Exposed)
    } else {
        readback::STALE.fetch_add(1, Relaxed);
        fault::outcome(Outcome::StaleRetry);
        Ok(SnapshotOutcome::StaleRetry)
    }
}

pub(super) fn prepare_cpu_read(start: u64, len: u64) {
    // If a submission races both attempts, leave the pages trapped. A direct
    // CPU access retries via on_fault instead of recursing without a bound.
    if snapshot_batch(start, len) {
        snapshot_batch(start, len);
    }
}

pub(super) fn snapshot_batch(start: u64, len: u64) -> bool {
    let _tag = super::reglock::tag(super::reglock::Site::Snapshot);
    let keys: Vec<_> = {
        let reg = REG.lock_for(super::remap_fast::Inflight::None);
        reg.prot_none_keys_in(start, len)
            .into_iter()
            .filter_map(|k| reg.get(k).map(|e| (k, e.tile.clone(), e.rearms)))
            .collect()
    };
    if keys.is_empty() {
        return false;
    }
    // One GPU wait, one `mprotect` pass and one publish for every tile of the read, not one
    // each per tile: a texture made from tiled memory took ~14 s per heap publish
    // (`w36-tiles7`: heap-scan threads in `sampled::make` -> here, one tile at a time).
    let issued = crate::devmem::issued();
    wait_for_tiles(&keys.iter().map(|(k, t, _)| (*k, t)).collect::<Vec<_>>());
    let mut read = if readback::batching() { read_tiles_batched(keys) } else { read_tiles_each(keys) };
    if super::smooth::enabled() && !read.is_empty() {
        read.sort_unstable_by_key(|(k, _, _)| *k);
        let _gates: Vec<_> = read.iter().map(|(_, t, _)| t.gate.lock()).collect();
        let stale_ok: Vec<bool> = read.iter().map(|(k, _, _)| crate::devmem::issued() == issued || fault::stale_accept(*k)).collect();
        return super::smooth::run_booked_outside_reg(
            |reg| {
                let mut vas = Vec::new();
                let mut flip = Vec::new();
                let mut stale = false;
                for ((key, tile, rearms), &ok_stale) in read.iter().zip(&stale_ok) {
                    if tile.dead.load(SeqCst) { continue; }
                    let Some(entry) = reg.get(*key) else { continue };
                    if entry.pending || !entry.prot_none || !Arc::ptr_eq(&entry.tile, tile) { continue; }
                    if entry.rearms != *rearms || !super::punch::may_expose(tile) || !ok_stale {
                        stale = true;
                        readback::STALE.fetch_add(1, Relaxed);
                        continue;
                    }
                    if !entry.aliases.is_empty() {
                        vas.extend(entry.aliases.iter().copied());
                    }
                    flip.push((*key, tile.clone(), *rearms));
                }
                if vas.is_empty() {
                    if !flip.is_empty() {
                        for (key, _, _) in &flip {
                            reg.set_prot_none(*key, false);
                            reg.mark_exposed(*key);
                            fault::exposed(*key);
                        }
                        super::snapshots::note();
                        publish_prot(reg);
                        SNAPSHOT_READS.fetch_add(flip.len() as u64, Relaxed);
                    }
                    return Err(stale);
                }
                Ok((fast::coalesce_page_ranges(vas), (flip, stale)))
            },
            |_, (flip, _)| {
                for (_, tile, _) in flip {
                    tile.snapshot_started.store(true, SeqCst);
                }
            },
            |ranges| reprotect_read(ranges),
            |reg, (flip, stale), res| {
                if let Err(why) = res {
                    tracing::warn!(why, "CPU tile snapshot: reprotect failed");
                    return false;
                }
                let mut flipped = 0u64;
                for (key, tile, rearms) in &flip {
                    if !tile.dead.load(SeqCst)
                        && reg.get(*key).is_some_and(|e| Arc::ptr_eq(&e.tile, tile) && e.prot_none && e.rearms == *rearms)
                    {
                        reg.set_prot_none(*key, false);
                        reg.mark_exposed(*key);
                        fault::exposed(*key);
                        flipped += 1;
                    }
                }
                if flipped != 0 {
                    super::snapshots::note();
                    publish_prot(reg);
                    SNAPSHOT_READS.fetch_add(flipped, Relaxed);
                }
                stale
            },
        );
    }
    let mut reg = REG.lock_for(super::remap_fast::Inflight::None);
    let mut vas = Vec::new();
    let mut flip = Vec::new();
    let mut stale = false;
    for (key, tile, rearms) in read {
        if tile.dead.load(SeqCst) {
            continue;
        }
        let Some(entry) = reg.get(key) else { continue };
        if entry.pending || !entry.prot_none || !Arc::ptr_eq(&entry.tile, &tile) {
            continue;
        }
        // Punched since the readback (the gates were let go): the file holds zeros, so the views stay closed.
        if entry.rearms != rearms || !super::punch::may_expose(&tile) || (crate::devmem::issued() != issued && !fault::stale_accept(key)) {
            stale = true;
            readback::STALE.fetch_add(1, Relaxed);
            continue;
        }
        if !entry.aliases.is_empty() {
            // A partial mprotect failure can leave some aliases readable: never punch again.
            tile.snapshot_started.store(true, SeqCst);
            vas.extend(entry.aliases.iter().copied());
        }
        fault::exposed(key);
        flip.push(key);
    }
    if !vas.is_empty()
        && let Err(why) = reprotect_read(&fast::coalesce_page_ranges(vas))
    {
        // As one tile's failure did: the tiles stay `prot_none` in the books.
        tracing::warn!(why, "CPU tile snapshot: reprotect failed");
        return false;
    }
    if !flip.is_empty() {
        for &key in &flip {
            reg.set_prot_none(key, false);
            reg.mark_exposed(key);
        }
        super::snapshots::note();
        publish_prot(&reg);
        SNAPSHOT_READS.fetch_add(flip.len() as u64, Relaxed);
    }
    stale
}

type Read = Vec<(PageKey, Arc<TileState>, u32)>;

/// The tiles of `keys` read back one at a time (`VICTORY_VRAM_TILES_BATCH=0`).
fn read_tiles_each(keys: Vec<(PageKey, Arc<TileState>, u32)>) -> Read {
    let mut read = Vec::with_capacity(keys.len());
    for (key, tile, rearms) in keys {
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
                read.push((key, tile.clone(), rearms));
            }
            Err(why) => tracing::warn!(why, backing = key.0, page = key.1, "CPU tile snapshot failed"),
        }
    }
    read
}

/// The same tiles read back together: their gates are held in key order (`keys` is sorted) for one
/// copy submission per [`READBACK_BATCH`](victory_vulkan::sparse_window::slabs::READBACK_BATCH) tiles.
fn read_tiles_batched(keys: Vec<(PageKey, Arc<TileState>, u32)>) -> Read {
    let ready: Vec<_> = keys.into_iter().filter(|(_, tile, _)| tile.ready.wait()).collect();
    let _gates: Vec<_> = ready.iter().map(|(_, tile, _)| tile.gate.lock()).collect();
    let live: Vec<&(PageKey, Arc<TileState>, u32)> = ready.iter().filter(|(_, tile, _)| !tile.dead.load(SeqCst)).collect();
    let items: Vec<(PageKey, &TileState)> = live.iter().map(|(key, tile, _)| (*key, &**tile)).collect();
    let results = readback_tiles_to_fd(&items);
    let mut read = Vec::with_capacity(live.len());
    for (&&(key, ref tile, rearms), res) in live.iter().zip(results) {
        match res {
            Ok(written) => {
                READBACK_BYTES.fetch_add(written, Relaxed);
                tile.punched.store(false, SeqCst);
                read.push((key, tile.clone(), rearms));
            }
            Err(why) => tracing::warn!(why, backing = key.0, page = key.1, "CPU tile snapshot failed"),
        }
    }
    read
}

pub(super) fn exclude_host_range(start: u64, len: u64) {
    let _tag = super::reglock::tag(super::reglock::Site::Exclude);
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len.min(64 << 20)).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    if super::remap_fast::filter::skip_exclude(lo, hi) {
        return;
    }
    if fast::fast_enabled() {
        fast::bump_skip_epoch();
    }
    let live_keys = REG
        .lock_for(super::remap_fast::Inflight::Range {
            va_lo: lo,
            va_hi: hi,
            backing: super::remap_fast::NO_BACKING,
        })
        .exclude_va_range(start, len);
    if !live_keys.is_empty() {
        let _ = demote_keys_batch(&live_keys, DemotePolicy::NoBan);
    }
}

/// Demotes any live or pending tiles overlapping a newly-marked GPU-written VA range.
pub(super) fn demote_written_range(start: u64, len: u64) -> u64 {
    let _tag = super::reglock::tag(super::reglock::Site::Demote);
    let live_keys = REG.lock_for(super::remap_fast::Inflight::None).live_keys_in_va_range(start, len);
    demote_written_keys(&live_keys)
}

pub(super) fn demote_written_keys(keys: &[PageKey]) -> u64 {
    if keys.is_empty() {
        return 0;
    }
    if fast::fast_enabled() {
        fast::bump_skip_epoch();
    }
    demote_keys_batch(keys, DemotePolicy::Written) as u64
}

/// Demotes live tiles inside `[start, start + len)` with cooldown without permanently excluding
/// the VA range or permanently host-banning pure-GPU tiles when a boundary page is cooling.
pub(super) fn demote_mixed_range(start: u64, len: u64, hold: Option<u64>, q: Option<&super::mixedq::Quarantine>) -> usize {
    let _tag = super::reglock::tag(super::reglock::Site::Demote);
    if fast::fast_enabled() {
        fast::bump_skip_epoch();
    }
    // The tiles are cloned in the same scope as the key lookup: the batched demotion answers its tile lookups from them instead
    // of taking `REG` again (`VICTORY_DEMOTE_REG_MERGE`, `vram_tiles_demote_reg.rs`).
    let (live_keys, hint) = {
        let mut reg = REG.lock_for(super::remap_fast::Inflight::None);
        if let Some(q) = q {
            super::mixedq::record(&mut reg, q); // in the lookup scope: no extra `REG` wait
        }
        super::demote::count_reg_scope();
        let mut keys = reg.live_keys_in_va_range(start, len);
        q.inspect(|q| q.join_into(&reg, &mut keys));
        let hint = if super::demote::merge_enabled() {
            super::demote::sorted_hint(keys.iter().filter_map(|&k| reg.get(k).map(|e| (k, e.tile.clone()))).collect())
        } else {
            Vec::new()
        };
        (keys, hint)
    };
    let policy = match hold {
        Some(until) if fast::fast_enabled() => DemotePolicy::MixedHold(until),
        _ if fast::fast_enabled() => DemotePolicy::MixedCooldown,
        _ => DemotePolicy::NoBan,
    };
    super::demote::demote_keys_batch_hinted(&live_keys, &hint, policy)
}

pub(super) fn evict_writable_keys(keys: &[PageKey]) -> usize {
    let _tag = super::reglock::tag(super::reglock::Site::Demote);
    demote_keys_batch(keys, DemotePolicy::NoBan)
}

pub(super) fn on_fault(addr: u64, _held: bool, f: Fault) -> Option<bool> {
    let (key, tile, prot_none, keep) = {
        let reg = REG.lock_for(super::remap_fast::Inflight::None);
        let Some(key) = reg.owner(addr) else {
            return if reg.was_freed(addr) { Some(true) } else { reg.is_lost(addr).then_some(false) };
        };
        let entry = reg.get(key)?;
        (key, entry.tile.clone(), entry.prot_none, super::rare::keeps(entry.aliases.iter().copied()))
    };
    if tile.ready.is_pending() {
        svc::phase(Phase::TileReady);
        let _ = tile.ready.wait();
        svc::phase(Phase::Answer);
        return on_fault(addr, _held, f);
    }
    let (ours, at) = if f.rip != 0 { place_of(f.rip) } else { (false, None) };
    if super::written::no_hitch::enabled() && tile.dead.load(SeqCst) {
        super::written::no_hitch::note_dedup_fault();
        drop(super::written::no_hitch::lock_gate(&tile.gate));
        return Some(true);
    }
    fault::note_fault(f, ours, prot_none);
    // A seam page (`vram_tiles_seam.rs`): the tile stays, the CPU's write goes to VRAM at the next flush. So does a page a recorded
    // one-time write names: sent home now, that write would land in the slot nobody reads any more (`vram_tiles_rare.rs`).
    if f.write && (keep || REG.lock_for(super::remap_fast::Inflight::None).is_seam(key))
        && super::seam::handle_fault_write(key, &tile, prot_none, keep)
    {
        return Some(true);
    }
    if !prot_none && !f.write { fault::outcome(Outcome::Passed); return Some(true); }
    // Internal reads always snapshot to PROT_READ; guest reads snapshot once, then cooldown-demote (a seam page: `guest_read_yields`).
    let seam = if prot_none && !f.write && !ours && !keep { super::seam::guest_read_yields(key) } else { None };
    if prot_none && !f.write && seam != Some(true) && (ours || keep || seam.is_some() || tile.guest_snapshots.fetch_add(1, Relaxed) == 0) {
        match snapshot_tile_to_read_status(key, &tile) {
            Ok(outcome) => {
                if super::async_demote::should_read_ahead(super::async_demote::enabled(), outcome) {
                    fault::read_ahead(addr, f);
                }
                return Some(true);
            }
            Err(why) => tracing::warn!(why, address = format_args!("{addr:#x}"), "VICTORY_VRAM_TILES: snapshot-to-read failed; demoting"),
        }
    }
    if LOGGED.fetch_add(1, Relaxed) < LOG_FIRST {
        tracing::warn!(
            address = format_args!("{addr:#x}"), thread = thread_name(f.tid), rip = format_args!("{:#x}", f.rip),
            at = at.as_deref().unwrap_or("unknown code"), write = f.write, ours, prot_none,
            backing = key.0, page_idx = key.1, stack = stack_frames(f.rsp),
            "VICTORY_VRAM_TILES: CPU fault demoting 64 KiB tile"
        );
    }
    super::written::no_hitch::note_fault(addr, f.rip, f.write, ours);
    let policy = if fast::fast_enabled() { DemotePolicy::FaultCooldown } else { DemotePolicy::MarkHost };
    fault::outcome(Outcome::Demote);
    super::rare::sent_home(addr);
    let demoted = demote_key(key, policy);
    if f.write && !ours && fault::write_ahead() { fault::demote_ahead(addr, f); }
    Some(demoted)
}

pub(super) fn tick() {
    super::snapshots::rearm();
    super::seam::tick();
    super::super::vram_sparse::drain();
    let Ok(cfg) = config() else { return };
    let fast = fast::fast_enabled();
    let now = crate::frame::current();
    let freed = fast && super::mixedq::leases(now);
    let mut punch_candidates = Vec::new();
    let (changed, expired, dead_ranges) = {
        let mut reg = REG.lock_for(super::remap_fast::Inflight::None);
        let dead = reg.dead(&|t| t.keep.strong_count() == 0 && !t.ready.is_pending());
        let changed = !dead.is_empty();
        let mark = unbind_mark();
        let mut dead_vas = Vec::new();
        for key in dead {
            let Some(tile) = reg.get(key).map(|e| e.tile.clone()) else { continue };
            let Some(_gate) = tile.gate.try_lock() else { continue };
            tile.dead.store(true, SeqCst);
            if let Some((entry, aliases)) = reg.demote_page(key, false, false) {
                for &va in &aliases {
                    victory_vulkan::sparse_window::enqueue_unbind_after(va, GRANULE, entry.tile.slot.memory, mark);
                }
                dead_vas.extend(aliases);
                if let Some(pool) = POOL.get().cloned() {
                    crate::remap::retire(Box::new(TileLease { pool, slab_id: entry.tile.slot.slab_id, slot_idx: entry.tile.slot.slot_idx }));
                }
            }
        }
        let dead_ranges = if !dead_vas.is_empty() { let r = fast::coalesce_page_ranges(dead_vas); forget(&r); r } else { Vec::new() };
        if super::super::vram_punch::tiles_punch_enabled() {
            for (k, t) in reg.keys_and_tiles() {
                if !t.punched.load(Relaxed) && !t.snapshot_started.load(Relaxed) && t.ready.is_ready()
                    && reg.get(k).is_some_and(|e| e.prot_none) {
                    punch_candidates.push((k, t.clone()));
                }
            }
        }
        let expired = fast && super::mixedq::expire(&mut reg, now, freed);
        if changed {
            publish_prot(&reg);
            crate::list::stamp_memo::note_import_retired();
        }
        (changed, expired, dead_ranges)
    };
    // Before the epoch moves: a thread that asks again because of it must find the queue's quiet lifted.
    if expired {
        super::promote::cooled();
    }
    if fast && (changed || expired) {
        fast::bump_skip_epoch();
    }
    if !dead_ranges.is_empty() {
        let ranges: Vec<(u64, u64)> = dead_ranges.into_iter().map(|(va, l)| (va, va + l)).collect();
        crate::list::heap_roots::on_imports_retired(&ranges);
    }
    super::punch::punch_tiles(&punch_candidates);
    super::evict::tick_idle_drain(now);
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
    readback::SUBMITS.fetch_add(1, Relaxed);
    readback::TILES.fetch_add(1, Relaxed);
    write_back(key, tile, &buf)
}
