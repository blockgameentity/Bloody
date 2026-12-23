//! Demotion of tiles back to host memory for `vram_tiles`: one tile at a time (`demote_key`, the CPU
//! fault path) or a batch (`demote_keys_batch`).
//!
//! A tile that can hold GPU-written bytes is read back into its memfd before the host pages are
//! trusted again. The batch does that for all its tiles with one wait for the GPU, one copy
//! submission per [`READBACK_BATCH`] tiles, one `mprotect` pass, one publish and one retire of the
//! heap roots, where the per-tile path did each once per tile (w92: 9.5k demotions, 9.5k publishes
//! of the whole tile map, a copy submission and a fence wait each). Lock order: tile gates in key order
//! -> `REG`. `VICTORY_VRAM_TILES_BATCH=0` runs every batch tile by tile.
//!
//! **Publish after a demotion (2026-12-20).** A demotion only removes pages, so it publishes through `publish_prot` (the light
//! map, `victory-devmem` `vram_tiles_light.rs`: clear the demoted pages from the last map) instead of rebuilding every span:
//! w208 made 15,967 full publishes (~0.6 ms each at 12k tiles, under `REG`: `reg_held_us` 10.0 s) against 483 light ones.
//! `VICTORY_VRAM_TILES_LIGHT_DEMOTE=0` = the full rebuild. The single-tile path also retires its alias ranges in one call
//! (`VICTORY_FAULT_RETIRE_ONCE`, `=0` = one `on_import_retired` per range).

use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};

use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{PageKey, TileEntry};
use victory_vulkan::sparse_window::slabs::READBACK_BATCH;

use super::super::vram_host::{unprotect};
use super::super::vram_sparse::unbind_mark;
use super::readback::{self, readback_tiles_to_fd};
use super::sync::readback_tile_to_fd;
use super::{DEMOTED, POOL, READBACK_BYTES, REG, TileLease, TileState, fast, kw, publish_prot};

#[path = "vram_tiles_demote_reg.rs"]
mod reg_merge;

/// `VICTORY_DEMOTE_REG_MERGE` (default on): see `vram_tiles_demote_reg.rs`.
pub(super) fn merge_enabled() -> bool {
    reg_merge::enabled()
}

/// One `REG` scope of the demotion path, for `demote_reg_scopes`.
pub(super) fn count_reg_scope() {
    reg_merge::count_scope();
}

/// A hint for [`demote_keys_batch_hinted`]: tiles cloned under the caller's own `REG` scope.
pub(super) fn sorted_hint(hint: Vec<(PageKey, Arc<TileState>)>) -> Vec<(PageKey, Arc<TileState>)> {
    reg_merge::sorted(hint)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DemotePolicy {
    NoBan,
    Written,
    MarkHost,
    FaultCooldown,
    MixedCooldown,
    /// Collateral of a mixed view: cools until this frame, no strike (see `cause`).
    MixedHold(u64),
    /// A tile under a texture's GPU source (`texhyg`): cools per strike, host-banned past `n` strikes.
    TextureCooldown(u32),
}

impl DemotePolicy {
    /// Slot of the `vram_tiles.demoted_by.*` counter (`vram_tiles_hot`).
    pub(super) fn slot(self) -> usize {
        match self {
            DemotePolicy::NoBan => 0,
            DemotePolicy::Written => 1,
            DemotePolicy::MarkHost => 2,
            DemotePolicy::FaultCooldown => 3,
            DemotePolicy::MixedCooldown => 4,
            DemotePolicy::MixedHold(_) => 5,
            DemotePolicy::TextureCooldown(_) => 6,
        }
    }
}

/// Whether the host copy of `tile` may be older than VRAM: it can hold GPU-written bytes.
fn must_readback(policy: DemotePolicy, tile: &TileState, e: &TileEntry<Arc<TileState>>) -> bool {
    policy == DemotePolicy::Written
        || tile.gpu_writable.load(SeqCst)
        || e.prot_none
        || e.aliases.iter().any(|&va| crate::devmem::pool::is_gpu_writable(va))
}

fn demote_entry(
    reg: &mut victory_devmem::vram_tiles::TileRegistry<Arc<TileState>>,
    key: PageKey,
    policy: DemotePolicy,
) -> Option<(TileEntry<Arc<TileState>>, Vec<u64>)> {
    let out = match policy {
        DemotePolicy::NoBan | DemotePolicy::Written => reg.demote_page(key, false, false),
        DemotePolicy::MarkHost => reg.demote_page(key, true, false),
        DemotePolicy::FaultCooldown => {
            let (base, strikes) = super::fault::fault_cooldown();
            let now = crate::frame::current();
            let age = reg.get(key).map_or(u64::MAX, |e| now.saturating_sub(e.tile.born_frame));
            let strikes = if super::hot::quarantine::fast_ban(age) { 0 } else { strikes };
            let out = reg.demote_page_cooldown(key, now, base, strikes, false);
            if out.is_some() {
                // The CPU touched this page: a shadow screen (`vram_shadow/screen.rs`) counts it, not collateral cooling.
                reg.mark_cpu_struck(key);
            }
            out
        },
        DemotePolicy::MixedCooldown => reg.demote_page_cooldown(key, crate::frame::current(), 30, u32::MAX, false),
        DemotePolicy::MixedHold(until) => reg.demote_page_hold(key, until),
        DemotePolicy::TextureCooldown(n) => reg.demote_page_cooldown(key, crate::frame::current(), super::texhyg::COOLDOWN_BASE, n, false),
    };
    if let Some((_, aliases)) = &out {
        super::hot::note_demote(policy, aliases);
    }
    out
}

pub(super) fn demote_keys_batch(keys: &[PageKey], policy: DemotePolicy) -> usize {
    demote_keys_batch_hinted(keys, &[], policy)
}

/// [`demote_keys_batch`] with the tiles of `keys` the caller already cloned out of `REG` (`hint`, sorted by key: [`reg_merge::sorted`]).
pub(super) fn demote_keys_batch_hinted(keys: &[PageKey], hint: &[(PageKey, Arc<TileState>)], policy: DemotePolicy) -> usize {
    let _tag = super::reglock::tag(super::reglock::Site::Demote);
    if keys.is_empty() {
        return 0;
    }
    if readback::batching() && keys.len() > 1 {
        return demote_keys_fast(keys, hint, policy);
    }
    demote_keys_each(keys, policy)
}

fn demote_keys_each(keys: &[PageKey], policy: DemotePolicy) -> usize {
    let mut batch = DemoteBatch { waited: false, retired: Some(Vec::new()) };
    let mut done = 0usize;
    for &key in keys {
        if demote_key_waited(key, policy, &mut batch) {
            done += 1;
        }
    }
    if let Some(ranges) = batch.retired.filter(|r| !r.is_empty()) {
        crate::list::heap_roots::on_imports_retired(&ranges);
    }
    done
}

pub(super) fn demote_key(key: PageKey, policy: DemotePolicy) -> bool {
    let _tag = super::reglock::tag(super::reglock::Site::Demote);
    demote_key_waited(key, policy, &mut DemoteBatch { waited: false, retired: None })
}

struct DemoteBatch {
    waited: bool,
    retired: Option<Vec<(u64, u64)>>,
}

/// The tile of `key`, once it is ready; `None` when the key is gone.
fn ready_tile(key: PageKey) -> Option<Arc<TileState>> {
    loop {
        reg_merge::count_scope();
        kw::DEMOTE_READY_LOCKS.fetch_add(1, Relaxed);
        let t = REG.lock_for(super::remap_fast::Inflight::None).get(key)?.tile.clone();
        if t.ready.is_pending() {
            let _span = crate::critspan::WAIT_TILE_READY.span();
            let _ = t.ready.wait();
            continue;
        }
        return Some(t);
    }
}

/// `VICTORY_DEMOTE_READY_BATCH` (default on, `=0` = one `REG` scope per key, the behaviour before 2026-12-21): a group
/// of up to [`GATED`] keys looks its tiles up under one `REG` scope. w229: 34.7k tiles were demoted on job threads by
/// `keep_whole`'s fallback, each one taking `REG` alone just to clone its `Arc`, and every one of those acquisitions
/// queued behind the promoter/remap/backing-write convoy (`vram_tiles.reg.*.wait_us` 43 s over 54 s).
fn ready_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DEMOTE_READY_BATCH").map_or(true, |v| v.trim() != "0"))
}

/// One answer per key of `keys`, in order: the ready tile, `None` for a key that is gone. The lookup takes `lookup` once for
/// the whole slice; a key whose tile is still pending is waited for outside it and looked up again alone, as `ready_tile` does.
fn ready_many<T>(
    keys: &[PageKey],
    lookup: impl FnOnce(&[PageKey]) -> Vec<Option<Arc<T>>>,
    pending: impl Fn(&Arc<T>) -> bool,
    mut single: impl FnMut(PageKey) -> Option<Arc<T>>,
) -> Vec<Option<Arc<T>>> {
    let mut found = lookup(keys);
    for (slot, &key) in found.iter_mut().zip(keys) {
        if slot.as_ref().is_some_and(&pending) {
            *slot = single(key);
        }
    }
    found
}

/// The ready tiles of `keys` (`None` = gone) with one `REG` scope for the lookup.
fn ready_tiles(keys: &[PageKey], hint: &[(PageKey, Arc<TileState>)]) -> Vec<Option<Arc<TileState>>> {
    if !ready_batch() || keys.len() < 2 {
        return keys.iter().map(|&k| ready_tile(k)).collect();
    }
    if !hint.is_empty() && reg_merge::enabled() {
        // The caller cloned these tiles under its own `REG` scope: only the keys it does not have take one more.
        let (mut found, missing) = reg_merge::from_hint(keys, hint);
        kw::DEMOTE_HINTED.fetch_add((keys.len() - missing.len()) as u64, Relaxed);
        if !missing.is_empty() {
            kw::DEMOTE_READY_LOCKS.fetch_add(1, Relaxed);
            reg_merge::count_scope();
            let reg = REG.lock_for(super::remap_fast::Inflight::None);
            for &i in &missing {
                found[i] = reg.get(keys[i]).map(|e| e.tile.clone());
            }
        }
        for (slot, &key) in found.iter_mut().zip(keys) {
            if slot.as_ref().is_some_and(|t| t.ready.is_pending()) {
                *slot = ready_tile(key);
            }
        }
        return found;
    }
    reg_merge::count_scope();
    kw::DEMOTE_READY_LOCKS.fetch_add(1, Relaxed);
    kw::DEMOTE_READY_BATCHED.fetch_add(keys.len() as u64, Relaxed);
    ready_many(
        keys,
        |keys| {
            let reg = REG.lock_for(super::remap_fast::Inflight::None);
            keys.iter().map(|&k| reg.get(k).map(|e| e.tile.clone())).collect()
        },
        |t| t.ready.is_pending(),
        ready_tile,
    )
}

/// [`demote_key`] as part of `batch`.
fn demote_key_waited(key: PageKey, policy: DemotePolicy, batch: &mut DemoteBatch) -> bool {
    let fast = fast::fast_enabled();
    let ready = kw::timed(&kw::DEMOTE_READY_US);
    let Some(tile) = ready_tile(key) else { return true };
    drop(ready);

    let gating = kw::timed(&kw::DEMOTE_GATE_US);
    let _gate = lock_gate(&tile);
    drop(gating);
    // Keep ownership, protections and the lease intact until every byte is
    // restored. A concurrent remap can change the alias set during the wait.
    let mut restored = false;
    let ranges = loop {
        let mut reg = REG.lock_for(super::remap_fast::Inflight::None);
        let Some(e) = reg.get(key) else { return true };
        if !Arc::ptr_eq(&tile, &e.tile) || tile.dead.load(SeqCst) {
            return true;
        }
        if !restored && must_readback(policy, &tile, e) {
            drop(reg);
            if !batch.waited || super::super::vram_tiles_wait::mode() != super::super::vram_tiles_wait::Mode::Off {
                let gpu = kw::timed_in(&kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
                super::sync::wait_for_tiles(&[(key, &tile)]);
                drop(gpu);
                batch.waited = true;
            }
            let reading = kw::timed_in(&kw::DEMOTE_READBACK_US, &crate::critspan::WAIT_TILE_READBACK);
            let read = readback_tile_to_fd(key, &tile);
            drop(reading);
            match read {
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
        let Some((_, aliases)) = demote_entry(&mut reg, key, policy) else { return true };
        let mark = unbind_mark();
        for &va in &aliases {
            victory_vulkan::sparse_window::demote_tile(va, GRANULE, tile.slot.memory, mark);
        }
        let ranges: Vec<(u64, u64)> = if fast {
            fast::coalesce_page_ranges(aliases)
        } else {
            aliases.into_iter().map(|va| (va, GRANULE)).collect()
        };
        unprotect(&ranges);
        publish_prot(&reg);
        crate::list::stamp_memo::note_import_retired();
        break ranges;
    };
    drop(_gate);
    if fast {
        fast::bump_skip_epoch();
    }
    if let Some(pool) = POOL.get().cloned() {
        crate::remap::retire(Box::new(TileLease { pool, slab_id: tile.slot.slab_id, slot_idx: tile.slot.slot_idx }));
    }
    match batch.retired.as_mut() {
        Some(all) => all.extend(ranges.iter().map(|&(va, l)| (va, va + l))),
        None if retire_once() => {
            let all: Vec<(u64, u64)> = ranges.iter().map(|&(va, l)| (va, va + l)).collect();
            crate::list::heap_roots::on_imports_retired(&all);
        },
        None => ranges.iter().for_each(|&(va, l)| crate::list::heap_roots::on_import_retired(va, va + l)),
    }
    DEMOTED.fetch_add(1, Relaxed);
    true
}

/// The gate of `tile`; a wait for another thread's hold (an upload, a finish, a fault) is a `wait.tile_gate` span.
fn lock_gate(tile: &TileState) -> parking_lot::MutexGuard<'_, ()> {
    if let Some(guard) = tile.gate.try_lock() {
        return guard;
    }
    let _span = crate::critspan::WAIT_TILE_GATE.span();
    tile.gate.lock()
}

/// A single-tile demotion (the CPU fault path) retires its alias ranges in one call to
/// `heap_roots::on_imports_retired` (one stamp-memo generation bump and one index pass for all of them) instead of one
/// `on_import_retired` per range (`VICTORY_FAULT_RETIRE_ONCE`, default on, `=0` = per range, the behaviour before
/// 2026-12-20). A tile of w208 had ~5 alias ranges (`alias_binds` 85k over 17k tiles): each call bumped the
/// generation, so every fault made every memoized descriptor miss five times over.
fn retire_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_FAULT_RETIRE_ONCE").map_or(true, |v| v.trim() != "0"))
}

/// Most tiles whose gates one batch holds at once.
const GATED: usize = 4 * READBACK_BATCH;

/// Demotes `keys` (the result counts keys demoted or already gone, like the per-tile path) in groups
/// of [`GATED`] tiles: each group is read back and demoted under one hold of its gates.
fn demote_keys_fast(keys: &[PageKey], hint: &[(PageKey, Arc<TileState>)], policy: DemotePolicy) -> usize {
    let mut keys = keys.to_vec();
    // One order for every batch thread: gates are taken in key order.
    keys.sort_unstable();
    keys.dedup();
    let mut done = 0usize;
    let mut retired: Vec<(u64, u64)> = Vec::new();
    let mut waited = false;
    for group in keys.chunks(GATED) {
        done += demote_group(group, hint, policy, &mut waited, &mut retired);
    }
    if !retired.is_empty() {
        crate::list::heap_roots::on_imports_retired(&retired);
    }
    done
}

fn demote_group(
    group: &[PageKey],
    hint: &[(PageKey, Arc<TileState>)],
    policy: DemotePolicy,
    waited: &mut bool,
    retired: &mut Vec<(u64, u64)>,
) -> usize {
    let fast = fast::fast_enabled();
    let mut done = 0usize;
    let mut tiles: Vec<(PageKey, Arc<TileState>)> = Vec::with_capacity(group.len());
    let ready = kw::timed(&kw::DEMOTE_READY_US);
    for (&key, found) in group.iter().zip(ready_tiles(group, hint)) {
        match found {
            Some(t) => tiles.push((key, t)),
            None => done += 1,
        }
    }
    drop(ready);
    let gating = kw::timed(&kw::DEMOTE_GATE_US);
    let _gates: Vec<_> = tiles.iter().map(|(_, t)| lock_gate(t)).collect();
    drop(gating);

    // What needs the GPU's bytes; a tile gone or dead meanwhile is done.
    let mut live: Vec<(PageKey, &Arc<TileState>)> = Vec::with_capacity(tiles.len());
    let mut read_idx: Vec<usize> = Vec::new();
    // One guard for the validation and, when nothing needs the GPU's bytes, the demoting scope too (`vram_tiles_demote_reg.rs`).
    let mut held = Some(REG.lock_for(super::remap_fast::Inflight::None));
    reg_merge::count_scope();
    {
        let reg = held.as_ref().expect("just taken");
        for (key, tile) in &tiles {
            match reg.get(*key) {
                Some(e) if Arc::ptr_eq(tile, &e.tile) && !tile.dead.load(SeqCst) => {
                    if must_readback(policy, tile, e) {
                        read_idx.push(live.len());
                    }
                    live.push((*key, tile));
                }
                _ => done += 1,
            }
        }
    }
    kw::DEMOTE_TILES_READBACK.fetch_add(read_idx.len() as u64, Relaxed);
    kw::DEMOTE_TILES_CLEAN.fetch_add((live.len() - read_idx.len()) as u64, Relaxed);
    if !reg_merge::keep_guard(reg_merge::enabled(), read_idx.len()) {
        held = None;
    }
    let mut read_ok = vec![false; live.len()];
    if !read_idx.is_empty() {
        if !*waited || super::super::vram_tiles_wait::mode() != super::super::vram_tiles_wait::Mode::Off {
            let wait: Vec<(PageKey, &Arc<TileState>)> = read_idx.iter().map(|&i| (live[i].0, live[i].1)).collect();
            let gpu = kw::timed_in(&kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
            super::sync::wait_for_tiles(&wait);
            drop(gpu);
            *waited = true;
        }
        let items: Vec<(PageKey, &TileState)> = read_idx.iter().map(|&i| (live[i].0, &**live[i].1)).collect();
        let reading = kw::timed_in(&kw::DEMOTE_READBACK_US, &crate::critspan::WAIT_TILE_READBACK);
        let results = readback_tiles_to_fd(&items);
        drop(reading);
        for (&i, res) in read_idx.iter().zip(results) {
            match res {
                Ok(written) => {
                    READBACK_BYTES.fetch_add(written, Relaxed);
                    read_ok[i] = true;
                }
                Err(why) => {
                    tracing::error!(why, backing = live[i].0.0, page_idx = live[i].0.1, "tile readback failed, retaining VRAM");
                }
            }
        }
    }

    let mut again: Vec<PageKey> = Vec::new();
    let mut gone: Vec<(&Arc<TileState>, Vec<u64>)> = Vec::new();
    let mut aliases_all: Vec<u64> = Vec::new();
    {
        let mut reg = match held.take() {
            Some(guard) => {
                kw::DEMOTE_REG_MERGED.fetch_add(1, Relaxed);
                guard
            }
            None => {
                reg_merge::count_scope();
                REG.lock_for(super::remap_fast::Inflight::None)
            }
        };
        let mut was_read = vec![false; live.len()];
        for &i in &read_idx {
            was_read[i] = true;
        }
        for (i, &(key, tile)) in live.iter().enumerate() {
            if was_read[i] && !read_ok[i] {
                continue; // readback failed: the tile stays in VRAM, not counted
            }
            let Some(e) = reg.get(key) else { done += 1; continue };
            if !Arc::ptr_eq(tile, &e.tile) || tile.dead.load(SeqCst) {
                done += 1;
                continue;
            }
            // A tile read back (or not) above may have become one that needs it while `REG` was free.
            if !was_read[i] && must_readback(policy, tile, e) {
                again.push(key);
                continue;
            }
            tile.dead.store(true, SeqCst);
            let Some((_, aliases)) = demote_entry(&mut reg, key, policy) else { done += 1; continue };
            aliases_all.extend(aliases.iter().copied());
            gone.push((tile, aliases));
        }
        if !gone.is_empty() {
            let mark = unbind_mark();
            for (tile, aliases) in &gone {
                for &va in aliases {
                    victory_vulkan::sparse_window::demote_tile(va, GRANULE, tile.slot.memory, mark);
                }
            }
            let ranges: Vec<(u64, u64)> = if fast {
                fast::coalesce_page_ranges(aliases_all)
            } else {
                aliases_all.into_iter().map(|va| (va, GRANULE)).collect()
            };
            unprotect(&ranges);
            publish_prot(&reg);
            crate::list::stamp_memo::note_import_retired();
            retired.extend(ranges.iter().map(|&(va, l)| (va, va + l)));
        }
    }
    drop(_gates);
    if fast && !gone.is_empty() {
        fast::bump_skip_epoch();
    }
    if let Some(pool) = POOL.get() {
        for (tile, _) in &gone {
            crate::remap::retire(Box::new(TileLease {
                pool: pool.clone(),
                slab_id: tile.slot.slab_id,
                slot_idx: tile.slot.slot_idx,
            }));
        }
    }
    DEMOTED.fetch_add(gone.len() as u64, Relaxed);
    readback::BATCH_DEMOTED.fetch_add(gone.len() as u64, Relaxed);
    readback::DEMOTE_BATCHES.fetch_add(1, Relaxed);
    done += gone.len();
    if !again.is_empty() {
        // Needs the GPU's bytes and was not read: the per-tile path reads it (the gates are free now).
        done += demote_keys_each(&again, policy);
    }
    done
}

#[cfg(test)]
mod ready_tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Fake {
        pending: AtomicBool,
    }

    fn keys(n: u64) -> Vec<PageKey> {
        (0..n).map(|i| (7, i)).collect()
    }

    fn fake(pending: bool) -> Arc<Fake> {
        Arc::new(Fake { pending: AtomicBool::new(pending) })
    }

    #[test]
    fn one_lookup_answers_every_ready_key_and_none_goes_alone() {
        let ks = keys(5);
        let tiles: Vec<Option<Arc<Fake>>> = vec![Some(fake(false)), None, Some(fake(false)), Some(fake(false)), None];
        let lookups = Cell::new(0);
        let singles = Cell::new(0);
        let out = ready_many(
            &ks,
            |_| {
                lookups.set(lookups.get() + 1);
                tiles.clone()
            },
            |t| t.pending.load(Ordering::Relaxed),
            |_| {
                singles.set(singles.get() + 1);
                None
            },
        );
        assert_eq!(lookups.get(), 1);
        assert_eq!(singles.get(), 0, "a ready or gone key needs no second look");
        let shape: Vec<bool> = out.iter().map(Option::is_some).collect();
        assert_eq!(shape, [true, false, true, true, false]);
        assert!(Arc::ptr_eq(out[0].as_ref().unwrap(), tiles[0].as_ref().unwrap()));
    }

    #[test]
    fn a_pending_tile_is_looked_up_again_alone_as_the_per_key_path_does() {
        let ks = keys(3);
        let ready_later = fake(false);
        let tiles = vec![Some(fake(false)), Some(fake(true)), Some(fake(true))];
        let asked = std::cell::RefCell::new(Vec::new());
        let out = ready_many(
            &ks,
            |_| tiles.clone(),
            |t| t.pending.load(Ordering::Relaxed),
            |k| {
                asked.borrow_mut().push(k);
                // Key 1 became ready, key 2 vanished while it was waited for.
                (k == ks[1]).then(|| ready_later.clone())
            },
        );
        assert_eq!(*asked.borrow(), vec![ks[1], ks[2]]);
        assert!(Arc::ptr_eq(out[0].as_ref().unwrap(), tiles[0].as_ref().unwrap()));
        assert!(Arc::ptr_eq(out[1].as_ref().unwrap(), &ready_later));
        assert!(out[2].is_none());
    }

    #[test]
    fn the_answer_has_one_entry_per_key_in_order() {
        let ks = keys(64);
        let tiles: Vec<Option<Arc<Fake>>> = ks.iter().map(|k| (k.1 % 3 != 0).then(|| fake(false))).collect();
        let out = ready_many(&ks, |_| tiles.clone(), |t| t.pending.load(Ordering::Relaxed), |_| unreachable!());
        assert_eq!(out.len(), ks.len());
        for (a, b) in out.iter().zip(&tiles) {
            assert_eq!(a.is_some(), b.is_some());
        }
    }
}
