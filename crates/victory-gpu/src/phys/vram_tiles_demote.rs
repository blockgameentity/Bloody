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

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering::{Relaxed, SeqCst}};

use smallvec::SmallVec;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{PageKey, TileEntry};
use victory_vulkan::sparse_window::slabs::READBACK_BATCH;

use super::super::vram_host::unprotect;
use super::super::vram_sparse::unbind_mark;
use super::readback::{self, readback_tiles_to_fd};
use super::phase::open;
use super::reglock::RegGuard;
use super::sync::readback_tile_to_fd;
use super::{DEMOTED, POOL, READBACK_BYTES, REG, TileLease, TileState, fast, kw, publish_prot};

#[path = "vram_tiles_demote_reg.rs"]
mod reg_merge;
#[path = "vram_tiles_demote_fast_v2.rs"]
pub(super) mod fast_v2;

/// Reusable per-thread scratch for batch demotions (Wave 7A `ProtectScratch` pattern).
#[derive(Default)]
struct DemoteScratch {
    keys: Vec<PageKey>,
    retired: Vec<(u64, u64)>,
    read_idx: Vec<usize>,
    read_ok: Vec<bool>,
    was_read: Vec<bool>,
    aliases_all: Vec<u64>,
    ranges: Vec<(u64, u64)>,
    gone_idx: Vec<usize>,
    again: Vec<PageKey>,
}

impl DemoteScratch {
    fn capacity_score(&self) -> usize {
        self.aliases_all.capacity() + self.ranges.capacity() + self.retired.capacity() + self.keys.capacity()
    }
}

thread_local! {
    static DEMOTE_SCRATCH: RefCell<DemoteScratch> = const {
        RefCell::new(DemoteScratch {
            keys: Vec::new(),
            retired: Vec::new(),
            read_idx: Vec::new(),
            read_ok: Vec::new(),
            was_read: Vec::new(),
            aliases_all: Vec::new(),
            ranges: Vec::new(),
            gone_idx: Vec::new(),
            again: Vec::new(),
        })
    };
}

/// Panic- and re-entrancy-safe TLS scratch lease.
struct ScratchGuard(Option<DemoteScratch>);

impl ScratchGuard {
    fn take() -> Self {
        let scratch = DEMOTE_SCRATCH.try_with(|c| std::mem::take(&mut *c.borrow_mut())).unwrap_or_default();
        Self(Some(scratch))
    }
}

impl std::ops::Deref for ScratchGuard {
    type Target = DemoteScratch;
    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("scratch present until drop")
    }
}

impl std::ops::DerefMut for ScratchGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_mut().expect("scratch present until drop")
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        if let Some(s) = self.0.take() {
            let _ = DEMOTE_SCRATCH.try_with(|c| {
                let mut slot = c.borrow_mut();
                if s.capacity_score() >= slot.capacity_score() {
                    *slot = s;
                }
            });
        }
    }
}

/// Coalesces `GRANULE`-aligned aliases into contiguous `(start, len)` spans without heap allocation
/// for typical single-tile alias counts.
fn coalesce_aliases_small(aliases: &mut [u64], out: &mut SmallVec<[(u64, u64); 8]>) {
    out.clear();
    if aliases.is_empty() {
        return;
    }
    aliases.sort_unstable();
    let mut prev = aliases[0];
    out.push((prev, GRANULE));
    for &va in &aliases[1..] {
        if va == prev {
            continue;
        }
        prev = va;
        if let Some((s, l)) = out.last_mut()
            && *s + *l == va
        {
            *l += GRANULE;
        } else {
            out.push((va, GRANULE));
        }
    }
}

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
    /// A clean tile whose host copy a view reads, about to be written by the GPU (`hostview`): home as it is, nothing to read back.
    HostViewed,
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
            DemotePolicy::HostViewed => 7,
        }
    }
}

/// Whether the host copy of `tile` may be older than VRAM: it can hold GPU-written bytes.
fn must_readback(policy: DemotePolicy, tile: &TileState, e: &TileEntry<Arc<TileState>>) -> bool {
    super::async_demote::must_readback_tile(policy, tile, e.prot_none, || {
        e.aliases.iter().any(|&va| crate::devmem::pool::is_gpu_writable(va))
    })
}

fn demote_entry(
    reg: &mut victory_devmem::vram_tiles::TileRegistry<Arc<TileState>>,
    key: PageKey,
    born_frame: u64,
    policy: DemotePolicy,
) -> Option<(TileEntry<Arc<TileState>>, Vec<u64>)> {
    let out = match policy {
        DemotePolicy::NoBan | DemotePolicy::Written | DemotePolicy::HostViewed => reg.demote_page(key, false, false),
        DemotePolicy::MarkHost => reg.demote_page(key, true, false),
        DemotePolicy::FaultCooldown => {
            let (base, strikes) = super::fault::fault_cooldown();
            let now = crate::frame::current();
            let age = now.saturating_sub(born_frame);
            let fast_ban = super::hot::quarantine::fast_ban(age);
            let out = if super::backoff::enabled() {
                super::backoff::cpu_touch(reg, key, born_frame, now, fast_ban, (base, strikes))
            } else {
                reg.demote_page_cooldown(key, now, base, if fast_ban { 0 } else { strikes }, false)
            };
            if out.is_some() {
                reg.mark_cpu_struck(key); // CPU-touched: shadow screen counts it, not collateral cooling.
                super::pool_fast::dampen_fault_storm(reg, key, now);
            }
            out
        },
        DemotePolicy::MixedCooldown if super::backoff::enabled() => super::backoff::importer(reg, key, born_frame, crate::frame::current()),
        DemotePolicy::MixedCooldown => reg.demote_page_cooldown(key, crate::frame::current(), 30, u32::MAX, false),
        DemotePolicy::MixedHold(until) => reg.demote_page_hold(key, until),
        DemotePolicy::TextureCooldown(n) => reg.demote_page_cooldown(key, crate::frame::current(), super::texhyg::COOLDOWN_BASE, n, false),
    };
    if let Some((_, aliases)) = &out {
        super::seam::on_demoted(reg, key);
        super::hot::note_demote(policy, aliases);
        super::cooling_stats::note_demoted(policy.slot(), key);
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
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = std::env::var("VICTORY_DEMOTE_READY_BATCH").map_or(true, |v| v.trim() != "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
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

    let mut pre_waited = super::pool_fast::pre_wait_single(key, &tile, policy, batch.waited);
    let gating = kw::timed(&kw::DEMOTE_GATE_US);
    let mut _gate = lock_gate(&tile);
    drop(gating);
    // Keep ownership, protections and the lease intact until every byte is
    // restored. A concurrent remap can change the alias set during the wait.
    let mut restored = false;
    let mut v2_retries = 0u32;
    let fast_v2_on = super::super::vram_tiles_wait::fast_v2_enabled();
    let ranges = loop {
        let mut reg = REG.lock_for(super::remap_fast::Inflight::None);
        let Some(e) = reg.get(key) else { return true };
        if !Arc::ptr_eq(&tile, &e.tile) || tile.dead.load(SeqCst) {
            return true;
        }
        let born_frame = e.tile.born_frame;
        if !restored && must_readback(policy, &tile, e) {
            drop(reg);
            if fast_v2_on {
                let target = fast_v2::plan_wait_target(&[(key, &tile)]);
                if target.0 == [0, 0] {
                    super::super::vram_tiles_wait::note_completed_skip();
                } else if v2_retries < fast_v2::MAX_UNLOCKED_WAIT_RETRIES {
                    v2_retries += 1;
                    drop(_gate);
                    super::super::vram_tiles_wait::note_unlocked_retry();
                    let gpu = kw::timed_in(&kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
                    super::sync::wait_for_tiles(&[(key, &tile)]);
                    drop(gpu);
                    _gate = lock_gate(&tile);
                    continue;
                } else {
                    super::super::vram_tiles_wait::note_gated_fallback();
                    let gpu = kw::timed_in(&kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
                    super::sync::wait_for_tiles(&[(key, &tile)]);
                    drop(gpu);
                }
                batch.waited = true;
            } else {
                let skip_wait = (batch.waited && super::super::vram_tiles_wait::mode() == super::super::vram_tiles_wait::Mode::Off)
                    || super::pool_fast::wait_covered(pre_waited, crate::devmem::issued());
                if !skip_wait {
                    if super::pool_fast::enabled() && pre_waited.is_some() {
                        drop(_gate);
                        let t = crate::devmem::issued();
                        let gpu = kw::timed_in(&kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
                        super::sync::wait_for_tiles(&[(key, &tile)]);
                        drop(gpu);
                        pre_waited = Some(t);
                        _gate = lock_gate(&tile);
                        if tile.dead.load(SeqCst) {
                            return true;
                        }
                        if !super::pool_fast::wait_covered(pre_waited, crate::devmem::issued()) {
                            let gpu = kw::timed_in(&kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
                            super::sync::wait_for_tiles(&[(key, &tile)]);
                            drop(gpu);
                        }
                    } else {
                        let gpu = kw::timed_in(&kw::DEMOTE_GPU_US, &crate::critspan::WAIT_TILE_GPU);
                        super::sync::wait_for_tiles(&[(key, &tile)]);
                        drop(gpu);
                    }
                    batch.waited = true;
                }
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
        } else if !restored && fast_v2_on {
            super::super::vram_tiles_wait::note_readonly_demote_skip();
        }
        let mut ranges: SmallVec<[(u64, u64); 8]> = SmallVec::new();
        if fast {
            let mut aliases: SmallVec<[u64; 8]> = e.aliases.iter().copied().collect();
            coalesce_aliases_small(&mut aliases, &mut ranges);
        } else {
            ranges.extend(e.aliases.iter().map(|&va| (va, GRANULE)));
        }
        // The syscall runs with `REG` free, the tile registered and dead until it is done (`vram_tiles_open.rs`).
        let opening = if open::enabled() {
            let Some(opening) = open::try_open(&ranges) else {
                drop(reg);
                open::wait_remaps(&ranges);
                continue;
            };
            Some(opening)
        } else {
            None
        };
        tile.dead.store(true, SeqCst);
        reg = open_pages(opening.as_ref(), reg, &ranges);
        let Some((_, aliases)) = demote_entry(&mut reg, key, born_frame, policy) else { return true };
        debug_assert_eq!(aliases.len() as u64 * GRANULE, ranges.iter().map(|r| r.1).sum::<u64>(), "a view came or went while opening");
        let mark = unbind_mark();
        for &va in &aliases {
            victory_vulkan::sparse_window::demote_tile(va, GRANULE, tile.slot.memory, mark);
        }
        publish_prot(&reg);
        crate::list::stamp_memo::note_import_retired();
        drop(reg);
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
            let mut all: SmallVec<[(u64, u64); 8]> = SmallVec::with_capacity(ranges.len());
            all.extend(ranges.iter().map(|&(va, l)| (va, va + l)));
            crate::list::heap_roots::on_imports_retired(&all);
        },
        None => ranges.iter().for_each(|&(va, l)| crate::list::heap_roots::on_import_retired(va, va + l)),
    }
    DEMOTED.fetch_add(1, Relaxed);
    true
}

/// Opens `ranges` for the CPU: with `REG` free under a booking, else under `reg` (`VICTORY_DEMOTE_OPEN_OUTSIDE=0`). The guard it
/// answers is the scope that takes the tiles out of the registry.
fn open_pages<'a>(opening: Option<&open::Opening>, reg: RegGuard<'a>, ranges: &[(u64, u64)]) -> RegGuard<'a> {
    let Some(opening) = opening else {
        unprotect(ranges);
        return reg;
    };
    opening.run(reg, || unprotect(ranges), || {
        reg_merge::count_scope();
        REG.lock_for(super::remap_fast::Inflight::None)
    })
}

/// The gate of `tile`; a wait for another thread's hold (an upload, a finish, a fault) is a `wait.tile_gate` span.
fn lock_gate(tile: &TileState) -> parking_lot::MutexGuard<'_, ()> {
    super::async_demote::lock_gate(&tile.gate)
}

/// A single-tile demotion (the CPU fault path) retires its alias ranges in one call to
/// `heap_roots::on_imports_retired` (one stamp-memo generation bump and one index pass for all of them) instead of one
/// `on_import_retired` per range (`VICTORY_FAULT_RETIRE_ONCE`, default on, `=0` = per range, the behaviour before
/// 2026-12-20). A tile of w208 had ~5 alias ranges (`alias_binds` 85k over 17k tiles): each call bumped the
/// generation, so every fault made every memoized descriptor miss five times over.
fn retire_once() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = std::env::var("VICTORY_FAULT_RETIRE_ONCE").map_or(true, |v| v.trim() != "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// Most tiles whose gates one batch holds at once.
const GATED: usize = 4 * READBACK_BATCH;

/// Demotes `keys` (the result counts keys demoted or already gone, like the per-tile path) in groups
/// of [`GATED`] tiles: each group is read back and demoted under one hold of its gates.
fn demote_keys_fast(keys: &[PageKey], hint: &[(PageKey, Arc<TileState>)], policy: DemotePolicy) -> usize {
    let mut scratch = ScratchGuard::take();
    scratch.keys.clear();
    scratch.keys.extend_from_slice(keys);
    // One order for every batch thread: gates are taken in key order.
    scratch.keys.sort_unstable();
    scratch.keys.dedup();
    scratch.retired.clear();
    let keys_sorted = std::mem::take(&mut scratch.keys);
    let mut done = 0usize;
    let mut waited = false;
    let mut again_all: Vec<PageKey> = Vec::new();
    for group in keys_sorted.chunks(super::written::no_hitch::gated_limit(GATED)) {
        done += demote_group(group, hint, policy, &mut waited, &mut scratch);
        if !scratch.again.is_empty() {
            again_all.append(&mut scratch.again);
        }
    }
    scratch.keys = keys_sorted;
    let retired = std::mem::take(&mut scratch.retired);
    drop(scratch);
    if !retired.is_empty() {
        crate::list::heap_roots::on_imports_retired(&retired);
    }
    if !again_all.is_empty() {
        // Needs the GPU's bytes and was not read: the per-tile path reads it (the gates and scratch are free now).
        done += demote_keys_each(&again_all, policy);
    }
    done
}

fn demote_group(
    group: &[PageKey],
    hint: &[(PageKey, Arc<TileState>)],
    policy: DemotePolicy,
    waited: &mut bool,
    scratch: &mut DemoteScratch,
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
    let mut pre_waited = super::pool_fast::pre_wait_group(&tiles, policy, *waited);
    let gating = kw::timed(&kw::DEMOTE_GATE_US);
    let mut gates: Vec<Option<_>> = if super::super::vram_tiles_wait::fast_v2_enabled() {
        let gate_refs: SmallVec<[&parking_lot::Mutex<()>; 16]> = tiles.iter().map(|(_, t)| &t.gate).collect();
        fast_v2::acquire_gates_ordered(&gate_refs, super::async_demote::lock_gate)
    } else {
        tiles.iter().map(|(_, t)| Some(lock_gate(t))).collect()
    };
    drop(gating);

    // What needs the GPU's bytes; a tile gone or dead meanwhile is done.
    let mut live: Vec<(PageKey, &Arc<TileState>)> = Vec::with_capacity(tiles.len());
    let mut live_ti: Vec<usize> = Vec::with_capacity(tiles.len());
    scratch.read_idx.clear();
    // One guard for the validation and, when nothing needs the GPU's bytes, the demoting scope too (`vram_tiles_demote_reg.rs`).
    let mut held = Some(REG.lock_for(super::remap_fast::Inflight::None));
    reg_merge::count_scope();
    {
        let reg = held.as_ref().expect("just taken");
        let async_on = super::async_demote::enabled();
        let drop_dead = super::written::no_hitch::enabled() || async_on;
        for (ti, (key, tile)) in tiles.iter().enumerate() {
            match reg.get(*key) {
                Some(e) if Arc::ptr_eq(tile, &e.tile) && !tile.dead.load(SeqCst) => {
                    if must_readback(policy, tile, e) { scratch.read_idx.push(live.len()); }
                    live.push((*key, tile));
                    live_ti.push(ti);
                }
                _ => {
                    if drop_dead {
                        gates[ti] = None;
                        if async_on { super::async_demote::note_dead_gate_dropped(); }
                    }
                    done += 1;
                }
            }
        }
    }
    let read_n = scratch.read_idx.len();
    kw::DEMOTE_TILES_READBACK.fetch_add(read_n as u64, Relaxed);
    kw::DEMOTE_TILES_CLEAN.fetch_add((live.len() - read_n) as u64, Relaxed);
    // Phase 1 clean-first split (`VICTORY_TILE_ASYNC_DEMOTE=1`): demote and release clean gates first.
    let mut dirty_ti: Vec<usize> = Vec::new();
    let (clean_idx, do_split) = super::async_demote::split_clean_dirty(live.len(), &scratch.read_idx);
    if do_split {
        let clean_live: Vec<(PageKey, &Arc<TileState>)> = clean_idx.iter().map(|&i| live[i]).collect();
        let mut clean_again = Vec::new();
        scratch.was_read.clear();
        scratch.read_ok.clear();
        let (clean_gone, clean_open, clean_reg) = loop {
            let reg = match held.take() {
                Some(g) => { kw::DEMOTE_REG_MERGED.fetch_add(1, Relaxed); g }
                None => { reg_merge::count_scope(); REG.lock_for(super::remap_fast::Inflight::None) }
            };
            let g = pick_live(&reg, &clean_live, policy, fast, scratch);
            if scratch.gone_idx.is_empty() || !open::enabled() {
                break (g, None, reg);
            }
            match open::try_open(&scratch.ranges) {
                Some(op) => break (g, Some(op), reg),
                None => { drop(reg); open::wait_remaps(&scratch.ranges); }
            }
        };
        done += clean_gone;
        if !scratch.again.is_empty() {
            clean_again.append(&mut scratch.again);
        }
        if scratch.gone_idx.is_empty() {
            drop(clean_reg);
        } else {
            for &i in &scratch.gone_idx {
                clean_live[i].1.dead.store(true, SeqCst);
            }
            let mut clean_reg = open_pages(clean_open.as_ref(), clean_reg, &scratch.ranges);
            let mark = unbind_mark();
            scratch.gone_idx.retain(|&i| {
                let (key, tile) = clean_live[i];
                let Some((_, aliases)) = demote_entry(&mut clean_reg, key, tile.born_frame, policy) else { return false };
                for &va in &aliases {
                    victory_vulkan::sparse_window::demote_tile(va, GRANULE, tile.slot.memory, mark);
                }
                true
            });
            publish_prot(&clean_reg);
            crate::list::stamp_memo::note_import_retired();
            drop(clean_reg);
            scratch.retired.extend(scratch.ranges.iter().map(|&(va, l)| (va, va + l)));
        }
        drop(clean_open);
        for &i in &clean_idx {
            gates[live_ti[i]] = None;
        }
        let clean_n = scratch.gone_idx.len();
        if fast && clean_n != 0 {
            fast::bump_skip_epoch();
        }
        if let Some(pool) = POOL.get() {
            for &i in &scratch.gone_idx {
                let t = clean_live[i].1;
                crate::remap::retire(Box::new(TileLease { pool: pool.clone(), slab_id: t.slot.slab_id, slot_idx: t.slot.slot_idx }));
            }
        }
        DEMOTED.fetch_add(clean_n as u64, Relaxed);
        readback::BATCH_DEMOTED.fetch_add(clean_n as u64, Relaxed);
        super::async_demote::note_clean_first(clean_n);
        done += clean_n;
        let dirty_live: Vec<(PageKey, &Arc<TileState>)> = scratch.read_idx.iter().map(|&i| live[i]).collect();
        dirty_ti.extend(scratch.read_idx.iter().map(|&i| live_ti[i]));
        live = dirty_live;
        scratch.read_idx.clear();
        scratch.read_idx.extend(0..live.len());
        scratch.again = clean_again;
    }
    let mut deferred_again = if do_split { std::mem::take(&mut scratch.again) } else { Vec::new() };
    if !reg_merge::keep_guard(reg_merge::enabled(), read_n) { held = None; }
    scratch.read_ok.clear();
    scratch.was_read.clear();
    if read_n > 0 {
        scratch.read_ok.resize(live.len(), false);
        scratch.was_read.resize(live.len(), false);
        if !*waited || super::super::vram_tiles_wait::mode() != super::super::vram_tiles_wait::Mode::Off {
            let wait: Vec<(PageKey, &Arc<TileState>)> = scratch.read_idx.iter().map(|&i| (live[i].0, live[i].1)).collect();
            let ti = if do_split { &dirty_ti[..] } else { &live_ti[..] };
            if super::super::vram_tiles_wait::fast_v2_enabled() {
                fast_v2::wait_for_dirty_retry_v2(&tiles, &wait, &mut gates, ti, &mut pre_waited);
            } else {
                super::pool_fast::wait_for_dirty_retry(&tiles, &wait, &mut gates, ti, &mut pre_waited);
            }
            *waited = true;
        }
        let read_live: Vec<usize> = scratch.read_idx.iter().copied().filter(|&i| !live[i].1.dead.load(SeqCst)).collect();
        for &i in &read_live { scratch.was_read[i] = true; }
        let items: Vec<(PageKey, &TileState)> = read_live.iter().map(|&i| (live[i].0, &**live[i].1)).collect();
        let reading = kw::timed_in(&kw::DEMOTE_READBACK_US, &crate::critspan::WAIT_TILE_READBACK);
        let results = if items.is_empty() { Vec::new() } else { readback_tiles_to_fd(&items) };
        drop(reading);
        for (i, res) in read_live.into_iter().zip(results) {
            match res {
                Ok(written) => { READBACK_BYTES.fetch_add(written, Relaxed); scratch.read_ok[i] = true; }
                Err(why) => tracing::error!(why, backing = live[i].0.0, page_idx = live[i].0.1, "tile readback failed, retaining VRAM"),
            }
        }
    }
    let (gone, opening, reg) = loop {
        let reg = match held.take() {
            Some(guard) => { kw::DEMOTE_REG_MERGED.fetch_add(1, Relaxed); guard }
            None => { reg_merge::count_scope(); REG.lock_for(super::remap_fast::Inflight::None) }
        };
        let gone = pick_live(&reg, &live, policy, fast, scratch);
        if scratch.gone_idx.is_empty() || !open::enabled() { break (gone, None, reg); }
        match open::try_open(&scratch.ranges) {
            Some(opening) => break (gone, Some(opening), reg),
            None => {
                drop(reg);
                open::wait_remaps(&scratch.ranges);
            }
        }
    };
    done += gone;
    if scratch.gone_idx.is_empty() {
        drop(reg);
    } else {
        for &i in &scratch.gone_idx {
            live[i].1.dead.store(true, SeqCst);
        }
        // One pass over the group's pages with `REG` free, its tiles registered and dead until it is done (`vram_tiles_open.rs`).
        let mut reg = open_pages(opening.as_ref(), reg, &scratch.ranges);
        let mark = unbind_mark();
        scratch.gone_idx.retain(|&i| {
            let (key, tile) = live[i];
            // The gates are held, so nobody else can have taken it out; its lease is retired only by who did.
            let Some((_, aliases)) = demote_entry(&mut reg, key, tile.born_frame, policy) else { return false };
            for &va in &aliases {
                victory_vulkan::sparse_window::demote_tile(va, GRANULE, tile.slot.memory, mark);
            }
            true
        });
        publish_prot(&reg);
        crate::list::stamp_memo::note_import_retired();
        drop(reg);
        scratch.retired.extend(scratch.ranges.iter().map(|&(va, l)| (va, va + l)));
    }
    drop(opening);
    drop(gates);
    if fast && !scratch.gone_idx.is_empty() {
        fast::bump_skip_epoch();
    }
    if let Some(pool) = POOL.get() {
        for &i in &scratch.gone_idx {
            let t = live[i].1;
            crate::remap::retire(Box::new(TileLease { pool: pool.clone(), slab_id: t.slot.slab_id, slot_idx: t.slot.slot_idx }));
        }
    }
    if !deferred_again.is_empty() {
        scratch.again.append(&mut deferred_again);
    }
    let gone_n = scratch.gone_idx.len();
    DEMOTED.fetch_add(gone_n as u64, Relaxed);
    readback::BATCH_DEMOTED.fetch_add(gone_n as u64, Relaxed);
    readback::DEMOTE_BATCHES.fetch_add(1, Relaxed);
    done + gone_n
}

/// Which of `live` this scope may demote, into `scratch.gone_idx` with their pages in `scratch.ranges` (coalesced over the group when
/// `fast`), and `scratch.again` for the ones that need the GPU's bytes after all. Answers how many were gone already. Changes nothing in
/// the registry: it runs again after a wait for a remap.
fn pick_live(
    reg: &super::reglock::Registry,
    live: &[(PageKey, &Arc<TileState>)],
    policy: DemotePolicy,
    fast: bool,
    scratch: &mut DemoteScratch,
) -> usize {
    scratch.gone_idx.clear();
    scratch.aliases_all.clear();
    scratch.ranges.clear();
    scratch.again.clear();
    let mut gone = 0;
    let has_reads = !scratch.was_read.is_empty();
    for (i, &(key, tile)) in live.iter().enumerate() {
        let tile_was_read = has_reads && scratch.was_read[i];
        if tile_was_read && !scratch.read_ok[i] {
            continue; // readback failed: the tile stays in VRAM, not counted
        }
        let Some(e) = reg.get(key).filter(|e| Arc::ptr_eq(tile, &e.tile) && !tile.dead.load(SeqCst)) else {
            gone += 1;
            continue;
        };
        // A tile read back (or not) above may have become one that needs it while `REG` was free.
        if !tile_was_read && must_readback(policy, tile, e) {
            scratch.again.push(key);
            continue;
        }
        scratch.aliases_all.extend(e.aliases.iter().copied());
        scratch.gone_idx.push(i);
    }
    if fast {
        fast::coalesce_page_ranges_into(&mut scratch.aliases_all, &mut scratch.ranges);
    } else {
        scratch.ranges.extend(scratch.aliases_all.iter().map(|&va| (va, GRANULE)));
    }
    gone
}

#[cfg(test)]
#[path = "vram_tiles_demote_tests.rs"]
mod tests;
