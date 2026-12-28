//! `VICTORY_VRAM_TILES_SEAM_WT=1` (default off): a view's seam pages stay VRAM tiles, and the CPU writes
//! to them through a write-through protocol instead of demoting them.
//!
//! **The case** (w90/w92: 346 and 327 `keep_whole` mixed views, 23 of the 24 logged in w90 and 24 of 24
//! in w92 have the seam page as `first_gap`). A GPU view starts or ends inside a 64 KiB page it shares
//! with an allocation the CPU writes. Each CPU store used to demote that page's tile (strike, cooldown,
//! ban) and with it the whole view (`eed314ce`: 27.4 ms in host RAM, 0.007 ms in VRAM). Host-binding
//! the page (`vram_tiles_hostbind.rs`) failed on this driver (G15: host import memory is not in the
//! sparse buffer's memory types). So the page stays a tile, and the CPU's bytes go to VRAM instead.
//!
//! **Protocol.** Rules of the bytes are in [`super::seam_model`] (reference-model tested).
//! - CPU read of a page the GPU may have written: the existing snapshot (`PROT_NONE` -> readback ->
//!   `PROT_READ`), now merged so pending CPU deltas win (`write_back`).
//! - CPU write: the page is `PROT_READ` (a snapshot first if it was trapped). The fault copies the
//!   host page as the shadow, opens the page `PROT_READ|PROT_WRITE` and marks it dirty; later stores
//!   cost nothing.
//! - Flush, before a submission is issued (`record.rs`) and again when it has been issued (`rearm`):
//!   per dirty page, with its gate held, the page is closed (`PROT_NONE` when the GPU may write the
//!   tile, else `PROT_READ`), its CPU deltas against the shadow are cut and **all dirty pages' deltas go
//!   up in one batched copy**. Only delta bytes are copied: a submission in flight may be writing the
//!   bytes around them.
//! - A demotion reads the tile back through the same merge, so the host file ends up the page.
//!
//! **Holds (`VICTORY_VRAM_TILES_SEAM_HOLD=1`, default off).** Marking a page drops its cooldown, so a mixed view's fallback could not hold
//! it off the tiles: view A marked and promoted a page, view B (mixed for a CPU-hot page elsewhere) demoted it, and A marked it again,
//! each time with a GPU wait and a readback (w249, `docs/status/vram-tiles-cooling-2026-12-24.md`). With the switch a demotion with a
//! hold takes the mark away and the page is not marked again until the hold ends (`TileRegistry::set_seam_yields`).
//!
//! **Fast path (`VICTORY_VRAM_TILES_SEAM_FAST=1`, default off).** Eliminates the `seam_dirty` fault storm:
//! - Single-gate `enter_write`: holds `tile.gate` once across snapshot + `shadow` capture + direct
//!   `PROT_NONE -> PROT_READ|PROT_WRITE`, closing the lock gap (no double fault, accurate `StaleRetry` outcome).
//! - Stay-open write-through for `!tile.gpu_writable` pages: `flush_dirty` updates `shadow` with the exact
//!   captured delta bytes uploaded (`apply_synced`) and leaves the page `PROT_READ|PROT_WRITE`, closing it
//!   only after `VICTORY_VRAM_TILES_SEAM_IDLE_FLUSHES` (64) zero-delta flushes or if `gpu_writable` flips on.
//! - Flat delta packing (one `Vec<u8>` per tile instead of one per byte range) and immediate gate release
//!   for clean stay-open pages.
//! - Optional `VICTORY_VRAM_TILES_SEAM_WT_BUDGET` (default `0` = unlimited to keep the full PCIe win):
//!   a `gpu_writable` seam page exceeding N trapped write faults in 30 frames yields its mark to `FaultCooldown`.
//!
//! **Pages that keep faulting (`VICTORY_VRAM_TILES_SEAM_ADAPT=1`, default off)** go home and are held there: [`adapt`].
//!
//! Lock order: tile gate -> `REG` -> `SEAMS`. `VICTORY_VRAM_TILES_SEAM_WT_MAX` caps the seam pages (4096).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Relaxed, SeqCst}};
use std::time::Duration;

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::PageKey;

use super::super::vram_host::{rearm as protect_none, reprotect_read};
use super::fault::{self, Outcome};
use super::seam_model::{SeamBudget, SeamPage};
use super::{POOL, REG, TileState, fast, hostbind, publish_prot};

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_VRAM_TILES_SEAM_WT") {
        Some(v) => v == "1",
        None => adapt::v2_enabled(),
    })
}

pub(super) fn adapt_v2_active() -> bool {
    adapt::v2_active()
}

pub(super) fn adapt_is_held(key: PageKey, now: u64) -> bool {
    adapt::is_held(key, now)
}

pub(super) fn note_v2_precheck_skip() {
    adapt::note_precheck_skip();
}

pub(super) fn note_v2_cool_cap() {
    adapt::note_cool_cap();
}

pub(super) fn v2_quarantine_first() -> u64 {
    adapt::V2_QUARANTINE_FIRST
}

pub(super) fn v2_quarantine_max() -> u64 {
    adapt::V2_QUARANTINE_MAX
}

pub(super) fn fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| adapt::enabled() || std::env::var_os("VICTORY_VRAM_TILES_SEAM_FAST").is_some_and(|v| v == "1"))
}

fn hold_binds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| adapt::enabled() || std::env::var_os("VICTORY_VRAM_TILES_SEAM_HOLD").is_some_and(|v| v == "1"))
}

fn cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_SEAM_WT_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096))
}

fn idle_limit() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_SEAM_IDLE_FLUSHES").ok().and_then(|v| v.parse().ok()).unwrap_or(64))
}

fn fault_budget() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_SEAM_WT_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

#[path = "vram_tiles_seam_fast.rs"]
mod fast_path;
#[path = "vram_tiles_seam_adapt.rs"]
mod adapt;

static SEAMS: Mutex<BTreeMap<PageKey, SeamPage>> = Mutex::new(BTreeMap::new());
static BUDGET: Mutex<SeamBudget> = Mutex::new(SeamBudget::new());
static DIRTY: AtomicUsize = AtomicUsize::new(0);
static VIEWS: AtomicU64 = AtomicU64::new(0);
static MARKED: AtomicU64 = AtomicU64::new(0);
static NO_PLAN: AtomicU64 = AtomicU64::new(0);
static HELD_OFF: AtomicU64 = AtomicU64::new(0);
static WRITE_FAULTS: AtomicU64 = AtomicU64::new(0);
static FLUSHES: AtomicU64 = AtomicU64::new(0);
static FLUSH_TILES: AtomicU64 = AtomicU64::new(0);
static DELTA_BYTES: AtomicU64 = AtomicU64::new(0);
static DELTA_RANGES: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static UPLOAD_FAILED: AtomicU64 = AtomicU64::new(0);
static MERGES: AtomicU64 = AtomicU64::new(0);
static FAST_SINGLE_GATE: AtomicU64 = AtomicU64::new(0);
static FAST_STALE_RETRIES: AtomicU64 = AtomicU64::new(0);
static FAST_STAY_OPEN_HITS: AtomicU64 = AtomicU64::new(0);
static FAST_STAY_OPEN_IDLE: AtomicU64 = AtomicU64::new(0);
static FAST_IDLE_CLOSES: AtomicU64 = AtomicU64::new(0);
static FAST_FLIP_CLOSES: AtomicU64 = AtomicU64::new(0);
static FAST_BUDGET_YIELDS: AtomicU64 = AtomicU64::new(0);

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("views_whole", &VIEWS), ("pages_marked", &MARKED), ("no_plan", &NO_PLAN), ("held_off", &HELD_OFF), ("write_faults", &WRITE_FAULTS),
        ("flushes", &FLUSHES), ("flush_tiles", &FLUSH_TILES), ("delta_bytes", &DELTA_BYTES), ("delta_ranges", &DELTA_RANGES),
        ("flush_skipped", &SKIPPED), ("upload_failed", &UPLOAD_FAILED), ("readback_merges", &MERGES),
        ("fast_single_gate", &FAST_SINGLE_GATE), ("fast_stale_retries", &FAST_STALE_RETRIES),
        ("fast_stay_open_hits", &FAST_STAY_OPEN_HITS), ("fast_stay_open_idle", &FAST_STAY_OPEN_IDLE),
        ("fast_idle_closes", &FAST_IDLE_CLOSES), ("fast_flip_closes", &FAST_FLIP_CLOSES),
        ("fast_budget_yields", &FAST_BUDGET_YIELDS),
    ] {
        out.push((format!("vram_tiles.seam_{n}"), v.load(Relaxed)));
    }
    out.push(("vram_tiles.seam_dirty_now".into(), DIRTY.load(Relaxed) as u64));
    adapt::counts(out);
}

fn recount(m: &BTreeMap<PageKey, SeamPage>) {
    DIRTY.store(m.values().filter(|p| p.is_dirty()).count(), Relaxed);
}

/// Runs `f` on the host bytes of the tile's page (a private mapping of the memfd, not the title's view).
fn with_mem<R>(tile: &TileState, key: PageKey, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    crate::phys::backing_io::read_with(tile.fd.fd(), key.1 * GRANULE, GRANULE, f)
}

/// `PROT_READ | PROT_WRITE` on title ranges whose trap counts stay as they are.
fn open_for_write(ranges: &[(u64, u64)]) -> Result<(), String> {
    #[cfg(unix)]
    {
        let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::TileProtect);
        for &(a, l) in ranges {
            // Protected title views of tiles (the registry lock is held: no remap races it). Not a bare `mprotect`: a guard marker outlives it.
            crate::devmem::orphan::open_rw(a, l)?;
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = ranges;
        Err("no seam write-through on this host".into())
    }
}

/// A CPU write fault on a seam tile whose page is `PROT_READ` (the caller snapshots a trapped one
/// first). `true` = handled, the write retries; `false` = demote as before.
pub(super) fn enter_dirty(key: PageKey, tile: &Arc<TileState>) -> bool {
    // A busy gate: the write faults again (the service must not wait on it for good).
    let Some(_gate) = super::fault::lock_gate(tile) else { return true };
    if tile.dead.load(SeqCst) {
        return true;
    }
    let reg = REG.lock();
    let Some(e) = reg.get(key) else { return true };
    if !Arc::ptr_eq(&e.tile, tile) || e.prot_none {
        // Gone, or rearmed since the snapshot: the write faults again and snapshots again.
        return true;
    }
    let ranges = fast::coalesce_page_ranges(e.aliases.iter().copied().collect());
    let began = {
        let mut m = SEAMS.lock();
        match with_mem(tile, key, |mem| m.entry(key).or_default().begin_write(mem)) {
            Some(b) => {
                recount(&m);
                b
            }
            None => return false,
        }
    };
    // The merge in `write_back` and the flush rely on a snapshot having been read: nothing may punch the page.
    tile.snapshot_started.store(true, SeqCst);
    if let Err(why) = open_for_write(&ranges) {
        tracing::warn!(why, backing = key.0, page = key.1, "seam write-through: cannot open the page for writing");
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

/// Entry point from `sync::on_fault` for a CPU write to a seam (or `rare_writes`-kept) tile.
pub(super) fn handle_fault_write(key: PageKey, tile: &Arc<TileState>, prot_none: bool, keep: bool) -> bool {
    if fast_enabled() {
        return fast_path::enter_write(key, tile, keep).unwrap_or(false);
    }
    let trapped = if prot_none { super::sync::snapshot_tile_to_read(key, tile).is_ok() } else { true };
    if trapped && enter_dirty(key, tile) {
        if keep {
            super::rare::kept();
        }
        fault::outcome(Outcome::SeamDirty);
        return true;
    }
    false
}

/// A guest read of the trapped tile `key` (`VICTORY_VRAM_TILES_SEAM_ADAPT`): `Some(false)` = a snapshot, the seam tile stays; `Some(true)` =
/// it keeps faulting, send it home; `None` = no seam page, or the switch is off.
pub(super) fn guest_read_yields(key: PageKey) -> Option<bool> {
    if !adapt::enabled() {
        return None;
    }
    let mut reg = REG.lock();
    reg.is_seam(key).then(|| adapt::trapped(&mut reg, key, true))
}

/// Drops any shadow or fault-budget state when `key` is demoted out of `REG`.
/// Lock order: caller holds `tile.gate -> REG` (`reg` is its registry).
pub(super) fn on_demoted(reg: &mut super::reglock::Registry, key: PageKey) {
    if adapt::enabled() {
        adapt::demoted(reg, key);
    }
    if DIRTY.load(Relaxed) != 0 {
        let mut m = SEAMS.lock();
        if m.remove(&key).is_some() {
            recount(&m);
        }
    }
    if fault_budget() != 0 {
        BUDGET.lock().forget(key);
    }
}

/// Closes every dirty seam page and uploads its CPU deltas to its tile, in one batched copy.
pub(super) fn flush_dirty() {
    if DIRTY.load(Relaxed) == 0 {
        return;
    }
    if fast_enabled() {
        fast_path::flush_dirty_fast();
        return;
    }
    let (Some(q), Some(pool)) = (crate::record::shared(), POOL.get()) else { return };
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
    // Declared after `tiles`: the guards drop first.
    let mut held = Vec::with_capacity(tiles.len());
    let mut segs: Vec<Vec<(u64, Vec<u8>)>> = Vec::new();
    let mut keys_done: Vec<PageKey> = Vec::new();
    let mut slots = Vec::new();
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
        {
            let mut reg = REG.lock();
            let Some(e) = reg.get(*key) else { continue };
            let ranges = fast::coalesce_page_ranges(e.aliases.iter().copied().collect());
            let none = tile.gpu_writable.load(SeqCst) || e.prot_none;
            let was_none = e.prot_none;
            if let Err(why) = if none { protect_none(&ranges) } else { reprotect_read(&ranges) } {
                tracing::warn!(why, backing = key.0, page = key.1, "seam write-through: cannot close the page");
                SKIPPED.fetch_add(1, Relaxed);
                continue;
            }
            if none && !was_none && reg.set_prot_none(*key, true) {
                if let Some(e) = reg.get_mut(*key) {
                    e.rearms = e.rearms.wrapping_add(1);
                }
                closed = true;
            }
        }
        let cut = {
            let m = SEAMS.lock();
            let Some(page) = m.get(key) else { continue };
            with_mem(tile, *key, |mem| {
                page.deltas(mem).into_iter().map(|(a, b)| (a as u64, mem[a..b].to_vec())).collect::<Vec<_>>()
            })
        };
        let Some(cut) = cut else {
            SKIPPED.fetch_add(1, Relaxed);
            continue;
        };
        held.push(gate);
        keys_done.push(*key);
        slots.push(tile.slot);
        segs.push(cut);
    }
    if closed {
        publish_prot(&REG.lock());
    }
    if keys_done.is_empty() {
        return;
    }
    let items: Vec<_> = slots.iter().zip(&segs).map(|(s, c)| (*s, c.iter().map(|(o, b)| (*o, b.as_slice())).collect::<Vec<_>>())).collect();
    let bytes: u64 = segs.iter().flatten().map(|(_, b)| b.len() as u64).sum();
    let ranges: u64 = segs.iter().map(|c| c.len() as u64).sum();
    match pool.upload_deltas(q.device(), &items) {
        Ok(()) => {
            let mut m = SEAMS.lock();
            for key in &keys_done {
                if let Some(mut p) = m.remove(key) {
                    p.synced(); // clean: the entry is dropped until the next write fault
                }
            }
            recount(&m);
            FLUSHES.fetch_add(1, Relaxed);
            FLUSH_TILES.fetch_add(keys_done.len() as u64, Relaxed);
            DELTA_BYTES.fetch_add(bytes, Relaxed);
            DELTA_RANGES.fetch_add(ranges, Relaxed);
            super::UPLOAD_BYTES.fetch_add(bytes, Relaxed);
        }
        Err(why) => {
            // The shadows stay: the next flush cuts the same deltas again.
            UPLOAD_FAILED.fetch_add(1, Relaxed);
            tracing::error!(why, tiles = keys_done.len(), "seam write-through: delta upload failed");
        }
    }
    drop(held);
}

/// Closes an open dirty page for writes, so that no CPU store lands between the merge reading the host bytes and its result being written
/// over them (a mixed view's demotion reads back pages that are open). A store that comes now faults and waits for the gate the caller holds.
fn close_for_merge(key: PageKey, tile: &TileState) {
    if !SEAMS.lock().get(&key).is_some_and(SeamPage::is_dirty) {
        return;
    }
    let reg = REG.lock();
    let Some(e) = reg.get(key).filter(|e| !e.prot_none && std::ptr::eq(Arc::as_ptr(&e.tile), tile)) else { return };
    if let Err(why) = reprotect_read(&fast::coalesce_page_ranges(e.aliases.iter().copied().collect())) {
        tracing::warn!(why, backing = key.0, page = key.1, "seam write-through: cannot close the page for its readback");
    }
}

/// A tile is read back into its host file: pending CPU deltas stay on top of the VRAM bytes. The caller holds the gate, not `REG`.
pub(super) fn merge_readback(key: PageKey, tile: &TileState, vram: &[u8]) -> Option<Vec<u8>> {
    if DIRTY.load(Relaxed) == 0 {
        return None;
    }
    if adapt::enabled() {
        close_for_merge(key, tile);
    }
    let mut m = SEAMS.lock();
    let page = m.get_mut(&key)?;
    let out = with_mem(tile, key, |mem| page.merge_readback(vram, mem)).flatten();
    recount(&m);
    if out.is_some() {
        MERGES.fetch_add(1, Relaxed);
    }
    out
}

/// Host bytes `[off, off + bytes.len())` of the page were uploaded whole (a DMA write of the backing).
pub(super) fn resync(key: PageKey, off: u64, bytes: &[u8]) {
    if DIRTY.load(Relaxed) == 0 {
        return;
    }
    if let Some(p) = SEAMS.lock().get_mut(&key) {
        p.resync(off as usize, bytes);
    }
}

/// Makes `[start, start + len)` whole by keeping its seam pages as tiles. `true` = the caller re-checks
/// that the view is device-contiguous now; `false` = nothing was tried (a page that is not a seam page
/// is uncovered, or no room for more seam pages).
pub(super) fn cover_view(start: u64, len: u64) -> bool {
    if !enabled() || len == 0 || len > super::MAX_ENSURE_SPAN {
        return false;
    }
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    let heap = crate::list::heap_roots::geometry().map(|(s, c, st)| (s, s.saturating_add(u64::from(c).saturating_mul(st))));
    let mut mark = Vec::new();
    {
        let reg = REG.lock();
        let mut va = lo;
        while va < hi {
            if reg.owner(va).is_none() {
                let run = super::super::run_at(va).filter(|r| r.fd >= 0 && r.va <= va && r.va.saturating_add(r.len) >= va + GRANULE);
                let in_heap = heap.is_some_and(|(s, e)| va < e && va.saturating_add(GRANULE) > s);
                let Some(run) = run.filter(|_| hostbind::is_seam(start, len, va) && !in_heap) else {
                    NO_PLAN.fetch_add(1, Relaxed);
                    return false;
                };
                let off = run.offset + (va - run.va);
                if off % GRANULE != 0 || reg.is_va_excluded(va) || super::pin::overlaps_va(va) {
                    NO_PLAN.fetch_add(1, Relaxed);
                    return false;
                }
                mark.push((va, (run.backing, off / GRANULE)));
            }
            va += GRANULE;
        }
    }
    if mark.is_empty() {
        return false;
    }
    {
        let mut reg = REG.lock();
        if reg.seam_keys().len() + mark.len() > cap() {
            NO_PLAN.fetch_add(1, Relaxed);
            return false;
        }
        reg.set_seam_yields(hold_binds());
        let now = crate::frame::current();
        let held = if adapt::enabled() {
            adapt::holds(mark.iter().map(|m| m.1), len, now)
        } else {
            fast_enabled() && fault_budget() > 0 && mark.iter().any(|&(_, key)| reg.is_host_or_cooling(key, now))
        };
        if held || mark.iter().any(|&(_, key)| reg.seam_vetoed(key, now)) {
            HELD_OFF.fetch_add(1, Relaxed);
            return false;
        }
        for &(_, key) in &mark {
            MARKED.fetch_add(u64::from(reg.mark_seam(key)), Relaxed);
        }
    }
    for &(va, _) in &mark {
        super::batch::ensure_span(va, GRANULE);
    }
    VIEWS.fetch_add(1, Relaxed);
    true
}

/// Once a second: seam marks and shadows of pages that are not tiles any more are dropped (the next
/// `keep_whole` of a view that still needs them marks them again).
pub(super) fn tick() {
    if !enabled() {
        return;
    }
    let mut reg = REG.lock();
    for key in reg.seam_keys() {
        if reg.get(key).is_none() {
            reg.unmark_seam(key);
        }
    }
    let mut m = SEAMS.lock();
    m.retain(|k, _| reg.get(*k).is_some());
    recount(&m);
}
