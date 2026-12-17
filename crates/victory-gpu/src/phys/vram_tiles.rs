//! `VICTORY_VRAM_TILES=1`: Phase 1 & Phase 2 Tile-Backed Virtual-VA Sparse VRAM Engine.
//!
//! Physical 64 KiB pages `(backing, page_idx)` are promoted into 8 MiB strictly `DEVICE_LOCAL`
//! (`!HOST_VISIBLE` = 0 BAR1) [`TileSlabPool`] slabs and bound into `[0, 512 GiB)` sparse
//! window at *all* live virtual alias VAs from `BACKING_VIEWS`. Contiguous title views become
//! device-contiguous with zero seams and zero `VK_EXT_external_memory_host` memfd pinning.

#[path = "vram_tiles_sync.rs"]
mod sync;

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Relaxed, SeqCst}};
use std::sync::{Arc, LazyLock, OnceLock, Weak};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::park::Fault;
use victory_devmem::vram::upload_segments;
use victory_devmem::vram_tiles::{PageKey, TileMap, TileRegistry};
use victory_vulkan::sparse_window::slabs::{TILE_SIZE, TileSlabPool, TileSlot};

use super::vram::{BACKING_VIEWS, config};
use super::vram_host::{data_ranges, forget, protect, unprotect};
use super::vram_sparse::register_order;
use crate::devmem::backing::Held;

const MAX_ENSURE_SPAN: u64 = 512 << 20;
const LOG_FIRST: u64 = 32;

pub(super) struct TileState {
    pub(super) slot: TileSlot,
    pub(super) keep: Weak<dyn Any + Send + Sync>,
    pub(super) fd: Arc<Held>,
    pub(super) ready: super::vram_ready::Ready,
    pub(super) dead: AtomicBool,
    pub(super) gate: Mutex<()>,
    pub(super) used: AtomicU64,
}

struct TileLease {
    pool: Arc<TileSlabPool>,
    slab_id: u32,
    slot_idx: u16,
}

impl Drop for TileLease {
    fn drop(&mut self) {
        self.pool.free_tile(self.slab_id, self.slot_idx);
    }
}

static POOL: OnceLock<Arc<TileSlabPool>> = OnceLock::new();
static PUBLISHED: LazyLock<ArcSwap<TileMap>> = LazyLock::new(|| ArcSwap::from_pointee(TileMap::default()));
static REG: LazyLock<Mutex<TileRegistry<Arc<TileState>>>> = LazyLock::new(|| Mutex::new(TileRegistry::default()));
static MAKE: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
static TICKING: AtomicBool = AtomicBool::new(false);
static LIVE: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU64 = AtomicU64::new(0);
static WIN_INFO: OnceLock<Option<(u64, victory_vulkan::sparse_window::Geometry, u32)>> = OnceLock::new();

static PROMOTED: AtomicU64 = AtomicU64::new(0);
static DEMOTED: AtomicU64 = AtomicU64::new(0);
static ALIAS_BINDS: AtomicU64 = AtomicU64::new(0);
static FAST_HITS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static READBACK_BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether tile-backed sparse VRAM is active on this discrete GPU. Bypasses completely on UMA.
pub(crate) fn enabled() -> bool {
    if !victory_vulkan::sparse_window::tiles_requested() || crate::devmem::unified_memory() {
        return false;
    }
    config().is_ok() && win_info().is_some()
}

fn win_info() -> Option<(u64, victory_vulkan::sparse_window::Geometry, u32)> {
    *WIN_INFO.get_or_init(|| {
        let q = crate::record::shared()?;
        register_order();
        victory_vulkan::sparse_window::window_info(q.device())
    })
}

fn slab_pool() -> Option<&'static Arc<TileSlabPool>> {
    let q = crate::record::shared()?;
    Some(POOL.get_or_init(|| {
        crate::counters::register_provider(counts_provider);
        Arc::new(TileSlabPool::new(q.device()))
    }))
}

fn publish(reg: &TileRegistry<Arc<TileState>>) {
    let Some((base, geom, _)) = win_info() else { return };
    PUBLISHED.store(Arc::new(reg.snapshot_map(base, geom.origin, geom.size)));
    LIVE.store(reg.len() as u64, Relaxed);
}

fn start_tick() {
    if !TICKING.swap(true, SeqCst) {
        let _ = std::thread::Builder::new().name("vram-tiles-tick".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            sync::tick();
        });
    }
}

/// Fast-path BDA lookup + lazy promotion for a view `[address, address + byte_size)` in pool VRAM.
pub(crate) fn stamp_device_address(address: u64, byte_size: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    let want = byte_size.max(1);
    let snap = PUBLISHED.load();
    if snap.device_room(address).is_some_and(|r| r >= want) {
        FAST_HITS.fetch_add(1, Relaxed);
        return snap.device_address(address);
    }
    drop(snap);
    if !crate::devmem::pool::contains(address) {
        return None;
    }
    ensure_span(address, want);
    PUBLISHED.load().device_address(address)
}

/// Contiguous GPU-accessible room from `address` in tile-backed sparse VRAM.
pub(crate) fn device_room(address: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    PUBLISHED.load().device_room(address)
}

/// O(log N) window BDA lookup without allocating/promoting.
pub(crate) fn device_address_of(address: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    PUBLISHED.load().device_address(address)
}

/// Single-page promotion entrypoint for `phys::place` callers.
pub(crate) fn place_address(address: u64) -> Option<super::Place> {
    if !enabled() || !crate::devmem::pool::contains(address) {
        return None;
    }
    ensure_span(address, 1);
    let snap = PUBLISHED.load();
    let (_, hi) = snap.span_at(address)?;
    let va_lo = address & !(GRANULE - 1);
    let device = snap.device_address(va_lo)?;
    Some(super::Place { va_lo, va_hi: hi, buffer: 0, device, into: 0 })
}

fn ensure_span(address: u64, byte_size: u64) {
    let start_page = address & !(GRANULE - 1);
    let end_page = address
        .saturating_add(byte_size.min(MAX_ENSURE_SPAN))
        .saturating_add(GRANULE - 1)
        & !(GRANULE - 1);
    let mut at = start_page;
    while at < end_page {
        let snap = PUBLISHED.load();
        if let Some(room) = snap.device_room(at) {
            at = at.saturating_add(room) & !(GRANULE - 1);
            if at <= start_page {
                break;
            }
            continue;
        }
        drop(snap);
        if !crate::devmem::pool::contains(at) {
            break;
        }
        let Some(run) = super::run_at(at) else { break };
        let off = run.offset + (at - run.va);
        let page_start = (off / GRANULE) * GRANULE;
        if super::host_chunk(run.backing, page_start / super::CHUNK) {
            at += GRANULE;
            continue;
        }
        let _ = promote_page(&run, page_start);
        at += GRANULE;
    }
}

fn promote_page(run: &super::PhysRun, page_start: u64) -> bool {
    let Ok(cfg) = config() else { return false };
    let Some(q) = crate::record::shared() else { return false };
    let Some((_, geom, type_bits)) = win_info() else { return false };
    let Some(pool) = slab_pool() else { return false };
    let key: PageKey = (run.backing, page_start / GRANULE);

    loop {
        {
            let mut reg = REG.lock();
            if let Some(e) = reg.get_mut(key) {
                e.last_use = crate::frame::current();
                let tile = e.tile.clone();
                if tile.ready.is_pending() {
                    drop(reg);
                    tile.ready.wait();
                    continue;
                }
                tile.used.store(crate::frame::current(), Relaxed);
                return true;
            }
            if reg.is_host(key) || reg.cpu_demotions >= cfg.max_demotions {
                return false;
            }
            if (reg.len() as u64).saturating_add(1).saturating_mul(GRANULE) > cfg.budget {
                return false;
            }
        }
        if !victory_vulkan::budget::admits(victory_vulkan::budget::current(), GRANULE) {
            return false;
        }
        let Some(views_of) = BACKING_VIEWS.get().copied() else { return false };

        let _making = MAKE.lock();
        let views = views_of(run.backing, page_start, GRANULE);
        if views.is_empty() || !views.iter().all(|&(va, len, _)| crate::devmem::pool::contains_range(va, len)) {
            REG.lock().mark_host(key);
            return false;
        }
        let alias_vas: Vec<u64> = views
            .iter()
            .filter_map(|&(va, len, _)| {
                let va_p = va & !(GRANULE - 1);
                geom.offset(va_p, GRANULE).filter(|_| len >= GRANULE).map(|_| va_p)
            })
            .collect();
        if alias_vas.is_empty() {
            return false;
        }
        let Ok(fd) = Held::of(run) else { return false };
        let Ok(slot) = pool.alloc_tile(q.device(), type_bits) else { return false };
        let tile = Arc::new(TileState {
            slot,
            keep: Arc::downgrade(&run.keep),
            fd,
            ready: super::vram_ready::Ready::pending(),
            dead: AtomicBool::new(false),
            gate: Mutex::new(()),
            used: AtomicU64::new(crate::frame::current()),
        });

        let protected = {
            let mut reg = REG.lock();
            if reg.get(key).is_some() {
                drop(reg);
                pool.free_tile(slot.slab_id, slot.slot_idx);
                continue;
            }
            if reg.is_host(key) {
                drop(reg);
                pool.free_tile(slot.slab_id, slot.slot_idx);
                return false;
            }
            let added = reg.insert_tile(key, tile.clone(), &alias_vas);
            let ranges: Vec<(u64, u64)> = added.iter().map(|&va| (va, GRANULE)).collect();
            protect(&ranges)
        };
        if protected.is_err() {
            let mut reg = REG.lock();
            if let Some((_, aliases)) = reg.demote_page(key, true, false) {
                let ranges: Vec<(u64, u64)> = aliases.into_iter().map(|va| (va, GRANULE)).collect();
                forget(&ranges);
            }
            drop(reg);
            tile.ready.set(false);
            pool.free_tile(slot.slab_id, slot.slot_idx);
            return false;
        }

        // Upload initial data synchronously BEFORE exposing window BDA or enqueueing binds.
        let upload_res = {
            let _gate = tile.gate.lock();
            if tile.dead.load(SeqCst) {
                Err("demoted during init".to_owned())
            } else {
                upload_initial_tile(q.device(), pool, &tile.slot, tile.fd.fd(), page_start)
            }
        };

        match upload_res {
            Ok(copied) => {
                UPLOAD_BYTES.fetch_add(copied, Relaxed);
                let reg = REG.lock();
                if tile.dead.load(SeqCst) {
                    drop(reg);
                    tile.ready.set(false);
                    return false;
                }
                if let Some(entry) = reg.get(key) {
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
                }
                publish(&reg);
                PROMOTED.fetch_add(1, Relaxed);
                start_tick();
                drop(reg);
                tile.ready.set(true);
                return true;
            }
            Err(_) => {
                let mut reg = REG.lock();
                if let Some((_, aliases)) = reg.demote_page(key, true, false) {
                    let ranges: Vec<(u64, u64)> = aliases.into_iter().map(|va| (va, GRANULE)).collect();
                    unprotect(&ranges);
                }
                publish(&reg);
                drop(reg);
                tile.ready.set(false);
                pool.free_tile(slot.slab_id, slot.slot_idx);
                return false;
            }
        }
    }
}

fn upload_initial_tile(
    device: &victory_vulkan::device::Device,
    pool: &TileSlabPool,
    slot: &TileSlot,
    fd: i32,
    page_start: u64,
) -> Result<u64, String> {
    let segs = upload_segments(&data_ranges(fd, page_start, TILE_SIZE), page_start, TILE_SIZE);
    if segs.is_empty() {
        pool.init_tile(device, slot, None)?;
        return Ok(0);
    }
    let page = page_start & !4095;
    let view = crate::phys::map_view(fd, page, (page_start - page) + TILE_SIZE, 4096).ok_or("map_view")?;
    // SAFETY: view covers `TILE_SIZE` bytes of `fd` at `page_start`.
    let slice = unsafe { std::slice::from_raw_parts(view.ptr.add((page_start - page) as usize), TILE_SIZE as usize) };
    pool.init_tile(device, slot, Some(slice))?;
    Ok(segs.iter().map(|&(_, n)| n).sum())
}

pub(crate) fn on_remapped(start: u64, len: u64) {
    sync::on_remapped(start, len);
}

pub(crate) fn on_backing_written(backing: u64, offset: u64, len: u64) {
    sync::on_backing_written(backing, offset, len);
}

pub(crate) fn owns(start: u64, len: u64) -> bool {
    LIVE.load(Relaxed) != 0 && PUBLISHED.load().owns_any(start, len)
}

pub(crate) fn readable_cap(address: u64, end: Option<u64>) -> Option<u64> {
    let end = end?;
    if LIVE.load(Relaxed) == 0 {
        return Some(end);
    }
    Some(PUBLISHED.load().readable_end(address, end))
}

pub(crate) fn on_fault(addr: u64, held: bool, f: Fault) -> Option<bool> {
    sync::on_fault(addr, held, f)
}

fn counts_provider(out: &mut Vec<(String, u64)>) {
    out.push(("vram_tiles.live_tiles".into(), LIVE.load(Relaxed)));
    out.push(("vram_tiles.promoted".into(), PROMOTED.load(Relaxed)));
    out.push(("vram_tiles.demoted".into(), DEMOTED.load(Relaxed)));
    out.push(("vram_tiles.alias_binds".into(), ALIAS_BINDS.load(Relaxed)));
    out.push(("vram_tiles.fast_hits".into(), FAST_HITS.load(Relaxed)));
    out.push(("vram_tiles.upload_bytes".into(), UPLOAD_BYTES.load(Relaxed)));
    out.push(("vram_tiles.readback_bytes".into(), READBACK_BYTES.load(Relaxed)));
    if let Some(pool) = POOL.get() {
        let (slabs, tiles, bytes, made, freed) = pool.stats();
        out.push(("vram_tiles.slabs_live".into(), slabs as u64));
        out.push(("vram_tiles.slab_tiles_in_use".into(), tiles as u64));
        out.push(("vram_tiles.slab_bytes".into(), bytes));
        out.push(("vram_tiles.slabs_made".into(), made));
        out.push(("vram_tiles.slabs_freed".into(), freed));
    }
}
