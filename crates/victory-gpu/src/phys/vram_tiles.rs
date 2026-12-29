//! `VICTORY_VRAM_TILES=1`: Full-Coverage 64 KiB `(backing, page_idx)` Sparse VRAM Engine.
//!
//! Physical 64 KiB pages `(backing, page_idx)` are promoted in batches into 8 MiB strictly
//! `DEVICE_LOCAL` (`!HOST_VISIBLE` = 0 BAR1) [`TileSlabPool`] slabs and bound into `[0, 512 GiB)`
//! sparse window at *all* live virtual alias VAs from `BACKING_VIEWS`.
//!
//! - Pool views (`devmem::pool`) start `PROT_NONE` (GPU-writable) and upgrade to `PROT_READ` on
//!   internal Rust CPU reads instead of demoting.
//! - Non-pool GPU-read buffers start `PROT_READ` so CPU reads run at full speed with zero faults
//!   and only CPU writes trigger trap + fast demotion.
//! - Opt-in `VICTORY_VRAM_TILES_PUNCH=1` reclaims duplicate host RAM via `FALLOC_FL_PUNCH_HOLE`
//!   strictly on `PROT_NONE` tiles outside active `phys::CHUNKS`.

#[path = "vram_tiles_async.rs"]
mod promote;
pub(super) use promote::reask_quiet;
#[path = "vram_tiles_written.rs"]
pub(crate) mod written;
#[path = "vram_tiles_batch.rs"] mod batch;
#[path = "vram_tiles_evict.rs"] mod evict;
#[path = "vram_tiles_fast.rs"]
mod fast;
#[path = "vram_tiles_upload.rs"]
mod upload;
#[path = "vram_tiles_pin.rs"] mod pin;
#[path = "vram_tiles_punch.rs"] mod punch;
#[path = "vram_tiles_snapshots.rs"]
pub(crate) mod snapshots;
#[path = "vram_tiles_fault.rs"]
mod fault;
#[path = "vram_tiles_sync.rs"]
mod sync;
#[path = "vram_tiles_demote.rs"]
mod demote;
#[path = "vram_tiles_async_demote.rs"] pub(crate) mod async_demote;
#[path = "vram_tiles_pool_fast.rs"] pub(crate) mod pool_fast;
#[path = "vram_tiles_cause.rs"]
mod cause;
#[path = "vram_tiles_blocker.rs"] mod blocker;
#[path = "vram_tiles_cooling_stats.rs"] mod cooling_stats;
#[path = "vram_tiles_readback.rs"] mod readback;
#[path = "vram_tiles_whole.rs"]
mod whole;
#[path = "vram_tiles_hostbind.rs"]
mod hostbind;
#[path = "vram_tiles_hostview.rs"]
pub(crate) mod hostview;
#[path = "vram_tiles_seam_model.rs"]
mod seam_model;
#[path = "vram_tiles_seam.rs"]
mod seam;
#[path = "vram_tiles_stamp.rs"] mod stamp;
#[path = "vram_tiles_coherent.rs"]
pub(crate) mod coherent;
#[path = "vram_tiles_rare.rs"]
pub(crate) mod rare;
#[path = "vram_tiles_walk.rs"] mod walk;
pub(crate) use walk::tiles_among;
#[path = "vram_tiles_pace.rs"] mod pace;
#[path = "vram_tiles_hot.rs"] pub(crate) mod hot;
#[path = "vram_tiles_mixedq.rs"] mod mixedq;
#[path = "vram_tiles_backoff.rs"] mod backoff;
#[path = "vram_tiles_smooth.rs"] pub(in crate::phys) mod smooth;
#[path = "vram_tiles_lease.rs"] mod lease;
#[path = "vram_tiles_reglock.rs"] mod reglock;
#[path = "vram_tiles_remap.rs"] mod remap_fast;
#[path = "vram_tiles_phase.rs"] mod phase;
#[path = "vram_tiles_pipe.rs"] mod pipe;
#[path = "vram_tiles_finish.rs"] mod finish;
#[path = "vram_tiles_kw.rs"] pub(in crate::phys) mod kw;
#[path = "vram_tiles_texhyg.rs"] mod texhyg;
pub(crate) use texhyg::demote_for_texture;
pub(crate) use cause::{Exclusion, cpu_census, granule_census, range_exclusion};
#[cfg(test)]
pub(crate) use cause::exclusion_with;
pub(crate) use whole::keep_whole;
use whole::mixed;
pub(crate) use stamp::{count_fast_hit, generation, maybe_request_promote, owns_generation, stamp_device_address, stamp_device_span, with_stamp_v3_caches};

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Relaxed, SeqCst}};
use std::sync::{Arc, LazyLock, OnceLock, Weak};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::park::Fault;
use victory_devmem::vram_tiles::{TileMap, TileRegistry};
use victory_vulkan::sparse_window::slabs::{TileSlabPool, TileSlot};

use super::vram::config;
use super::vram_sparse::register_order;
use crate::devmem::backing::Held;

const MAX_ENSURE_SPAN: u64 = 512 << 20;
const PROMOTE_WINDOW: u64 = 8 << 20;
const LOG_FIRST: u64 = 32;

pub(super) struct TileState {
    pub(super) slot: TileSlot,
    pub(super) keep: Weak<dyn Any + Send + Sync>,
    pub(super) fd: Arc<Held>,
    pub(super) ready: super::vram_ready::Ready,
    pub(super) dead: AtomicBool,
    // Sticky across snapshots and removal of the last pool alias.
    pub(super) gpu_writable: AtomicBool,
    /// A GPU write was recorded through an alias that is gone since (`hostview::dropping`).
    pub(super) wrote: AtomicBool,
    pub(super) upload_failed: AtomicBool,
    pub(super) punched: AtomicBool,
    pub(super) gate: Mutex<()>,
    pub(super) snapshot_started: AtomicBool,
    pub(super) guest_snapshots: AtomicU32, pub(super) born: super::vram_tiles_wait::Lanes, pub(super) born_frame: u64,
}

pub(super) struct TileLease {
    pub(super) pool: Arc<TileSlabPool>,
    pub(super) slab_id: u32,
    pub(super) slot_idx: u16,
}

impl Drop for TileLease {
    fn drop(&mut self) {
        self.pool.free_tile(self.slab_id, self.slot_idx);
    }
}

static POOL: OnceLock<Arc<TileSlabPool>> = OnceLock::new();
static PUBLISHED: LazyLock<ArcSwap<TileMap>> = LazyLock::new(|| ArcSwap::from_pointee(TileMap::default()));
static PUB_SEQ: AtomicU64 = AtomicU64::new(0);
static PROT_NONE_EYTZ_GEN: AtomicU64 = AtomicU64::new(u64::MAX);
static PROT_NONE_EYTZ: LazyLock<ArcSwap<(u64, Arc<victory_blood::range_scan::EytzRanges>)>> =
    LazyLock::new(|| ArcSwap::from_pointee((u64::MAX, Arc::new(victory_blood::range_scan::EytzRanges::default()))));
static PROT_NONE_EYTZ_REBUILDS: AtomicU64 = AtomicU64::new(0);
static PROT_NONE_EYTZ_SHARED: AtomicU64 = AtomicU64::new(0);
static PROT_NONE_EYTZ_SKIPS: AtomicU64 = AtomicU64::new(0);
static REG: LazyLock<reglock::RegLock> = LazyLock::new(reglock::RegLock::global);
static MAKE: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
static TICKING: AtomicBool = AtomicBool::new(false);
static LIVE: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Set while a texture's source is imported (`without_promotion`): such an import reads
    /// already-published tiles but never promotes. A texture source is excluded from tiles
    /// (`texture_source::keep_out_of_tiles`), and promoting the 8 MiB window around it pulled
    /// neighbouring textures into VRAM only to demote them when they were made (w38-tiles1: 7,621
    /// demotions, 111 MB read back, `gpu_detile` 164 s summed vs 7.5 s with tiles off).
    static NO_PROMOTE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with promotion off on this thread (texture-source imports).
pub(crate) fn without_promotion<R>(f: impl FnOnce() -> R) -> R {
    let old = NO_PROMOTE.replace(true);
    let r = f();
    NO_PROMOTE.set(old);
    r
}

fn promotion_off() -> bool {
    NO_PROMOTE.get()
}
static WIN_INFO: OnceLock<Option<(u64, victory_vulkan::sparse_window::Geometry, u32)>> = OnceLock::new();
static WIN_BASE: AtomicU64 = AtomicU64::new(0);
static WIN_SIZE: AtomicU64 = AtomicU64::new(0);
static BUDGET: AtomicU64 = AtomicU64::new(0);
static PROMOTED: AtomicU64 = AtomicU64::new(0);
static DEMOTED: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static ALIAS_BINDS: AtomicU64 = AtomicU64::new(0);
static FAST_HITS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static READBACK_BYTES: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT_READS: AtomicU64 = AtomicU64::new(0);
static PUNCHED_BYTES: AtomicU64 = AtomicU64::new(0);
static PUNCH_CALLS: AtomicU64 = AtomicU64::new(0);

/// Whether tile-backed sparse VRAM is active on this discrete GPU. Bypasses completely on UMA.
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ENABLED.load(Relaxed) {
        return true;
    }
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    // Acquire pairs with Release in `init_enabled` so `WIN_BASE`/`WIN_SIZE` are visible once `2`.
    match STATE.load(std::sync::atomic::Ordering::Acquire) {
        1 => false,
        2 => true,
        _ => init_enabled(&STATE),
    }
}

/// Tests: the engine is on without a device (`hostview` drives the resource paths over it).
#[cfg(test)]
static TEST_ENABLED: AtomicBool = AtomicBool::new(false);

#[cold]
fn init_enabled(state: &std::sync::atomic::AtomicU8) -> bool {
    if !victory_vulkan::sparse_window::tiles_requested()
        || crate::devmem::unified_memory()
        || config().is_err()
    {
        state.store(1, Relaxed);
        return false;
    }
    if win_info().is_some() {
        state.store(2, std::sync::atomic::Ordering::Release);
        true
    } else {
        false
    }
}

#[inline]
pub(super) fn tiles_budget() -> u64 {
    let b = BUDGET.load(Relaxed);
    if b != 0 { b } else { init_tiles_budget() }
}

#[cold]
fn init_tiles_budget() -> u64 {
    let b = if let Ok(mib) = std::env::var("VICTORY_VRAM_TILES_MAX_MIB")
        && let Ok(v) = mib.trim().parse::<u64>()
    {
        (v << 20).max(64 << 20)
    } else {
        config().map_or(512 << 20, |c| c.budget)
    };
    BUDGET.store(b, Relaxed);
    b
}

pub(super) fn win_info() -> Option<(u64, victory_vulkan::sparse_window::Geometry, u32)> {
    *WIN_INFO.get_or_init(|| {
        let q = crate::record::shared()?;
        register_order();
        let info = victory_vulkan::sparse_window::window_info(q.device())?;
        WIN_BASE.store(info.0, Relaxed);
        WIN_SIZE.store(info.1.size, Relaxed);
        Some(info)
    })
}

pub(super) fn slab_pool() -> Option<&'static Arc<TileSlabPool>> {
    let q = crate::record::shared()?;
    Some(POOL.get_or_init(|| {
        crate::counters::register_provider(counts_provider);
        Arc::new(TileSlabPool::new(q.device()))
    }))
}

pub(super) fn publish(reg: &TileRegistry<Arc<TileState>>) {
    let Some((base, geom, _)) = win_info() else { return };
    readback::PUBLISH_FULL.fetch_add(1, Relaxed);
    store_map(reg, reg.snapshot_map(base, geom.origin, geom.size));
}

/// [`publish`] after nothing but `PROT_NONE` <-> `PROT_READ` flips: the spans of the last map stay, only
/// its `PROT_NONE` spans are edited (a CPU snapshot or a rearm used to rebuild every span, per call).
/// The generation, `LIVE` and the `PROT_NONE` bounds move exactly as in [`publish`].
pub(super) fn publish_prot(reg: &TileRegistry<Arc<TileState>>) {
    if win_info().is_some() && readback::batching() {
        let light = reg.snapshot_map_light(&PUBLISHED.load());
        if let Some(map) = light {
            readback::PUBLISH_LIGHT.fetch_add(1, Relaxed);
            return store_map(reg, map);
        }
    }
    publish(reg);
}

fn store_map(reg: &TileRegistry<Arc<TileState>>, map: TileMap) {
    store_map_live(map, reg.len() as u64);
}

fn store_map_live(map: TileMap, new_live: u64) {
    let prev = PUBLISHED.load();
    let prev_live = LIVE.load(Relaxed);
    let owns_changed = (prev_live == 0) != (new_live == 0)
        || !Arc::ptr_eq(&map.spans, &prev.spans)
        || !Arc::ptr_eq(&map.pending_spans, &prev.pending_spans);
    drop(prev);
    if owns_changed {
        stamp::begin_owns_publish();
    }
    stamp::begin_publish();
    let _seq = PUB_SEQ.fetch_add(1, std::sync::atomic::Ordering::Release).wrapping_add(1);
    let pn_gen = map.prot_none_gen;
    let blood = crate::resource::range_blood::enabled();
    let update_eytz = blood && PROT_NONE_EYTZ_GEN.load(Relaxed) != pn_gen;
    if update_eytz {
        let eytz = if let Some(shared) = map.prot_none_eytz() {
            PROT_NONE_EYTZ_SHARED.fetch_add(1, Relaxed);
            shared
        } else {
            PROT_NONE_EYTZ_REBUILDS.fetch_add(1, Relaxed);
            Arc::new(victory_blood::range_scan::EytzRanges::from_spans(
                map.prot_none_spans.as_ref().clone(),
            ))
        };
        PROT_NONE_EYTZ.store(Arc::new((pn_gen, eytz)));
    } else if blood {
        PROT_NONE_EYTZ_SKIPS.fetch_add(1, Relaxed);
    }
    if fast::fast_enabled() {
        let (pn_lo, pn_hi) = map.prot_none_bounds();
        let packed = fast::pack_pn_bounds(pn_lo, pn_hi);
        fast::pn_widen_before_publish(packed);
        PUBLISHED.store(Arc::new(map));
        LIVE.store(new_live, Relaxed);
        fast::pn_publish_exact(packed);
    } else {
        PUBLISHED.store(Arc::new(map));
        LIVE.store(new_live, Relaxed);
    }
    if update_eytz {
        PROT_NONE_EYTZ_GEN.store(pn_gen, std::sync::atomic::Ordering::Release);
    }
    stamp::end_publish();
    if owns_changed {
        stamp::end_owns_publish();
    }
}

pub(super) fn start_tick() {
    if !TICKING.swap(true, SeqCst) {
        let _ = std::thread::Builder::new().name("vram-tiles-tick".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            sync::tick();
        });
    }
}

/// Invalidates per-thread negative promotion caches when descriptor heap bounds change.
pub(crate) fn note_heap_changed() {
    if fast::fast_enabled() {
        fast::bump_skip_epoch();
    }
}

/// Whether any tile map is live (what [`snapshot`] checks), without taking the snapshot.
#[inline]
pub(crate) fn live() -> bool {
    LIVE.load(Relaxed) != 0
}

/// Keep one ownership snapshot for a complete descriptor range walk.
#[inline]
pub(crate) fn snapshot() -> Option<arc_swap::Guard<Arc<TileMap>>> {
    (LIVE.load(Relaxed) != 0).then(|| PUBLISHED.load())
}

/// A tile placement is transient. Saving it as a host import would mask
/// the backing that becomes current again on eviction.
pub(crate) fn window_buffer(buffer: u64) -> bool {
    victory_vulkan::sparse_window::tiles_requested()
        && crate::record::shared()
            .and_then(|q| victory_vulkan::sparse_window::buffer_info(q.device()))
            .is_some_and(|(b, ..)| b == buffer)
}

/// Contiguous GPU-accessible room from `address` in tile-backed sparse VRAM.
#[inline]
pub(crate) fn device_room(address: u64) -> Option<u64> {
    if LIVE.load(Relaxed) == 0 || !enabled() {
        return None;
    }
    PUBLISHED.load().device_room(address)
}

/// Check a stamped view against a single tile snapshot without promoting it.
#[inline]
pub(crate) fn covers_view(address: u64, device: u64, bytes: u64) -> bool {
    if device == 0 || bytes == 0 || LIVE.load(Relaxed) == 0 || !enabled() {
        return false;
    }
    let snap = PUBLISHED.load();
    snap.device_address(address) == Some(device)
        && snap.device_room(address).is_some_and(|room| room >= bytes)
}

/// Whether ready tiles serve every byte of a small range (`vram_shadow/tiled.rs`).
pub(crate) fn holds_small(start: u64, len: u64) -> bool {
    LIVE.load(Relaxed) != 0 && enabled() && crate::phys::vram_shadow::tiled::holds(&PUBLISHED.load(), start, len)
}

/// O(log N) window BDA lookup without allocating/promoting.
#[inline]
pub(crate) fn device_address_of(address: u64) -> Option<u64> {
    if LIVE.load(Relaxed) == 0 || !enabled() {
        return None;
    }
    PUBLISHED.load().device_address(address)
}

/// Lock-free check whether `dev_addr` lies inside the sparse window (and `vram_tiles` is active).
#[inline]
pub(crate) fn is_window_bda(dev_addr: u64) -> bool {
    if dev_addr == 0 || !enabled() {
        return false;
    }
    let base = WIN_BASE.load(Relaxed);
    let size = WIN_SIZE.load(Relaxed);
    dev_addr >= base && dev_addr.wrapping_sub(base) < size
}

/// Returns `(base, size)` of the active sparse window, or `(0, 0)` when disabled.
#[inline]
pub(crate) fn window_bounds() -> (u64, u64) {
    if !enabled() {
        return (0, 0);
    }
    (WIN_BASE.load(Relaxed), WIN_SIZE.load(Relaxed))
}

/// Window BDA lookup requiring contiguous tile coverage of `[address, address + size)`.
#[inline]
pub(crate) fn device_address_for(address: u64, size: u64) -> Option<u64> {
    if LIVE.load(Relaxed) == 0 || !enabled() || (size == 0 && !written::allowed()) {
        return None;
    }
    let want = size.max(1);
    let snap = PUBLISHED.load();
    snap.device_room(address)
        .is_some_and(|room| room >= want)
        .then(|| snap.device_address(address))
        .flatten()
}

/// Sparse window `(buffer, offset)` if `address` is live in `vram_tiles`.
#[inline]
pub(crate) fn sparse_place(address: u64) -> Option<(u64, u64)> {
    if LIVE.load(Relaxed) == 0 || !enabled() {
        return None;
    }
    let snap = PUBLISHED.load();
    let _ = snap.span_at(address)?;
    let q = crate::record::shared()?;
    let (buf, geom, lead) = victory_vulkan::sparse_window::buffer_info(q.device())?;
    let off = address.checked_sub(geom.origin)?;
    (off < geom.size).then_some((buf, lead + off))
}

/// Sparse window `(buffer, offset)` only if `[address, address + size)` is contiguously live.
#[inline]
pub(crate) fn sparse_place_for(address: u64, size: u64) -> Option<(u64, u64)> {
    if LIVE.load(Relaxed) == 0 || !enabled() || (size == 0 && !written::allowed()) {
        return None;
    }
    let want = size.max(1);
    let snap = PUBLISHED.load();
    if snap.device_room(address).is_none_or(|room| room < want) {
        return None;
    }
    let q = crate::record::shared()?;
    let (buf, geom, lead) = victory_vulkan::sparse_window::buffer_info(q.device())?;
    let off = address.checked_sub(geom.origin)?;
    (off.saturating_add(want) <= geom.size).then_some((buf, lead + off))
}

/// Single-chunk promotion entrypoint for `phys::place` callers (returns real `sparse_buffer`).
pub(crate) fn place_address(address: u64) -> Option<super::Place> {
    if !enabled() {
        return None;
    }
    if PUBLISHED.load().span_at(address).is_none() {
        if promotion_off() || !written::allowed() {
            return None;
        }
        if promote::enabled() {
            promote::request(address, PROMOTE_WINDOW);
            return None;
        }
        batch::ensure_span(address, PROMOTE_WINDOW);
    }
    let q = crate::record::shared()?;
    let (buf, geom, lead) = victory_vulkan::sparse_window::buffer_info(q.device())?;
    let snap = PUBLISHED.load();
    let (_, hi) = snap.span_at(address)?;
    let va_lo = address & !(GRANULE - 1);
    let win_end = geom.origin.saturating_add(geom.size);
    let va_hi = hi.min(win_end);
    if va_hi <= va_lo {
        return None;
    }
    let device = snap.device_address(va_lo)?;
    let into = lead + va_lo.checked_sub(geom.origin)?;
    Some(super::Place { va_lo, va_hi, buffer: buf, device, into })
}

/// Early promotion entrypoint for `resource::import_at`: returns `Some(sparse_buffer)` if `address`
/// is served from tile-backed VRAM so no host `VK_EXT_external_memory_host` chunk is needed.
pub(crate) fn import_address(address: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    let q = crate::record::shared()?;
    let (buf, ..) = victory_vulkan::sparse_window::buffer_info(q.device())?;
    if PUBLISHED.load().device_address(address).is_some() {
        FAST_HITS.fetch_add(1, Relaxed);
        return Some(buf);
    }
    if promotion_off() || !written::allowed() {
        return None;
    }
    if let Some(run) = super::run_at(address) {
        let span = PROMOTE_WINDOW.min(run.va.saturating_add(run.len).saturating_sub(address)).max(1);
        if fast::fast_enabled() {
            let start_page = address & !(GRANULE - 1);
            let end_page = address
                .saturating_add(span.min(MAX_ENSURE_SPAN))
                .saturating_add(GRANULE - 1)
                & !(GRANULE - 1);
            if fast::skip_cache_hit(start_page, end_page) {
                return None;
            }
        }
        if promote::enabled() {
            promote::request(address, span);
            return None;
        }
        batch::ensure_span(address, span);
        if PUBLISHED.load().device_address(address).is_some() {
            return Some(buf);
        }
    }
    None
}

fn subtract_spans(lo: u64, hi: u64, spans: &[(u64, u64)]) -> Vec<(u64, u64)> {
    if hi <= lo {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur = lo;
    let idx = spans.partition_point(|&(_, s_hi)| s_hi <= lo);
    for &(s_lo, s_hi) in &spans[idx..] {
        if s_lo >= hi {
            break;
        }
        if s_lo > cur {
            out.push((cur, s_lo.min(hi)));
        }
        cur = cur.max(s_hi);
        if cur >= hi {
            break;
        }
    }
    if cur < hi {
        out.push((cur, hi));
    }
    out
}

/// Sub-intervals of `[lo, hi)` NOT covered by live or pending `vram_tiles`.
pub(crate) fn host_gaps(lo: u64, hi: u64) -> Vec<(u64, u64)> {
    if hi <= lo {
        return Vec::new();
    }
    if !enabled() || LIVE.load(Relaxed) == 0 {
        return vec![(lo, hi)];
    }
    let snap = PUBLISHED.load();
    let gaps = subtract_spans(lo, hi, &snap.spans);
    if snap.pending_spans.is_empty() {
        return gaps;
    }
    gaps.into_iter().flat_map(|(a, b)| subtract_spans(a, b, &snap.pending_spans)).collect()
}

/// The single uncovered host sub-interval of `[lo, hi)` containing `address` (`None` if inside `vram_tiles`).
pub(crate) fn host_gap_for(address: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
    if fast::fast_enabled() {
        if hi <= lo || address < lo || address >= hi {
            return None;
        }
        if !enabled() || LIVE.load(Relaxed) == 0 {
            return Some((lo, hi));
        }
        return PUBLISHED.load().gap_for(address, lo, hi);
    }
    host_gaps(lo, hi).into_iter().find(|&(a, b)| address >= a && address < b)
}

/// A descriptor has a single base address. A sparse prefix followed by an
/// unrelated host address (or vice versa) would drop everything past the seam.
#[inline]
pub(crate) fn whole_views() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_whole_views(&STATE),
    }
}

#[cold]
fn init_whole_views(state: &std::sync::atomic::AtomicU8) -> bool {
    let on = victory_vulkan::sparse_window::tiles_requested()
        && !std::env::var_os("VICTORY_VRAM_TILES_WHOLE").is_some_and(|v| v == "0");
    state.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Pins `[start, start + len)` against concurrent tile promotion/mprotect while host-importing.
pub(crate) fn pin_host_import(start: u64, len: u64) -> Option<pin::HostImportPin> {
    enabled().then(|| pin::acquire(start, len)).flatten()
}

/// Demotes any live or pending tiles overlapping `[start, start + len)` with cooldown.
pub(crate) fn demote_overlapping(start: u64, len: u64) -> usize {
    demote_overlapping_held(start, len, None, None)
}

/// [`demote_overlapping`] with the tiles cooling until `hold` (no strike) instead of an escalating cooldown.
fn demote_overlapping_held(start: u64, len: u64, hold: Option<u64>, q: Option<&mixedq::Quarantine>) -> usize {
    if !enabled() || len == 0 {
        return 0;
    }
    coherent::note_forced_host(start, len.min(MAX_ENSURE_SPAN));
    let (mut at, end, mut done) = (start, start.saturating_add(len.min(MAX_ENSURE_SPAN)), 0);
    while at < end {
        let bytes = (end - at).min(64 << 20);
        done += sync::demote_mixed_range(at, bytes, hold, q.filter(|_| at == start));
        at += bytes;
    }
    done
}

/// Why the first page of `[start, start + len)` that is not a tile did not promote (`placement` census).
pub(crate) fn uncovered_reason(start: u64, len: u64) -> &'static str {
    batch::first_uncovered_reason(start, len).0
}

/// [`uncovered_reason`] with the first page that caused it.
pub(crate) fn uncovered_reason_at(start: u64, len: u64) -> (&'static str, u64) {
    lease::touch(start, len); // the GPU reads it from the host now
    let found = batch::first_uncovered_reason(start, len);
    if found.0 == "cooling" {
        let _site = reglock::scope(reglock::Site::Census);
        blocker::note_cooling(start, len);
    }
    found
}

/// Inclusive first and last pages for a nonempty host-only range.
pub(crate) fn host_pages(start: u64, len: u64) -> (u64, u64) {
    debug_assert!(len != 0);
    (start / GRANULE, start.saturating_add(len - 1) / GRANULE)
}

/// Permanently excludes VA range `[start, start + len)` from tile promotion, demoting live tiles.
pub(crate) fn exclude_host_range(start: u64, len: u64) {
    if !victory_vulkan::sparse_window::tiles_requested() || len == 0 {
        return;
    }
    let (mut at, end) = (start, start.saturating_add(len.min(MAX_ENSURE_SPAN)));
    while at < end {
        let bytes = (end - at).min(64 << 20);
        texhyg::exclude(at, bytes);
        at += bytes;
    }
}

/// Snapshots any `PROT_NONE` tiles overlapping `[start, start + len)` to `PROT_READ` before CPU reads.
#[inline]
pub(crate) fn prepare_cpu_read(start: u64, len: u64) {
    if len == 0 || LIVE.load(Relaxed) == 0 || !enabled() || !PUBLISHED.load().owns_prot_none(start, len) {
        return;
    }
    sync::prepare_cpu_read(start, len);
}

pub(crate) fn on_remapped(start: u64, len: u64) { sync::on_remapped(start, len); }
/// Before a submission is issued: the CPU's writes to seam pages (`VICTORY_VRAM_TILES_SEAM_WT`) go to their tiles.
pub(crate) fn seam_flush_before_submit() { seam::flush_dirty(); }
pub(crate) fn on_backing_written(backing: u64, offset: u64, len: u64) { sync::on_backing_written(backing, offset, len); }
#[inline]
pub(crate) fn protected(start: u64, len: u64) -> bool { len != 0 && LIVE.load(Relaxed) != 0 && PUBLISHED.load().owns_prot_none(start, len) }
#[inline]
pub(crate) fn owns(start: u64, len: u64) -> bool { len != 0 && LIVE.load(Relaxed) != 0 && PUBLISHED.load().owns_any(start, len) }
/// Tests and benches: pretend tiles are live, so `owns` reads the (empty) published map as a run does.
#[cfg(test)]
pub(crate) fn test_set_live(n: u64) { LIVE.store(n, Relaxed); }
#[cfg(test)]
pub(crate) fn test_begin_publish() { stamp::begin_owns_publish(); stamp::begin_publish(); }
#[cfg(test)]
pub(crate) fn test_end_publish() { stamp::end_publish(); stamp::end_owns_publish(); }
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn test_force_owns_gen(v: u8) { stamp::OWNS_GEN_FORCE.store(v, Relaxed); }
/// Tests and benches: simulate a `PROT_NONE` <-> `PROT_READ`-only light publish sharing `spans` and `pending_spans`.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn test_store_map_prot_flip() {
    let prev = PUBLISHED.load();
    let prev_live = LIVE.load(Relaxed);
    let cloned = (**prev).clone();
    drop(prev);
    store_map_live(cloned, prev_live);
}

/// `end`, or the first protected page of the published map before it (`readable_memo`).
pub(crate) fn published_end(address: u64, end: u64) -> u64 {
    if LIVE.load(Relaxed) == 0 { end } else { PUBLISHED.load().readable_end(address, end) }
}
#[cfg(test)]
pub(crate) fn test_set_enabled(on: bool) { TEST_ENABLED.store(on, Relaxed); }
/// Tests and benches: exactly the pages `sorted` are protected tiles.
#[cfg(test)]
pub(crate) fn test_protect(sorted: &[u64]) {
    let reg: TileRegistry<Arc<TileState>> = TileRegistry::default();
    store_map(&reg, TileMap::build(sorted.iter().map(|&p| (p, true)), 0, 0, 1 << 47));
    stamp::begin_publish();
    LIVE.store(sorted.len() as u64, Relaxed);
    stamp::end_publish();
}

pub(crate) fn readable_cap(address: u64, end: Option<u64>) -> Option<u64> {
    let end = end?;
    if LIVE.load(Relaxed) == 0 {
        return Some(end);
    }
    if fast::fast_enabled() {
        if address >= end || !fast::pn_may_overlap_live(address, end) {
            return Some(end);
        }
        if crate::devmem::host::TRAP
            .get()
            .is_some_and(|trap| !super::vram::span_watched(trap, address, end))
        {
            return Some(end);
        }
    }
    if crate::resource::range_blood::enabled() {
        let pn_gen = PROT_NONE_EYTZ_GEN.load(std::sync::atomic::Ordering::Acquire);
        let snap = PROT_NONE_EYTZ.load();
        if pn_gen != u64::MAX && snap.0 == pn_gen {
            return Some(snap.1.cap_one(address, end));
        }
    }
    Some(PUBLISHED.load().readable_end(address, end))
}

pub(crate) fn on_fault(addr: u64, held: bool, f: Fault) -> Option<bool> { sync::on_fault(addr, held, f) }

fn counts_provider(out: &mut Vec<(String, u64)>) {
    out.push(("vram_tiles.live_tiles".into(), LIVE.load(Relaxed)));
    out.push(("vram_tiles.eytz_rebuilds".into(), PROT_NONE_EYTZ_REBUILDS.load(Relaxed)));
    out.push(("vram_tiles.eytz_shared".into(), PROT_NONE_EYTZ_SHARED.load(Relaxed)));
    out.push(("vram_tiles.eytz_skips".into(), PROT_NONE_EYTZ_SKIPS.load(Relaxed)));
    whole::counts(out);
    hostbind::counts(out);
    seam::counts(out);
    texhyg::counts(out);
    out.push(("vram_tiles.promoted".into(), PROMOTED.load(Relaxed)));
    out.push(("vram_tiles.async_requested".into(), promote::REQUESTED.load(Relaxed)));
    out.push(("vram_tiles.async_dropped".into(), promote::DROPPED.load(Relaxed)));
    out.push(("vram_tiles.async_retires".into(), promote::RETIRES.load(Relaxed)));
    promote::push_stats(out);
    coherent::push_stats(out);
    out.push(("vram_tiles.gpu_written_pages".into(), written::MARKED.load(Relaxed)));
    out.push(("vram_tiles.gpu_written_skips".into(), written::SKIPPED.load(Relaxed)));
    out.push(("vram_tiles.gpu_written_demotes".into(), written::DEMOTED.load(Relaxed)));
    out.push(("vram_tiles.demoted".into(), DEMOTED.load(Relaxed)));
    out.push(("vram_tiles.evicted".into(), EVICTED.load(Relaxed)));
    out.push(("vram_tiles.alias_binds".into(), ALIAS_BINDS.load(Relaxed)));
    out.push(("vram_tiles.fast_hits".into(), FAST_HITS.load(Relaxed)));
    out.push(("vram_tiles.snapshot_reads".into(), SNAPSHOT_READS.load(Relaxed)));
    out.push(("vram_tiles.upload_bytes".into(), UPLOAD_BYTES.load(Relaxed)));
    out.push(("vram_tiles.readback_bytes".into(), READBACK_BYTES.load(Relaxed)));
    out.push(("vram_tiles.punched_bytes".into(), PUNCHED_BYTES.load(Relaxed)));
    out.push(("vram_tiles.punch_calls".into(), PUNCH_CALLS.load(Relaxed)));
    punch::counts(out);
    readback::counts(out); super::vram_tiles_wait::counts(out); reglock::push(out); remap_fast::push_stats(out); kw::push(out);
    fault::push_stats(out);
    smooth::counts(out);
    evict::counts(out); async_demote::counts(out); pool_fast::counts(out);
    super::pool_promote::counts(out);
    super::pcie_slim_v3::counts(out);
    if let Some(pool) = POOL.get() {
        let (slabs, tiles, bytes, made, freed) = pool.stats();
        let live = LIVE.load(Relaxed);
        out.push(("vram_tiles.slabs_live".into(), slabs as u64));
        out.push(("vram_tiles.slab_tiles_in_use".into(), tiles as u64));
        out.push(("vram_tiles.retiring_tiles".into(), (tiles as u64).saturating_sub(live)));
        out.push(("vram_tiles.slab_bytes".into(), bytes));
        out.push(("vram_tiles.slabs_made".into(), made));
        out.push(("vram_tiles.slabs_freed".into(), freed));
    }
}

#[cfg(test)]
#[path = "vram_tiles_tests.rs"]
mod tests;
