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
#[path = "vram_tiles_batch.rs"]
mod batch;
#[path = "vram_tiles_fast.rs"]
mod fast;
#[path = "vram_tiles_punch.rs"]
mod punch;
#[path = "vram_tiles_snapshots.rs"]
pub(crate) mod snapshots;
#[path = "vram_tiles_sync.rs"]
mod sync;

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
    pub(super) upload_failed: AtomicBool,
    pub(super) punched: AtomicBool,
    pub(super) gate: Mutex<()>,
    pub(super) snapshot_started: AtomicBool,
    pub(super) guest_snapshots: AtomicU32,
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
static REG: LazyLock<Mutex<TileRegistry<Arc<TileState>>>> = LazyLock::new(|| Mutex::new(TileRegistry::default()));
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
static BUDGET: OnceLock<u64> = OnceLock::new();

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
pub(crate) fn enabled() -> bool {
    if !victory_vulkan::sparse_window::tiles_requested() || crate::devmem::unified_memory() {
        return false;
    }
    config().is_ok() && win_info().is_some()
}

pub(super) fn tiles_budget() -> u64 {
    *BUDGET.get_or_init(|| {
        if let Ok(mib) = std::env::var("VICTORY_VRAM_TILES_MAX_MIB")
            && let Ok(v) = mib.trim().parse::<u64>()
        {
            return (v << 20).max(64 << 20);
        }
        config().map_or(512 << 20, |c| c.budget)
    })
}

pub(super) fn win_info() -> Option<(u64, victory_vulkan::sparse_window::Geometry, u32)> {
    *WIN_INFO.get_or_init(|| {
        let q = crate::record::shared()?;
        register_order();
        victory_vulkan::sparse_window::window_info(q.device())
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
    let map = reg.snapshot_map(base, geom.origin, geom.size);
    if fast::fast_enabled() {
        let (pn_lo, pn_hi) = map.prot_none_bounds();
        let packed = fast::pack_pn_bounds(pn_lo, pn_hi);
        fast::pn_widen_before_publish(packed);
        PUBLISHED.store(Arc::new(map));
        LIVE.store(reg.len() as u64, Relaxed);
        fast::pn_publish_exact(packed);
    } else {
        PUBLISHED.store(Arc::new(map));
        LIVE.store(reg.len() as u64, Relaxed);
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

/// Fast-path BDA lookup + lazy promotion for `[address, address + byte_size)` across any eligible
/// `< 512 GiB` physical run. Returns `Some` only when the entire requested span is covered.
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
    if fast::fast_enabled() {
        let start_page = address & !(GRANULE - 1);
        let end_page = address
            .saturating_add(want.min(MAX_ENSURE_SPAN))
            .saturating_add(GRANULE - 1)
            & !(GRANULE - 1);
        if fast::skip_cache_hit(start_page, end_page) {
            return None;
        }
    }
    if promote::enabled() {
        promote::request(address, want);
        return None;
    }
    batch::ensure_span(address, want);
    let snap = PUBLISHED.load();
    snap.device_room(address)
        .is_some_and(|r| r >= want)
        .then(|| snap.device_address(address))
        .flatten()
}

/// Keep one ownership snapshot for a complete descriptor range walk.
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
pub(crate) fn device_room(address: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    PUBLISHED.load().device_room(address)
}

/// Check a stamped view against a single tile snapshot without promoting it.
pub(crate) fn covers_view(address: u64, device: u64, bytes: u64) -> bool {
    if !enabled() || device == 0 || bytes == 0 {
        return false;
    }
    let snap = PUBLISHED.load();
    snap.device_address(address) == Some(device)
        && snap.device_room(address).is_some_and(|room| room >= bytes)
}

/// O(log N) window BDA lookup without allocating/promoting.
pub(crate) fn device_address_of(address: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    PUBLISHED.load().device_address(address)
}

/// Sparse window `(buffer, offset)` if `address` is live in `vram_tiles`.
pub(crate) fn sparse_place(address: u64) -> Option<(u64, u64)> {
    if !enabled() {
        return None;
    }
    let q = crate::record::shared()?;
    let snap = PUBLISHED.load();
    let _ = snap.span_at(address)?;
    let (buf, _, geom, _) = victory_vulkan::sparse_window::buffer_info(q.device())?;
    let off = address.checked_sub(geom.origin)?;
    (off < geom.size).then_some((buf, off))
}

/// Single-chunk promotion entrypoint for `phys::place` callers (returns real `sparse_buffer`).
pub(crate) fn place_address(address: u64) -> Option<super::Place> {
    if !enabled() {
        return None;
    }
    if PUBLISHED.load().span_at(address).is_none() {
        if promotion_off() {
            return None;
        }
        if promote::enabled() {
            promote::request(address, PROMOTE_WINDOW);
            return None;
        }
        batch::ensure_span(address, PROMOTE_WINDOW);
    }
    let q = crate::record::shared()?;
    let (buf, _, geom, _) = victory_vulkan::sparse_window::buffer_info(q.device())?;
    let snap = PUBLISHED.load();
    let (_, hi) = snap.span_at(address)?;
    let va_lo = address & !(GRANULE - 1);
    let win_end = geom.origin.saturating_add(geom.size);
    let va_hi = hi.min(win_end);
    if va_hi <= va_lo {
        return None;
    }
    let device = snap.device_address(va_lo)?;
    let into = va_lo.checked_sub(geom.origin)?;
    Some(super::Place { va_lo, va_hi, buffer: buf, device, into })
}

/// Early promotion entrypoint for `resource::import_at`: returns `Some(sparse_buffer)` if `address`
/// is served from tile-backed VRAM so no host `VK_EXT_external_memory_host` chunk is needed.
pub(crate) fn import_address(address: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    let q = crate::record::shared()?;
    let (buf, _, _, _) = victory_vulkan::sparse_window::buffer_info(q.device())?;
    if PUBLISHED.load().device_address(address).is_some() {
        FAST_HITS.fetch_add(1, Relaxed);
        return Some(buf);
    }
    if promotion_off() {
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

/// Sub-intervals of `[lo, hi)` NOT covered by live `vram_tiles` (so `bind_host` never overwrites VRAM tiles).
pub(crate) fn host_gaps(lo: u64, hi: u64) -> Vec<(u64, u64)> {
    if hi <= lo {
        return Vec::new();
    }
    if !enabled() || LIVE.load(Relaxed) == 0 {
        return vec![(lo, hi)];
    }
    subtract_spans(lo, hi, &PUBLISHED.load().spans)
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
pub(crate) fn whole_views() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    victory_vulkan::sparse_window::tiles_requested()
        && *ON.get_or_init(|| !std::env::var_os("VICTORY_VRAM_TILES_WHOLE").is_some_and(|v| v == "0"))
}

fn mixed(map: &TileMap, start: u64, len: u64) -> bool {
    map.owns_any(start, len) && map.device_room(start).is_none_or(|room| room < len)
}

static MIXED: AtomicU64 = AtomicU64::new(0);
static GAP_PROMOTED: AtomicU64 = AtomicU64::new(0);

/// Keep a mixed view whole: first try eagerly promoting the missing gap pages into VRAM tiles so
/// a partial overlap promotes rather than demoting live tiles. Only fall back to host exclusion if
/// the view remains mixed after promotion.
pub(crate) fn keep_whole(start: u64, len: u64) {
    if !whole_views() || len == 0 || len > MAX_ENSURE_SPAN || LIVE.load(Relaxed) == 0 {
        return;
    }
    if !mixed(&PUBLISHED.load(), start, len)
        || crate::resource::device_room(start).is_some_and(|room| room >= len)
    {
        return;
    }
    if !promotion_off() {
        batch::ensure_span(start, len);
        if !mixed(&PUBLISHED.load(), start, len)
            || crate::resource::device_room(start).is_some_and(|room| room >= len)
        {
            GAP_PROMOTED.fetch_add(1, Relaxed);
            return;
        }
    }
    MIXED.fetch_add(1, Relaxed);
    exclude_host_range(start, len);
}

/// Inclusive first and last pages for a nonempty host-only range. An
/// unaligned table or mip can cover one more tile than its size suggests.
pub(crate) fn host_pages(start: u64, len: u64) -> (u64, u64) {
    debug_assert!(len != 0);
    (start / GRANULE, start.saturating_add(len - 1) / GRANULE)
}

/// Excludes VA range `[start, start + len)` (e.g. root descriptor tables) from tile promotion,
/// demoting any live tile currently mapped there.
pub(crate) fn exclude_host_range(start: u64, len: u64) {
    if !victory_vulkan::sparse_window::tiles_requested() || len == 0 {
        return;
    }
    // The registry bounds each walk to 64 MiB. A single view can be larger.
    let mut at = start;
    let end = start.saturating_add(len.min(MAX_ENSURE_SPAN));
    while at < end {
        let bytes = (end - at).min(64 << 20);
        sync::exclude_host_range(at, bytes);
        at += bytes;
    }
}

/// Ensures any `PROT_NONE` tiles overlapping `[start, start + len)` are snapshotted to `PROT_READ`
/// before Victory's own CPU readers touch them.
pub(crate) fn prepare_cpu_read(start: u64, len: u64) {
    if !enabled() || LIVE.load(Relaxed) == 0 || len == 0 {
        return;
    }
    if !PUBLISHED.load().owns_prot_none(start, len) {
        return;
    }
    sync::prepare_cpu_read(start, len);
}

pub(crate) fn on_remapped(start: u64, len: u64) {
    sync::on_remapped(start, len);
}

pub(crate) fn on_backing_written(backing: u64, offset: u64, len: u64) {
    sync::on_backing_written(backing, offset, len);
}

pub(crate) fn protected(start: u64, len: u64) -> bool {
    LIVE.load(Relaxed) != 0 && PUBLISHED.load().owns_prot_none(start, len)
}

pub(crate) fn owns(start: u64, len: u64) -> bool {
    LIVE.load(Relaxed) != 0 && PUBLISHED.load().owns_any(start, len)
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
    Some(PUBLISHED.load().readable_end(address, end))
}

pub(crate) fn on_fault(addr: u64, held: bool, f: Fault) -> Option<bool> {
    sync::on_fault(addr, held, f)
}

fn counts_provider(out: &mut Vec<(String, u64)>) {
    out.push(("vram_tiles.live_tiles".into(), LIVE.load(Relaxed)));
    out.push(("vram_tiles.mixed_views".into(), MIXED.load(Relaxed)));
    out.push(("vram_tiles.gap_promoted".into(), GAP_PROMOTED.load(Relaxed)));
    out.push(("vram_tiles.promoted".into(), PROMOTED.load(Relaxed)));
    out.push(("vram_tiles.async_requested".into(), promote::REQUESTED.load(Relaxed)));
    out.push(("vram_tiles.async_dropped".into(), promote::DROPPED.load(Relaxed)));
    out.push(("vram_tiles.async_retires".into(), promote::RETIRES.load(Relaxed)));
    out.push(("vram_tiles.demoted".into(), DEMOTED.load(Relaxed)));
    out.push(("vram_tiles.evicted".into(), EVICTED.load(Relaxed)));
    out.push(("vram_tiles.alias_binds".into(), ALIAS_BINDS.load(Relaxed)));
    out.push(("vram_tiles.fast_hits".into(), FAST_HITS.load(Relaxed)));
    out.push(("vram_tiles.snapshot_reads".into(), SNAPSHOT_READS.load(Relaxed)));
    out.push(("vram_tiles.upload_bytes".into(), UPLOAD_BYTES.load(Relaxed)));
    out.push(("vram_tiles.readback_bytes".into(), READBACK_BYTES.load(Relaxed)));
    out.push(("vram_tiles.punched_bytes".into(), PUNCHED_BYTES.load(Relaxed)));
    out.push(("vram_tiles.punch_calls".into(), PUNCH_CALLS.load(Relaxed)));
    if let Some(pool) = POOL.get() {
        let (slabs, tiles, bytes, made, freed) = pool.stats();
        out.push(("vram_tiles.slabs_live".into(), slabs as u64));
        out.push(("vram_tiles.slab_tiles_in_use".into(), tiles as u64));
        out.push(("vram_tiles.slab_bytes".into(), bytes));
        out.push(("vram_tiles.slabs_made".into(), made));
        out.push(("vram_tiles.slabs_freed".into(), freed));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_views_include_both_seam_directions_and_interior_islands() {
        let p = GRANULE;
        let map = TileMap::build([(p, true), (2 * p, false), (4 * p, true)].into_iter(), 0, 0, 8 * p);
        assert!(!mixed(&map, 0, p));
        assert!(!mixed(&map, p, 2 * p));
        assert!(!mixed(&map, p + 77, 2 * p - 77));
        assert!(mixed(&map, p - 1, 2));
        assert!(mixed(&map, 3 * p - 1, 2));
        assert!(mixed(&map, 0, 4 * p));
        assert!(mixed(&map, p, 4 * p));
        assert!(!mixed(&map, 0, 0));
    }

    #[test]
    fn host_range_memo_distinguishes_a_straddling_table_or_mip() {
        let page = 15 * GRANULE;
        assert_eq!(host_pages(page, 8192), host_pages(page + GRANULE - 8192, 8192));
        assert_eq!(host_pages(page + GRANULE - 8192 + 32, 8192), (15, 16));
        assert_eq!(host_pages(page + 256, GRANULE * 2), (15, 17));
        assert_eq!(host_pages(page, GRANULE * 2), (15, 16));
    }

    #[test]
    fn subtract_spans_leaves_only_uncovered_host_gaps() {
        let spans = vec![(0x2000_0000, 0x2010_0000), (0x2030_0000, 0x2050_0000)];
        let gaps = subtract_spans(0x1ff0_0000, 0x2060_0000, &spans);
        assert_eq!(
            gaps,
            vec![
                (0x1ff0_0000, 0x2000_0000),
                (0x2010_0000, 0x2030_0000),
                (0x2050_0000, 0x2060_0000),
            ]
        );
        assert!(subtract_spans(0x2000_0000, 0x2010_0000, &spans).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn memfd_punch_and_repopulate_preserves_nonzero_readback() {
        // SAFETY: creating a temporary anonymous memfd owned exclusively by this test.
        let fd = unsafe { libc::memfd_create(c"vram-tiles-punch-test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        assert_eq!(unsafe { libc::ftruncate(fd, (2 * GRANULE) as i64) }, 0);
        let pattern = [0xA5u8; GRANULE as usize];
        assert_eq!(
            unsafe { libc::pwrite(fd, pattern.as_ptr().cast(), pattern.len(), 0) },
            pattern.len() as isize
        );
        assert!(!super::super::vram_host::is_hole(fd, 0, GRANULE));

        assert!(super::super::os::punch(fd, 0, GRANULE));
        assert!(super::super::vram_host::is_hole(fd, 0, GRANULE));

        let mut verify = [0xFFu8; 4096];
        assert_eq!(
            unsafe { libc::pread(fd, verify.as_mut_ptr().cast(), verify.len(), 0) },
            verify.len() as isize
        );
        assert!(verify.iter().all(|&b| b == 0), "punched tile reads zero");

        // Simulate demotion readback restoring GPU bytes into punched hole.
        let restored = [0x5Au8; 4096];
        assert_eq!(
            unsafe { libc::pwrite(fd, restored.as_ptr().cast(), restored.len(), 4096) },
            restored.len() as isize
        );
        assert!(!super::super::vram_host::is_hole(fd, 0, GRANULE));
        unsafe { libc::close(fd) };
    }
}
