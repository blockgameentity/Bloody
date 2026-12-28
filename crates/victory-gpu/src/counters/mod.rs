//! Always-on counters of what a title's textures and memory cost us, lifted
//! into `report.json` by the soak (`VICTORY_COUNTERS=<file>`, the same
//! convention as `VICTORY_GPU_STATS`: a flat JSON object of integers, rewritten
//! once a second because the harness ends a run with SIGKILL).
//!
//! * **Stages** ([`time`]): a guard that records its duration (`clock`) into a
//!   histogram by stage and by thread name (`rows`). 8 buckets an octave, plain
//!   stores by the row's one writer, no locks.
//! * **Objects** ([`import_made`], [`image_made`]...): imports and images made
//!   and let go, in count and bytes.
//! * **Memory** ([`memory`]): cache class of title memory (write-combined,
//!   uncached, cached), texture bytes by class, our CPU reads and writes by
//!   class and by reader, aliased physical pages.
//! * **Heap** ([`heap_written`], [`heap_nonzero`]): the highest descriptor
//!   index of the title's resource heap that was written, or held anything.
//! * **Samples** ([`dump`]): `/proc/self/smaps` PSS by class at 20/40/60/90 s
//!   (`VICTORY_COUNTERS_AT` overrides).
//!
//! Nothing here changes what the title or the recorder does.

mod clock;
mod crit;
mod dump;
pub(crate) mod driver_mem;
pub mod hist;
mod owners;
mod rows;
pub mod lockstat;
pub mod memory;
mod smaps;
mod timer;
mod totals;
pub(crate) use totals::stage_totals;
pub use timer::{Timer, time};
use rows::{THREADS, slot};
#[cfg(windows)]
mod winws;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use parking_lot::Mutex;

use hist::Hist;

/// What a stage measures. Names are the dump's keys.
#[derive(Clone, Copy, Debug)]
pub enum Stage {
    /// `import_at` that had to import (the whole call).
    Import,
    /// ... of which `/proc/self/maps` read to find the mapping.
    ImportMaps,
    /// ... of which `mirror::import`: `vkAllocateMemory` + `vkCreateBuffer`.
    ImportVulkan,
    /// `readable_end`: is the title's range readable (snapshot or re-read).
    Readable,
    /// `Image::new`: `vkCreateImage` and its memory.
    ImageCreate,
    /// `ImageView::with_range`.
    ImageView,
    /// `linear_mip0`: detiling mip 0 on the CPU.
    Detile,
    /// `upload::upload`: the `hostImageCopy` into the image.
    Upload,
    /// A whole texture made: readability, image, detile and upload.
    Texture,
    /// `heap_roots::word`: one publish of the resource heap.
    Publish,
    /// `Heap::gather`: comparing descriptor words to find new or changed ones.
    Gather,
    /// `stamp_slot_with`: one descriptor slot, record decode to stamped words.
    Stamp,
    /// ... of which `descriptor::view_of_record`: the view decode.
    ViewDecode,
    /// `bind_placed_texture`: cache lookup plus a make when missing.
    BindPlaced,
    /// Frame budget (`perf frame`): the whole `submit_to_vulkan` (the title's
    /// `ExecuteCommandLists`, on its own thread), waits included.
    Submit,
    /// ... of which waiting for the per-lane `SUBMITTING` lock.
    SubmitLock,
    /// ... of which waiting on the timeline for a free slot before recording.
    SlotWait,
    /// ... of which `execute_streams_with_waits`: recording and `vkQueueSubmit`.
    Execute,
    /// Any blocking wait on the GPU timeline (`record::shared::wait_on`).
    TimelineWait,
    /// A fence block: the title waited on `SetEventOnCompletion`.
    FenceBlock,
    /// A bind that waited for a pipeline compile on a worker (`made::Slot::wait`).
    PipeWait,
    /// A guest wait (`WaitForSingleObject` and friends) that had to block.
    GuestWait,
    /// The window sink: blit, overlay and present (includes the acquire).
    Present,
    /// `table_cache::stamp_table`: one root table scan, every slot (memo hits
    /// included; `stamp` times only the slots that go the whole way).
    TableStamp,
    /// `gpu_detile::try_detile_gpu`: source resolve, tables, and the `run_detile` call.
    GpuDetile,
    /// ... of which `victory_vulkan::detile::run_detile`: the runner lock, views and sets, recording and `vkQueueSubmit2`.
    DetileRun,
    /// `placed_texture_cached`: the `PLACED_SLOTS` lookup and its hazard/target checks (b17: ~480 ms/frame of `bind_placed` was in no timer).
    PlacedCached,
    /// `make_placed_texture`: `sampled_placed_view`, the image and view of a placed texture (holds `texture`).
    PlacedView,
    /// ... `record_slot_view` + `update_sampled_raw`: writing the Set 1 descriptor.
    SlotBind,
    /// ... `note_bound_slot` (the owning target's slot list, under `TARGETS`).
    NoteBound,
    /// ... the `PLACED_SLOTS` entry insert.
    PlacedMap,
    /// `list::stamp_cbv`: a constant buffer view stamped the lean way (otherwise in `stamp`).
    StampCbv,
}

const STAGES: usize = 32;
const STAGE_NAMES: [&str; STAGES] = [
    "import", "import_maps", "import_vulkan", "readable", "image_create", "image_view", "detile", "upload", "texture",
    "publish", "gather", "stamp", "view_decode", "bind_placed", "submit", "submit_lock", "slot_wait", "execute",
    "timeline_wait", "fence_block", "pipe_wait", "guest_wait", "present", "table_stamp", "gpu_detile", "detile_run", "placed_cached", "placed_view", "slot_bind", "note_bound", "placed_map", "stamp_cbv",
];
/// The shared last row's name in the dump.
pub const OVERFLOW_NAME: &str = "other-threads";

static HISTS: [[Hist; THREADS]; STAGES] = [const { [const { Hist::new() }; THREADS] }; STAGES];

/// Where the histograms lie, `[start, end)`.
#[cfg(target_os = "linux")]
pub(crate) fn hists_span() -> (usize, usize) {
    let at = &raw const HISTS as usize;
    (at, at + size_of_val(&HISTS))
}

/// A plain counter pair, count and bytes.
struct Live {
    made: AtomicU64,
    made_bytes: AtomicU64,
    gone: AtomicU64,
    gone_bytes: AtomicU64,
}

impl Live {
    const fn new() -> Live {
        Live { made: AtomicU64::new(0), made_bytes: AtomicU64::new(0), gone: AtomicU64::new(0), gone_bytes: AtomicU64::new(0) }
    }
    fn fields(&self, name: &str, out: &mut Vec<(String, u64)>) {
        let (m, mb, g, gb) =
            (self.made.load(Relaxed), self.made_bytes.load(Relaxed), self.gone.load(Relaxed), self.gone_bytes.load(Relaxed));
        out.push((format!("{name}.made"), m));
        out.push((format!("{name}.made_bytes"), mb));
        out.push((format!("{name}.live"), m.saturating_sub(g)));
        out.push((format!("{name}.live_bytes"), mb.saturating_sub(gb)));
    }
}

/// `stamp_slot` calls, by thread. Counted, not timed: hundreds of millions a
/// run, almost all a tag check (`texture` and `publish` time the costly part).
#[repr(align(128))]
struct Calls(AtomicU64);
static STAMP_CALLS: [Calls; THREADS] = [const { Calls(AtomicU64::new(0)) }; THREADS];

thread_local! {
    static STAMPS_HERE: Cell<u32> = const { Cell::new(0) };
}

/// Counted in this thread and added to the shared row every 256 calls (exact
/// to within 255 per thread).
pub fn stamp_called() {
    let n = STAMPS_HERE.with(Cell::get) + 1;
    if n < 256 {
        STAMPS_HERE.with(|c| c.set(n));
        return;
    }
    STAMPS_HERE.with(|c| c.set(0));
    STAMP_CALLS[slot()].0.fetch_add(u64::from(n), Relaxed);
}

static IMPORTS: Live = Live::new();
static IMAGES: Live = Live::new();
/// Imports asked for that were already there.
static IMPORT_HITS: AtomicU64 = AtomicU64::new(0);

pub fn import_made(bytes: u64) {
    IMPORTS.made.fetch_add(1, Relaxed);
    IMPORTS.made_bytes.fetch_add(bytes, Relaxed);
}
pub fn import_gone(bytes: u64) {
    IMPORTS.gone.fetch_add(1, Relaxed);
    IMPORTS.gone_bytes.fetch_add(bytes, Relaxed);
}
/// `n` slices populated before a host-pointer import (`prefault`).
pub fn prefault(n: u64) {
    PREFAULT_SLICES.fetch_add(n, Relaxed);
    PREFAULT_CALLS.fetch_add(1, Relaxed);
}
static PREFAULT_SLICES: AtomicU64 = AtomicU64::new(0);
static PREFAULT_CALLS: AtomicU64 = AtomicU64::new(0);
pub fn import_hit() {
    IMPORT_HITS.fetch_add(1, Relaxed);
}
/// `n` import hits counted elsewhere (a thread's batch).
pub fn import_hits(n: u64) {
    IMPORT_HITS.fetch_add(n, Relaxed);
}
/// An image of `bytes` (mip 0) was made.
pub fn image_made(bytes: u64) {
    IMAGES.made.fetch_add(1, Relaxed);
    IMAGES.made_bytes.fetch_add(bytes, Relaxed);
}
pub fn image_gone(bytes: u64) {
    IMAGES.gone.fetch_add(1, Relaxed);
    IMAGES.gone_bytes.fetch_add(bytes, Relaxed);
}

/// A slot ring that hands out slots in turn: how many binds, and how many
/// came after the ring was full once (each one rewrites a slot that was
/// bound before, whether or not a draw ever read it).
pub struct Ring {
    binds: AtomicU64,
    size: u64,
}

impl Ring {
    pub const fn new(size: u64) -> Ring {
        Ring { binds: AtomicU64::new(0), size }
    }
    pub fn bind(&self) {
        self.binds.fetch_add(1, Relaxed);
    }
    fn fields_with_overwrites(&self, name: &str, overwrites: u64, out: &mut Vec<(String, u64)>) {
        let b = self.binds.load(Relaxed);
        out.push((format!("ring.{name}.binds"), b));
        out.push((format!("ring.{name}.size"), self.size));
        out.push((format!("ring.{name}.overwrites"), overwrites));
    }
    fn fields(&self, name: &str, out: &mut Vec<(String, u64)>) {
        self.fields_with_overwrites(name, self.binds.load(Relaxed).saturating_sub(self.size), out);
    }
}

/// Set 1's slots: placed textures (`PLACED_BASE..SAMPLED_COUNT`) and ordinary ones (`1..PLACED_BASE`),
/// matching `crate::pipeline::textures::PLACED_BASE` (`SAMPLED_COUNT / 2`).
const PLACED_BASE: u32 = victory_vulkan::pipeline::SAMPLED_COUNT / 2;
pub static PLACED_RING: Ring = Ring::new((victory_vulkan::pipeline::SAMPLED_COUNT - PLACED_BASE) as u64);
pub static SAMPLED_RING: Ring = Ring::new((PLACED_BASE - 1) as u64);

static HEAP_WRITTEN: AtomicU64 = AtomicU64::new(0);
static HEAP_NONZERO: AtomicU64 = AtomicU64::new(0);
static HEAP_SWEEP_N: AtomicU64 = AtomicU64::new(0);
static HEAP_SWEEP_US: AtomicU64 = AtomicU64::new(0);
static HEAP_SWEEP_B: AtomicU64 = AtomicU64::new(0);
/// The `heap-sweep` thread stamped `n` descriptors in `us` (`VICTORY_HEAP_SWEEP_ASYNC=1`).
pub fn heap_sweep_async(n: u64, us: u64) {
    HEAP_SWEEP_N.fetch_add(n, Relaxed);
    HEAP_SWEEP_US.fetch_add(us, Relaxed);
    HEAP_SWEEP_B.fetch_add(1, Relaxed);
}
static HEAP_COUNT: AtomicU64 = AtomicU64::new(0);
static HEAP_START: AtomicU64 = AtomicU64::new(0);

/// The resource heap the title set: its address and descriptor count.
pub fn heap_set(start: u64, count: u32) {
    HEAP_START.store(start, Relaxed);
    HEAP_COUNT.store(u64::from(count), Relaxed);
}
/// The title wrote descriptors up to (not including) `index_end`.
pub fn heap_written(index_end: u64) {
    // A high-water mark: almost every call is below it, and a read leaves the line shared.
    if index_end > HEAP_WRITTEN.load(Relaxed) {
        HEAP_WRITTEN.fetch_max(index_end, Relaxed);
    }
}
/// Test isolation: the high-water marks are process-wide.
#[cfg(test)]
pub(crate) fn reset_heap_marks_for_test() {
    HEAP_NONZERO.store(0, Relaxed);
    HEAP_WRITTEN.store(0, Relaxed);
}
/// A scan found a descriptor with non-zero words at `index_end - 1`.
pub fn heap_nonzero(index_end: u64) {
    if index_end > HEAP_NONZERO.load(Relaxed) {
        HEAP_NONZERO.fetch_max(index_end, Relaxed);
    }
}

type Provider = fn(&mut Vec<(String, u64)>);
static PROVIDERS: Mutex<Vec<Provider>> = Mutex::new(Vec::new());

/// Registers a function that adds fields at each dump (once per `provider`):
/// for state kept in another crate (the XMem page books).
pub fn register_provider(provider: Provider) {
    let mut all = PROVIDERS.lock();
    if !all.iter().any(|p| *p as usize == provider as usize) {
        all.push(provider);
    }
}

/// Every counter as `(name, value)`: what the dump writes.
pub fn fields() -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let names = rows::by_name();
    for (s, name) in STAGE_NAMES.iter().enumerate() {
        for (thread, at) in &names {
            stage_fields(name, thread, at.iter().map(|&t| &HISTS[s][t]), &mut out);
        }
        // Threads past the named rows (empty, and so not dumped, until one comes).
        stage_fields(name, OVERFLOW_NAME, &HISTS[s][THREADS - 1..], &mut out);
        // The stage over all threads.
        stage_fields(name, "all", &HISTS[s], &mut out);
    }
    out.extend(victory_core::huge::fields());
    out.extend(victory_core::thp::fields());
    IMPORTS.fields("import", &mut out);
    out.push(("import.hits".into(), IMPORT_HITS.load(Relaxed)));
    out.push(("import.prefault_calls".into(), PREFAULT_CALLS.load(Relaxed)));
    out.push(("import.prefault_slices".into(), PREFAULT_SLICES.load(Relaxed)));
    out.extend(crate::prefault::fields().map(|(n, v)| (n.to_string(), v)));
    let null = victory_vulkan::command::null_bind::counts();
    out.push(("null_binds.graphics".into(), null[0]));
    out.push(("null_binds.compute".into(), null[1]));
    out.push(("stamp.calls".into(), STAMP_CALLS.iter().map(|c| c.0.load(Relaxed)).sum()));
    out.extend(victory_core::pagecache::fields());
    victory_vulkan::waitstat::fields(&mut out);
    out.extend(victory_vulkan::vram_ledger::fields());
    for (name, v) in victory_vulkan::image::dedicated_target_fields() {
        out.push((name.to_owned(), v));
    }
    let (batches, textures, pool_wait_us) = victory_vulkan::detile::batch_stats();
    out.push(("detile_batch.batches".into(), batches));
    out.push(("detile_batch.textures".into(), textures));
    out.push(("detile_batch.pool_wait_us".into(), pool_wait_us));
    // `VICTORY_DETILE_BUFFER`: textures written through the scratch buffer (no storage views).
    let buffered = victory_vulkan::detile::buffer_stats();
    out.push(("detile_buffer.textures".into(), buffered.textures));
    out.push(("detile_buffer.views_avoided".into(), buffered.views_avoided));
    out.push(("detile_buffer.bytes".into(), buffered.bytes));
    out.push(("detile_buffer.scratch_bytes".into(), buffered.scratch_bytes));
    out.push(("detile_buffer.fallback_full".into(), buffered.fallback_full));
    out.push(("detile_buffer.fallback_too_big".into(), buffered.fallback_too_big));
    IMAGES.fields("image", &mut out);
    if crate::pipeline::placed_slot_pool::enabled() {
        PLACED_RING.fields_with_overwrites("placed", 0, &mut out);
    } else {
        PLACED_RING.fields("placed", &mut out);
    }
    crate::pipeline::placed_slot_pool::fields(&mut out);
    SAMPLED_RING.fields("sampled", &mut out);
    out.push(("heap.start".into(), HEAP_START.load(Relaxed)));
    out.push(("heap.count".into(), HEAP_COUNT.load(Relaxed)));
    out.push(("heap.written_high".into(), HEAP_WRITTEN.load(Relaxed)));
    out.push(("heap.nonzero_high".into(), HEAP_NONZERO.load(Relaxed)));
    out.push(("heap.sweep_async.descriptors".into(), HEAP_SWEEP_N.load(Relaxed)));
    out.push(("heap.sweep_async.us".into(), HEAP_SWEEP_US.load(Relaxed)));
    out.push(("heap.sweep_async.batches".into(), HEAP_SWEEP_B.load(Relaxed)));
    let (deferred, at_once) = crate::fence_async::counts();
    out.push(("fence_async.deferred".into(), deferred));
    out.push(("fence_async.at_once".into(), at_once));
    for (name, n) in crate::fence::counts() {
        out.push((format!("fence.{name}"), n));
    }
    // The futex park of a title thread spinning on a fence value (`VICTORY_FENCE_SPIN_PARK`).
    for (name, n) in victory_core::critpath::park::counts() {
        out.push((format!("fence.{name}"), n));
    }
    for (name, n) in crate::fence::latency_counts() {
        out.push((format!("fence.{name}"), n));
    }
    for (name, n) in crate::fence_async::timing() {
        out.push((format!("fence_async.{name}"), n));
    }
    for (name, n) in crate::record::xqueue::counts() {
        out.push((format!("xqueue.{name}"), n));
    }
    for (name, n) in crate::record::xqueue::fuse_counts() {
        out.push((format!("submit_fuse.{name}"), n));
    }
    out.extend(crate::record::inflight::counts());
    if let Some(n) = victory_vulkan::sanitize::refused_evidence() {
        out.push(("ptr_guard.refused".into(), n));
    }
    for (name, n) in crate::maps::counts() {
        out.push((format!("readable.{name}"), n));
    }
    for (name, n) in crate::host_read::counts() {
        out.push((format!("value_read.{name}"), n));
    }
    for (name, n) in crate::host_write::counts() {
        out.push((format!("store_direct.{name}"), n));
    }
    #[cfg(target_os = "linux")]
    for (name, n) in crate::phys::counts() {
        out.push((format!("phys.{name}"), n));
    }
    #[cfg(target_os = "linux")]
    for (name, n) in crate::phys::vram::counts() {
        out.push((format!("phys.{name}"), n));
    }
    out.push(("ucrt_heap_mib".into(), victory_core::arena::ucrt_live_bytes() >> 20));
    for (name, n) in victory_vulkan::cache::counts() {
        out.push((format!("pipeline_cache.{name}"), n));
    }
    for (name, n) in victory_vulkan::pipeline_binary::counts() {
        out.push((format!("pipeline_binary.{name}"), n));
    }
    out.extend(victory_vulkan::pipeline_live::counts());
    out.extend(crate::pipeline::superseded_counts());
    out.extend(crate::pipeline::raster_mode::counts());
    out.extend(crate::pipeline::depth_census::counts());
    out.extend(crate::pipeline::depth_bias::counts());
    out.extend(crate::pipeline::depth_clip::counts());
    out.extend(crate::pipeline::depth_bounds::counts());
    out.extend(crate::pipeline::independent_blend::counts());
    out.extend(crate::pipeline::ignored_census::counts());
    out.extend(crate::pipeline::part_evict_counts());
    for (name, n) in victory_vulkan::sparse_window::counts() {
        out.push((format!("sparse.{name}"), n));
    }
    for (name, n) in victory_vulkan::view_shape::counts() {
        out.push((format!("imgview.{name}"), n));
    }
    out.push(("imgview.layered_late".to_string(), crate::resource::view_first::layered_late()));
    for (name, n) in crate::resource::view_first::counters() {
        out.push((format!("view_first.{name}"), n));
    }
    out.push(("imgview.uav_1d_mip".to_string(), crate::list::stamp_view::uav_1d_mip()));
    out.push(("imgview.plane_mip".to_string(), crate::list::stamp_view::plane_mip()));
    for (name, n) in victory_vulkan::component_mapping::counts() {
        out.push((format!("srv_swizzle.{name}"), n));
    }
    out.extend(crate::target::tex_modes::counts());
    out.extend(crate::target::depth_twin_fields());
    memory::fields(&mut out);
    crate::descriptor::view_fields(&mut out);
    crate::pipeline::shader_borrow::fields(&mut out);
    out.extend(victory_core::hook_pmc::counts());
    let (rings, bytes) = victory_core::critpath::ring_memory();
    out.extend([("critpath.rings".to_owned(), rings), ("critpath.ring_bytes".to_owned(), bytes)]);
    // Called with no lock held: a provider may take locks of its own.
    let providers = PROVIDERS.lock().clone();
    for p in providers {
        p(&mut out);
    }
    out
}

fn stage_fields<'a>(stage: &str, thread: &str, hists: impl IntoIterator<Item = &'a Hist>, out: &mut Vec<(String, u64)>) {
    let mut s = hist::Summary::new();
    for h in hists {
        h.merge_into(&mut s);
    }
    if s.count == 0 {
        return;
    }
    let key = |what: &str| format!("t.{stage}.{thread}.{what}");
    out.push((key("count"), s.count));
    out.push((key("sum_us"), s.sum / 1000));
    out.push((key("p50_us"), s.percentile(500) / 1000));
    out.push((key("p99_us"), s.percentile(990) / 1000));
    out.push((key("max_us"), s.max / 1000));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_counts_are_made_less_gone() {
        let _serial = crate::test_serial::lock();
        image_made(100);
        image_made(50);
        image_gone(100);
        let f = fields();
        let get = |k: &str| f.iter().find(|(n, _)| n == k).map(|(_, v)| *v).unwrap();
        assert_eq!((get("image.live"), get("image.live_bytes")), (1, 50));
    }

    #[test]
    fn a_ring_counts_binds_past_its_size_as_overwrites() {
        let _serial = crate::test_serial::lock();
        let r = Ring::new(3);
        for _ in 0..5 {
            r.bind();
        }
        let mut out = Vec::new();
        r.fields("t", &mut out);
        assert!(out.contains(&("ring.t.overwrites".to_owned(), 2)));
    }

    #[test]
    fn set_one_rings_partition_sampled_count_without_overlap() {
        let _serial = crate::test_serial::lock();
        let total = u64::from(victory_vulkan::pipeline::SAMPLED_COUNT);
        let placed_base = u64::from(PLACED_BASE);
        let mut out = Vec::new();
        PLACED_RING.fields("placed", &mut out);
        SAMPLED_RING.fields("sampled", &mut out);
        let placed_size = out.iter().find(|(k, _)| k == "ring.placed.size").unwrap().1;
        let sampled_size = out.iter().find(|(k, _)| k == "ring.sampled.size").unwrap().1;
        assert_eq!(placed_size, total - placed_base);
        assert_eq!(sampled_size, placed_base - 1);
        // Slot 0 is the stand-in, 1..placed_base are ordinary sampled slots,
        // and placed_base..total are placed slots.
        assert_eq!(1 + sampled_size + placed_size, total);
        assert!(placed_size >= 131_072);
    }

    #[test]
    fn placed_ring_reports_zero_overwrites_when_slot_reuse_is_enabled() {
        let _serial = crate::test_serial::lock();
        crate::pipeline::placed_slot_pool::TEST_ON.with(|c| c.set(Some(true)));
        let f = fields();
        crate::pipeline::placed_slot_pool::TEST_ON.with(|c| c.set(None));
        let get = |k: &str| f.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
        assert_eq!(get("ring.placed.overwrites"), Some(0));
        assert_eq!(get("ring.placed.reuse_enabled"), Some(1));
        assert_eq!(get("ring.placed.capacity"), Some(131_072));
    }
}
