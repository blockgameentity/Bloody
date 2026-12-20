//! Always-on counters of what a title's textures and memory cost us, lifted
//! into `report.json` by the soak (`VICTORY_COUNTERS=<file>`, the same
//! convention as `VICTORY_GPU_STATS`: a flat JSON object of integers, rewritten
//! once a second because the harness ends a run with SIGKILL).
//!
//! * **Stages** ([`time`]): a guard that records its duration into a
//!   histogram by stage and by thread name. 8 buckets an octave, one
//!   `fetch_add` per sample, no locks.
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

mod dump;
pub(crate) mod driver_mem;
pub mod hist;
mod owners;
pub mod lockstat;
pub mod memory;
mod smaps;
#[cfg(windows)]
mod winws;

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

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
    /// ... the `PLACED_SLOTS` entry insert and `placed_volatile::made`.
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
/// Rows of thread names kept; the last row is shared by every thread past the
/// others and is dumped as [`OVERFLOW_NAME`]. (64 was too few: a world load
/// names ~53 guest threads plus tex-make, heap-scan and pipeline workers, and
/// the 64th name -- `guest-32` in `dl1` -- then carried every later thread's
/// time under its own name: its `stamp` and `guest_wait` were many threads'.)
const THREADS: usize = 128;
/// The shared last row's name in the dump.
pub const OVERFLOW_NAME: &str = "other-threads";

static HISTS: [[Hist; THREADS]; STAGES] = [const { [const { Hist::new() }; THREADS] }; STAGES];
static NAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());

thread_local! {
    static SLOT: Cell<u8> = const { Cell::new(u8::MAX) };
}

/// This thread's row, by its name (first use takes a lock).
fn slot() -> usize {
    let s = SLOT.with(Cell::get);
    if s != u8::MAX {
        return s as usize;
    }
    let name = std::thread::current().name().unwrap_or("unnamed").to_owned();
    let mut names = NAMES.lock();
    let at = names.iter().position(|n| *n == name).unwrap_or_else(|| {
        if names.len() < THREADS - 1 {
            names.push(name);
            names.len() - 1
        } else {
            THREADS - 1
        }
    });
    SLOT.with(|c| c.set(at as u8));
    at
}

/// Wall timers of the hot stages: on unless `VICTORY_STAGE_TIMERS=0` (also
/// `off`/`false`/`no`). Off, [`time`] reads no clock and records no histogram
/// sample, so every `t.<stage>.*` row stays empty; counts, rings, imports,
/// providers and the dump are untouched, and nothing but those rows reads a
/// timer, so correctness does not depend on them.
fn timers_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_timers(std::env::var("VICTORY_STAGE_TIMERS").ok().as_deref()))
}

/// `VICTORY_STAGE_TIMERS=cpu`: every timer reads this thread's CPU time instead of the wall clock (a syscall each,
/// ~0.3 us: a diagnostic, not a default). On a machine with more runnable threads than cores a wall timer counts
/// the time a thread waited to run again; w103 (load 45 on 28 threads): `table_stamp` p50 9 us, mean 22 us, and
/// the five job threads' CPU 46 ms/frame in all against 27 ms/frame of that one timer.
fn cpu_timers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_STAGE_TIMERS").is_ok_and(|v| v.trim() == "cpu"))
}

fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid out-pointer for the call.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

fn parse_timers(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false" | "no"))
}

/// Records the time from now to its drop into `stage`, for this thread.
pub struct Timer {
    stage: Stage,
    /// `None` when stage timers are off: nothing is read or recorded.
    began: Option<Instant>,
    /// `VICTORY_STAGE_TIMERS=cpu`: this thread's CPU time at the start (`began` is then `None`).
    cpu: Option<u64>,
    /// `VICTORY_CRIT_PATH`: the critical-path recorder's begin time (0 = not recorded).
    crit: u64,
}

pub fn time(stage: Stage) -> Timer {
    dump::ensure();
    let mut timer = Timer::start(stage, timers_enabled());
    timer.crit = crit_begin(stage);
    timer
}

/// How a stage is written to the critical-path trace (`None`: not at all). Exact spans are the single
/// big hooks (a submit, a slot wait); the table stamps of a job are one apportioned burst. The inner
/// stages of those (`stamp`, `view_decode`...) are left out: they are inside a recorded one, and
/// millions a run.
fn crit_mode(stage: Stage) -> Option<victory_core::critpath::StageMode> {
    use Stage::*;
    use victory_core::critpath::StageMode::{Burst, Exact};
    match stage {
        TableStamp => Some(Burst),
        Import | Texture | Publish | Submit | SubmitLock | SlotWait | Execute | TimelineWait | FenceBlock | PipeWait | Present
        | GpuDetile => Some(Exact),
        _ => None,
    }
}

#[inline]
fn crit_begin(stage: Stage) -> u64 {
    if crit_mode(stage).is_none() {
        return 0;
    }
    let begin = victory_core::critpath::stage_begin();
    if begin != 0 {
        static NAMES_SENT: std::sync::Once = std::sync::Once::new();
        NAMES_SENT.call_once(|| {
            for (id, name) in STAGE_NAMES.iter().enumerate() {
                victory_core::critpath::register_family(id as u16, name);
            }
        });
    }
    begin
}

impl Timer {
    fn start(stage: Stage, enabled: bool) -> Self {
        if enabled && cpu_timers() {
            return Self { stage, began: None, cpu: Some(thread_cpu_ns()), crit: 0 };
        }
        Self { stage, began: enabled.then(Instant::now), cpu: None, crit: 0 }
    }

    /// Ends the sample without waiting for the drop.
    pub fn done(self) {}
}

impl Drop for Timer {
    fn drop(&mut self) {
        if self.crit != 0
            && let Some(mode) = crit_mode(self.stage)
        {
            victory_core::critpath::stage_end(self.stage as u16, self.crit, mode);
        }
        if let Some(began) = self.began {
            let ns = began.elapsed().as_nanos() as u64;
            HISTS[self.stage as usize][slot()].record(ns);
        } else if let Some(began) = self.cpu {
            HISTS[self.stage as usize][slot()].record(thread_cpu_ns().saturating_sub(began));
        }
    }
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
    fn fields(&self, name: &str, out: &mut Vec<(String, u64)>) {
        let b = self.binds.load(Relaxed);
        out.push((format!("ring.{name}.binds"), b));
        out.push((format!("ring.{name}.size"), self.size));
        out.push((format!("ring.{name}.overwrites"), b.saturating_sub(self.size)));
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
    let names = NAMES.lock().clone();
    for (s, name) in STAGE_NAMES.iter().enumerate() {
        for (t, thread) in names.iter().enumerate() {
            stage_fields(name, thread, &HISTS[s][t..=t], &mut out);
        }
        // Threads past the named rows (empty, and so not dumped, until one comes).
        stage_fields(name, OVERFLOW_NAME, &HISTS[s][THREADS - 1..], &mut out);
        // The stage over all threads.
        stage_fields(name, "all", &HISTS[s], &mut out);
    }
    IMPORTS.fields("import", &mut out);
    out.push(("import.hits".into(), IMPORT_HITS.load(Relaxed)));
    out.push(("import.prefault_calls".into(), PREFAULT_CALLS.load(Relaxed)));
    out.push(("import.prefault_slices".into(), PREFAULT_SLICES.load(Relaxed)));
    let null = victory_vulkan::command::null_bind::counts();
    out.push(("null_binds.graphics".into(), null[0]));
    out.push(("null_binds.compute".into(), null[1]));
    out.push(("stamp.calls".into(), STAMP_CALLS.iter().map(|c| c.0.load(Relaxed)).sum()));
    out.extend(victory_core::pagecache::fields());
    victory_vulkan::waitstat::fields(&mut out);
    let (batches, textures, pool_wait_us) = victory_vulkan::detile::batch_stats();
    out.push(("detile_batch.batches".into(), batches));
    out.push(("detile_batch.textures".into(), textures));
    out.push(("detile_batch.pool_wait_us".into(), pool_wait_us));
    IMAGES.fields("image", &mut out);
    PLACED_RING.fields("placed", &mut out);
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
    for (name, n) in crate::fence::latency_counts() {
        out.push((format!("fence.{name}"), n));
    }
    for (name, n) in crate::fence_async::timing() {
        out.push((format!("fence_async.{name}"), n));
    }
    for (name, n) in crate::record::xqueue::counts() {
        out.push((format!("xqueue.{name}"), n));
    }
    out.extend(crate::record::inflight::counts());
    if let Some(n) = victory_vulkan::sanitize::refused_evidence() {
        out.push(("ptr_guard.refused".into(), n));
    }
    for (name, n) in crate::maps::counts() {
        out.push((format!("readable.{name}"), n));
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
    out.extend(crate::pipeline::part_evict_counts());
    for (name, n) in victory_vulkan::sparse_window::counts() {
        out.push((format!("sparse.{name}"), n));
    }
    for (name, n) in victory_vulkan::view_shape::counts() {
        out.push((format!("imgview.{name}"), n));
    }
    for (name, n) in victory_vulkan::component_mapping::counts() {
        out.push((format!("srv_swizzle.{name}"), n));
    }
    out.extend(crate::target::tex_modes::counts());
    memory::fields(&mut out);
    // Called with no lock held: a provider may take locks of its own.
    let providers = PROVIDERS.lock().clone();
    for p in providers {
        p(&mut out);
    }
    out
}

fn stage_fields(stage: &str, thread: &str, hists: &[Hist], out: &mut Vec<(String, u64)>) {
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
    fn a_timed_stage_shows_up_under_its_thread_and_in_the_total() {
        let _serial = crate::test_serial::lock();
        std::thread::Builder::new()
            .name("counter-test".into())
            .spawn(|| {
                for _ in 0..3 {
                    let _t = Timer::start(Stage::Detile, true);
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            })
            .unwrap()
            .join()
            .unwrap();
        let f = fields();
        let get = |k: &str| f.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
        assert_eq!(get("t.detile.counter-test.count"), Some(3));
        assert_eq!(get("t.detile.all.count"), Some(3));
        assert!(get("t.detile.all.sum_us").unwrap() >= 6000);
        assert!(get("t.detile.counter-test.max_us").unwrap() >= 2000);
        assert_eq!(get("t.upload.all.count"), None, "other stages are empty");
    }

    #[test]
    fn stage_timers_switch_parses_only_explicit_off_values() {
        for off in ["0", "off", "false", "no", " 0 "] {
            assert!(!parse_timers(Some(off)), "{off:?}");
        }
        for on in ["1", "on", "", "yes"] {
            assert!(parse_timers(Some(on)), "{on:?}");
        }
        assert!(parse_timers(None), "default stays on");
    }

    #[test]
    fn disabled_stage_skips_the_clock_without_changing_global_settings() {
        let t = Timer::start(Stage::PlacedMap, false);
        assert!(t.began.is_none());
        drop(t);
        assert!(Timer::start(Stage::PlacedMap, true).began.is_some());
    }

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
}
