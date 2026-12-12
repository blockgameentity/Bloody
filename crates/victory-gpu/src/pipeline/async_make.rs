//! Pipelines made off the thread that binds them (`docs/vulkan-dynamic-state.md`,
//! step 7).
//!
//! A title's thread that binds a pipeline the host has not made yet used to
//! stop in the driver's compiler until it was done: 10 ms for a UI shader with
//! a cold cache, seconds for the title's big ones (the warm job's p99 was
//! 10.8 s). Now (the default; `VICTORY_ASYNC_PIPELINES=0` is the old way)
//! the first bind starts the compile on a worker and answers "not yet", which is what a bind with no pipeline
//! already is: the draws that use it are dropped until it is ready (the next
//! frame that binds it finds it), instead of the whole frame waiting.
//!
//! **Lanes.** Graphics links, compute compiles and optimised relinks each have
//! their own workers. With one FIFO of 4 workers a world load queued ~600
//! graphics pipelines (GPL fast links, microseconds each) behind compute
//! compiles of seconds each, three workers sat in `create_compute_pipelines`
//! for over 10 s, and every world pass drew nothing: `draws=4864 drawn=0`,
//! 95 % of null binds "still being made on a worker" (`target/loop/mips-4`).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::{Condvar, Mutex};

use super::async_queue::{Job, Queue};

struct Pool {
    queue: Mutex<Queue>,
    ready: Condvar,
}

/// Which workers a job runs on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Lane {
    /// Dedicated fast lane for fullscreen post-process, tonemap, sky, lighting,
    /// TAA2, UI, and other small graphics passes (< 48 KiB combined SPIR-V) so
    /// they never wait behind medium or giant world/mesh shader compiles.
    FastGraphics,
    /// Dedicated 2-worker lane for `GraphicsClass::Lighting` passes >= 48 KiB
    /// (`TL_PS_*`, `TL_PS_NoDir_*`, `PS_TAA2_*`, `ps_sky_*`, point/spot/capsule/
    /// quad lights, `PS_SSSResolve`): compiles 2-way in parallel without ever
    /// routing to `GiantGraphics` or waiting on `big_graphics_compile_lock()`.
    Lighting,
    /// Medium world geometry / mesh graphics pipelines (48..512 KiB SPIR-V):
    /// never touches `big_graphics_compile_lock()`, so 128..512 KiB GBuffer
    /// mesh shaders never stall behind >512 KiB compiles.
    Graphics,
    /// Giant graphics pipelines (>= 512 KiB combined SPIR-V): 2 workers on
    /// their own lane so multi-second compiles serialized on
    /// `big_graphics_compile_lock()` never starve `FastGraphics` or `Graphics`.
    GiantGraphics,
    /// A normal compute pipeline a bind is waiting for (10–50 ms compiles).
    Compute,
    /// Large compute pipelines (16 KiB+ container / 96..512 KiB SPIR-V):
    /// 3 workers so slow 224-512 KiB shaders drain in parallel without
    /// starving core world culling or lighting compute passes while still
    /// bounding peak compiler IR RAM.
    BigCompute,
    /// Compute pipelines whose SPIR-V is giant (> 512 KiB): 2 workers on their
    /// own lane so no other lane waits for them; shaders above 1 MiB serialize
    /// on `big_compile_lock()` so `libnvidia-glcore` never holds two
    /// multi-hundred-MiB compiler IR graphs simultaneously.
    GiantCompute,
    /// Work no bind waits for (an optimised relink of a pipeline that exists).
    Background,
    /// In-process background shader warmer (E-core + `SCHED_IDLE`, yields to
    /// foreground binds and pauses whenever rolling frame p99 exceeds 16.6 ms).
    Warm,
}

impl Lane {
    fn index(self) -> usize { self as usize }

    fn name(self) -> &'static str {
        match self {
            Lane::FastGraphics => "pipeline-fast",
            Lane::Lighting => "pipeline-light",
            Lane::Graphics => "pipeline",
            Lane::GiantGraphics => "pipeline-giant",
            Lane::Compute => "pipeline-cs",
            Lane::BigCompute => "pipeline-cs-big",
            Lane::GiantCompute => "pipeline-cs-giant",
            Lane::Background => "pipeline-bg",
            Lane::Warm => "pipeline-warm",
        }
    }

    /// Workers per lane (foreground total = 20 == `COMPILE_WORKER_CAP`).
    fn workers(self) -> usize {
        let key = match self {
            Lane::FastGraphics => "fast",
            Lane::Lighting => "lighting",
            Lane::Graphics => "graphics",
            Lane::GiantGraphics => "giant",
            Lane::Compute => "compute",
            Lane::BigCompute => "bigcompute",
            Lane::GiantCompute => "giantcompute",
            Lane::Background => "background",
            Lane::Warm => "warm",
        };
        super::async_workers::configured(key).unwrap_or_else(|| self.default_workers())
    }

    fn default_workers(self) -> usize {
        match self {
            // Dedicated fast lane for small graphics passes (< 48 KiB SPIR-V).
            Lane::FastGraphics => 3,
            // Dedicated 2-worker lane for `GraphicsClass::Lighting` (>= 48 KiB):
            // caps concurrent `TL_PS_*` compiles at 2 to bound peak PSS while
            // draining ~180 lighting pipelines without GiantGraphics starvation.
            Lane::Lighting => 2,
            // Medium graphics/mesh pipelines (48..512 KiB SPIR-V).
            Lane::Graphics => 3,
            // Giant graphics pipelines (>= 512 KiB non-lighting SPIR-V).
            Lane::GiantGraphics => 2,
            Lane::Compute => 3,
            Lane::BigCompute => 3,
            // 4 workers: up to 3 >1 MiB compiles run at once (`giant_permit`) beside a 0.5-1 MiB one.
            Lane::GiantCompute => 4,
            Lane::Background => 1,
            Lane::Warm => 1,
        }
    }
}

/// Combined SPIR-V below this routes to [`Lane::FastGraphics`].
pub(crate) const FAST_GRAPHICS_SPIRV: usize = 48 * 1024;
/// A single graphics compile above this SPIR-V size takes [`big_graphics_compile_lock`].
/// Kept at 512 KiB so concurrent driver IR graphs of huge shaders never stack up
/// in `other.anon` (+3.4 GiB PSS spike at 1 MiB).
pub(crate) const BIG_GRAPHICS_LOCK_SPIRV: usize = 512 * 1024;
/// Combined SPIR-V at or above this routes mesh pipelines to [`Lane::GiantGraphics`].
/// Aligned with [`BIG_GRAPHICS_LOCK_SPIRV`] (512 KiB) so 128..512 KiB GBuffer
/// mesh pipelines drain in parallel on `Lane::Graphics` instead of stalling
/// behind >512 KiB `big_graphics_compile_lock()` compiles on `Lane::GiantGraphics`.
pub(crate) const GIANT_GRAPHICS_SPIRV: usize = BIG_GRAPHICS_LOCK_SPIRV;
/// Non-mesh `VS+PS` pipelines also stay on `FastGraphics`/`Graphics` up to
/// [`BIG_GRAPHICS_LOCK_SPIRV`] (512 KiB).
pub(crate) const GIANT_NON_MESH_GRAPHICS_SPIRV: usize = BIG_GRAPHICS_LOCK_SPIRV;

/// A single `GraphicsClass::Lighting` compile above this SPIR-V size (1 MiB)
/// serializes on [`big_lighting_compile_lock`] rather than [`big_graphics_compile_lock`],
/// so 550–800 KiB `TL_PS_*` pipelines compile 2-way in parallel on [`Lane::Lighting`]
/// without ever waiting on giant mesh/GBuffer compiles.
pub(crate) const BIG_LIGHTING_LOCK_SPIRV: usize = 1024 * 1024;

/// Target graphics compile lane for a pipeline's combined SPIR-V size, mesh flag,
/// and priority class.
pub(crate) fn graphics_lane_for_spirv(
    combined_spirv_bytes: usize,
    is_mesh: bool,
    class: GraphicsClass,
) -> Lane {
    if combined_spirv_bytes < FAST_GRAPHICS_SPIRV {
        return Lane::FastGraphics;
    }
    if class.is_lighting() {
        return Lane::Lighting;
    }
    let giant = if is_mesh { GIANT_GRAPHICS_SPIRV } else { GIANT_NON_MESH_GRAPHICS_SPIRV };
    if combined_spirv_bytes < giant {
        Lane::Graphics
    } else {
        Lane::GiantGraphics
    }
}

/// Priority class for a graphics pipeline on `FastGraphics`/`Lighting`/`Graphics`/`GiantGraphics`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum GraphicsClass {
    /// Sub-tiered lighting/sky/TAA2 (`0`: primary sunlit/sky/TAA2/local lights,
    /// `1`: other directional `tl_ps_pbr_*`, `2`: `tl_ps_nodir_*` / `vs_tiledlighting`).
    Lighting(u8),
    /// Primary GBuffer geometry (`MS_VS_TransformD`, `PS_DeferredTextured`; Tier 1/2).
    GBuffer,
    /// Particles, decals, shadows, weathering, and other secondary passes (Tier 3).
    Secondary,
}

impl GraphicsClass {
    pub(crate) const fn is_lighting(self) -> bool {
        matches!(self, Self::Lighting(_))
    }
}

/// Classifies a shader name into its graphics priority tier.
pub(crate) fn classify_world_graphics(name: &str) -> GraphicsClass {
    let n = name.to_ascii_lowercase();
    if n.contains("tl_ps_pbr_material_standard")
        || n.contains("tl_ps_nodir_pbr_material_standard")
        || n.contains("ps_taa2_")
        || n.contains("ps_sky_")
        || n.contains("ps_sssresolve")
        || n.contains("pspointlight")
        || n.contains("psspotlight")
        || n.contains("pscapsulelight")
        || n.contains("psquadlight")
    {
        GraphicsClass::Lighting(0)
    } else if n.contains("tl_ps_pbr_") && !n.contains("_nodir_") {
        GraphicsClass::Lighting(1)
    } else if n.contains("tl_ps_") || n.contains("vs_tiledlighting") {
        GraphicsClass::Lighting(2)
    } else if n.contains("ps_deferredtextured") || n.contains("ms_vs_transformd") {
        GraphicsClass::GBuffer
    } else {
        GraphicsClass::Secondary
    }
}

/// Classifies a shader hash by looking up its title name.
pub(crate) fn graphics_class_for_hash(hash: &str) -> GraphicsClass {
    victory_shaders::names::name_of(hash)
        .map(|name| classify_world_graphics(&name))
        .unwrap_or(GraphicsClass::Secondary)
}

/// Whether a shader name belongs to a critical world lighting, GBuffer, TAA2,
/// or sky graphics pass.
pub(crate) fn is_critical_world_graphics(name: &str) -> bool {
    classify_world_graphics(name) != GraphicsClass::Secondary
}

/// GBuffer shaders at or above this size (e.g. 1.1 MiB `MS_VS_TransformD`
/// taking 95s) drop to Tier 2 so they never starve `< 768 KiB` GBuffer or
/// `TL_PS_PBR_*` lighting shaders.
const MONSTER_GBUFFER_SPIRV: usize = 768 * 1024;
const TIER0_DIR_LIGHTING_OFFSET: usize = 500_000;
const TIER0_NODIR_LIGHTING_OFFSET: usize = 1_000_000;
const TIER1_GBUFFER_OFFSET: usize = 3_000_000;
const TIER2_MONSTER_OFFSET: usize = 10_000_000;
const TIER3_SECONDARY_OFFSET: usize = 20_000_000;

/// Size-ordered tiered queue priority for graphics pipelines:
/// - Tier 0 (`Lighting(0..=2)`): primary sunlit/sky/TAA2 (`0 + bytes`), other directional
///   `tl_ps_pbr_*` (`500_000 + bytes`), `tl_ps_nodir_*`/`vs_tiledlighting` (`1_000_000 + bytes`)
/// - Tier 1 (`GBuffer` `< 768 KiB`): `3_000_000 + spirv_bytes`
/// - Tier 2 (`GBuffer` `>= 768 KiB` monsters): `10_000_000 + spirv_bytes`
/// - Tier 3 (`Secondary`: particles/shadows/decals): `20_000_000 + spirv_bytes`
pub(crate) fn graphics_priority(class: GraphicsClass, spirv_bytes: usize) -> usize {
    match class {
        GraphicsClass::Lighting(0) => spirv_bytes.min(TIER1_GBUFFER_OFFSET - 1),
        GraphicsClass::Lighting(1) => {
            TIER0_DIR_LIGHTING_OFFSET.saturating_add(spirv_bytes).min(TIER1_GBUFFER_OFFSET - 1)
        }
        GraphicsClass::Lighting(_) => {
            TIER0_NODIR_LIGHTING_OFFSET.saturating_add(spirv_bytes).min(TIER1_GBUFFER_OFFSET - 1)
        }
        GraphicsClass::GBuffer if spirv_bytes < MONSTER_GBUFFER_SPIRV => {
            TIER1_GBUFFER_OFFSET.saturating_add(spirv_bytes)
        }
        GraphicsClass::GBuffer => TIER2_MONSTER_OFFSET.saturating_add(spirv_bytes),
        GraphicsClass::Secondary => TIER3_SECONDARY_OFFSET.saturating_add(spirv_bytes.max(1)),
    }
}

/// Returns a heavier lane to re-queue onto when `combined_spirv_bytes` exceeds
/// `current`'s tier, or `None` when `current` should compile the pipeline now.
pub(crate) fn graphics_next_tier(
    current: Lane,
    combined_spirv_bytes: usize,
    is_mesh: bool,
    class: GraphicsClass,
) -> Option<Lane> {
    let target = graphics_lane_for_spirv(combined_spirv_bytes, is_mesh, class);
    match (current, target) {
        (Lane::FastGraphics, Lane::Lighting | Lane::Graphics | Lane::GiantGraphics) => {
            Some(target)
        }
        (Lane::Graphics, Lane::Lighting | Lane::GiantGraphics) => Some(target),
        _ => None,
    }
}

/// Serializes giant compute shader compiles (> 1 MiB SPIR-V) and background
/// LTO relinks so `libnvidia-glcore` does not hold multiple 200-400 MiB IR
/// graphs in `other.anon` simultaneously.
pub(crate) fn big_compile_lock() -> super::big_gate::Guard {
    super::big_gate::COMPUTE.enter()
}

/// Serializes foreground giant non-lighting graphics/mesh shader compiles
/// separately from [`big_compile_lock`] and [`big_lighting_compile_lock`].
pub(crate) fn big_graphics_compile_lock() -> super::big_gate::Guard {
    super::big_gate::GRAPHICS.enter()
}

/// Serializes >1 MiB `GraphicsClass::Lighting` compiles only against each other,
/// never behind [`big_graphics_compile_lock`].
pub(crate) fn big_lighting_compile_lock() -> super::big_gate::Guard {
    super::big_gate::LIGHTING.enter()
}

/// Acquires the large-shader compile lock for a graphics stage when required.
/// `GraphicsClass::Lighting` never takes [`big_graphics_compile_lock`].
pub(crate) fn graphics_compile_lock(
    class: GraphicsClass,
    spirv_bytes: usize,
) -> Option<super::big_gate::Guard> {
    match class {
        GraphicsClass::Lighting(_) => {
            (spirv_bytes > BIG_LIGHTING_LOCK_SPIRV).then(big_lighting_compile_lock)
        }
        GraphicsClass::GBuffer | GraphicsClass::Secondary => {
            (spirv_bytes > BIG_GRAPHICS_LOCK_SPIRV).then(big_graphics_compile_lock)
        }
    }
}

/// While non-zero the compute lanes take nothing from their queues.
static COMPUTE_HOLD: AtomicUsize = AtomicUsize::new(0);

/// Holds the compute lanes' workers back until dropped. The boot warmer
/// queues ~1000 compute pipelines in rpf order; a worker that popped the first
/// one found an empty queue and started whatever came first (a ray-tracing
/// resolve, 1 MiB of SPIR-V) ahead of everything queued a millisecond later,
/// and the 2 giant workers were busy for the first minute. Held, the queue is
/// complete before the first pop and the priority order applies from job one.
pub(crate) struct ComputeHold;

pub(crate) fn hold_compute() -> ComputeHold {
    COMPUTE_HOLD.fetch_add(1, Ordering::AcqRel);
    ComputeHold
}

impl Drop for ComputeHold {
    fn drop(&mut self) {
        COMPUTE_HOLD.fetch_sub(1, Ordering::AcqRel);
        for lane in [Lane::Compute, Lane::BigCompute, Lane::GiantCompute] {
            if let Some(pool) = POOLS[lane.index()].get() {
                pool.ready.notify_all();
            }
        }
    }
}

static POOLS: [OnceLock<&'static Pool>; 9] = [const { OnceLock::new() }; 9];

/// Whether compiles run on workers: the default; `VICTORY_ASYNC_PIPELINES=0`
/// makes the binding thread wait for the compiler, the old way.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_ASYNC_PIPELINES").is_some_and(|v| v == "0"))
}

/// Runs `job` on a graphics worker, in the order jobs arrive.
pub(crate) fn submit(job: Job) {
    submit_to(Lane::Graphics, job);
}

/// Runs `job` on the dedicated `FastGraphics` lane so fullscreen post-process,
/// tonemap, and present composite passes never wait behind world-geometry or
/// mesh shader compiles.
pub(crate) fn submit_front(job: Job) {
    let pool = POOLS[Lane::FastGraphics.index()].get_or_init(|| start(Lane::FastGraphics));
    pool.queue.lock().push_front(job);
    pool.ready.notify_one();
}

/// Compile jobs running on any lane now (foreground and warm).
pub(crate) fn active() -> usize {
    ACTIVE_COMPILERS.load(Ordering::Relaxed)
}

/// Current queued job count for `lane` (excluding jobs currently running on workers).
pub(crate) fn pending(lane: Lane) -> u64 {
    POOLS[lane.index()].get().map_or(0, |pool| pool.queue.lock().len() as u64)
}

/// `(wanted, deferred)` queued on the foreground lanes (`Queue::split`).
pub(crate) fn pending_split() -> (u64, u64) {
    let each = FOREGROUND.map(|l| POOLS[l.index()].get().map_or((0, 0), |p| p.queue.lock().split()));
    each.iter().fold((0, 0), |(w, d), &(a, b)| (w + a as u64, d + b as u64))
}

/// Runs `job` on a worker of `lane`, in the order that lane's jobs arrive.
pub(crate) fn submit_to(lane: Lane, job: Job) {
    submit_prioritized(lane, usize::MAX, job);
}

/// Runs `job` on a worker of `lane`, scheduling smaller `priority` values first
/// (with FIFO tie-breaking) so short compiles are not starved behind giant ones.
pub(crate) fn submit_prioritized(lane: Lane, priority: usize, job: Job) {
    let pool = POOLS[lane.index()].get_or_init(|| start(lane));
    pool.queue.lock().push(priority, None, job);
    pool.ready.notify_one();
}

/// Runs `job` on a worker of `lane`, dynamically boosting jobs whose shader
/// continues to be bound every frame while waiting in the queue.
pub(crate) fn submit_with_binds(lane: Lane, priority: usize, binds: Arc<AtomicU64>, job: Job) {
    submit_permit_job(lane, priority, binds, false, job);
}

/// [`submit_with_binds`]; `needs_permit` = the job compiles under a
/// `giant_permit` (its worker takes one with the job, `Queue::pop_reserving`).
pub(crate) fn submit_permit_job(lane: Lane, priority: usize, binds: Arc<AtomicU64>, needs_permit: bool, job: Job) {
    let pool = POOLS[lane.index()].get_or_init(|| start(lane));
    pool.queue.lock().push_job(priority, Some(binds), needs_permit, job);
    pool.ready.notify_one();
}

/// Rolling 1-second frame-time p99 threshold above which `Lane::Warm` pauses.
const P99_BUDGET_US: u64 = 16_600;
/// Total compile-worker concurrency cap (counted across foreground + warm).
const COMPILE_WORKER_CAP: usize = 20;

static P99_US: AtomicU64 = AtomicU64::new(0);
static FOREGROUND_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ACTIVE_COMPILERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct FrameWindow {
    hist: hdrhistogram::Histogram<u64>,
    started: std::time::Instant,
}

static FRAME_WINDOW: OnceLock<Mutex<FrameWindow>> = OnceLock::new();

fn frame_window() -> &'static Mutex<FrameWindow> {
    FRAME_WINDOW.get_or_init(|| {
        let hist = hdrhistogram::Histogram::<u64>::new_with_bounds(1, 1_000_000, 3)
            .expect("valid histogram bounds");
        Mutex::new(FrameWindow {
            hist,
            started: std::time::Instant::now(),
        })
    })
}

/// The lanes a bind waits on (not `Background` / `Warm`).
const FOREGROUND: [Lane; 7] = [
    Lane::FastGraphics, Lane::Lighting, Lane::Graphics, Lane::GiantGraphics, Lane::Compute, Lane::BigCompute, Lane::GiantCompute,
];

fn is_foreground(lane: Lane) -> bool {
    FOREGROUND.contains(&lane)
}

/// Whether foreground pipeline workers currently hold active or queued compiles,
/// used by background CPU warming ([`super::boot_warm`]) and [`Lane::Warm`] to
/// yield immediately.
pub(crate) fn foreground_busy() -> bool {
    FOREGROUND_ACTIVE.load(Ordering::Relaxed) > 0 || FOREGROUND.into_iter().any(|l| pending(l) > 0)
}

/// Whether a graphics lane has queued or running work. The boot warmer yields to
/// this and not to [`foreground_busy`]: the primed compute queue is hundreds
/// deep for minutes, and a warmer that waited for it translated nothing.
pub(crate) fn graphics_busy() -> bool {
    [Lane::FastGraphics, Lane::Lighting, Lane::Graphics, Lane::GiantGraphics]
        .into_iter()
        .any(|l| pending(l) > 0)
}

/// Records the latest presented frame duration in milliseconds into the
/// rolling 1-second `hdrhistogram` window used to pace [`Lane::Warm`].
pub fn note_frame_ms(ms: f64) {
    let us = (ms.max(0.001) * 1000.0).round().clamp(1.0, 1_000_000.0) as u64;
    let mut win = frame_window().lock();
    if win.started.elapsed() >= std::time::Duration::from_secs(1) && !win.hist.is_empty() {
        P99_US.store(win.hist.value_at_quantile(0.99), Ordering::Relaxed);
        win.hist.reset();
        win.started = std::time::Instant::now();
    }
    let _ = win.hist.record(us);
    if win.hist.len() >= 4 {
        P99_US.store(win.hist.value_at_quantile(0.99), Ordering::Relaxed);
    }
}

/// Latest rolling 1-second frame-time p99 in milliseconds.
pub fn frame_p99_ms() -> f64 {
    P99_US.load(Ordering::Relaxed) as f64 / 1000.0
}

pub(crate) fn p99_exceeds_budget() -> bool {
    P99_US.load(Ordering::Relaxed) > P99_BUDGET_US
}

pub(crate) fn set_idle_priority() { crate::host_os::idle_priority() }

fn low_latency_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_LOW_LATENCY").is_some_and(|v| v == "0"))
}

fn background_should_wait(low_latency: bool) -> bool {
    foreground_busy() || (low_latency && p99_exceeds_budget())
}

fn maybe_pace_compile(lane: Lane) {
    let low_latency = low_latency_enabled();
    if lane == Lane::Background {
        // Always defer GPL LTO relinks whenever any foreground graphics or
        // compute lane has active or queued work so background LTO never
        // steals CPU, `big_compile_lock()`, or compiler IR RAM from unbuilt
        // foreground pipelines.
        while background_should_wait(low_latency) {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    } else if lane == Lane::Warm {
        // SCHED_IDLE already keeps it off busy cores; waiting on the compute
        // queue or the frame-time p99 (both stay high for minutes in a world
        // load) stalled the warm entirely. `warm_book_blocking` paces per item.
        while graphics_busy() {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    }
}

struct ActiveGuard {
    fg: bool,
    counted: bool,
}

impl ActiveGuard {
    fn enter(fg: bool) -> Self {
        if fg {
            FOREGROUND_ACTIVE.fetch_add(1, Ordering::Relaxed);
        }
        ACTIVE_COMPILERS.fetch_add(1, Ordering::Relaxed);
        Self { fg, counted: true }
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        if self.fg {
            FOREGROUND_ACTIVE.fetch_sub(1, Ordering::Relaxed);
        }
        if self.counted {
            ACTIVE_COMPILERS.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

fn start(lane: Lane) -> &'static Pool {
    let compute_lane = matches!(lane, Lane::Compute | Lane::BigCompute | Lane::GiantCompute);
    // Compute lanes hold ~1000 primed pipelines nobody has bound yet: a bind
    // waiting goes first (`Queue::bound_first`).
    let queue = if compute_lane { Queue::compute(super::async_queue::deferred_last()) } else { Queue::default() };
    let pool: &'static Pool = Box::leak(Box::new(Pool { queue: Mutex::new(queue), ready: Condvar::new() }));
    let track_fg = is_foreground(lane);
    let permits = lane == Lane::GiantCompute && super::giant_permit::pop_reserving();
    for n in 0..lane.workers() {
        let _ = std::thread::Builder::new().name(format!("{}-{n}", lane.name())).spawn(move || {
            victory_core::topology::pin_compile_worker();
            if matches!(lane, Lane::Warm | Lane::Background) {
                set_idle_priority();
            }
            loop {
                let job = {
                    let mut queue = pool.queue.lock();
                    loop {
                        if compute_lane && COMPUTE_HOLD.load(Ordering::Acquire) > 0 {
                            pool.ready.wait_for(&mut queue, std::time::Duration::from_millis(50));
                            continue;
                        }
                        if permits {
                            match queue.pop_reserving(super::giant_permit::try_acquire_for) {
                                Some((job, permit)) => break (job, permit),
                                // Only permit jobs queued and none free: look again soon.
                                None if queue.len() > 0 => {
                                    pool.ready.wait_for(&mut queue, std::time::Duration::from_millis(250));
                                    continue;
                                }
                                None => {}
                            }
                        } else if let Some(job) = queue.pop() {
                            break (job, None);
                        }
                        pool.ready.wait(&mut queue);
                    }
                };
                let (job, permit) = job;
                if let Some(permit) = permit {
                    super::giant_permit::reserve(permit);
                }
                maybe_pace_compile(lane);
                let _active = ActiveGuard::enter(track_fg);
                // A pipeline build must finish its own slot even when it panics.
                // Run the completion outside the unwind so a worker survives and
                // queued pipelines are not stranded behind a permanently empty slot.
                let mut job = Some(job);
                let complete = AssertUnwindSafe(|| job.take().expect("pipeline job")());
                let _ = catch_unwind(complete).inspect_err(|_| {
                    tracing::warn!("an asynchronous pipeline build panicked");
                });
                debug_assert!(job.is_none());
                super::giant_permit::release_reserved();
            }
        });
    }
    pool
}
#[cfg(test)]
#[path = "async_make_tests.rs"]
mod tests;
