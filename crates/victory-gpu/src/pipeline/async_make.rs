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

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::{Condvar, Mutex};

type Job = Box<dyn FnOnce() + Send>;

struct QueuedJob {
    priority: usize,
    seq: u64,
    binds: Option<Arc<AtomicU64>>,
    job: Job,
}

impl QueuedJob {
    fn effective_priority(&self) -> (usize, u64) {
        let boost = self
            .binds
            .as_ref()
            .map_or(0, |b| b.load(Ordering::Relaxed).min(64) as usize);
        let rank = self.priority / boost.max(1);
        (rank, self.seq)
    }
}

#[derive(Default)]
struct Queue {
    front: VecDeque<Job>,
    jobs: Vec<QueuedJob>,
    next_seq: u64,
}

impl Queue {
    fn len(&self) -> usize {
        self.front.len() + self.jobs.len()
    }

    fn push_front(&mut self, job: Job) {
        self.front.push_front(job);
    }

    fn push(&mut self, priority: usize, binds: Option<Arc<AtomicU64>>, job: Job) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.jobs.push(QueuedJob {
            priority,
            seq,
            binds,
            job,
        });
    }

    fn pop(&mut self) -> Option<Job> {
        if let Some(job) = self.front.pop_front() {
            return Some(job);
        }
        let best = self
            .jobs
            .iter()
            .enumerate()
            .min_by_key(|(_, entry)| entry.effective_priority())
            .map(|(idx, _)| idx)?;
        Some(self.jobs.swap_remove(best).job)
    }
}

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
    /// Medium world geometry / mesh graphics pipelines (48..128 KiB SPIR-V).
    Graphics,
    /// Giant graphics pipelines (>= 128 KiB combined SPIR-V): 1 worker so a
    /// multi-second compile can never starve `FastGraphics` or `Graphics`.
    GiantGraphics,
    /// A normal compute pipeline a bind is waiting for (10–50 ms compiles).
    Compute,
    /// Large compute pipelines (16 KiB+ container / 96..512 KiB SPIR-V):
    /// 2 workers so one slow ~300 KiB shader cannot stall core world culling
    /// or lighting compute passes while still bounding peak compiler IR RAM.
    BigCompute,
    /// Compute pipelines whose SPIR-V is giant (> 512 KiB): one at a time so
    /// `libnvidia-glcore` never holds two multi-hundred-MiB compiler IR graphs,
    /// and on their own worker so no other lane's worker waits for them.
    GiantCompute,
    /// Work no bind waits for (an optimised relink of a pipeline that exists).
    Background,
    /// In-process background shader warmer (E-core + `SCHED_IDLE`, yields to
    /// foreground binds and pauses whenever rolling frame p99 exceeds 16.6 ms).
    Warm,
}

impl Lane {
    fn index(self) -> usize {
        self as usize
    }

    fn name(self) -> &'static str {
        match self {
            Lane::FastGraphics => "pipeline-fast",
            Lane::Graphics => "pipeline",
            Lane::GiantGraphics => "pipeline-giant",
            Lane::Compute => "pipeline-cs",
            Lane::BigCompute => "pipeline-cs-big",
            Lane::GiantCompute => "pipeline-cs-giant",
            Lane::Background => "pipeline-bg",
            Lane::Warm => "pipeline-warm",
        }
    }

    /// Workers per lane.
    fn workers(self) -> usize {
        let _ = std::thread::available_parallelism();
        match self {
            // Dedicated fast lane for small graphics passes (< 48 KiB SPIR-V:
            // sky, deferred lighting, tonemap, TAA2, UI) — low RAM, fast links.
            Lane::FastGraphics => 4,
            // Medium graphics/mesh pipelines (48..128 KiB SPIR-V).
            Lane::Graphics => 3,
            // Giant graphics pipelines (>= 128 KiB SPIR-V): 4 concurrent workers
            // so 216-280 KiB world mesh pipelines compile in parallel while still
            // isolated from FastGraphics and Graphics lanes.
            Lane::GiantGraphics => 4,
            Lane::Compute => 3,
            Lane::BigCompute => 2,
            Lane::GiantCompute => 2,
            Lane::Background => 1,
            Lane::Warm => 1,
        }
    }
}

/// Combined SPIR-V below this routes to [`Lane::FastGraphics`].
pub(crate) const FAST_GRAPHICS_SPIRV: usize = 48 * 1024;
/// Combined SPIR-V at or above this routes mesh pipelines to [`Lane::GiantGraphics`].
pub(crate) const GIANT_GRAPHICS_SPIRV: usize = 128 * 1024;
/// A single graphics compile above this SPIR-V size takes [`big_graphics_compile_lock`].
/// Kept at 512 KiB so concurrent driver IR graphs of huge shaders never stack up
/// in `other.anon` (+3.4 GiB PSS spike at 1 MiB).
pub(crate) const BIG_GRAPHICS_LOCK_SPIRV: usize = 512 * 1024;
/// Non-mesh `VS+PS` pipelines stay on `FastGraphics`/`Graphics` up to
/// [`BIG_GRAPHICS_LOCK_SPIRV`] (512 KiB) so `Lane::Graphics` workers never
/// serialize on `big_graphics_compile_lock()` and starve fast graphics compiles.
/// Larger lighting shaders (e.g. 620-653 KiB `TL_PS_PBR_MATERIAL_*`) route to
/// `Lane::GiantGraphics` at priority `0` ahead of mesh variants and particles.
pub(crate) const GIANT_NON_MESH_GRAPHICS_SPIRV: usize = BIG_GRAPHICS_LOCK_SPIRV;

/// Target graphics compile lane for a pipeline's combined SPIR-V size and mesh flag.
pub(crate) fn graphics_lane_for_spirv(combined_spirv_bytes: usize, is_mesh: bool) -> Lane {
    let giant = if is_mesh { GIANT_GRAPHICS_SPIRV } else { GIANT_NON_MESH_GRAPHICS_SPIRV };
    if combined_spirv_bytes < FAST_GRAPHICS_SPIRV {
        Lane::FastGraphics
    } else if combined_spirv_bytes < giant {
        Lane::Graphics
    } else {
        Lane::GiantGraphics
    }
}

/// Whether a shader name belongs to a critical world lighting, GBuffer, TAA2,
/// or sky graphics pass that should jump ahead of particles/shadows/secondary
/// passes on graphics lanes.
pub(crate) fn is_critical_world_graphics(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("vs_tiledlighting")
        || n.contains("tl_ps_pbr_")
        || n.contains("ps_deferredtextured")
        || n.contains("ms_vs_transformd")
        || n.contains("ps_taa2_")
        || n.contains("ps_sky_")
}

/// Queue priority for a graphics pipeline on `FastGraphics`/`Graphics`/`GiantGraphics`:
/// critical world lighting/GBuffer/TAA2/sky get priority `0`, while other
/// pipelines sort by SPIR-V size (`>= 1`).
pub(crate) fn graphics_priority(critical: bool, spirv_bytes: usize) -> usize {
    if critical { 0 } else { spirv_bytes.max(1) }
}

/// Returns a heavier lane to re-queue onto when `combined_spirv_bytes` exceeds
/// `current`'s tier, or `None` when `current` should compile the pipeline now.
pub(crate) fn graphics_next_tier(
    current: Lane,
    combined_spirv_bytes: usize,
    is_mesh: bool,
) -> Option<Lane> {
    let target = graphics_lane_for_spirv(combined_spirv_bytes, is_mesh);
    match (current, target) {
        (Lane::FastGraphics, Lane::Graphics | Lane::GiantGraphics) => Some(target),
        (Lane::Graphics, Lane::GiantGraphics) => Some(Lane::GiantGraphics),
        _ => None,
    }
}

/// Serializes giant compute shader compiles (> 224 KiB SPIR-V) and background
/// LTO relinks so `libnvidia-glcore` does not hold multiple 200-400 MiB IR
/// graphs in `other.anon` simultaneously.
pub(crate) fn big_compile_lock() -> parking_lot::MutexGuard<'static, ()> {
    static BIG_COMPILE: Mutex<()> = Mutex::new(());
    BIG_COMPILE.lock()
}

/// Serializes foreground giant graphics/mesh shader compiles separately from
/// [`big_compile_lock`] so a slow compute compile or background LTO relink
/// cannot stall interactive graphics.
pub(crate) fn big_graphics_compile_lock() -> parking_lot::MutexGuard<'static, ()> {
    static BIG_GRAPHICS_COMPILE: Mutex<()> = Mutex::new(());
    BIG_GRAPHICS_COMPILE.lock()
}

static POOLS: [OnceLock<&'static Pool>; 8] = [
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
];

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

/// Current queued job count for `lane` (excluding jobs currently running on workers).
pub(crate) fn pending(lane: Lane) -> u64 {
    POOLS[lane.index()]
        .get()
        .map_or(0, |pool| pool.queue.lock().len() as u64)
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
    let pool = POOLS[lane.index()].get_or_init(|| start(lane));
    pool.queue.lock().push(priority, Some(binds), job);
    pool.ready.notify_one();
}

/// Rolling 1-second frame-time p99 threshold above which `Lane::Warm` pauses.
const P99_BUDGET_US: u64 = 16_600;
/// Total compile-worker concurrency cap (counted across foreground + warm).
const COMPILE_WORKER_CAP: usize = 18;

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

fn is_foreground(lane: Lane) -> bool {
    matches!(
        lane,
        Lane::FastGraphics
            | Lane::Graphics
            | Lane::GiantGraphics
            | Lane::Compute
            | Lane::BigCompute
            | Lane::GiantCompute
    )
}

/// Whether foreground pipeline workers currently hold active or queued compiles,
/// used by background CPU warming ([`super::boot_warm`]) and [`Lane::Warm`] to
/// yield immediately.
pub(crate) fn foreground_busy() -> bool {
    FOREGROUND_ACTIVE.load(Ordering::Relaxed) > 0
        || pending(Lane::FastGraphics) > 0
        || pending(Lane::Graphics) > 0
        || pending(Lane::GiantGraphics) > 0
        || pending(Lane::Compute) > 0
        || pending(Lane::BigCompute) > 0
        || pending(Lane::GiantCompute) > 0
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

#[cfg(target_os = "linux")]
fn set_idle_priority() {
    let param = libc::sched_param { sched_priority: 0 };
    // SAFETY: `pid = 0` configures the calling thread only; failure under
    // restricted containers or cgroups is ignored cleanly.
    unsafe {
        let _ = libc::sched_setscheduler(0, libc::SCHED_IDLE, &param);
    }
}

#[cfg(not(target_os = "linux"))]
fn set_idle_priority() {}

fn maybe_pace_compile(lane: Lane) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| !std::env::var_os("VICTORY_LOW_LATENCY").is_some_and(|v| v == "0")) {
        return;
    }
    if lane == Lane::Warm {
        while foreground_busy()
            || p99_exceeds_budget()
            || ACTIVE_COMPILERS.load(Ordering::Relaxed) >= COMPILE_WORKER_CAP
        {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    } else if lane == Lane::Background && p99_exceeds_budget() {
        std::thread::sleep(std::time::Duration::from_millis(2));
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
    let pool: &'static Pool = Box::leak(Box::new(Pool {
        queue: Mutex::new(Queue::default()),
        ready: Condvar::new(),
    }));
    let track_fg = is_foreground(lane);
    for n in 0..lane.workers() {
        let _ = std::thread::Builder::new().name(format!("{}-{n}", lane.name())).spawn(move || {
            victory_core::topology::pin_background_worker();
            if lane == Lane::Warm {
                set_idle_priority();
            }
            loop {
                let job = {
                    let mut queue = pool.queue.lock();
                    loop {
                        if let Some(job) = queue.pop() {
                            break job;
                        }
                        pool.ready.wait(&mut queue);
                    }
                };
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
            }
        });
    }
    pool
}

#[cfg(test)]
#[path = "async_make_tests.rs"]
mod tests;
