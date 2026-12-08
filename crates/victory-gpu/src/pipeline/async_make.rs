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
            Lane::GiantCompute => 1,
            Lane::Background => 1,
            Lane::Warm => 1,
        }
    }
}

/// Combined SPIR-V below this routes to [`Lane::FastGraphics`].
pub(crate) const FAST_GRAPHICS_SPIRV: usize = 48 * 1024;
/// Combined SPIR-V at or above this routes to [`Lane::GiantGraphics`].
pub(crate) const GIANT_GRAPHICS_SPIRV: usize = 128 * 1024;

/// Target graphics compile lane for a pipeline's combined SPIR-V size.
pub(crate) fn graphics_lane_for_spirv(combined_spirv_bytes: usize) -> Lane {
    if combined_spirv_bytes < FAST_GRAPHICS_SPIRV {
        Lane::FastGraphics
    } else if combined_spirv_bytes < GIANT_GRAPHICS_SPIRV {
        Lane::Graphics
    } else {
        Lane::GiantGraphics
    }
}

/// Returns a heavier lane to re-queue onto when `combined_spirv_bytes` exceeds
/// `current`'s tier, or `None` when `current` should compile the pipeline now.
pub(crate) fn graphics_next_tier(current: Lane, combined_spirv_bytes: usize) -> Option<Lane> {
    let target = graphics_lane_for_spirv(combined_spirv_bytes);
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
const COMPILE_WORKER_CAP: usize = 17;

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
mod tests {
    use super::*;

    #[test]
    fn a_panicking_job_does_not_stop_the_worker() {
        let (tx, rx) = std::sync::mpsc::channel();
        submit(Box::new(|| panic!("synthetic pipeline build panic")));
        submit(Box::new(move || tx.send(()).expect("test receiver")));
        rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("the queued pipeline should still run");
    }

    /// A graphics job runs while every compute worker is busy: the lanes do
    /// not share workers.
    #[test]
    fn graphics_does_not_wait_behind_compute() {
        let (release, held) = std::sync::mpsc::channel::<()>();
        let held = std::sync::Arc::new(parking_lot::Mutex::new(held));
        for _ in 0..Lane::Compute.workers() + 1 {
            let held = std::sync::Arc::clone(&held);
            submit_to(Lane::Compute, Box::new(move || {
                let _ = held.lock().recv_timeout(std::time::Duration::from_secs(20));
            }));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        submit(Box::new(move || tx.send(()).expect("test receiver")));
        let ran = rx.recv_timeout(std::time::Duration::from_secs(5));
        for _ in 0..Lane::Compute.workers() + 1 {
            let _ = release.send(());
        }
        ran.expect("a graphics job ran while compute was full");
    }

    #[test]
    fn queue_runs_smaller_priority_first_and_preserves_fifo_ties() {
        let mut q = Queue::default();
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let push = |q: &mut Queue, priority: usize, binds: Option<Arc<AtomicU64>>, tag: &'static str| {
            let order = std::sync::Arc::clone(&order);
            q.push(priority, binds, Box::new(move || order.lock().push(tag)));
        };
        let hot = Arc::new(AtomicU64::new(1));
        push(&mut q, 65_000, None, "big-1");
        push(&mut q, 17_000, None, "med-1");
        push(&mut q, 65_000, None, "big-2");
        push(&mut q, 17_000, None, "med-2");
        push(&mut q, 24_000, Some(Arc::clone(&hot)), "hot");
        push(&mut q, 9_000, None, "small");
        // Simulate hot shader being re-bound on subsequent frames while queued.
        hot.store(4, Ordering::Relaxed);
        q.push_front(Box::new({
            let order = std::sync::Arc::clone(&order);
            move || order.lock().push("front")
        }));
        while let Some(job) = q.pop() {
            job();
        }
        assert_eq!(
            *order.lock(),
            vec!["front", "hot", "small", "med-1", "med-2", "big-1", "big-2"]
        );
    }

    #[test]
    fn big_graphics_compile_lock_does_not_block_on_giant_compute_lock() {
        let _compute_guard = big_compile_lock();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _gfx_guard = big_graphics_compile_lock();
            tx.send(()).expect("test receiver");
        });
        rx.recv_timeout(std::time::Duration::from_secs(2))
            .expect("graphics compile lock should be decoupled from giant compute lock");
    }

    #[test]
    fn big_compute_has_two_concurrent_workers() {
        assert_eq!(Lane::BigCompute.workers(), 2);
        assert_eq!(Lane::GiantCompute.workers(), 1);
        let (release, held) = std::sync::mpsc::channel::<()>();
        let held = std::sync::Arc::new(Mutex::new(held));
        submit_to(
            Lane::BigCompute,
            Box::new({
                let held = std::sync::Arc::clone(&held);
                move || {
                    let _ = held.lock().recv_timeout(std::time::Duration::from_secs(10));
                }
            }),
        );
        let (tx, rx) = std::sync::mpsc::channel();
        submit_to(
            Lane::BigCompute,
            Box::new(move || tx.send(()).expect("test receiver")),
        );
        let ran = rx.recv_timeout(std::time::Duration::from_secs(5));
        let _ = release.send(());
        ran.expect("second BigCompute job should run while first BigCompute worker is blocked");
    }

    #[test]
    fn note_frame_ms_tracks_rolling_p99_and_warm_lane_executes() {
        for _ in 0..8 {
            note_frame_ms(8.0);
        }
        assert!(frame_p99_ms() <= 16.6);
        assert!(!p99_exceeds_budget());

        let (tx, rx) = std::sync::mpsc::channel();
        submit_to(Lane::Warm, Box::new(move || tx.send(()).expect("warm ran")));
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("Lane::Warm runs when foreground and p99 budget are clear");
    }

    #[test]
    fn graphics_lane_routing_splits_fast_medium_and_giant_spirv() {
        assert_eq!(Lane::FastGraphics.workers(), 4);
        assert_eq!(Lane::Graphics.workers(), 3);
        assert_eq!(Lane::GiantGraphics.workers(), 4);
        assert_eq!(graphics_lane_for_spirv(0), Lane::FastGraphics);
        assert_eq!(graphics_lane_for_spirv(FAST_GRAPHICS_SPIRV - 1), Lane::FastGraphics);
        assert_eq!(graphics_lane_for_spirv(FAST_GRAPHICS_SPIRV), Lane::Graphics);
        assert_eq!(graphics_lane_for_spirv(GIANT_GRAPHICS_SPIRV - 1), Lane::Graphics);
        assert_eq!(graphics_lane_for_spirv(GIANT_GRAPHICS_SPIRV), Lane::GiantGraphics);
        assert_eq!(graphics_lane_for_spirv(256 * 1024), Lane::GiantGraphics);

        assert_eq!(graphics_next_tier(Lane::FastGraphics, 32 * 1024), None);
        assert_eq!(graphics_next_tier(Lane::FastGraphics, FAST_GRAPHICS_SPIRV), Some(Lane::Graphics));
        assert_eq!(graphics_next_tier(Lane::FastGraphics, GIANT_GRAPHICS_SPIRV), Some(Lane::GiantGraphics));
        assert_eq!(graphics_next_tier(Lane::Graphics, 64 * 1024), None);
        assert_eq!(graphics_next_tier(Lane::Graphics, GIANT_GRAPHICS_SPIRV), Some(Lane::GiantGraphics));
        assert_eq!(graphics_next_tier(Lane::GiantGraphics, 512 * 1024), None);

        // Verify GiantGraphics runs multiple jobs concurrently and never blocks FastGraphics/Graphics.
        let (release, held) = std::sync::mpsc::channel::<()>();
        let held = std::sync::Arc::new(Mutex::new(held));
        for _ in 0..Lane::GiantGraphics.workers() - 1 {
            let held = std::sync::Arc::clone(&held);
            submit_to(Lane::GiantGraphics, Box::new(move || {
                let _ = held.lock().recv_timeout(std::time::Duration::from_secs(10));
            }));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        submit_to(Lane::GiantGraphics, Box::new({ let tx = tx.clone(); move || { let _ = tx.send("giant"); } }));
        submit_to(Lane::FastGraphics, Box::new({ let tx = tx.clone(); move || { let _ = tx.send("fast"); } }));
        submit_to(Lane::Graphics, Box::new(move || { let _ = tx.send("med"); }));
        let mut got = [
            rx.recv_timeout(std::time::Duration::from_secs(5)).expect("worker ran"),
            rx.recv_timeout(std::time::Duration::from_secs(5)).expect("worker ran"),
            rx.recv_timeout(std::time::Duration::from_secs(5)).expect("worker ran"),
        ];
        for _ in 0..Lane::GiantGraphics.workers() - 1 {
            let _ = release.send(());
        }
        got.sort_unstable();
        assert_eq!(got, ["fast", "giant", "med"]);
    }
}
