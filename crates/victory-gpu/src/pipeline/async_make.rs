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

use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;

use parking_lot::{Condvar, Mutex};

type Job = Box<dyn FnOnce() + Send>;

struct QueuedJob {
    priority: usize,
    seq: u64,
    job: Job,
}

impl PartialEq for QueuedJob {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.seq == other.seq
    }
}

impl Eq for QueuedJob {}

impl Ord for QueuedJob {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Max-heap by `BinaryHeap`: invert `(priority, seq)` so smaller
        // priority runs first and equal priorities preserve FIFO order.
        other
            .priority
            .cmp(&self.priority)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for QueuedJob {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

#[derive(Default)]
struct Queue {
    front: VecDeque<Job>,
    jobs: BinaryHeap<QueuedJob>,
    next_seq: u64,
}

impl Queue {
    fn len(&self) -> usize {
        self.front.len() + self.jobs.len()
    }

    fn push_front(&mut self, job: Job) {
        self.front.push_front(job);
    }

    fn push(&mut self, priority: usize, job: Job) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.jobs.push(QueuedJob { priority, seq, job });
    }

    fn pop(&mut self) -> Option<Job> {
        self.front
            .pop_front()
            .or_else(|| self.jobs.pop().map(|entry| entry.job))
    }
}

struct Pool {
    queue: Mutex<Queue>,
    ready: Condvar,
}

/// Which workers a job runs on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Lane {
    /// Dedicated fast lane for fullscreen post-process, tonemap, and swapchain
    /// composite passes (`post_or_present`) so they never wait behind giant
    /// world/mesh shader compiles.
    FastGraphics,
    /// World geometry / mesh graphics pipelines.
    Graphics,
    /// A normal compute pipeline a bind is waiting for (10–50 ms compiles).
    Compute,
    /// Giant compute pipelines (> 8 KiB console code, 10–40 s compiles):
    /// isolated on 1 worker so they never starve normal compute or multiply RAM.
    BigCompute,
    /// Compute pipelines whose SPIR-V is giant (> 400 KiB; the instance
    /// culling kernels, 20-40 s in the driver): one at a time so
    /// `libnvidia-glcore` never holds two compiler IR graphs of gigabytes, and
    /// on their own worker so no other lane's worker waits for them.
    GiantCompute,
    /// Work no bind waits for (an optimised relink of a pipeline that exists).
    Background,
}

impl Lane {
    fn index(self) -> usize {
        self as usize
    }

    fn name(self) -> &'static str {
        match self {
            Lane::FastGraphics => "pipeline-fast",
            Lane::Graphics => "pipeline",
            Lane::Compute => "pipeline-cs",
            Lane::BigCompute => "pipeline-cs-big",
            Lane::GiantCompute => "pipeline-cs-giant",
            Lane::Background => "pipeline-bg",
        }
    }

    /// Workers per lane.
    fn workers(self) -> usize {
        let _ = std::thread::available_parallelism();
        match self {
            // Dedicated fast lane for non-mesh VS+PS passes (deferred lighting,
            // sky, fullscreen post/tonemap/present) — tiny shaders, low RAM.
            Lane::FastGraphics => 3,
            // Cap concurrent pipeline compilers strictly so `libnvidia-glcore`
            // does not multiply transient multi-GiB compiler IR across threads.
            Lane::Graphics => 2,
            Lane::Compute => 2,
            Lane::BigCompute => 1,
            Lane::GiantCompute => 1,
            Lane::Background => 1,
        }
    }
}

/// Serializes giant shader compiles across compute, graphics/mesh parts, and
/// LTO relinks so `libnvidia-glcore` only holds one large IR graph at a time.
pub(crate) fn big_compile_lock() -> parking_lot::MutexGuard<'static, ()> {
    static BIG_COMPILE: Mutex<()> = Mutex::new(());
    BIG_COMPILE.lock()
}

static POOLS: [OnceLock<&'static Pool>; 6] = [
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
    pool.queue.lock().push(priority, job);
    pool.ready.notify_one();
}

static LAST_FRAME_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// O15: Records the latest frame time in milliseconds so background pipeline
/// compilation yields briefly when interactive frames exceed 14 ms.
pub(crate) fn note_frame_ms(ms: u64) {
    LAST_FRAME_MS.store(ms, std::sync::atomic::Ordering::Relaxed);
}

fn maybe_pace_compile() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| !std::env::var_os("VICTORY_LOW_LATENCY").is_some_and(|v| v == "0")) {
        return;
    }
    if LAST_FRAME_MS.load(std::sync::atomic::Ordering::Relaxed) > 14 {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

fn start(lane: Lane) -> &'static Pool {
    let pool: &'static Pool = Box::leak(Box::new(Pool {
        queue: Mutex::new(Queue::default()),
        ready: Condvar::new(),
    }));
    for n in 0..lane.workers() {
        let _ = std::thread::Builder::new().name(format!("{}-{n}", lane.name())).spawn(move || {
            victory_core::topology::pin_background_worker();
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
                maybe_pace_compile();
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
        let push = |q: &mut Queue, priority: usize, tag: &'static str| {
            let order = std::sync::Arc::clone(&order);
            q.push(priority, Box::new(move || order.lock().push(tag)));
        };
        push(&mut q, 65_000, "big-1");
        push(&mut q, 17_000, "med-1");
        push(&mut q, 65_000, "big-2");
        push(&mut q, 17_000, "med-2");
        push(&mut q, 9_000, "small");
        q.push_front(Box::new({
            let order = std::sync::Arc::clone(&order);
            move || order.lock().push("front")
        }));
        while let Some(job) = q.pop() {
            job();
        }
        assert_eq!(
            *order.lock(),
            vec!["front", "small", "med-1", "med-2", "big-1", "big-2"]
        );
    }
}
