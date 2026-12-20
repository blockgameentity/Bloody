//! Pipelined tile promotion: the `vram-promote` worker submits a batch's copies and goes on with the next
//! batch while a `vram-finish` thread waits for the copy fences and then binds, publishes and marks the
//! tiles ready, in submission order.
//!
//! Why (w107, `target/loop/w107-ab/0-plain`): 3,050 batches of ~8 tiles spent 76.7 s wall / 63.4 s CPU in
//! `phase.upload_*`, ~25 ms a batch for a 512 KB copy, because the worker made the copy, then sat in a
//! fence wait that spins in the driver. Now the copy goes to the tile-copy queue
//! (`device/tile_queue.rs`: a channel of its own, not behind texture uploads) and the worker waits for
//! nothing; the finisher sleeps on the fence (`PendingTiles::wait` naps 50-500 us).
//!
//! Correctness is the old protocol's, stretched in time: a tile stays `pending` (readers and writers wait
//! on `Ready`) from creation until its copy completed and its aliases are bound; only [`finish_batch`]
//! (after the fence) binds a tile and sets it ready. The worker waits on a pending tile of its own through
//! `Ready`, which the finisher sets, so it never deadlocks on itself. At the end of a drain the worker calls
//! [`barrier`] before it retires the heap imports of the ranges it promoted.
//!
//! * `VICTORY_TILE_PIPE=0`: the old synchronous upload (fence wait on the worker).
//! * `VICTORY_TILE_PIPE_DEPTH` (default 4): batches in flight; the worker blocks in `submit` beyond it.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use parking_lot::{Condvar, Mutex};

macro_rules! cells {
    ($($name:ident),* $(,)?) => { $(pub(super) static $name: AtomicU64 = AtomicU64::new(0);)* };
}

cells!(
    SUBMITTED, TILES, FINISHED, FAILED, INFLIGHT_MAX, FULL_WAIT_US, FENCE_WAIT_US, FINISH_US, BARRIER_US,
);

/// One submitted batch: wait for its copies, then finish it with the verdict.
pub(super) struct Job {
    pub(super) wait: Box<dyn FnOnce() -> bool + Send>,
    pub(super) finish: Box<dyn FnOnce(bool) + Send>,
}

struct State {
    jobs: VecDeque<Job>,
    running: bool,
    closed: bool,
}

struct Inner {
    state: Mutex<State>,
    cv: Condvar,
}

/// A bounded in-order pipeline with one finisher thread.
pub(super) struct Pipe {
    inner: Arc<Inner>,
    depth: usize,
}

impl Pipe {
    pub(super) fn spawn(depth: usize, name: &str) -> Pipe {
        let inner = Arc::new(Inner {
            state: Mutex::new(State { jobs: VecDeque::new(), running: false, closed: false }),
            cv: Condvar::new(),
        });
        let thread_inner = inner.clone();
        let _ = std::thread::Builder::new().name(name.to_owned()).spawn(move || finisher(&thread_inner));
        Pipe { inner, depth: depth.max(1) }
    }

    /// Queues `job`, blocking while `depth` batches are already in flight.
    pub(super) fn submit(&self, job: Job) {
        let mut s = self.inner.state.lock();
        if s.jobs.len() + usize::from(s.running) >= self.depth {
            let t = Instant::now();
            while s.jobs.len() + usize::from(s.running) >= self.depth {
                self.inner.cv.wait(&mut s);
            }
            FULL_WAIT_US.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        }
        s.jobs.push_back(job);
        INFLIGHT_MAX.fetch_max((s.jobs.len() + usize::from(s.running)) as u64, Relaxed);
        self.inner.cv.notify_all();
    }

    /// Blocks until every submitted job has been finished.
    pub(super) fn barrier(&self) {
        let mut s = self.inner.state.lock();
        if s.jobs.is_empty() && !s.running {
            return;
        }
        let t = Instant::now();
        while !s.jobs.is_empty() || s.running {
            self.inner.cv.wait(&mut s);
        }
        BARRIER_US.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
    }

    #[cfg(test)]
    pub(super) fn inflight(&self) -> usize {
        let s = self.inner.state.lock();
        s.jobs.len() + usize::from(s.running)
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        self.inner.state.lock().closed = true;
        self.inner.cv.notify_all();
    }
}

fn finisher(inner: &Inner) {
    loop {
        let job = {
            let mut s = inner.state.lock();
            loop {
                if let Some(job) = s.jobs.pop_front() {
                    s.running = true;
                    break job;
                }
                if s.closed {
                    return;
                }
                inner.cv.wait(&mut s);
            }
        };
        let t = Instant::now();
        let ok = (job.wait)();
        FENCE_WAIT_US.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        if !ok {
            FAILED.fetch_add(1, Relaxed);
        }
        let t = Instant::now();
        (job.finish)(ok);
        FINISH_US.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        FINISHED.fetch_add(1, Relaxed);
        inner.state.lock().running = false;
        inner.cv.notify_all();
    }
}

static PIPE: OnceLock<Pipe> = OnceLock::new();

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
}

fn switch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TILE_PIPE").map_or(true, |v| v.trim() != "0"))
}

fn depth() -> usize {
    std::env::var("VICTORY_TILE_PIPE_DEPTH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4)
}

/// Marks the calling thread (the `vram-promote` worker) as one that pipelines its uploads. Other callers
/// of `ensure_span` (the synchronous mode) keep the blocking upload.
pub(super) fn enable_on_this_thread() {
    ON.with(|c| c.set(true));
}

/// While alive, this thread's promotion uploads are pipelined too (a `keep_whole` job thread; `VICTORY_KEEP_WHOLE_ASYNC`).
pub(super) struct PipeScope(bool);

/// `None` when the pipe is switched off (`VICTORY_TILE_PIPE=0`).
pub(super) fn scoped() -> Option<PipeScope> {
    switch_on().then(|| PipeScope(ON.with(|c| c.replace(true))))
}

impl Drop for PipeScope {
    fn drop(&mut self) {
        ON.with(|c| c.set(self.0));
    }
}

/// Whether this thread's promotion uploads are pipelined.
pub(super) fn active() -> bool {
    switch_on() && ON.with(Cell::get)
}

/// Queues a submitted batch on the shared pipeline (started on first use).
pub(super) fn submit(tiles: usize, job: Job) {
    SUBMITTED.fetch_add(1, Relaxed);
    TILES.fetch_add(tiles as u64, Relaxed);
    PIPE.get_or_init(|| Pipe::spawn(depth(), "vram-finish")).submit(job);
}

/// Waits until every batch submitted so far is bound and published (no-op when none ever was).
pub(super) fn barrier() {
    if let Some(p) = PIPE.get() {
        p.barrier();
    }
}

/// Tiles submitted so far: the worker counts a range as promoted once its batch is submitted.
pub(super) fn submitted_tiles() -> u64 {
    TILES.load(Relaxed)
}

pub(crate) fn push(out: &mut Vec<(String, u64)>) {
    for (name, cell) in [
        ("batches", &SUBMITTED), ("tiles", &TILES), ("finished", &FINISHED), ("failed", &FAILED),
        ("inflight_max", &INFLIGHT_MAX), ("full_wait_us", &FULL_WAIT_US),
        ("fence_wait_us", &FENCE_WAIT_US), ("finish_us", &FINISH_US), ("barrier_us", &BARRIER_US),
    ] {
        out.push((format!("vram_tiles.async.pipe.{name}"), cell.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "vram_tiles_pipe_tests.rs"]
mod tests;
