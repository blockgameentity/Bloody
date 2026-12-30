//! `VICTORY_DSTORAGE_PIPE=1`: a submission's reads as one stream of small jobs.
//!
//! The rayon path ([`super::exec::execute_all`]) reads every file span of a submission, waits for
//! the last of them, then decodes. And all queues share its pool: a worker that waits for the rest
//! of queue A's submission takes up work of queue B meanwhile, whole submissions of it, and A is
//! answered only when that is done. Here
//!
//! * a span's reads are decoded as soon as *its* bytes are there, first by the worker that read it;
//! * a worker never waits, so a submission is answered when its own last read ends;
//! * queues take turns, job by job, so a small submission does not stand behind a large one;
//! * decoding goes before reading, so at most one span (2 MiB) a worker is held undecoded. The old
//!   path held the whole submission's compressed bytes;
//! * a worker does not wait for the kernel where it need not: page-cache drops go to the `cache-drop` thread
//!   (`VICTORY_DROP_BATCH`), whose `fadvise` can drain every CPU's page lists, and plain reads are copied into
//!   title memory by us (`exec::read_buffered`).
//!
//! What the title can see is unchanged: this only replaces how the reads *between* two statuses
//! run, which have no order among themselves; `portable_run` stores statuses and signals fences.
//! The workers and the submit threads run on the E cores unless `VICTORY_DSTORAGE_CPUS` says
//! otherwise (`victory_core::helper_cpus`).

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::{Condvar, Mutex};

use super::exec::{INVALID_DATA, execute_read};
use super::exec::spans::{Plan, Prefetched, part, plan, read_span};
use super::latency::Marks;
use super::queue::Request;
use super::{E_PENDING, S_OK};

type DoneFn = Box<dyn FnOnce(Vec<Result<(), i32>>) + Send>;

enum Completion {
    Wait { done: Mutex<bool>, wake: Condvar },
    Callback(Mutex<Option<DoneFn>>),
}

struct Job {
    reads: Vec<Request>,
    plan: Plan,
    /// Reads that lie in no span.
    single: Vec<usize>,
    results: Vec<AtomicI32>,
    left: AtomicUsize,
    marks: Marks,
    completion: Completion,
}

/// Reads of `job` whose bytes are in memory (or could not be read together: `None`).
struct Ready {
    job: Arc<Job>,
    reads: Vec<(usize, Option<Prefetched>)>,
}

/// File work of `job` nobody has begun: its spans, then its single reads.
struct Fresh {
    job: Arc<Job>,
    next: usize,
}

#[derive(Default)]
struct Lanes {
    ready: VecDeque<Ready>,
    fresh: VecDeque<Fresh>,
    idle: usize,
}

enum Task {
    Decode(Arc<Job>, usize, Option<Prefetched>),
    Span(Arc<Job>, usize),
}

impl Lanes {
    fn take(&mut self) -> Option<Task> {
        if let Some(mut r) = self.ready.pop_front() {
            let (idx, pre) = r.reads.pop()?;
            let job = Arc::clone(&r.job);
            if !r.reads.is_empty() {
                self.ready.push_back(r);
            }
            return Some(Task::Decode(job, idx, pre));
        }
        let mut f = self.fresh.pop_front()?;
        let (job, n) = (Arc::clone(&f.job), f.next);
        f.next += 1;
        if f.next < job.plan.spans.len() + job.single.len() {
            self.fresh.push_back(f);
        }
        Some(match n.checked_sub(job.plan.spans.len()) {
            None => Task::Span(job, n),
            Some(k) => {
                let idx = job.single[k];
                Task::Decode(job, idx, None)
            }
        })
    }
}

thread_local! {
    static ON_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread is one of the pipe's.
pub(super) fn on_worker() -> bool {
    ON_WORKER.get()
}

pub(super) struct Pipe {
    lanes: Mutex<Lanes>,
    work: Condvar,
}

impl Pipe {
    fn new() -> Self {
        Self { lanes: Mutex::new(Lanes::default()), work: Condvar::new() }
    }

    /// Starts `threads` workers; how many could be started.
    fn start(&'static self, threads: usize) -> usize {
        (0..threads)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage-{i}"))
                    .spawn(|| {
                        crate::roles::apply(crate::roles::Role::Background);
                        self.run();
                    })
                    .inspect_err(|e| tracing::warn!(%e, "dstorage(portable): a pipe worker could not start"))
                    .is_ok()
            })
            .count()
    }

    fn wake(&self, lanes: &Lanes, tasks: usize) {
        for _ in 0..tasks.min(lanes.idle) {
            self.work.notify_one();
        }
    }

    fn run(&self) -> ! {
        ON_WORKER.set(true);
        let mut lanes = self.lanes.lock();
        loop {
            let Some(task) = lanes.take() else {
                lanes.idle += 1;
                self.work.wait(&mut lanes);
                lanes.idle -= 1;
                continue;
            };
            parking_lot::MutexGuard::unlocked(&mut lanes, || self.step(task));
        }
    }

    fn step(&self, task: Task) {
        match task {
            Task::Decode(job, idx, pre) => job.decode(idx, pre),
            Task::Span(job, n) => {
                let span = &job.plan.spans[n];
                let buf = job.marks.around(|| catch_unwind(|| read_span(span)).ok().flatten());
                let items = &job.plan.items[span.first..span.first + span.count];
                // Take the first item for this worker directly; queue the rest in file order.
                let (own, rest) = if super::exec::spans::batch_enabled() || super::fast_v2::enabled() {
                    let (first, tail) = items.split_first().map_or((None, &[][..]), |(f, t)| (Some(f), t));
                    (first.map(|i| (i.idx, buf.as_ref().map(|b| part(span, i, b)))), tail)
                } else {
                    (None, items)
                };
                // Popped from the back, so in file order.
                let mut reads: Vec<_> =
                    rest.iter().rev().map(|i| (i.idx, buf.as_ref().map(|b| part(span, i, b)))).collect();
                let own = own.or_else(|| reads.pop());
                drop(buf);
                if !reads.is_empty() {
                    let n = reads.len();
                    let mut lanes = self.lanes.lock();
                    lanes.ready.push_back(Ready { job: Arc::clone(&job), reads });
                    self.wake(&lanes, n);
                }
                if let Some((idx, pre)) = own {
                    job.decode(idx, pre);
                }
            }
        }
    }

    fn enqueue_job(&self, reads: &[Request], coalesce: bool, completion: Completion) -> Arc<Job> {
        let plan = if coalesce { plan(reads) } else { Plan::default() };
        let single = if plan.spans.is_empty() {
            (0..reads.len()).collect()
        } else if cfg!(target_pointer_width = "64") && victory_blood::dstorage_fast::enabled() {
            let mut spanned = vec![0u8; reads.len()];
            for span in &plan.spans {
                for item in &plan.items[span.first..span.first + span.count] {
                    spanned[item.idx] = 1u8;
                }
            }
            let mut out = vec![0usize; reads.len()];
            #[cfg(target_pointer_width = "64")]
            let written = {
                // SAFETY: `usize` and `u64` have identical size and alignment on 64-bit targets.
                let out_u64 = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u64>(), out.len()) };
                victory_blood::dstorage_fast::mark_unspanned(&spanned, out_u64)
            };
            #[cfg(not(target_pointer_width = "64"))]
            let written: Option<usize> = None;
            if let Some(w) = written {
                out.truncate(w);
                out
            } else {
                (0..reads.len()).filter(|&i| spanned[i] == 0).collect()
            }
        } else {
            let mut spanned = vec![false; reads.len()];
            for span in &plan.spans {
                for item in &plan.items[span.first..span.first + span.count] {
                    spanned[item.idx] = true;
                }
            }
            (0..reads.len()).filter(|&i| !spanned[i]).collect()
        };
        let job = Arc::new(Job {
            reads: reads.to_vec(),
            single,
            results: reads.iter().map(|_| AtomicI32::new(E_PENDING)).collect(),
            left: AtomicUsize::new(reads.len()),
            marks: Marks::new(),
            plan,
            completion,
        });
        let tasks = job.plan.spans.len() + job.single.len();
        let mut lanes = self.lanes.lock();
        lanes.fresh.push_back(Fresh { job: Arc::clone(&job), next: 0 });
        self.wake(&lanes, tasks);
        job
    }

    /// Runs `reads` on the workers and calls `on_done` with results in request order
    /// as soon as the last read completes, without blocking the caller.
    pub(super) fn submit_job(&self, reads: &[Request], coalesce: bool, on_done: DoneFn) {
        if reads.is_empty() {
            on_done(Vec::new());
            return;
        }
        self.enqueue_job(reads, coalesce, Completion::Callback(Mutex::new(Some(on_done))));
    }

    /// Runs `reads` on the workers and returns their results in request order.
    pub(super) fn execute(&self, reads: &[Request], coalesce: bool) -> Vec<Result<(), i32>> {
        if reads.is_empty() {
            return Vec::new();
        }
        let job = self.enqueue_job(reads, coalesce, Completion::Wait { done: Mutex::new(false), wake: Condvar::new() });
        if let Completion::Wait { done, wake } = &job.completion {
            let mut finished = done.lock();
            while !*finished {
                wake.wait(&mut finished);
            }
        }
        job.marks.close();
        job.collect_results()
    }
}

impl Job {
    fn collect_results(&self) -> Vec<Result<(), i32>> {
        self.results
            .iter()
            .map(|r| match r.load(Ordering::Relaxed) {
                S_OK => Ok(()),
                hr => Err(hr),
            })
            .collect()
    }

    fn decode(&self, idx: usize, pre: Option<Prefetched>) {
        // A panic must not leave the submission unanswered: its queue would wait for good.
        let res = self.marks.around(|| {
            catch_unwind(AssertUnwindSafe(|| execute_read(&self.reads[idx], pre.as_ref()))).unwrap_or_else(|_| {
                tracing::error!(idx, "dstorage(portable): a read panicked on its worker");
                Err(INVALID_DATA)
            })
        });
        drop(pre);
        self.results[idx].store(res.err().unwrap_or(S_OK), Ordering::Relaxed);
        // The last one's `Acquire` sees every result and every byte written before the others' `Release`.
        if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            match &self.completion {
                Completion::Wait { done, wake } => {
                    *done.lock() = true;
                    wake.notify_one();
                }
                Completion::Callback(cb) => {
                    self.marks.close();
                    if let Some(on_done) = cb.lock().take() {
                        on_done(self.collect_results());
                    }
                }
            }
        }
    }
}

/// The pipe when `VICTORY_DSTORAGE_PIPE=1` or `VICTORY_DSTORAGE_PIPELINE=1` and its workers run; one for every queue.
pub(super) fn get() -> Option<&'static Pipe> {
    static PIPE: OnceLock<Option<&'static Pipe>> = OnceLock::new();
    *PIPE.get_or_init(|| {
        let wanted = victory_core::helper_cpus::dstorage_pipe() || super::pipeline::enabled();
        if !wanted || std::env::var_os("VICTORY_DSTORAGE_SERIAL").is_some_and(|v| v == "1") {
            return None;
        }
        make()
    })
}

/// As many workers as the old pool has, or one a CPU they may use when those are fewer.
pub(super) fn make() -> Option<&'static Pipe> {
    let cpus = victory_core::helper_cpus::dstorage_cpus()
        .map_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()), |c| c.len());
    let pipe: &'static Pipe = Box::leak(Box::new(Pipe::new()));
    let threads = pipe.start(cpus.clamp(2, 16));
    tracing::info!(
        threads,
        pipeline = super::pipeline::enabled(),
        "dstorage(portable): pipe active, reads and decodes overlap"
    );
    (threads > 0).then_some(pipe)
}

#[cfg(test)]
#[path = "portable_pipe_tests.rs"]
mod tests;
