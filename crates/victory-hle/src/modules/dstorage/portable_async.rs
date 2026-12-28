//! The queue's ordered worker: what makes `IDStorageQueueX::Submit` return at
//! once, as it does on the console.
//!
//! One thread per queue (`dstorage-submit-N`, made on the queue's first
//! asynchronous `Submit`) runs the submissions one after another, in the order
//! they were submitted. Inside a submission nothing changes: segments run in
//! order on the read pool, statuses are stored in order with the same error
//! accumulation, and a fence is signalled only after everything before it
//! completed ([`super::run::run_batch`] is the one place that does it).
//!
//! The worker holds the queue's [`ErrorState`] and nothing else of the queue,
//! so `Release` can drop the queue object; dropping the [`Executor`] runs what
//! is still queued and joins the thread. `drain` is `Close`'s wait.

use std::collections::VecDeque;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread::JoinHandle;
use std::time::Instant;

use parking_lot::{Condvar, Mutex};

use super::pipeline::{self, PipeJob, PipeShared};
use super::portable_reads;
use super::run::{Command, ErrorState, run_batch};

struct Job {
    cmds: Vec<Command>,
    queued: Instant,
}

struct Inner {
    jobs: VecDeque<Job>,
    free: Vec<Vec<Command>>,
    drain_waiters: u32,
    running: bool,
    closing: bool,
}

struct Shared {
    inner: Mutex<Inner>,
    work: Condvar,
    idle: Condvar,
}

enum Backend {
    Serial(Arc<Shared>),
    Pipeline(Arc<PipeShared>),
}

pub(super) struct Executor {
    backend: Backend,
    thread: Option<JoinHandle<()>>,
}

const MAX_POOLED_VECS: usize = 8;

impl Executor {
    /// Starts the worker, or says why it could not start.
    pub(super) fn spawn(errors: Arc<ErrorState>) -> std::io::Result<Self> {
        if pipeline::enabled() {
            Self::spawn_pipeline(errors, super::pipe::get())
        } else {
            Self::spawn_serial(errors)
        }
    }

    fn spawn_serial(errors: Arc<ErrorState>) -> std::io::Result<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let shared = Arc::new(Shared {
            inner: Mutex::new(Inner {
                jobs: VecDeque::new(),
                free: Vec::new(),
                drain_waiters: 0,
                running: false,
                closing: false,
            }),
            work: Condvar::new(),
            idle: Condvar::new(),
        });
        let worker = shared.clone();
        let thread = std::thread::Builder::new()
            .name(format!("dstorage-submit-{id}"))
            .spawn(move || {
                crate::roles::apply(crate::roles::Role::Background);
                work(&worker, &errors);
            })?;
        Ok(Self {
            backend: Backend::Serial(shared),
            thread: Some(thread),
        })
    }

    pub(super) fn spawn_pipeline(
        errors: Arc<ErrorState>,
        pipe: Option<&'static super::pipe::Pipe>,
    ) -> std::io::Result<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let shared = Arc::new(PipeShared::new());
        let worker = shared.clone();
        let thread = std::thread::Builder::new()
            .name(format!("dstorage-submit-{id}"))
            .spawn(move || {
                crate::roles::apply(crate::roles::Role::Background);
                pipeline::work(&worker, &errors, pipe);
            })?;
        Ok(Self {
            backend: Backend::Pipeline(shared),
            thread: Some(thread),
        })
    }

    /// Pops a recycled empty command buffer, or allocates one sized to `cap`.
    pub(super) fn take_vec(&self, cap: usize) -> Vec<Command> {
        let popped = match &self.backend {
            Backend::Serial(shared) => shared.inner.lock().free.pop(),
            Backend::Pipeline(shared) => shared.inner.lock().free.pop(),
        };
        popped.unwrap_or_else(|| Vec::with_capacity(cap))
    }

    /// Queues one submission behind the ones before it.
    pub(super) fn push(&self, cmds: Vec<Command>) {
        match &self.backend {
            Backend::Serial(shared) => {
                let mut inner = shared.inner.lock();
                let was_running = inner.running;
                inner.jobs.push_back(Job {
                    cmds,
                    queued: Instant::now(),
                });
                portable_reads::async_depth(inner.jobs.len() + usize::from(was_running));
                drop(inner);
                // If `running` is true, the worker will loop back and pop from `jobs`
                // under `inner` before ever waiting on `work`.
                if !was_running {
                    shared.work.notify_one();
                }
            }
            Backend::Pipeline(shared) => {
                let mut inner = shared.inner.lock();
                inner.jobs.push_back(PipeJob {
                    cmds,
                    queued: Instant::now(),
                });
                portable_reads::async_depth(inner.jobs.len() + inner.inflight_count);
                drop(inner);
                shared.work.notify_one();
            }
        }
    }

    /// Waits until every submission pushed so far has completed.
    pub(super) fn drain(&self) {
        let start = Instant::now();
        let waited = match &self.backend {
            Backend::Serial(shared) => {
                let mut inner = shared.inner.lock();
                let waited = !inner.jobs.is_empty() || inner.running;
                if waited {
                    inner.drain_waiters = inner.drain_waiters.saturating_add(1);
                    while !inner.jobs.is_empty() || inner.running {
                        shared.idle.wait(&mut inner);
                    }
                    inner.drain_waiters = inner.drain_waiters.saturating_sub(1);
                }
                waited
            }
            Backend::Pipeline(shared) => {
                let mut inner = shared.inner.lock();
                let waited = !inner.jobs.is_empty() || inner.inflight_count > 0;
                if waited {
                    inner.drain_waiters = inner.drain_waiters.saturating_add(1);
                    while !inner.jobs.is_empty() || inner.inflight_count > 0 {
                        shared.idle.wait(&mut inner);
                    }
                    inner.drain_waiters = inner.drain_waiters.saturating_sub(1);
                }
                waited
            }
        };
        if waited {
            portable_reads::async_drained(start);
        }
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        match &self.backend {
            Backend::Serial(shared) => {
                shared.inner.lock().closing = true;
                shared.work.notify_all();
            }
            Backend::Pipeline(shared) => {
                shared.inner.lock().closing = true;
                shared.work.notify_all();
            }
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn work(shared: &Shared, errors: &ErrorState) {
    loop {
        let mut job = {
            let mut inner = shared.inner.lock();
            loop {
                if let Some(job) = inner.jobs.pop_front() {
                    inner.running = true;
                    break job;
                }
                if inner.closing {
                    return;
                }
                shared.work.wait(&mut inner);
            }
        };
        let started = Instant::now();
        let busy = super::latency::busy();
        // A panic in a read must not leave `running` set: `Close` would wait
        // for a job that is never finished.
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| run_batch(errors, &job.cmds)));
        if outcome.is_err() {
            tracing::error!("dstorage(portable): a submission panicked on its worker; its statuses stay pending");
        }
        drop(busy);
        super::latency::completed(job.queued);
        portable_reads::async_job(job.queued, started);
        job.cmds.clear();
        let notify_idle = {
            let mut inner = shared.inner.lock();
            if inner.free.len() < MAX_POOLED_VECS && job.cmds.capacity() > 0 {
                inner.free.push(job.cmds);
            }
            inner.running = false;
            inner.jobs.is_empty() && inner.drain_waiters > 0
        };
        if notify_idle {
            shared.idle.notify_all();
        }
    }
}
