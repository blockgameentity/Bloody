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

use super::portable_reads;
use super::run::{Command, ErrorState, run_batch};

struct Job {
    cmds: Vec<Command>,
    queued: Instant,
}

struct Inner {
    jobs: VecDeque<Job>,
    running: bool,
    closing: bool,
}

struct Shared {
    inner: Mutex<Inner>,
    work: Condvar,
    idle: Condvar,
}

pub(super) struct Executor {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Executor {
    /// Starts the worker, or says why it could not start.
    pub(super) fn spawn(errors: Arc<ErrorState>) -> std::io::Result<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let shared = Arc::new(Shared {
            inner: Mutex::new(Inner {
                jobs: VecDeque::new(),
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
            shared,
            thread: Some(thread),
        })
    }

    /// Queues one submission behind the ones before it.
    pub(super) fn push(&self, cmds: Vec<Command>) {
        let mut inner = self.shared.inner.lock();
        inner.jobs.push_back(Job {
            cmds,
            queued: Instant::now(),
        });
        portable_reads::async_depth(inner.jobs.len() + usize::from(inner.running));
        drop(inner);
        self.shared.work.notify_one();
    }

    /// Waits until every submission pushed so far has completed.
    pub(super) fn drain(&self) {
        let start = Instant::now();
        let mut inner = self.shared.inner.lock();
        let waited = !inner.jobs.is_empty() || inner.running;
        while !inner.jobs.is_empty() || inner.running {
            self.shared.idle.wait(&mut inner);
        }
        drop(inner);
        if waited {
            portable_reads::async_drained(start);
        }
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        self.shared.inner.lock().closing = true;
        self.shared.work.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn work(shared: &Shared, errors: &ErrorState) {
    loop {
        let job = {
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
        // A panic in a read must not leave `running` set: `Close` would wait
        // for a job that is never finished.
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| run_batch(errors, &job.cmds)));
        if outcome.is_err() {
            tracing::error!("dstorage(portable): a submission panicked on its worker; its statuses stay pending");
        }
        portable_reads::async_job(job.queued, started);
        let mut inner = shared.inner.lock();
        inner.running = false;
        if inner.jobs.is_empty() {
            shared.idle.notify_all();
        }
    }
}
