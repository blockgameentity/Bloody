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

use std::collections::VecDeque;
use std::sync::OnceLock;

use parking_lot::{Condvar, Mutex};

type Job = Box<dyn FnOnce() + Send>;

struct Pool {
    queue: Mutex<VecDeque<Job>>,
    ready: Condvar,
}

static POOL: OnceLock<&'static Pool> = OnceLock::new();

/// Whether compiles run on workers: the default; `VICTORY_ASYNC_PIPELINES=0`
/// makes the binding thread wait for the compiler, the old way.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_ASYNC_PIPELINES").is_some_and(|v| v == "0"))
}

/// Runs `job` on a worker, in the order jobs arrive.
pub(crate) fn submit(job: Job) {
    let pool = POOL.get_or_init(|| {
        let pool: &'static Pool = Box::leak(Box::new(Pool { queue: Mutex::new(VecDeque::new()), ready: Condvar::new() }));
        let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 4).clamp(1, 4));
        for n in 0..workers {
            let _ = std::thread::Builder::new().name(format!("pipeline-{n}")).spawn(move || {
                loop {
                    let job = {
                        let mut queue = pool.queue.lock();
                        loop {
                            if let Some(job) = queue.pop_front() {
                                break job;
                            }
                            pool.ready.wait(&mut queue);
                        }
                    };
                    job();
                }
            });
        }
        pool
    });
    pool.queue.lock().push_back(job);
    pool.ready.notify_one();
}
