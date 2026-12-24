//! The thread that runs the cold-eviction sweeps.
//!
//! A sweep used to run on whichever title thread bound a pipeline when it came due. w252: 26 such binds took
//! 100-400 ms each, 8 of the 8.7 ms/frame the critical path charged to `set_pipeline.key`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::Thread;

/// The frame of the sweep asked for and not yet begun, 0 = none.
static DUE: AtomicU64 = AtomicU64::new(0);

/// Asks for a sweep at `now_frame` and returns at once; a sweep still waiting is replaced by this one.
pub(super) fn ask(now_frame: u64) {
    static THREAD: OnceLock<Option<Thread>> = OnceLock::new();
    DUE.store(now_frame.max(1), Ordering::Release);
    // Normal priority on purpose: a sweep holds the pipeline maps' locks for a moment, which binds wait on.
    let thread = THREAD.get_or_init(|| {
        let spawned = std::thread::Builder::new().name("cold-evict".into()).spawn(run);
        spawned.inspect_err(|e| tracing::warn!(%e, "no cold-evict thread: pipelines are not evicted")).ok().map(|h| h.thread().clone())
    });
    if let Some(thread) = thread {
        thread.unpark();
    }
}

fn run() {
    loop {
        match DUE.swap(0, Ordering::AcqRel) {
            0 => std::thread::park(),
            frame => super::sweep(frame),
        }
    }
}
