//! `VICTORY_RETIRE_FREE_THREAD` (default on, `=0` = the submitting thread frees, as before): what an issue
//! found due (`take_due_with_compute`) is dropped on a `retire-free` thread.
//!
//! Dropping retired imports is `vkFreeMemory` plus an unpin of title pages: 30-130 ms bursts, ~4 ms/frame on the
//! one thread that submits (w232), with nothing handed to the GPU meanwhile.
//!
//! Why the drop may happen later or on another thread: *whether* a thing may go is decided by `take_due` under the
//! submission's locks, exactly as before (retire margin, both timelines, the `xqueue` gate, the guard table without
//! the range published). Past that decision no recorded or in-flight work names it, and nothing is told to the title
//! when it is dropped. A late drop only keeps the pages pinned a little longer, bounded by [`CAP`].
//! The exception is a part of memory another owner holds: dropping it is one reference count, and the caller does it
//! at once, so a later retirement of that memory does not mistake a queued part for a live owner.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::{Condvar, Mutex};

/// Things that may wait to be freed; past it the caller frees its batch itself (backpressure).
const CAP: usize = 4096;

static HANDED: AtomicU64 = AtomicU64::new(0);
static INLINE: AtomicU64 = AtomicU64::new(0);
static FREE_US: AtomicU64 = AtomicU64::new(0);
static FREE_MAX_US: AtomicU64 = AtomicU64::new(0);

struct State<T> {
    batches: VecDeque<Vec<T>>,
    /// Things queued or being freed.
    pending: usize,
}

struct Inner<T> {
    state: Mutex<State<T>>,
    work: Condvar,
    idle: Condvar,
    cap: usize,
    free: fn(Vec<T>),
}

/// A thread that frees batches in the order they were handed over.
pub(super) struct Freer<T: Send + 'static> {
    inner: Arc<Inner<T>>,
}

impl<T: Send + 'static> Freer<T> {
    /// `None` when no thread could be started.
    pub(super) fn start(cap: usize, free: fn(Vec<T>)) -> Option<Self> {
        let state = Mutex::new(State { batches: VecDeque::new(), pending: 0 });
        let inner = Arc::new(Inner { state, work: Condvar::new(), idle: Condvar::new(), cap, free });
        let run = Arc::clone(&inner);
        std::thread::Builder::new().name("retire-free".into()).spawn(move || run.run()).ok()?;
        Some(Self { inner })
    }

    /// Hands `batch` to the thread, or frees it here when too much is waiting already.
    pub(super) fn hand(&self, batch: Vec<T>) {
        if batch.is_empty() {
            return;
        }
        let mut st = self.inner.state.lock();
        if st.pending + batch.len() > self.inner.cap {
            drop(st);
            INLINE.fetch_add(1, Relaxed);
            (self.inner.free)(batch);
            return;
        }
        st.pending += batch.len();
        st.batches.push_back(batch);
        HANDED.fetch_add(1, Relaxed);
        self.inner.work.notify_one();
    }

    /// Returns once everything handed over so far has been freed.
    pub(super) fn drain(&self) {
        let mut st = self.inner.state.lock();
        while st.pending > 0 {
            self.inner.idle.wait(&mut st);
        }
    }
}

impl<T: Send + 'static> Inner<T> {
    fn run(&self) {
        let mut st = self.state.lock();
        let mut freed_any = false;
        loop {
            let Some(batch) = st.batches.pop_front() else {
                if freed_any && victory_core::slim::host_trim_v2() && victory_core::arena::trim_thread_due() {
                    freed_any = false;
                    parking_lot::MutexGuard::unlocked(&mut st, victory_core::arena::trim_thread_v2);
                    continue;
                }
                self.work.wait(&mut st);
                continue;
            };
            freed_any = true;
            let n = batch.len();
            drop(st);
            let began = Instant::now();
            {
                let _span = crate::critspan::ISSUE_FREE_RETIRED.span();
                (self.free)(batch);
            }
            let us = began.elapsed().as_micros() as u64;
            FREE_US.fetch_add(us, Relaxed);
            FREE_MAX_US.fetch_max(us, Relaxed);
            st = self.state.lock();
            st.pending -= n;
            if st.pending == 0 {
                self.idle.notify_all();
            }
        }
    }
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_RETIRE_FREE_THREAD").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false")))
}

fn process() -> &'static OnceLock<Option<Freer<super::Entry>>> {
    static FREER: OnceLock<Option<Freer<super::Entry>>> = OnceLock::new();
    &FREER
}

/// Frees `batch` off this thread when the switch is on.
pub(super) fn free_later(batch: Vec<super::Entry>) {
    if batch.is_empty() {
        return;
    }
    let freer = if on() { process().get_or_init(|| Freer::start(CAP, super::finish)).as_ref() } else { None };
    match freer {
        Some(f) => f.hand(batch),
        None => super::finish(batch),
    }
}

/// Waits for the handed-over frees (before the device goes).
pub(super) fn drain() {
    if let Some(Some(f)) = process().get() {
        f.drain();
    }
}

/// `retire_free_*` for the counters (`phys.*`).
pub(crate) fn fields() -> [(&'static str, u64); 4] {
    [
        ("retire_free_handed", HANDED.load(Relaxed)),
        ("retire_free_inline", INLINE.load(Relaxed)),
        ("retire_free_us", FREE_US.load(Relaxed)),
        ("retire_free_max_us", FREE_MAX_US.load(Relaxed)),
    ]
}

#[cfg(test)]
#[path = "remap_free_tests.rs"]
mod tests;
