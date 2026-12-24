//! The round-robin sweep's stamps, made off the title's thread (`VICTORY_HEAP_SWEEP_ASYNC=1`, off).
//!
//! b14: 287 heap publishes summed 26.5 s on the title's submitting thread (p99 0.96 s); 133 of them,
//! 15.4 s, were a bare sweep window (`looked` 1024: no announced write, no retry), each stamping ~1000
//! descriptors at 0.3-1.5 ms apiece (buffer imports, `readable_end`, render-target images) while the
//! GPU waited for the submission. The sweep only finds writes nobody announced (raw copies), so a
//! draw already tolerated those slots being stamped some milliseconds after the write; stamping them
//! on the `heap-sweep` thread instead widens that by the stamp time and takes it off the title's path.
//!
//! What stays on the title's thread: every *announced* write (`wrote`, a retry, a reopened slot, a
//! full rescan) and every unordered-access view, buffer or texture, whatever found it: a UAV is read
//! and written by compute that may run in the very next submission, and the old freeze came from
//! a stand-in in exactly such a slot. A deferred slot is not given a stand-in either: it keeps the
//! title's own record until the worker stamps it, which is the state any slot is in before its first
//! sweep. A backlog past [`MOST_PENDING`] descriptors is stamped inline again (back-pressure).

use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::Job;
use crate::descriptor::View;

/// Descriptors queued or being stamped at most; more are stamped inline by the publish.
const MOST_PENDING: usize = 16384;

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_HEAP_SWEEP_ASYNC").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
pub(super) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// Whether the record `words` may be stamped later: a view that is not an unordered-access one.
/// A record that decodes to nothing stays inline (its stamp is a few loads).
pub(super) fn deferrable(words: [u32; 3]) -> bool {
    if words[0] != u32::from_le_bytes(*b"vVIE") {
        return false;
    }
    matches!(
        crate::descriptor::view_of_record(words),
        Some(View::Constant(..) | View::Placed(false, ..) | View::Shader(..))
    )
}

struct Batch {
    start: u64,
    count: u32,
    step: u64,
    jobs: Vec<Job>,
}

struct Queue {
    batches: Mutex<VecDeque<Batch>>,
    ready: Condvar,
    pending: AtomicUsize,
}

static QUEUE: Queue = Queue {
    batches: Mutex::new(VecDeque::new()),
    ready: Condvar::new(),
    pending: AtomicUsize::new(0),
};

/// Descriptors the worker has not finished.
pub(super) fn pending() -> usize {
    QUEUE.pending.load(Ordering::Relaxed)
}

/// Hands `jobs` to the worker. Gives them back when the backlog is full (stamp them inline).
pub(super) fn submit(start: u64, count: u32, step: u64, jobs: Vec<Job>) -> Result<(), Vec<Job>> {
    if jobs.is_empty() {
        return Ok(());
    }
    if QUEUE.pending.load(Ordering::Relaxed).saturating_add(jobs.len()) > MOST_PENDING {
        return Err(jobs);
    }
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        let spawned = std::thread::Builder::new().name("heap-sweep".into()).spawn(run);
        if let Err(e) = spawned {
            tracing::warn!(%e, "no heap-sweep thread: deferred sweep stamps are never made");
        }
    });
    QUEUE.pending.fetch_add(jobs.len(), Ordering::Relaxed);
    QUEUE.batches.lock().push_back(Batch { start, count, step, jobs });
    QUEUE.ready.notify_one();
    Ok(())
}

fn run() {
    let mut results = Vec::new();
    loop {
        let batch = {
            let mut batches = QUEUE.batches.lock();
            loop {
                if let Some(batch) = batches.pop_front() {
                    break batch;
                }
                QUEUE.ready.wait(&mut batches);
            }
        };
        let began = std::time::Instant::now();
        let n = batch.jobs.len();
        results.clear();
        super::heap_stamp::stamp_jobs_into(batch.start, batch.step, &batch.jobs, &mut results);
        super::heap_stamp::commit_slice(batch.start, batch.count, batch.step, &results, true);
        results.clear();
        QUEUE.pending.fetch_sub(n, Ordering::Relaxed);
        crate::counters::heap_sweep_async(n as u64, began.elapsed().as_micros() as u64);
        if n >= 256 || began.elapsed().as_millis() >= 20 {
            tracing::info!(n, us = began.elapsed().as_micros() as u64, "heap sweep stamped off the title's thread");
        }
    }
}

#[cfg(test)]
#[path = "heap_sweep_tests.rs"]
mod tests;
