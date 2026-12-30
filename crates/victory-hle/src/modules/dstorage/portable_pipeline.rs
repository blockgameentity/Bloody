//! `VICTORY_DSTORAGE_PIPELINE=1`: pipelined DirectStorage execution with
//! strictly ordered per-queue status and fence completion (default **off**).
//!
//! Two problems hurt streaming tail latency on live loads (`r200-base`, `r200-rt-all`,
//! `r200-emit-all`: `lat_p99 = 196-262 ms`, `lat_max = 486-942 ms`, `tail_ms = 9.8-10.3 s`):
//!
//! 1. With `VICTORY_DSTORAGE_PIPE` off, all 17 queues share one `rayon::ThreadPool`
//!    via two `pool.install` barriers per batch (`prefetch_coalesced` then decode),
//!    preceded by serial `posix_fadvise(WILLNEED)` calls (which block 12-79 ms in btrfs
//!    metadata mutexes) and direct `pread64` into guest VA (holding `mmap_read_lock`).
//!    Enabling `VICTORY_DSTORAGE_PIPELINE=1` routes reads through [`super::pipe`],
//!    which eliminates both `WILLNEED` stalls and `rayon::install` cross-queue tails,
//!    overlaps span reads with chunk decoding, and buffers plain reads off guest VA.
//! 2. `portable_async` runs one submission at a time per queue (`running: bool`),
//!    so back-to-back submissions on one queue serialize behind each other. Here,
//!    up to [`MAX_INFLIGHT`] file-sourced submissions with pairwise-disjoint
//!    destination ranges run concurrently on [`super::pipe`], while commits
//!    (`finish_read`, `store_status`, `signal_fence`, error records) strictly follow
//!    FIFO submission order. Overlapping, `MEMORY_SOURCE`, `PAGE_DESTINATION`, or
//!    mid-batch `Signal` submissions act as FIFO barriers.

use std::collections::VecDeque;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use parking_lot::{Condvar, Mutex};

use super::exec::{MEMORY_SOURCE, PAGE_DESTINATION, coalesce_enabled};
use super::pipe::Pipe;
use super::portable_reads;
use super::queue::Request;
use super::run::{Command, ErrorState, finish_read, run_batch, signal_fence, store_status};
use super::S_OK;

/// Most submissions one queue may have executing concurrently on the pipe.
pub(super) const MAX_INFLIGHT: usize = 8;
const MAX_POOLED_VECS: usize = 8;

/// Whether `VICTORY_DSTORAGE_PIPELINE` is enabled (default **ON**, `=0` disables; read once).
#[inline]
pub(super) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(state: &AtomicU8) -> bool {
    let on = !matches!(std::env::var("VICTORY_DSTORAGE_PIPELINE").ok().as_deref().map(str::trim), Some("0" | "off" | "false"));
    state.store(if on { 1 } else { 2 }, Ordering::Relaxed);
    if on {
        tracing::info!(
            max_inflight = MAX_INFLIGHT,
            "dstorage(portable): VICTORY_DSTORAGE_PIPELINE=1, pipelined submissions with FIFO fence order"
        );
    }
    on
}

/// Checks whether `cmds` can safely execute concurrently with earlier in-flight
/// submissions on the same queue.
///
/// Returns `Some(sorted_disjoint_dst_ranges)` when every read is file-sourced,
/// targets a non-null plain-memory range, has pairwise disjoint destinations
/// within `cmds`, and no `Read`/`Status` follows a `Signal`. Empty `cmds`
/// (status/signal-only) returns `Some(Vec::new())` and commits strictly in FIFO order.
pub(super) fn extract_disjoint_ranges(cmds: &[Command]) -> Option<Vec<(usize, usize)>> {
    let mut saw_signal = false;
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for cmd in cmds {
        match cmd {
            Command::Read(r) => {
                if saw_signal || r.options & (MEMORY_SOURCE | PAGE_DESTINATION) != 0 || r.destination.is_null() {
                    return None;
                }
                let start = r.destination as usize;
                let end = start.checked_add(r.destination_size as usize)?;
                if end > start {
                    ranges.push((start, end));
                }
            }
            Command::Status { .. } => {
                if saw_signal {
                    return None;
                }
            }
            Command::Signal { .. } => {
                saw_signal = true;
            }
        }
    }
    ranges.sort_unstable_by_key(|&(s, _)| s);
    let disjoint = if victory_blood::dstorage_fast::enabled() {
        victory_blood::dstorage_fast::ranges_disjoint(&ranges)
    } else {
        ranges.windows(2).all(|w| w[0].1 <= w[1].0)
    };
    if !disjoint {
        return None;
    }
    Some(ranges)
}

/// True when two sorted, non-overlapping half-open destination range lists intersect.
pub(super) fn ranges_overlap(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    if victory_blood::dstorage_fast::enabled() {
        return victory_blood::dstorage_fast::ranges_overlap(a, b);
    }
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (sa, ea) = a[i];
        if sa >= ea {
            i += 1;
            continue;
        }
        let (sb, eb) = b[j];
        if sb >= eb {
            j += 1;
            continue;
        }
        if sa < eb && sb < ea {
            return true;
        }
        if ea <= sb {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

/// Commits one completed submission's results in exact queue order:
/// `finish_read` (error accumulation + file release), `store_status`, and `signal_fence`.
pub(super) fn commit_commands(errors: &ErrorState, cmds: &[Command], results: Vec<Result<(), i32>>) {
    let mut batch_err = S_OK;
    let mut res_iter = results.into_iter();
    for cmd in cmds {
        match *cmd {
            Command::Read(req) => {
                if let Some(res) = res_iter.next() {
                    batch_err = finish_read(errors, &req, res, batch_err);
                }
            }
            Command::Status { array, index } => {
                store_status(array, index, batch_err);
                batch_err = S_OK;
            }
            Command::Signal { fence, value } => {
                signal_fence(fence, value);
            }
        }
    }
}

pub(super) struct PipeJob {
    pub(super) cmds: Vec<Command>,
    pub(super) queued: Instant,
}

enum InFlightState {
    Dispatched,
    Ready(Vec<Result<(), i32>>),
}

struct InFlight {
    seq: u64,
    cmds: Vec<Command>,
    queued: Instant,
    started: Instant,
    dst_ranges: Vec<(usize, usize)>,
    state: InFlightState,
}

pub(super) struct PipeInner {
    pub(super) jobs: VecDeque<PipeJob>,
    pub(super) free: Vec<Vec<Command>>,
    pub(super) drain_waiters: u32,
    pub(super) inflight_count: usize,
    pub(super) closing: bool,
    done: Vec<(u64, Vec<Result<(), i32>>)>,
}

impl PipeInner {
    pub(super) fn new() -> Self {
        Self {
            jobs: VecDeque::new(),
            free: Vec::new(),
            drain_waiters: 0,
            inflight_count: 0,
            closing: false,
            done: Vec::new(),
        }
    }
}

pub(super) struct PipeShared {
    pub(super) inner: Mutex<PipeInner>,
    pub(super) work: Condvar,
    pub(super) idle: Condvar,
}

impl PipeShared {
    pub(super) fn new() -> Self {
        Self {
            inner: Mutex::new(PipeInner::new()),
            work: Condvar::new(),
            idle: Condvar::new(),
        }
    }
}

fn can_dispatch(front_ranges: Option<&[(usize, usize)]>, inflight: &VecDeque<InFlight>) -> bool {
    if inflight.len() >= MAX_INFLIGHT {
        return false;
    }
    if inflight.is_empty() {
        return true;
    }
    let Some(ranges) = front_ranges else {
        // Non-pipelineable submission acts as a strict FIFO barrier.
        return false;
    };
    !inflight.iter().any(|entry| ranges_overlap(ranges, &entry.dst_ranges))
}

fn attach_done(inflight: &mut VecDeque<InFlight>, done: Vec<(u64, Vec<Result<(), i32>>)>) {
    for (seq, results) in done {
        if let Some(entry) = inflight.iter_mut().find(|e| e.seq == seq) {
            entry.state = InFlightState::Ready(results);
        }
    }
}

/// Queue worker loop for `VICTORY_DSTORAGE_PIPELINE=1`.
///
/// Dispatches up to [`MAX_INFLIGHT`] pairwise-disjoint submissions onto `pipe`
/// concurrently, and strictly commits statuses/fences in FIFO sequence order.
pub(super) fn work(shared: &Arc<PipeShared>, errors: &ErrorState, pipe: Option<&'static Pipe>) {
    let mut inflight: VecDeque<InFlight> = VecDeque::with_capacity(MAX_INFLIGHT);
    let mut next_seq: u64 = 0;
    let mut busy: Option<super::latency::Busy> = None;

    loop {
        // 1. Absorb any completed pipe jobs posted by worker callbacks.
        let completed = {
            let mut inner = shared.inner.lock();
            std::mem::take(&mut inner.done)
        };
        if !completed.is_empty() {
            attach_done(&mut inflight, completed);
        }

        // 2. Commit all contiguous ready entries at the FIFO head (strict order!).
        while matches!(inflight.front().map(|e| &e.state), Some(InFlightState::Ready(_))) {
            let mut entry = inflight.pop_front().expect("checked front");
            let InFlightState::Ready(results) = entry.state else {
                unreachable!();
            };
            let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
                commit_commands(errors, &entry.cmds, results);
            }));
            if outcome.is_err() {
                tracing::error!(seq = entry.seq, "dstorage(portable): a pipelined commit panicked");
            }
            super::latency::completed(entry.queued);
            portable_reads::async_job(entry.queued, entry.started);
            entry.cmds.clear();
            let notify_idle = {
                let mut inner = shared.inner.lock();
                if inner.free.len() < MAX_POOLED_VECS && entry.cmds.capacity() > 0 {
                    inner.free.push(entry.cmds);
                }
                inner.inflight_count -= 1;
                if inner.inflight_count == 0 {
                    busy = None;
                }
                inner.inflight_count == 0 && inner.jobs.is_empty() && inner.drain_waiters > 0
            };
            if notify_idle {
                shared.idle.notify_all();
            }
            // Pull in any completions that arrived while committing.
            let more = std::mem::take(&mut shared.inner.lock().done);
            if !more.is_empty() {
                attach_done(&mut inflight, more);
            }
        }

        // 3. Dispatch as many eligible queued submissions as fit the window.
        let mut dispatched_any = false;
        loop {
            let Some(pipe_ref) = pipe else {
                // `VICTORY_DSTORAGE_SERIAL=1`: fall back to serial FIFO batches.
                let mut job = {
                    let mut inner = shared.inner.lock();
                    let Some(job) = inner.jobs.pop_front() else {
                        break;
                    };
                    inner.inflight_count += 1;
                    job
                };
                run_serial_job(shared, errors, &mut job);
                dispatched_any = true;
                continue;
            };
            let next = {
                let mut inner = shared.inner.lock();
                let Some(front) = inner.jobs.front() else {
                    break;
                };
                let ranges = extract_disjoint_ranges(&front.cmds);
                if !can_dispatch(ranges.as_deref(), &inflight) {
                    break;
                }
                let job = inner.jobs.pop_front().expect("checked front");
                let seq = next_seq;
                next_seq += 1;
                inner.inflight_count += 1;
                if busy.is_none() {
                    busy = Some(super::latency::busy());
                }
                (job, ranges, seq)
            };
            let (job, ranges, seq) = next;
            let started = Instant::now();
            dispatched_any = true;
            let Some(dst_ranges) = ranges else {
                // Non-pipelineable barrier job; `inflight` is guaranteed empty here.
                run_serial_job_counted(shared, errors, job, started, &mut busy);
                continue;
            };
            let reads: Vec<Request> = job
                .cmds
                .iter()
                .filter_map(|c| match *c {
                    Command::Read(r) => Some(r),
                    _ => None,
                })
                .collect();
            if reads.is_empty() {
                // Status/signal-only submission: commit strictly in FIFO order.
                inflight.push_back(InFlight {
                    seq,
                    cmds: job.cmds,
                    queued: job.queued,
                    started,
                    dst_ranges,
                    state: InFlightState::Ready(Vec::new()),
                });
                continue;
            }
            inflight.push_back(InFlight {
                seq,
                cmds: job.cmds,
                queued: job.queued,
                started,
                dst_ranges,
                state: InFlightState::Dispatched,
            });
            let done_shared = Arc::clone(shared);
            pipe_ref.submit_job(
                &reads,
                coalesce_enabled(),
                Box::new(move |res| {
                    let mut inner = done_shared.inner.lock();
                    inner.done.push((seq, res));
                    drop(inner);
                    done_shared.work.notify_one();
                }),
            );
        }

        if dispatched_any || matches!(inflight.front().map(|e| &e.state), Some(InFlightState::Ready(_))) {
            continue;
        }

        // 4. Wait for new submissions or completed in-flight pipe jobs.
        let mut inner = shared.inner.lock();
        if !inner.done.is_empty() {
            let more = std::mem::take(&mut inner.done);
            drop(inner);
            attach_done(&mut inflight, more);
            continue;
        }
        // Guard against a submission arriving between step 3 unlocking `inner` and step 4
        // re-locking it (without this check `notify_one()` is lost and the queue stalls forever).
        if let Some(front) = inner.jobs.front()
            && (pipe.is_none()
                || can_dispatch(extract_disjoint_ranges(&front.cmds).as_deref(), &inflight))
        {
            drop(inner);
            continue;
        }
        if inner.closing && inner.jobs.is_empty() && inner.inflight_count == 0 {
            return;
        }
        shared.work.wait(&mut inner);
    }
}

fn run_serial_job(shared: &PipeShared, errors: &ErrorState, job: &mut PipeJob) {
    let started = Instant::now();
    let busy = super::latency::busy();
    let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| run_batch(errors, &job.cmds)));
    if outcome.is_err() {
        tracing::error!("dstorage(portable): a submission panicked on its worker; its statuses stay pending");
    }
    drop(busy);
    super::latency::completed(job.queued);
    portable_reads::async_job(job.queued, started);
    let mut recycled = std::mem::take(&mut job.cmds);
    recycled.clear();
    let notify_idle = {
        let mut inner = shared.inner.lock();
        if inner.free.len() < MAX_POOLED_VECS && recycled.capacity() > 0 {
            inner.free.push(recycled);
        }
        inner.inflight_count -= 1;
        inner.inflight_count == 0 && inner.jobs.is_empty() && inner.drain_waiters > 0
    };
    if notify_idle {
        shared.idle.notify_all();
    }
}

fn run_serial_job_counted(
    shared: &PipeShared,
    errors: &ErrorState,
    mut job: PipeJob,
    started: Instant,
    busy: &mut Option<super::latency::Busy>,
) {
    let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| run_batch(errors, &job.cmds)));
    if outcome.is_err() {
        tracing::error!("dstorage(portable): a submission panicked on its worker; its statuses stay pending");
    }
    super::latency::completed(job.queued);
    portable_reads::async_job(job.queued, started);
    job.cmds.clear();
    let notify_idle = {
        let mut inner = shared.inner.lock();
        if inner.free.len() < MAX_POOLED_VECS && job.cmds.capacity() > 0 {
            inner.free.push(job.cmds);
        }
        inner.inflight_count -= 1;
        if inner.inflight_count == 0 {
            *busy = None;
        }
        inner.inflight_count == 0 && inner.jobs.is_empty() && inner.drain_waiters > 0
    };
    if notify_idle {
        shared.idle.notify_all();
    }
}

#[cfg(test)]
#[path = "portable_pipeline_tests.rs"]
mod tests;
