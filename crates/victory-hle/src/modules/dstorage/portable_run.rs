//! Running one `Submit`'s commands: the segment/status/signal order the console
//! gives, with the read pool underneath ([`super::exec`]).
//!
//! Shared by the synchronous `Submit` (on the title's thread) and the queue's
//! ordered worker ([`super::submit_async`]): both call [`run_batch`], so the
//! two modes cannot drift apart in what they write or in what order.

use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use super::exec::{MEMORY_SOURCE, PAGE_DESTINATION, execute_all};
use super::queue::{DStorageFile, Instance, Request, StatusArray, release_instance};
use super::S_OK;

type StatusRef = *mut Instance<StatusArray>;

/// One enqueued command, in queue order.
pub(super) enum Command {
    Read(Request),
    Status { array: usize, index: u32 },
    Signal { fence: usize, value: u64 },
}

/// What a queue's failed reads left behind, for `RetrieveErrorRecord`. Shared
/// (`Arc`) with the worker, which must not hold the queue object itself or
/// `Release` could never drop it.
pub(super) struct ErrorState {
    pub(super) errors: AtomicU32,
    pub(super) first_error: AtomicI32,
}

impl ErrorState {
    pub(super) fn new() -> Self {
        Self {
            errors: AtomicU32::new(0),
            first_error: AtomicI32::new(S_OK),
        }
    }
}

/// Runs `cmds` in order: segments between signals, the statuses inside them,
/// each signal once everything before it completed.
pub(super) fn run_batch(errors: &ErrorState, cmds: &[Command]) {
    let mut batch_err = S_OK;
    let mut reads: Vec<Request> = Vec::new();
    let mut i = 0usize;
    while i < cmds.len() {
        let seg_end = cmds[i..]
            .iter()
            .position(|c| matches!(c, Command::Signal { .. }))
            .map_or(cmds.len(), |p| i + p);
        if seg_end > i {
            batch_err = run_segment(errors, &cmds[i..seg_end], batch_err, &mut reads);
        }
        if let Some(&Command::Signal { fence, value }) = cmds.get(seg_end) {
            signal_fence(fence, value);
        }
        i = seg_end + 1;
    }
}

/// True when multiple read spans separated by `Status` entries are file-sourced
/// plain-memory reads with pairwise disjoint destinations, allowing one fused
/// parallel + coalesced `execute_all` call while updating statuses in order.
pub(super) fn can_fuse_across_status(cmds: &[Command]) -> bool {
    let (mut spans, mut read_count, mut in_span) = (0usize, 0usize, false);
    for cmd in cmds {
        match cmd {
            Command::Read(r) => {
                if !in_span {
                    spans += 1;
                    in_span = true;
                }
                if r.options & (MEMORY_SOURCE | PAGE_DESTINATION) != 0 || r.destination.is_null() {
                    return false;
                }
                let start = r.destination as usize;
                if start.checked_add(r.destination_size as usize).is_none() {
                    return false;
                }
                read_count += 1;
            }
            Command::Status { .. } => in_span = false,
            Command::Signal { .. } => return false,
        }
    }
    if spans < 2 || read_count < 2 {
        return false;
    }
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(read_count);
    for cmd in cmds {
        if let Command::Read(r) = cmd {
            let start = r.destination as usize;
            let end = start + r.destination_size as usize;
            ranges.push((start, end));
        }
    }
    ranges.sort_unstable_by_key(|&(s, _)| s);
    if victory_blood::dstorage_fast::enabled() {
        victory_blood::dstorage_fast::ranges_disjoint(&ranges)
    } else {
        ranges.windows(2).all(|w| w[0].1 <= w[1].0)
    }
}

/// Signals `fence` with `value` and drops the reference `enqueue_signal` took.
///
/// The fence is our own D3D12 fence (host code: `victory-gpu`'s `fence::signal`,
/// which wakes waiters through the runtime's `SetEvent`): no guest frame is
/// entered, so a worker thread needs no TEB for it.
pub(super) fn signal_fence(fence: usize, value: u64) {
    let _ = unsafe { super::queue::com::<extern "win64" fn(usize, u64) -> i32>(fence, 0x50)(fence, value) };
    let _ = unsafe { super::queue::com::<extern "win64" fn(usize) -> u32>(fence, 0x10)(fence) };
}

pub(super) fn finish_read(q: &ErrorState, req: &Request, res: Result<(), i32>, mut batch_err: i32) -> i32 {
    super::portable_reads::note_read(req.options, u64::from(req.source_size), u64::from(req.destination_size), res);
    if req.options & MEMORY_SOURCE == 0 && !req.source.is_null() {
        release_instance(req.source.cast_mut().cast::<Instance<DStorageFile>>());
    }
    if let Err(hr) = res {
        if batch_err == S_OK {
            batch_err = hr;
        }
        if q.errors.fetch_add(1, Ordering::Relaxed) == 0 {
            q.first_error.store(hr, Ordering::Release);
        }
    }
    batch_err
}

pub(super) fn store_status(array: usize, index: u32, batch_err: i32) {
    let ptr = array as StatusRef;
    if let Some(slot) = unsafe { &*ptr }.state.entries.get(index as usize) {
        slot.store(batch_err, Ordering::Release);
    }
    release_instance(ptr);
}

fn run_segment(
    q: &ErrorState,
    seg: &[Command],
    mut batch_err: i32,
    reads: &mut Vec<Request>,
) -> i32 {
    reads.clear();
    if can_fuse_across_status(seg) {
        for cmd in seg {
            if let Command::Read(r) = *cmd {
                reads.push(r);
            }
        }
        let mut results = execute_all(reads).into_iter();
        reads.clear();
        for cmd in seg {
            match *cmd {
                Command::Read(req) => {
                    if let Some(res) = results.next() {
                        batch_err = finish_read(q, &req, res, batch_err);
                    }
                }
                Command::Status { array, index } => {
                    store_status(array, index, batch_err);
                    batch_err = S_OK;
                }
                Command::Signal { .. } => {}
            }
        }
        return batch_err;
    }
    for cmd in seg {
        match *cmd {
            Command::Read(req) => reads.push(req),
            Command::Status { array, index } => {
                batch_err = run_reads(q, reads, batch_err);
                store_status(array, index, batch_err);
                batch_err = S_OK;
            }
            Command::Signal { .. } => {}
        }
    }
    run_reads(q, reads, batch_err)
}

/// Runs the reads gathered since the last status or signal -- together, on the
/// read pool -- and returns the span's first failure in queue order.
fn run_reads(q: &ErrorState, reads: &mut Vec<Request>, mut batch_err: i32) -> i32 {
    if reads.is_empty() {
        return batch_err;
    }
    let results = execute_all(reads);
    for (req, res) in reads.drain(..).zip(results) {
        batch_err = finish_read(q, &req, res, batch_err);
    }
    batch_err
}
