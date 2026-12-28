//! `CopyPageMappingsBatchX`: the pages shown at one range, shown at another.
//!
//! In the loaded world this is the largest source of title-thread `mmap`s: w232 made 255,499
//! `map_shared` calls and only 78,134 of them came from `XMemMapPhysicalPages*`. Every `mmap`
//! writes the address-space lock, so (`VICTORY_XMEM_ALIAS_RUNS`, default on; `=0` = the old path):
//!
//! * ranges of one call that continue each other at both ends are one range ([`merged`]);
//! * a run whose destination already shows exactly those pages is not mapped again
//!   (`map_runs::show`, the check the `XMemMapPhysicalPages` path has);
//! * an unmap over memory that is anonymous already is `madvise` (`map_runs::zero`);
//! * the books lock is not held across the `mmap`s (every reader of the books stood behind it);
//!   writers of one range are ordered by `dest_lock` instead, which readers do not take.
//!
//! The GPU side hears [`victory_gpu::remap::memory_remapped`] for the whole range as before, also
//! for a run that was not mapped: the title may have rewritten a pool page and mapped it again to
//! say so.
//!
//! Counters: `xmem.map.alias_listed` (list entries and their pages), `alias_joined`; what the runs
//! did is in `xmem.map.{shared_over_*,noop_*,zero_*}` with the other callers.

use std::collections::VecDeque;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed};

use parking_lot::{Condvar, Mutex};
use smallvec::SmallVec;

use super::super::dest_lock;
use super::super::map_runs::{self, Applied};
use super::{Books, PAGE, PageSlice, books, books_read};

#[inline]
fn runs_on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = !std::env::var("VICTORY_XMEM_ALIAS_RUNS").is_ok_and(|v| v.trim() == "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// Opt-in queue-ordered async worker (`VICTORY_XMEM_ALIAS_ASYNC=1`, default OFF).
/// Flushed before queue `execute`/`execute_x`/`signal`/`signal2_x`.
#[inline]
fn async_on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("VICTORY_XMEM_ALIAS_ASYNC").is_ok_and(|v| v.trim() == "1");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

type AliasBatch = SmallVec<[(u64, u64, u64); 8]>;

const ASYNC_QUEUE_MAX: usize = 4096;

struct AsyncState {
    queue: VecDeque<AliasBatch>,
    running: bool,
    gen_done: u64,
    gen_next: u64,
}

static ASYNC_STATE: Mutex<AsyncState> = Mutex::new(AsyncState {
    queue: VecDeque::new(),
    running: false,
    gen_done: 0,
    gen_next: 0,
});
static ASYNC_CV: Condvar = Condvar::new();
static ASYNC_DONE_CV: Condvar = Condvar::new();
static ASYNC_PENDING: AtomicUsize = AtomicUsize::new(0);
static ASYNC_STARTED: AtomicBool = AtomicBool::new(false);

fn ensure_async_worker() {
    if ASYNC_STARTED.load(Relaxed) {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        victory_gpu::resource::use_alias_flush(flush_async);
        if let Err(e) = std::thread::Builder::new().name("xmem-alias".into()).spawn(|| {
            loop {
                let batch = {
                    let mut st = ASYNC_STATE.lock();
                    while st.queue.is_empty() {
                        ASYNC_CV.wait(&mut st);
                    }
                    st.running = true;
                    st.queue.pop_front().expect("checked non-empty")
                };
                if !apply_joined_sync(&batch) {
                    tracing::warn!(count = batch.len(), "async xmem alias batch failed");
                }
                {
                    let mut st = ASYNC_STATE.lock();
                    st.running = false;
                    st.gen_done += 1;
                    ASYNC_PENDING.fetch_sub(1, Relaxed);
                    ASYNC_DONE_CV.notify_all();
                }
            }
        }) {
            tracing::warn!(%e, "failed to spawn xmem-alias worker; falling back to sync");
        }
        ASYNC_STARTED.store(true, Relaxed);
    });
}

/// Blocks until all queued async alias batches submitted before this call have finished.
pub fn flush_async() {
    if ASYNC_PENDING.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let mut st = ASYNC_STATE.lock();
    let target = st.gen_next;
    while st.gen_done < target {
        ASYNC_DONE_CV.wait(&mut st);
    }
}

fn enqueue_async(joined: AliasBatch) -> bool {
    if joined.is_empty() {
        return true;
    }
    ensure_async_worker();
    let mut st = ASYNC_STATE.lock();
    if st.queue.len() >= ASYNC_QUEUE_MAX {
        drop(st);
        flush_async();
        return apply_joined_sync(&joined);
    }
    st.gen_next += 1;
    st.queue.push_back(joined);
    ASYNC_PENDING.fetch_add(1, std::sync::atomic::Ordering::Release);
    ASYNC_CV.notify_one();
    true
}

/// Coalesces adjacent `(to, len)` destination ranges so `memory_remapped` runs once per contiguous span.
fn notify_remapped(ranges: &[(u64, u64, u64)]) {
    if ranges.is_empty() {
        return;
    }
    if ranges.len() == 1 {
        let (to, _, len) = ranges[0];
        if len != 0 {
            victory_gpu::remap::memory_remapped(to, len);
        }
        return;
    }
    let mut merged: SmallVec<[(u64, u64); 8]> = SmallVec::new();
    for &(to, _, len) in ranges {
        if len == 0 {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && last.0.checked_add(last.1) == Some(to)
        {
            last.1 = last.1.saturating_add(len);
            continue;
        }
        merged.push((to, len));
    }
    for (to, len) in merged {
        victory_gpu::remap::memory_remapped(to, len);
    }
}

fn apply_joined_sync(joined: &[(u64, u64, u64)]) -> bool {
    let mut ok = true;
    for &(to, from, len) in joined {
        ok &= alias_runs(to as usize, from as usize, len as usize);
    }
    notify_remapped(joined);
    ok
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well, in
/// place of what `to` shows; `from` 0 unmaps (zeros, still readable: a
/// reservation here is read-write so the GPU can import it). False when an
/// address is not page-aligned or a source page is not physical memory (the
/// pages that are, are mapped all the same, as on Windows).
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let runs = runs_on();
    if runs && async_on() {
        let mut batch = SmallVec::new();
        batch.push((to, from, len));
        return enqueue_async(batch);
    }
    let (t, f, l) = (to as usize, from as usize, len as usize);
    let ok = if runs { alias_runs(t, f, l) } else { alias_locked(t, f, l) };
    // Outside the books' lock: the GPU side takes its own.
    victory_gpu::remap::memory_remapped(to, len);
    ok
}

/// [`map_alias`] of many ranges, in order.
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    if !runs_on() {
        let mut ok = true;
        for &(to, from, len) in ranges {
            ok &= alias_locked(to as usize, from as usize, len as usize);
        }
        notify_remapped(ranges);
        return ok;
    }
    let joined = merged(ranges);
    map_runs::note_alias(ranges, joined.len());
    if async_on() {
        return enqueue_async(joined);
    }
    apply_joined_sync(&joined)
}

/// Adjacent entries of one list joined where the result is the same: the destinations continue,
/// the sources continue (or both unmap), and the joined source does not reach into the joined
/// destination (done one after the other, the second would read what the first just mapped).
pub(in super::super) fn merged(ranges: &[(u64, u64, u64)]) -> AliasBatch {
    if ranges.len() <= 1 {
        let mut out = AliasBatch::new();
        out.extend_from_slice(ranges);
        return out;
    }
    let aligned = |r: &(u64, u64, u64)| (r.0 | r.1 | r.2).is_multiple_of(PAGE as u64);
    let mut out: AliasBatch = SmallVec::with_capacity(ranges.len());
    for &r in ranges {
        if let Some(last) = out.last_mut()
            && aligned(last)
            && aligned(&r)
            && last.0.checked_add(last.2) == Some(r.0)
            && if last.1 == 0 {
                r.1 == 0
            } else {
                let len = last.2 + r.2;
                r.1 != 0 && last.1 + last.2 == r.1 && (last.1 + len <= last.0 || last.0 + len <= last.1)
            }
        {
            last.2 += r.2;
            continue;
        }
        out.push(r);
    }
    out
}

/// The source pages of `len` bytes from `from`.
fn sources(books: &Books, from: usize, len: usize) -> SmallVec<[Option<PageSlice>; 8]> {
    (0..len / PAGE).map(|k| books.slice_at(from + k * PAGE)).collect()
}

/// How many entries from `k` on continue `slices[k]` (pages of one backing), or are all `None`.
fn run_at(slices: &[Option<PageSlice>], k: usize) -> usize {
    let mut run = 1;
    while let Some(next) = slices.get(k + run) {
        let continues = match (&slices[k], next) {
            (Some(first), Some(next)) => std::sync::Arc::ptr_eq(&next.backing, &first.backing) && next.index == first.index + run,
            (None, None) => true,
            _ => false,
        };
        if !continues {
            break;
        }
        run += 1;
    }
    run
}

/// Fresh zero pages at `[at, at + len)`, the books told first.
fn unmap(at: usize, len: usize) -> bool {
    let was_shown = books().forget(at, len);
    map_runs::zero(at, len, Some(was_shown))
}

fn valid(to: usize, from: usize, len: usize) -> bool {
    to.is_multiple_of(PAGE) && from.is_multiple_of(PAGE) && len.is_multiple_of(PAGE)
}

/// The new path: see the module.
pub(in super::super) fn alias_runs(to: usize, from: usize, len: usize) -> bool {
    let _writer = writers(to, from, len);
    alias_runs_unordered(to, from, len)
}

/// The stripes of what `alias` writes and of what it reads, so the pages it copies cannot move
/// between being looked up and being shown.
fn writers(to: usize, from: usize, len: usize) -> dest_lock::Guard {
    let source = if from == 0 { 0 } else { dest_lock::stripes(from, len) };
    dest_lock::lock(dest_lock::stripes(to, len) | source)
}

/// [`alias_runs`] without the writers' lock: for the bench that measures it, nothing else.
pub(in super::super) fn alias_runs_unordered(to: usize, from: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if !valid(to, from, len) {
        return false;
    }
    if from == 0 {
        return unmap(to, len);
    }
    // Every source page first: the source may overlap the destination.
    let slices = sources(&books_read(), from, len);
    let mut ok = true;
    let mut k = 0;
    while k < slices.len() {
        let (at, run) = (to + k * PAGE, run_at(&slices, k));
        match &slices[k] {
            None => {
                ok = false;
                unmap(at, run * PAGE);
            }
            Some(first) => match map_runs::show(at, first, run) {
                Applied::Noop => {}
                applied => {
                    let mut books = books();
                    books.forget(at, run * PAGE);
                    if applied == Applied::Mapped {
                        books.insert(at, first, run);
                    } else {
                        ok = false;
                    }
                }
            },
        }
        k += run;
    }
    ok
}

/// The old path (`VICTORY_XMEM_ALIAS_RUNS=0`): the books locked over one `mmap` per run.
pub(in super::super) fn alias_locked(to: usize, from: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if !valid(to, from, len) {
        return false;
    }
    let _writer = writers(to, from, len);
    let mut books = books();
    if from == 0 {
        books.forget(to, len);
        return super::super::host::map_zero(to, len);
    }
    let slices = sources(&books, from, len);
    books.forget(to, len);
    let mut ok = true;
    let mut k = 0;
    while k < slices.len() {
        let at = to + k * PAGE;
        let Some(first) = &slices[k] else {
            ok = false;
            super::super::host::map_zero(at, PAGE);
            k += 1;
            continue;
        };
        let run = run_at(&slices, k);
        if !super::super::host::map_shared(at, run * PAGE, &first.backing, first.index * PAGE) {
            ok = false;
        } else {
            books.insert(at, first, run);
        }
        k += run;
    }
    ok
}

#[cfg(test)]
mod async_tests {
    use super::*;

    #[test]
    fn merged_uses_inline_smallvec_and_joins_adjacent() {
        let p = |i: u64| i * PAGE as u64;
        let out = merged(&[(p(10), p(1), p(2)), (p(12), p(3), p(1)), (p(20), 0, p(1)), (p(21), 0, p(2))]);
        assert!(!out.spilled());
        assert_eq!(out.as_slice(), &[(p(10), p(1), p(3)), (p(20), 0, p(3))]);
    }

    #[test]
    fn async_worker_flushes_in_fifo_order() {
        let mut b1 = AliasBatch::new();
        b1.push((0, 0, 0));
        assert!(enqueue_async(b1));
        let mut b2 = AliasBatch::new();
        b2.push((0, 0, 0));
        assert!(enqueue_async(b2));
        flush_async();
        assert_eq!(ASYNC_PENDING.load(Relaxed), 0);
    }
}
