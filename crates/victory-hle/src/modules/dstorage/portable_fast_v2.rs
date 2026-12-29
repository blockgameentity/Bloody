//! `VICTORY_DSTORAGE_FAST_V2=1`: disk/I/O and polling fast paths for portable DirectStorage
//! (default **OFF**, accepts `1|on|true`, cached `AtomicU8`, no shader cache key change).
//!
//! Addresses the three `dstorage-*` bottlenecks measured in `r200-native4k-3200`:
//! 1. **Off-thread coalesced `POSIX_FADV_DONTNEED` (`DropQueue`)**: when `VICTORY_DSTORAGE_PIPELINE=1`
//!    runs without `VICTORY_DSTORAGE_PIPE=1`, `victory_core::pagecache::batch::queue()` stays off,
//!    so every `drop_range_pressed` executes synchronous `fadvise64` (`sys221`) on `dstorage-0..15`,
//!    blocking in `__flush_work` and `__lru_add_drain_all` (4.6–10.1 ms each). Here `dstorage-*`
//!    workers only enqueue `(file_ref, start, end)` (zero `dup` syscall: COM `add_ref_instance` keeps
//!    the `DStorageFile` alive until advised); one background `dstorage-drop` thread merges
//!    overlapping/touching ranges and calls `pagecache::drop_range_pressed` off the read path.
//! 2. **Coalesced, warm, no-zero-fill buffered I/O**: callers reuse W5-02's `SpanBuf` pool, skip
//!    serial `posix_fadvise(WILLNEED)`, keep 2 MiB scratch buffers warm (avoiding repeated realloc +
//!    page faults under `mmap_read_lock`), use 1 MiB buffered pieces for plain reads (even outside
//!    `pipe` workers so `pread64` avoids guest VA), and skip zero-fill before `pread64` on Linux.
//! 3. **Low-contention status polling**: `status_result` batches `PENDING_POLLS` updates in TLS
//!    (flushing every 1,024 polls instead of a global `lock xadd` per poll at ~18M polls/s) and
//!    applies progressive backoff (`spin_loop()` after 32 polls, sparse `yield_now()` after 256),
//!    resetting immediately when any poll completes.

use std::cell::Cell;
use std::ffi::c_void;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI64, AtomicU8, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use super::queue::{DStorageFile, Instance, add_ref_instance, release_instance};

/// How often the `dstorage-drop` worker flushes pending ranges if below thresholds.
const DROP_DELAY: Duration = Duration::from_millis(50);
const DROP_MAX_RANGES: usize = 256;
const DROP_MAX_BYTES: u64 = 64 << 20;

/// Number of `E_PENDING` polls batched in TLS before updating the global counter.
pub(super) const POLL_FLUSH_BATCH: u32 = 1024;
/// Streak thresholds for progressive status-poll backoff.
pub(super) const SPIN_AFTER_POLLS: u32 = 32;
pub(super) const YIELD_AFTER_POLLS: u32 = 256;
pub(super) const YIELD_STRIDE_MASK: u32 = 63;

/// Cached counters for observability/tests.
static DROPS_QUEUED: AtomicU64 = AtomicU64::new(0);
static DROPS_MERGED: AtomicU64 = AtomicU64::new(0);
static DROPS_ADVISED: AtomicU64 = AtomicU64::new(0);
static DROPS_FULL_SKIPS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static TLS_PENDING_POLLS: Cell<u32> = const { Cell::new(0) };
    static TLS_PENDING_STREAK: Cell<u32> = const { Cell::new(0) };
}

/// Parses a boolean runtime switch accepting `1|on|true` (trimmed, ASCII case-insensitive).
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn parse_on(value: Option<&str>) -> bool {
    super::exec::spans::parse_on(value)
}

/// Whether `VICTORY_DSTORAGE_FAST_V2` is active (default **OFF**; `1|on|true`).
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
    let on = parse_on(std::env::var("VICTORY_DSTORAGE_FAST_V2").ok().as_deref());
    state.store(if on { 1 } else { 2 }, Ordering::Relaxed);
    if on {
        tracing::info!(
            drop_delay_ms = DROP_DELAY.as_millis() as u64,
            drop_max_ranges = DROP_MAX_RANGES,
            drop_max_mib = DROP_MAX_BYTES >> 20,
            poll_flush_batch = POLL_FLUSH_BATCH,
            "dstorage(portable): VICTORY_DSTORAGE_FAST_V2=1 active (off-thread fadvise coalescing + warm buffered I/O + TLS-batched poll backoff)"
        );
    }
    on
}

/// Observable drop-queue totals: `(queued, merged, advised, full_skips)`.
#[cfg(test)]
#[allow(dead_code)]
pub(super) fn drop_totals() -> (u64, u64, u64, u64) {
    (
        DROPS_QUEUED.load(Ordering::Relaxed),
        DROPS_MERGED.load(Ordering::Relaxed),
        DROPS_ADVISED.load(Ordering::Relaxed),
        DROPS_FULL_SKIPS.load(Ordering::Relaxed),
    )
}

/// Classifies backoff action for consecutive `E_PENDING` poll `streak` (1-indexed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PollAction {
    Immediate,
    Spin,
    Yield,
}

#[inline]
pub(super) fn poll_action(streak: u32) -> PollAction {
    if streak <= SPIN_AFTER_POLLS {
        PollAction::Immediate
    } else if streak > YIELD_AFTER_POLLS && (streak & YIELD_STRIDE_MASK) == 0 {
        PollAction::Yield
    } else {
        PollAction::Spin
    }
}

/// Records one `E_PENDING` poll in TLS when `FAST_V2` is active:
/// batches global `fetch_add` by [`POLL_FLUSH_BATCH`] and applies progressive backoff.
#[inline]
pub(super) fn note_pending_poll(
    array: usize,
    index: u32,
    global_polls: &AtomicU64,
    unsubmitted: &AtomicI64,
    reads_done: &AtomicU64,
) {
    let flush = TLS_PENDING_POLLS.with(|cell| {
        let next = cell.get().wrapping_add(1);
        if next >= POLL_FLUSH_BATCH {
            cell.set(0);
            true
        } else {
            cell.set(next);
            false
        }
    });
    if flush {
        flush_pending_polls(array, index, POLL_FLUSH_BATCH, global_polls, unsubmitted, reads_done);
    }
    let streak = TLS_PENDING_STREAK.with(|cell| {
        let next = cell.get().saturating_add(1);
        cell.set(next);
        next
    });
    match poll_action(streak) {
        PollAction::Immediate => {}
        PollAction::Spin => std::hint::spin_loop(),
        PollAction::Yield => std::thread::yield_now(),
    }
}

#[cold]
fn flush_pending_polls(
    array: usize,
    index: u32,
    batch: u32,
    global_polls: &AtomicU64,
    unsubmitted: &AtomicI64,
    reads_done: &AtomicU64,
) {
    let prev = global_polls.fetch_add(u64::from(batch), Ordering::Relaxed);
    let next = prev + u64::from(batch);
    let prev_p2 = if prev == 0 { 0 } else { 1u64 << (63 - prev.leading_zeros()) };
    let next_p2 = 1u64 << (63 - next.leading_zeros());
    if next_p2 > prev_p2 && next_p2 >= u64::from(POLL_FLUSH_BATCH) {
        tracing::info!(
            polls = next,
            array = format_args!("{array:#x}"),
            index,
            unsubmitted = unsubmitted.load(Ordering::Relaxed),
            reads = reads_done.load(Ordering::Relaxed),
            "dstorage(portable): a status is polled while still pending"
        );
    }
}

/// Resets the caller thread's consecutive `E_PENDING` streak once a status completes.
#[inline]
pub(super) fn note_poll_complete() {
    TLS_PENDING_STREAK.with(|cell| {
        if cell.get() != 0 {
            cell.set(0);
        }
    });
}

// ---- Off-thread coalesced page-cache drop queue -----------------------------

/// Keeps an `Instance<DStorageFile>` alive across the drop queue via its COM refcount,
/// avoiding a `dup()` / `try_clone()` syscall on every DirectStorage read.
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
pub(super) struct ComFileRef(*mut Instance<DStorageFile>);

// SAFETY: `DStorageFile` holds a shared `std::fs::File`, immutable `path`, and thread-safe
// `DirectFile`. Holding a COM refcount guarantees the allocation stays live until `Drop`.
unsafe impl Send for ComFileRef {}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
impl ComFileRef {
    /// Takes an owning reference to `source`.
    ///
    /// # Safety
    /// `source` must point to a live `Instance<DStorageFile>` handed out by this module.
    unsafe fn acquire(source: *const c_void) -> Self {
        let ptr = source.cast_mut().cast::<Instance<DStorageFile>>();
        add_ref_instance(ptr);
        Self(ptr)
    }

    #[inline]
    fn file(&self) -> &std::fs::File {
        // SAFETY: kept alive by our COM reference until `Drop`.
        unsafe { &(*self.0).state.file }
    }
}

impl Drop for ComFileRef {
    fn drop(&mut self) {
        release_instance(self.0);
    }
}

/// A pending page-cache drop range `(key, [start, end))` paired with its owning handle.
pub(super) struct DropEntry<F> {
    pub(super) key: usize,
    pub(super) file: F,
    pub(super) start: u64,
    pub(super) end: u64,
}

/// Merges overlapping or touching ranges sharing the same `key` (never merges across a gap).
/// Invokes `advise(&first.file, first.start, merged_end - first.start)` once per merged run
/// and returns `(advised_count, merged_count)`.
pub(super) fn merge_and_advise<F>(
    mut batch: Vec<DropEntry<F>>,
    mut advise: impl FnMut(&F, u64, u64),
) -> (usize, usize) {
    if batch.is_empty() {
        return (0, 0);
    }
    batch.sort_unstable_by_key(|e| (e.key, e.start));
    let mut advised = 0usize;
    let mut merged = 0usize;
    let mut iter = batch.into_iter().peekable();
    while let Some(first) = iter.next() {
        let mut end = first.end;
        while let Some(next) = iter.next_if(|n| n.key == first.key && n.start <= end) {
            end = end.max(next.end);
            merged += 1;
            drop(next);
        }
        let len = end.saturating_sub(first.start);
        if len > 0 {
            advise(&first.file, first.start, len);
            advised += 1;
        }
        drop(first);
    }
    (advised, merged)
}

struct DropState<F> {
    pending: Vec<DropEntry<F>>,
    pending_bytes: u64,
    since: Option<Instant>,
    held_ranges: usize,
    held_bytes: u64,
    closing: bool,
    flush_target: u64,
    flush_done: u64,
}

impl<F> Default for DropState<F> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            pending_bytes: 0,
            since: None,
            held_ranges: 0,
            held_bytes: 0,
            closing: false,
            flush_target: 0,
            flush_done: 0,
        }
    }
}

impl<F> DropState<F> {
    fn fits(&self, len: u64, max_ranges: usize, max_bytes: u64) -> bool {
        self.held_ranges == 0
            || (self.held_ranges < max_ranges && self.held_bytes.saturating_add(len) <= max_bytes)
    }

    fn due(&self, flush_ranges: usize, flush_bytes: u64) -> bool {
        self.pending.len() >= flush_ranges || self.pending_bytes >= flush_bytes
    }
}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
pub(super) struct DropQueue<F: Send + 'static> {
    state: Mutex<DropState<F>>,
    wake: Condvar,
    flushed: Condvar,
    delay: Duration,
    max_ranges: usize,
    flush_ranges: usize,
    max_bytes: u64,
    flush_bytes: u64,
    worker: Mutex<Option<JoinHandle<()>>>,
}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
impl<F: Send + 'static> DropQueue<F> {
    #[cfg(test)]
    pub(super) fn spawn_arc(
        delay: Duration,
        max_ranges: usize,
        max_bytes: u64,
        advise: impl Fn(&F, u64, u64) + Send + Sync + 'static,
    ) -> std::io::Result<std::sync::Arc<Self>> {
        let shared = std::sync::Arc::new(Self {
            state: Mutex::new(DropState::default()),
            wake: Condvar::new(),
            flushed: Condvar::new(),
            delay,
            max_ranges,
            flush_ranges: (max_ranges / 2).max(1),
            max_bytes,
            flush_bytes: (max_bytes / 2).max(1),
            worker: Mutex::new(None),
        });
        let worker_ref = std::sync::Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("dstorage-drop-test".into())
            .spawn(move || worker_ref.run(advise))?;
        *shared.worker.lock() = Some(handle);
        Ok(shared)
    }

    #[cfg(test)]
    pub(super) fn shutdown(&self) {
        {
            let mut s = self.state.lock();
            s.closing = true;
            self.wake.notify_all();
        }
        if let Some(handle) = self.worker.lock().take() {
            let _ = handle.join();
        }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn spawn_leaked(
        delay: Duration,
        max_ranges: usize,
        max_bytes: u64,
        advise: impl Fn(&F, u64, u64) + Send + Sync + 'static,
    ) -> Option<&'static Self> {
        let queue: &'static Self = Box::leak(Box::new(Self {
            state: Mutex::new(DropState::default()),
            wake: Condvar::new(),
            flushed: Condvar::new(),
            delay,
            max_ranges,
            flush_ranges: (max_ranges / 2).max(1),
            max_bytes,
            flush_bytes: (max_bytes / 2).max(1),
            worker: Mutex::new(None),
        }));
        let handle = std::thread::Builder::new()
            .name("dstorage-drop".into())
            .spawn(move || {
                crate::roles::apply(crate::roles::Role::Background);
                queue.run(advise);
            })
            .inspect_err(|e| tracing::warn!(%e, "dstorage(portable): failed to spawn dstorage-drop worker"))
            .ok()?;
        *queue.worker.lock() = Some(handle);
        Some(queue)
    }

    /// Enqueues `[start, start + len)` without blocking on `fadvise64`.
    /// Returns `false` if the queue is full (clean pages remain reclaimable in page cache).
    pub(super) fn offer(&self, key: usize, start: u64, len: u64, make_file: impl FnOnce() -> F) -> bool {
        if len == 0 {
            return false;
        }
        let end = start.saturating_add(len);
        let len = end - start;
        {
            let mut s = self.state.lock();
            if s.closing || !s.fits(len, self.max_ranges, self.max_bytes) {
                drop(s);
                DROPS_FULL_SKIPS.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            s.held_ranges += 1;
            s.held_bytes += len;
        }
        // Acquire handle outside the mutex.
        let file = make_file();
        DROPS_QUEUED.fetch_add(1, Ordering::Relaxed);
        let mut s = self.state.lock();
        s.pending.push(DropEntry { key, file, start, end });
        s.pending_bytes += len;
        let first = s.since.is_none();
        if first {
            s.since = Some(Instant::now());
        }
        let wake = first || s.due(self.flush_ranges, self.flush_bytes);
        drop(s);
        if wake {
            self.wake.notify_one();
        }
        true
    }

    fn run(&self, advise: impl Fn(&F, u64, u64)) {
        loop {
            let (batch, count, bytes, target) = {
                let mut s = self.state.lock();
                loop {
                    if !s.pending.is_empty() {
                        let force = s.closing || s.flush_done < s.flush_target;
                        let since = s.since.unwrap_or_else(Instant::now);
                        let deadline = since + self.delay;
                        if force || s.due(self.flush_ranges, self.flush_bytes) || Instant::now() >= deadline {
                            let pending = std::mem::take(&mut s.pending);
                            let count = pending.len();
                            let bytes = s.pending_bytes;
                            s.pending_bytes = 0;
                            s.since = None;
                            break (pending, count, bytes, s.flush_target);
                        }
                        let _ = self.wake.wait_until(&mut s, deadline);
                        continue;
                    }
                    if s.flush_done < s.flush_target {
                        s.flush_done = s.flush_target;
                        self.flushed.notify_all();
                    }
                    if s.closing {
                        return;
                    }
                    self.wake.wait(&mut s);
                }
            };
            let (advised, merged) = merge_and_advise(batch, |f, off, len| advise(f, off, len));
            DROPS_ADVISED.fetch_add(advised as u64, Ordering::Relaxed);
            DROPS_MERGED.fetch_add(merged as u64, Ordering::Relaxed);
            let mut s = self.state.lock();
            s.held_ranges -= count;
            s.held_bytes -= bytes;
            if s.flush_done < target {
                s.flush_done = target;
                self.flushed.notify_all();
            }
        }
    }

    #[cfg(test)]
    pub(super) fn flush(&self) {
        let mut s = self.state.lock();
        if s.closing {
            return;
        }
        s.flush_target += 1;
        let target = s.flush_target;
        self.wake.notify_all();
        while s.flush_done < target && !s.closing {
            self.flushed.wait(&mut s);
        }
    }
}

#[cfg(target_os = "linux")]
fn global_drop_queue() -> Option<&'static DropQueue<ComFileRef>> {
    static QUEUE: OnceLock<Option<&'static DropQueue<ComFileRef>>> = OnceLock::new();
    *QUEUE.get_or_init(|| {
        DropQueue::spawn_leaked(DROP_DELAY, DROP_MAX_RANGES, DROP_MAX_BYTES, |file_ref: &ComFileRef, off, len| {
            victory_core::pagecache::drop_range_pressed(file_ref.file(), off, len);
        })
    })
}

/// Drops `[offset, offset + len)` from the OS page cache.
/// - When `FAST_V2` is ON and `source` is a COM `DStorageFile` pointer on Linux: enqueues onto the
///   background `dstorage-drop` thread (non-blocking, coalesced, zero `dup`/`fadvise64` on worker).
/// - When `FAST_V2` is OFF: calls `victory_core::pagecache::drop_range_pressed` unchanged.
#[inline]
pub(super) fn maybe_drop_range(source: Option<*const c_void>, file: &DStorageFile, offset: u64, len: u64) {
    if len == 0 {
        return;
    }
    if enabled() {
        #[cfg(target_os = "linux")]
        {
            if !victory_core::pagecache::enabled() {
                return;
            }
            if let Some(src) = source
                && let Some(q) = global_drop_queue()
            {
                let key = src as usize;
                // SAFETY: caller borrows `file` from the live COM object at `src`.
                q.offer(key, offset, len, || unsafe { ComFileRef::acquire(src) });
            }
            return;
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (source, file, offset, len);
            return;
        }
    }
    victory_core::pagecache::drop_range_pressed(&file.file, offset, len);
}

#[cfg(test)]
#[path = "portable_fast_v2_tests.rs"]
mod tests;
