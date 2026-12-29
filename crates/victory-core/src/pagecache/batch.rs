//! Cache drops on one `cache-drop` thread (`VICTORY_DROP_BATCH=1`, off by default; on with
//! `VICTORY_DSTORAGE_PIPE=1` unless it says `0`).
//!
//! A run makes over 100k `POSIX_FADV_DONTNEED` calls, many of a few KiB, on the threads that read the data. When a
//! page it should drop still sits in a CPU's LRU batch, the kernel drains the batches of every CPU and waits for
//! them (threads were sampled in `__lru_add_drain_all`). Here the reader only queues the range; the worker takes
//! what is pending every [`DELAY`] (sooner past [`FLUSH_RANGES`] / [`FLUSH_BYTES`]), merges ranges of one file that
//! overlap or touch (never across a gap: those bytes may be wanted) and advises once per merged range.
//!
//! The queue owns an open [`File`] per range, so a descriptor number can not be reused under it. It holds at most
//! [`MAX_RANGES`] / [`MAX_BYTES`], the ranges the worker is on included. An offer past that is refused and counted:
//! the pages stay in the cache (clean, reclaimable). Data read again before its drop costs one more disk read.

use std::fs::File;
use std::io;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

/// The longest a range waits for others to merge with.
const DELAY: Duration = Duration::from_millis(100);
/// Tighter wait under `VICTORY_RECLAIM_ZERO` so read-once pages exit cache promptly.
const DELAY_ZERO: Duration = Duration::from_millis(25);
/// Pending ranges / bytes that wake the worker before [`DELAY`]: half the limits, so offers fit while it works.
const FLUSH_RANGES: usize = MAX_RANGES / 2;
const FLUSH_BYTES: u64 = MAX_BYTES / 2;
const FLUSH_BYTES_ZERO: u64 = MAX_BYTES_ZERO / 2;
/// The most the queue holds: one descriptor each, so it stays well under a 1024 descriptor limit.
const MAX_RANGES: usize = 256;
/// The most bytes it holds. A larger single range is taken only while nothing else is held.
const MAX_BYTES: u64 = 64 << 20;
/// Tighter pending byte cap under `VICTORY_RECLAIM_ZERO`.
const MAX_BYTES_ZERO: u64 = 16 << 20;

/// Tunable flush/cap bounds for [`Queue`] (default vs `VICTORY_RECLAIM_ZERO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BatchLimits {
    delay: Duration,
    max_bytes: u64,
    flush_bytes: u64,
}

impl BatchLimits {
    const fn default_limits() -> Self {
        Self { delay: DELAY, max_bytes: MAX_BYTES, flush_bytes: FLUSH_BYTES }
    }

    const fn reclaim_zero() -> Self {
        Self { delay: DELAY_ZERO, max_bytes: MAX_BYTES_ZERO, flush_bytes: FLUSH_BYTES_ZERO }
    }

    const fn for_mode(reclaim_zero: bool) -> Self {
        if reclaim_zero { Self::reclaim_zero() } else { Self::default_limits() }
    }
}

struct Range {
    file: File,
    start: u64,
    end: u64,
}

#[derive(Default)]
struct State {
    pending: Vec<Range>,
    pending_bytes: u64,
    /// When the oldest pending range came in (`None` = nothing pending).
    since: Option<Instant>,
    /// Reserved, pending and being advised.
    held_ranges: usize,
    held_bytes: u64,
}

impl State {
    fn fits(&self, len: u64, max_bytes: u64) -> bool {
        self.held_ranges == 0 || (self.held_ranges < MAX_RANGES && self.held_bytes.saturating_add(len) <= max_bytes)
    }

    fn due(&self, flush_bytes: u64) -> bool {
        self.pending.len() >= FLUSH_RANGES || self.pending_bytes >= flush_bytes
    }
}

#[derive(Default)]
struct Stats {
    ranges_in: AtomicU64,
    bytes_in: AtomicU64,
    full_skips: AtomicU64,
    full_skip_bytes: AtomicU64,
    clone_fails: AtomicU64,
    /// Ranges that went out as part of another's call: `ranges_in` = `advises` + `merged` + still pending.
    merged: AtomicU64,
    advises: AtomicU64,
    advise_us: AtomicU64,
    advise_max_us: AtomicU64,
    held_max_bytes: AtomicU64,
}

pub(super) struct Queue {
    state: Mutex<State>,
    wake: Condvar,
    limits: BatchLimits,
    stats: Stats,
}

impl Default for Queue {
    fn default() -> Self {
        Self::with_limits(BatchLimits::default_limits())
    }
}

impl Queue {
    fn with_limits(limits: BatchLimits) -> Self {
        Self { state: Mutex::new(State::default()), wake: Condvar::new(), limits, stats: Stats::default() }
    }

    /// Queues `[start, start + len)` of the file `open` gives. `false` = not queued (empty, full, or `open`
    /// failed); it never waits for room, and `open` runs only when there is room.
    pub(super) fn offer(&self, start: u64, len: u64, open: impl FnOnce() -> io::Result<File>) -> bool {
        if len == 0 {
            return false;
        }
        let end = start.saturating_add(len);
        let len = end - start;
        {
            let mut s = self.state.lock();
            if !s.fits(len, self.limits.max_bytes) {
                drop(s);
                self.stats.full_skips.fetch_add(1, Relaxed);
                self.stats.full_skip_bytes.fetch_add(len, Relaxed);
                return false;
            }
            s.held_ranges += 1;
            s.held_bytes += len;
            self.stats.held_max_bytes.fetch_max(s.held_bytes, Relaxed);
        }
        // Outside the lock: duplicating a descriptor can wait for the process's descriptor table to grow.
        let Ok(file) = open() else {
            self.release(1, len);
            self.stats.clone_fails.fetch_add(1, Relaxed);
            return false;
        };
        self.stats.ranges_in.fetch_add(1, Relaxed);
        self.stats.bytes_in.fetch_add(len, Relaxed);
        let mut s = self.state.lock();
        s.pending.push(Range { file, start, end });
        s.pending_bytes += len;
        let first = s.since.is_none();
        if first {
            s.since = Some(Instant::now());
        }
        let wake = first || s.due(self.limits.flush_bytes);
        drop(s);
        if wake {
            self.wake.notify_one();
        }
        true
    }

    fn release(&self, ranges: usize, bytes: u64) {
        let mut s = self.state.lock();
        s.held_ranges -= ranges;
        s.held_bytes -= bytes;
    }

    /// Takes what is pending; it stays held until [`Queue::advise`] is through with it.
    fn take(state: &mut State) -> Vec<Range> {
        state.since = None;
        state.pending_bytes = 0;
        std::mem::take(&mut state.pending)
    }

    /// Waits until a batch is due and takes it.
    fn next_batch(&self) -> Vec<Range> {
        let mut s = self.state.lock();
        loop {
            let Some(since) = s.since else {
                self.wake.wait(&mut s);
                continue;
            };
            let deadline = since + self.limits.delay;
            if s.due(self.limits.flush_bytes) || Instant::now() >= deadline {
                return Self::take(&mut s);
            }
            let _ = self.wake.wait_until(&mut s, deadline);
        }
    }

    /// Calls `drop_range(file, offset, len)` once per run of overlapping or touching ranges of one file.
    fn advise(&self, batch: Vec<Range>, drop_range: impl Fn(&File, u64, u64)) {
        // Every file is open here, so two entries with one (device, inode) are the same file.
        let mut keyed: Vec<_> = batch.into_iter().enumerate().map(|(i, r)| (file_key(&r.file, i), r)).collect();
        keyed.sort_by_key(|(key, r)| (*key, r.start));
        let mut ranges = keyed.into_iter().peekable();
        while let Some((key, first)) = ranges.next() {
            let (mut end, mut count, mut bytes) = (first.end, 1, first.end - first.start);
            while let Some((_, next)) = ranges.next_if(|(k, r)| *k == key && r.start <= end) {
                end = end.max(next.end);
                count += 1;
                bytes += next.end - next.start;
            }
            let began = Instant::now();
            drop_range(&first.file, first.start, end - first.start);
            let us = began.elapsed().as_micros() as u64;
            self.stats.advises.fetch_add(1, Relaxed);
            self.stats.merged.fetch_add(count as u64 - 1, Relaxed);
            self.stats.advise_us.fetch_add(us, Relaxed);
            self.stats.advise_max_us.fetch_max(us, Relaxed);
            // Close before the room is given back: held ranges bound the open descriptors.
            drop(first);
            self.release(count, bytes);
        }
    }

    fn run(&self, drop_range: impl Fn(&File, u64, u64)) {
        loop {
            let batch = self.next_batch();
            self.advise(batch, &drop_range);
        }
    }
}

/// Which file a descriptor shows: `(0, device, inode)`, or a key of its own (`index`) when that can not be read.
fn file_key(file: &File, index: usize) -> (u8, u64, u64) {
    #[cfg(unix)]
    if let Ok(meta) = file.metadata() {
        use std::os::unix::fs::MetadataExt as _;
        return (0, meta.dev(), meta.ino());
    }
    let _ = file;
    (1, index as u64, 0)
}

fn on(value: Option<&str>, pipe: bool) -> bool {
    value.map_or(pipe, |v| v.trim() == "1")
}

static QUEUE: OnceLock<Option<&'static Queue>> = OnceLock::new();

/// The queue with its worker running, or `None`: the caller drops on its own thread (the switch is off, drops
/// are off or do nothing on this platform, or the thread could not be started).
#[inline]
pub(super) fn queue() -> Option<&'static Queue> {
    *QUEUE.get_or_init(|| {
        let wanted = cfg!(all(unix, target_env = "gnu"))
            && super::enabled()
            && on(std::env::var("VICTORY_DROP_BATCH").ok().as_deref(), crate::helper_cpus::dstorage_pipe());
        if !wanted {
            return None;
        }
        let queue: &'static Queue = Box::leak(Box::new(Queue::with_limits(BatchLimits::for_mode(super::reclaim_zero()))));
        let worker = std::thread::Builder::new().name("cache-drop".into()).spawn(|| {
            crate::helper_cpus::place_dstorage_thread();
            queue.run(super::drop_range)
        });
        worker.is_ok().then_some(queue)
    })
}

/// `pagecache.batch.*`, only once the batching runs. The worker's calls are in `pagecache.drops` / `drop_bytes` too.
pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    let Some(Some(queue)) = QUEUE.get() else { return };
    let s = &queue.stats;
    for (name, value) in [
        ("ranges_in", &s.ranges_in),
        ("bytes_in", &s.bytes_in),
        ("full_skips", &s.full_skips),
        ("full_skip_bytes", &s.full_skip_bytes),
        ("clone_fails", &s.clone_fails),
        ("merged", &s.merged),
        ("advises", &s.advises),
        ("advise_us", &s.advise_us),
        ("advise_max_us", &s.advise_max_us),
        ("held_max_bytes", &s.held_max_bytes),
    ] {
        out.push((format!("pagecache.batch.{name}"), value.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "batch_tests.rs"]
mod tests;
