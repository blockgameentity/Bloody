//! How long the title waited for its submissions, and where the time between the reads went.
//!
//! `portable_reads` sums what the workers do; a submission can take far longer than its share of
//! that, because the title submits the next batch of a queue only when the one before completed.
//! These say how long: from `Submit` to the status (a histogram), how long any queue had work, and
//! inside a submission the time before its first read began and after its last one ended.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::Mutex;

/// Two buckets an octave of microseconds, up to ~16 s.
const BUCKETS: usize = 48;
static LATENCY: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static LATENCY_MAX_US: AtomicU64 = AtomicU64::new(0);
/// Reading a submission's files before any of it is decoded (0 with the pipe).
static FETCH_NS: AtomicU64 = AtomicU64::new(0);
static START_NS: AtomicU64 = AtomicU64::new(0);
static TAIL_NS: AtomicU64 = AtomicU64::new(0);
/// Whole reads on the workers: `read + decode + write` and what those leave out.
static WORK_NS: AtomicU64 = AtomicU64::new(0);
static BUSY: Mutex<(u32, Option<Instant>, u64)> = Mutex::new((0, None, 0));

fn bucket(us: u64) -> usize {
    let us = us.max(1);
    let octave = us.ilog2() as usize;
    let half = octave > 0 && us >> (octave - 1) & 1 == 1;
    (octave * 2 + usize::from(half)).min(BUCKETS - 1)
}

/// The first value past `bucket`, in microseconds.
fn edge(bucket: usize) -> u64 {
    let base = 1u64 << (bucket / 2);
    if bucket % 2 == 1 { base * 2 } else { base + base.div_ceil(2) }
}

/// A submission handed over at `queued` has stored its status.
pub(super) fn completed(queued: Instant) {
    let us = queued.elapsed().as_micros() as u64;
    LATENCY[bucket(us)].fetch_add(1, Relaxed);
    LATENCY_MAX_US.fetch_max(us, Relaxed);
}

/// While one lives, a queue has work.
pub(super) struct Busy(());

pub(super) fn busy() -> Busy {
    let mut b = BUSY.lock();
    if b.0 == 0 {
        b.1 = Some(Instant::now());
    }
    b.0 += 1;
    Busy(())
}

impl Drop for Busy {
    fn drop(&mut self) {
        let mut b = BUSY.lock();
        b.0 -= 1;
        if b.0 == 0
            && let Some(since) = b.1.take()
        {
            b.2 += since.elapsed().as_nanos() as u64;
        }
    }
}

pub(super) fn fetched(since: Instant) {
    FETCH_NS.fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
}

/// When the first read of one submission began and its last one ended.
pub(super) struct Marks {
    base: Instant,
    first: AtomicU64,
    last: AtomicU64,
}

impl Marks {
    pub(super) fn new() -> Self {
        Self { base: Instant::now(), first: AtomicU64::new(u64::MAX), last: AtomicU64::new(0) }
    }

    fn now(&self) -> u64 {
        self.base.elapsed().as_nanos() as u64
    }

    /// Runs one piece of the submission's work.
    pub(super) fn around<R>(&self, work: impl FnOnce() -> R) -> R {
        let began = self.now();
        self.first.fetch_min(began, Relaxed);
        let out = work();
        let ended = self.now();
        self.last.fetch_max(ended, Relaxed);
        WORK_NS.fetch_add(ended - began, Relaxed);
        out
    }

    /// The submitting thread has the results.
    pub(super) fn close(&self) {
        let first = self.first.load(Relaxed);
        if first != u64::MAX {
            START_NS.fetch_add(first, Relaxed);
            TAIL_NS.fetch_add(self.now().saturating_sub(self.last.load(Relaxed)), Relaxed);
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Totals {
    pub(super) p50_us: u64,
    pub(super) p90_us: u64,
    pub(super) p99_us: u64,
    pub(super) max_us: u64,
    pub(super) busy_ms: u64,
    pub(super) fetch_ms: u64,
    pub(super) start_ms: u64,
    pub(super) tail_ms: u64,
    pub(super) work_ms: u64,
}

pub(super) fn totals() -> Totals {
    let counts: Vec<u64> = LATENCY.iter().map(|c| c.load(Relaxed)).collect();
    let ms = |c: &AtomicU64| c.load(Relaxed) / 1_000_000;
    let max_us = LATENCY_MAX_US.load(Relaxed);
    let at = |p: u64| percentile(&counts, p).min(max_us);
    let busy_ns = {
        let b = BUSY.lock();
        b.2 + b.1.map_or(0, |since| since.elapsed().as_nanos() as u64)
    };
    Totals {
        p50_us: at(50),
        p90_us: at(90),
        p99_us: at(99),
        max_us,
        busy_ms: busy_ns / 1_000_000,
        fetch_ms: ms(&FETCH_NS),
        start_ms: ms(&START_NS),
        tail_ms: ms(&TAIL_NS),
        work_ms: ms(&WORK_NS),
    }
}

/// The upper edge of the bucket that holds the `p`th percentile.
fn percentile(counts: &[u64], p: u64) -> u64 {
    let total: u64 = counts.iter().sum();
    let mut left = (total * p).div_ceil(100);
    for (i, &n) in counts.iter().enumerate() {
        if n > 0 && left <= n {
            return edge(i);
        }
        left -= n;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_value_lies_under_the_edge_of_its_bucket() {
        for us in (1..5000).chain([1 << 20, (1 << 20) + (1 << 19), (3 << 20) - 1]) {
            let b = bucket(us);
            assert!(us < edge(b).max(2), "{us} in {b}");
            assert!(b == 0 || us >= edge(b - 1) || us < 3, "{us} in {b}");
        }
    }

    #[test]
    fn percentiles_name_the_bucket_that_holds_them() {
        let mut counts = [0u64; BUCKETS];
        assert_eq!(percentile(&counts, 50), 0);
        counts[bucket(100)] = 90;
        counts[bucket(9000)] = 10;
        assert_eq!(percentile(&counts, 50), edge(bucket(100)));
        assert_eq!(percentile(&counts, 90), edge(bucket(100)));
        assert_eq!(percentile(&counts, 91), edge(bucket(9000)));
    }

    #[test]
    fn overlapping_queues_count_as_one_stretch() {
        let (a, b) = (busy(), busy());
        std::thread::sleep(std::time::Duration::from_millis(3));
        drop(a);
        assert!(BUSY.lock().0 >= 1);
        drop(b);
        assert!(totals().busy_ms >= 2);
    }
}
