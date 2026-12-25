//! A counter many threads bump on every call of a hot hook, kept off one shared cache line.
//!
//! A plain `static AtomicU64` that the five Subrender job threads each `fetch_add` per descriptor
//! written ping-pongs its line between cores (62 ns a call on five threads against ~2 ns on one;
//! `descriptor::hooks_bench`). Each thread here adds to a line of its own and a read sums them.
//! The total is what the one counter would show; reads are for reports.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const SHARDS: usize = Sharded::SHARDS;

#[repr(align(64))]
struct Line(AtomicU64);

pub(crate) struct Sharded([Line; SHARDS]);

static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static MINE: usize = NEXT.fetch_add(1, Relaxed) % SHARDS;
}

impl Sharded {
    /// Lines a counter has; [`Self::shard_index`] is below it.
    pub(crate) const SHARDS: usize = 16;

    pub(crate) const fn new() -> Self {
        Self([const { Line(AtomicU64::new(0)) }; SHARDS])
    }

    #[inline]
    pub(crate) fn shard_index() -> usize {
        // `try_with`: a thread being torn down uses shard 0 rather than panicking.
        MINE.try_with(|m| *m).unwrap_or(0)
    }

    #[inline]
    pub(crate) fn add_at(&self, at: usize, n: u64) {
        self.0[at].0.fetch_add(n, Relaxed);
    }

    #[inline]
    pub(crate) fn add(&self, n: u64) {
        self.add_at(Self::shard_index(), n);
    }

    #[allow(dead_code)]
    pub(crate) fn get(&self) -> u64 {
        self.0.iter().map(|l| l.0.load(Relaxed)).sum()
    }

    pub(crate) fn take(&self) -> u64 {
        self.0.iter().map(|l| l.0.swap(0, Relaxed)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_total_is_every_threads_sum() {
        static C: Sharded = Sharded::new();
        let threads: Vec<_> = (0..20).map(|_| std::thread::spawn(|| (0..1000).for_each(|_| C.add(3)))).collect();
        threads.into_iter().for_each(|t| t.join().unwrap());
        assert_eq!(C.get(), 20 * 1000 * 3);
    }
}
