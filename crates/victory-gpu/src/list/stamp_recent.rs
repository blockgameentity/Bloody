//! Duplicate notes can linearize at an acquire load instead of taking the shard lock.
//! Each bucket belongs to one shard. Under that lock, invalidate before removing or
//! changing a mapping, and remember only after establishing it. Collisions only evict.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

const BUCKETS: usize = 8192;
pub(super) struct Versions([AtomicU64; BUCKETS]);
// Static TLS is charged against each pthread's stack. Two inline tables
// consumed 48 KiB of a 256 KiB guest stack before its 128 KiB probe.
pub(super) struct Recent(Box<[Cell<(u64, u64, u64)>]>);

impl Versions {
    pub(super) const fn new() -> Self {
        Self([const { AtomicU64::new(1) }; BUCKETS])
    }

    pub(super) fn invalidate(&self, bucket: usize) {
        self.0[bucket % BUCKETS].fetch_add(1, Ordering::Release);
    }

    pub(super) fn seen(&self, recent: &Recent, bucket: usize, key: u64, value: u64) -> bool {
        let (k, v, version) = recent.0[bucket % recent.0.len()].get();
        k == key && v == value && version == self.0[bucket % BUCKETS].load(Ordering::Acquire)
    }

    pub(super) fn remember(&self, recent: &Recent, bucket: usize, key: u64, value: u64) {
        let version = self.0[bucket % BUCKETS].load(Ordering::Relaxed);
        recent.0[bucket % recent.0.len()].set((key, value, version));
    }
}

impl Recent {
    pub(super) fn new() -> Self {
        Self(vec![Cell::new((0, 0, 0)); 1024].into_boxed_slice())
    }
}
