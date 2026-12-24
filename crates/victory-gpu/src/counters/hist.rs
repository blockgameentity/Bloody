//! A fixed-bucket histogram of durations, lock-free: `fetch_add`s, or plain
//! stores when one thread writes it.
//!
//! Buckets are logarithmic with 8 steps per octave (about 12 % wide), so a
//! percentile read back is within that of the sample. Values are nanoseconds;
//! values below 8 get a bucket each.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Sub-buckets per octave, as a power of two.
const SUB_BITS: u32 = 3;
const SUB: u64 = 1 << SUB_BITS;
/// Enough for any `u64`: the octave of bit 63 is `(63 - SUB_BITS + 1) * SUB`.
pub const BUCKETS: usize = ((64 - SUB_BITS as usize) * SUB as usize) + SUB as usize;

pub struct Hist {
    buckets: [AtomicU64; BUCKETS],
    count: AtomicU64,
    sum: AtomicU64,
    max: AtomicU64,
}

/// The bucket a value falls in.
pub fn bucket_of(v: u64) -> usize {
    if v < SUB {
        return v as usize;
    }
    let top = 63 - v.leading_zeros();
    let sub = (v >> (top - SUB_BITS)) & (SUB - 1);
    ((top - SUB_BITS + 1) as u64 * SUB + sub) as usize
}

/// The smallest value in a bucket.
pub fn bucket_floor(b: usize) -> u64 {
    let b = b as u64;
    if b < SUB {
        return b;
    }
    let octave = b / SUB - 1 + SUB_BITS as u64;
    (1u64 << octave) | ((b % SUB) << (octave - SUB_BITS as u64))
}

impl Hist {
    pub const fn new() -> Hist {
        Hist {
            buckets: [const { AtomicU64::new(0) }; BUCKETS],
            count: AtomicU64::new(0),
            sum: AtomicU64::new(0),
            max: AtomicU64::new(0),
        }
    }

    pub fn record(&self, v: u64) {
        self.buckets[bucket_of(v)].fetch_add(1, Relaxed);
        self.count.fetch_add(1, Relaxed);
        self.sum.fetch_add(v, Relaxed);
        self.max.fetch_max(v, Relaxed);
    }

    /// [`Self::record`] for a histogram only the calling thread writes: plain
    /// loads and stores, no locked instruction. Readers see each field whole.
    pub(super) fn record_owned(&self, v: u64) {
        let add = |a: &AtomicU64, n: u64| a.store(a.load(Relaxed).wrapping_add(n), Relaxed);
        add(&self.buckets[bucket_of(v)], 1);
        add(&self.count, 1);
        add(&self.sum, v);
        if v > self.max.load(Relaxed) {
            self.max.store(v, Relaxed);
        }
    }

    pub fn count(&self) -> u64 {
        self.count.load(Relaxed)
    }

    /// Adds this histogram's samples to `into`.
    pub fn merge_into(&self, into: &mut Summary) {
        for (i, b) in self.buckets.iter().enumerate() {
            into.buckets[i] += b.load(Relaxed);
        }
        into.count += self.count.load(Relaxed);
        into.sum += self.sum.load(Relaxed);
        into.max = into.max.max(self.max.load(Relaxed));
    }
}

/// A plain copy of one or several histograms, to read percentiles from.
pub struct Summary {
    buckets: Vec<u64>,
    pub count: u64,
    pub sum: u64,
    pub max: u64,
}

impl Summary {
    pub fn new() -> Summary {
        Summary { buckets: vec![0; BUCKETS], count: 0, sum: 0, max: 0 }
    }

    /// The value below which `permille / 1000` of the samples lie (the floor of
    /// the bucket holding that sample, never above the maximum).
    pub fn percentile(&self, permille: u64) -> u64 {
        if self.count == 0 {
            return 0;
        }
        let want = (self.count * permille).div_ceil(1000).max(1);
        let mut seen = 0;
        for (i, n) in self.buckets.iter().enumerate() {
            seen += n;
            if seen >= want {
                return bucket_floor(i).min(self.max);
            }
        }
        self.max
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_are_monotone_and_floors_invert_them() {
        let _serial = crate::test_serial::lock();
        let mut last = 0;
        for v in (0..5000u64).chain([1 << 20, (1 << 20) + 1, u64::MAX / 3, u64::MAX]) {
            let b = bucket_of(v);
            assert!(b < BUCKETS, "{v} -> {b}");
            if v < 5000 {
                assert!(b >= last, "monotone at {v}");
                last = b;
            }
            let floor = bucket_floor(b);
            assert!(floor <= v, "floor {floor} of bucket {b} is above {v}");
            assert_eq!(bucket_of(floor), b, "the floor is in its own bucket");
            // Within 12.5 % of the value (8 steps per octave).
            assert!(v - floor <= v / 8 + 1, "{v} vs floor {floor}");
        }
    }

    #[test]
    fn percentiles_of_a_known_set() {
        let _serial = crate::test_serial::lock();
        let h = Hist::new();
        for v in 1..=1000u64 {
            h.record(v * 1000);
        }
        let mut s = Summary::new();
        h.merge_into(&mut s);
        assert_eq!((s.count, s.sum, s.max), (1000, 500_500_000, 1_000_000));
        let p50 = s.percentile(500);
        let p99 = s.percentile(990);
        assert!((437_000..=500_000).contains(&p50), "p50 {p50}");
        assert!((866_000..=990_000).contains(&p99), "p99 {p99}");
        assert!(s.percentile(1000) <= s.max);
    }

    #[test]
    fn an_empty_histogram_reads_zero() {
        let _serial = crate::test_serial::lock();
        let s = Summary::new();
        assert_eq!((s.percentile(500), s.percentile(990)), (0, 0));
    }
}
