//! SoA bucket storage and Blood AVX2 `u64x4` scan bridge for `crate::hazard`.
//!
//! Enabled by default (`VICTORY_BLOOD_HAZARD_SCAN=0` falls back to safe Rust SoA scanning).

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use smallvec::SmallVec;

static BLOOD_HAZARD_STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the Blood AVX2 `u64x4` hazard overlap scanner is enabled (default on;
/// `VICTORY_BLOOD_HAZARD_SCAN=0` selects the safe Rust SoA loop).
#[inline]
pub(crate) fn enabled() -> bool {
    match BLOOD_HAZARD_STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => enabled_cold(),
    }
}

#[cold]
fn enabled_cold() -> bool {
    let on = std::env::var_os("VICTORY_BLOOD_HAZARD_SCAN").is_none_or(|v| v != "0");
    if on {
        let _ = victory_blood::hazard_scan::anchor();
    }
    BLOOD_HAZARD_STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Structure-of-arrays bucket list (24 B/entry, identical to `Vec<(usize, u64, u64)>`) so AVX2
/// `u64x4` interval scans load contiguous keys/starts/ends with zero shuffle or duplication.
#[derive(Default)]
pub(crate) struct BucketList {
    keys: Vec<u64>,
    starts: Vec<u64>,
    ends: Vec<u64>,
}

impl BucketList {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[inline]
    pub(crate) fn push(&mut self, key: usize, start: u64, end: u64) {
        self.keys.push(key as u64);
        self.starts.push(start);
        self.ends.push(end);
    }

    pub(crate) fn retain_not(&mut self, key: usize, start: u64, end: u64) {
        let k = key as u64;
        let mut i = 0;
        while i < self.keys.len() {
            if self.keys[i] == k && self.starts[i] == start && self.ends[i] == end {
                self.keys.swap_remove(i);
                self.starts.swap_remove(i);
                self.ends.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    #[inline]
    pub(crate) fn has_overlap(&self, exclude_key: usize, start: u64, end: u64) -> bool {
        let ex = exclude_key as u64;
        let n = self.keys.len();
        if n >= 4 && enabled() {
            return victory_blood::hazard_scan::has_overlap(
                &self.keys,
                &self.starts,
                &self.ends,
                ex,
                start,
                end,
            );
        }
        (0..n).any(|i| self.keys[i] != ex && self.starts[i] < end && self.ends[i] > start)
    }

    pub(crate) fn collect_overlaps(
        &self,
        exclude_key: usize,
        start: u64,
        end: u64,
        out: &mut SmallVec<[usize; 8]>,
    ) {
        let ex = exclude_key as u64;
        if self.keys.len() >= 4 && enabled() {
            let mut tmp = [0u64; 16];
            let count = victory_blood::hazard_scan::collect_overlaps(
                &self.keys,
                &self.starts,
                &self.ends,
                ex,
                start,
                end,
                &mut tmp,
            );
            if count <= tmp.len() {
                for &k in &tmp[..count] {
                    out.push(k as usize);
                }
                return;
            }
            let mut big = vec![0u64; count];
            let filled = victory_blood::hazard_scan::collect_overlaps(
                &self.keys,
                &self.starts,
                &self.ends,
                ex,
                start,
                end,
                &mut big,
            );
            for &k in &big[..filled.min(big.len())] {
                out.push(k as usize);
            }
            return;
        }
        for i in 0..self.keys.len() {
            if self.keys[i] != ex && self.starts[i] < end && self.ends[i] > start {
                out.push(self.keys[i] as usize);
            }
        }
    }
}
