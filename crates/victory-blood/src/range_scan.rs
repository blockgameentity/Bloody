//! Zero-`setjmp`, branchless batch range-lookup backed by `blood/kernels/range_scan.blood`.
//!
//! Provides compact SoA sorted and 1-indexed Eytzinger layouts for fast amortized lookups over
//! `(base, end, dev_base)` spans (`readable_end`, `import_at`, `span_at`, `root_device_address`).

pub const RANGE_MISS: u64 = u64::MAX;

unsafe extern "C" {
    fn victory_blood_range_bsearch_batch(
        bases: *const u64,
        bases_len: usize,
        ends: *const u64,
        ends_len: usize,
        devs: *const u64,
        devs_len: usize,
        addrs: *const u64,
        addrs_len: usize,
        out_dev: *mut u64,
        out_dev_len: usize,
    ) -> u32;

    fn victory_blood_range_eytz_batch(
        e_bases: *const u64,
        e_bases_len: usize,
        e_ends: *const u64,
        e_ends_len: usize,
        e_devs: *const u64,
        e_devs_len: usize,
        n: u64,
        addrs: *const u64,
        addrs_len: usize,
        out_dev: *mut u64,
        out_dev_len: usize,
    ) -> u32;

    fn victory_blood_range_readable_eytz_batch(
        e_bases: *const u64,
        e_bases_len: usize,
        e_ends: *const u64,
        e_ends_len: usize,
        n: u64,
        addrs: *const u64,
        addrs_len: usize,
        out_end: *mut u64,
        out_end_len: usize,
    ) -> u32;

    fn victory_blood_range_cap_eytz_batch(
        e_bases: *const u64,
        e_bases_len: usize,
        e_ends: *const u64,
        e_ends_len: usize,
        n: u64,
        starts: *const u64,
        starts_len: usize,
        req_ends: *const u64,
        req_ends_len: usize,
        out_end: *mut u64,
        out_end_len: usize,
    ) -> u32;

    fn victory_blood_range_eytz_one(
        e_bases: *const u64,
        e_bases_len: usize,
        e_ends: *const u64,
        e_ends_len: usize,
        e_devs: *const u64,
        e_devs_len: usize,
        n: u64,
        addr: u64,
    ) -> u64;

    fn victory_blood_range_readable_eytz_one(
        e_bases: *const u64,
        e_bases_len: usize,
        e_ends: *const u64,
        e_ends_len: usize,
        n: u64,
        addr: u64,
    ) -> u64;

    fn victory_blood_range_cap_eytz_one(
        e_bases: *const u64,
        e_bases_len: usize,
        e_ends: *const u64,
        e_ends_len: usize,
        n: u64,
        start: u64,
        req_end: u64,
    ) -> u64;

    fn victory_blood_range_eytz_overlaps_one(
        e_bases: *const u64,
        e_bases_len: usize,
        e_ends: *const u64,
        e_ends_len: usize,
        n: u64,
        start: u64,
        end: u64,
    ) -> u32;

    fn victory_blood_range_eytz_span_one(
        e_bases: *const u64,
        e_bases_len: usize,
        e_ends: *const u64,
        e_ends_len: usize,
        n: u64,
        addr: u64,
        out_span: *mut u64,
        out_span_len: usize,
    ) -> u32;

    fn victory_blood_range_eytz_lookup_span_one(
        e_bases: *const u64,
        e_bases_len: usize,
        e_ends: *const u64,
        e_ends_len: usize,
        e_devs: *const u64,
        e_devs_len: usize,
        n: u64,
        addr: u64,
        out: *mut u64,
        out_len: usize,
    ) -> u32;

    fn victory_blood_range_scan_small_batch(
        bases: *const u64,
        bases_len: usize,
        ends: *const u64,
        ends_len: usize,
        devs: *const u64,
        devs_len: usize,
        addrs: *const u64,
        addrs_len: usize,
        out_dev: *mut u64,
        out_dev_len: usize,
    ) -> u32;

    fn victory_blood_eytz_build(
        spans: *const u64,
        spans_len: usize,
        n: u64,
        e_bases: *mut u64,
        e_bases_len: usize,
        e_ends: *mut u64,
        e_ends_len: usize,
    ) -> u32;
}

/// Flat sorted SoA arrays of disjoint ranges `(base, end, dev_base)`.
#[derive(Clone, Debug, Default)]
pub struct FlatRanges {
    pub bases: Vec<u64>,
    pub ends: Vec<u64>,
    pub devs: Vec<u64>,
}

impl FlatRanges {
    /// Builds from disjoint `(base, end, dev_base)` tuples (sorts by `base`).
    pub fn from_tuples(mut ranges: Vec<(u64, u64, u64)>) -> Self {
        ranges.sort_unstable_by_key(|r| r.0);
        let n = ranges.len();
        let mut bases = Vec::with_capacity(n);
        let mut ends = Vec::with_capacity(n);
        let mut devs = Vec::with_capacity(n);
        for (b, e, d) in ranges {
            bases.push(b);
            ends.push(e);
            devs.push(d);
        }
        Self { bases, ends, devs }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bases.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bases.is_empty()
    }

    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        (self.bases.len() + self.ends.len() + self.devs.len()) * std::mem::size_of::<u64>()
    }

    /// Resolves a batch of addresses using Blood branchless binary search.
    /// Writes `dev_base + (addr - base)` or [`RANGE_MISS`] into `out_dev`.
    #[inline]
    pub fn lookup_batch(&self, addrs: &[u64], out_dev: &mut [u64]) -> bool {
        if out_dev.len() < addrs.len() {
            return false;
        }
        // SAFETY: all slices are valid and live for the duration of the call.
        unsafe {
            victory_blood_range_bsearch_batch(
                self.bases.as_ptr(),
                self.bases.len(),
                self.ends.as_ptr(),
                self.ends.len(),
                self.devs.as_ptr(),
                self.devs.len(),
                addrs.as_ptr(),
                addrs.len(),
                out_dev.as_mut_ptr(),
                out_dev.len(),
            ) == 1
        }
    }

    /// Branchless linear scan over small arrays (e.g. <= 16 entries like `ROOT_LAST`).
    #[inline]
    pub fn scan_small_batch(&self, addrs: &[u64], out_dev: &mut [u64]) -> bool {
        if out_dev.len() < addrs.len() {
            return false;
        }
        // SAFETY: all slices are valid and live for the duration of the call.
        unsafe {
            victory_blood_range_scan_small_batch(
                self.bases.as_ptr(),
                self.bases.len(),
                self.ends.as_ptr(),
                self.ends.len(),
                self.devs.as_ptr(),
                self.devs.len(),
                addrs.as_ptr(),
                addrs.len(),
                out_dev.as_mut_ptr(),
                out_dev.len(),
            ) == 1
        }
    }
}

/// 1-indexed Eytzinger SoA layout of disjoint sorted ranges `(base, end, dev_base)`.
/// Slot 0 is a zero sentinel so branchless predecessor/lower-bound lookup avoids empty-slot branches.
#[derive(Clone, Debug, Default)]
pub struct EytzRanges {
    pub e_bases: Vec<u64>,
    pub e_ends: Vec<u64>,
    pub e_devs: Vec<u64>,
    pub n: usize,
}

impl EytzRanges {
    /// Builds from disjoint `(base, end, dev_base)` tuples (sorts by `base`).
    pub fn from_tuples(mut ranges: Vec<(u64, u64, u64)>) -> Self {
        ranges.sort_unstable_by_key(|r| r.0);
        let n = ranges.len();
        let mut e_bases = vec![0u64; n + 1];
        let mut e_ends = vec![0u64; n + 1];
        let mut e_devs = vec![0u64; n + 1];
        fn build(
            src: &[(u64, u64, u64)],
            k: usize,
            i: &mut usize,
            eb: &mut [u64],
            ee: &mut [u64],
            ed: &mut [u64],
        ) {
            if k <= src.len() {
                build(src, 2 * k, i, eb, ee, ed);
                let (b, e, d) = src[*i];
                eb[k] = b;
                ee[k] = e;
                ed[k] = d;
                *i += 1;
                build(src, 2 * k + 1, i, eb, ee, ed);
            }
        }
        let mut i = 0usize;
        build(&ranges, 1, &mut i, &mut e_bases, &mut e_ends, &mut e_devs);
        debug_assert_eq!(i, n);
        Self { e_bases, e_ends, e_devs, n }
    }

    /// Builds from disjoint `(base, end)` spans (`devs` left empty/unused for readable/cap/span queries).
    pub fn from_spans(mut spans: Vec<(u64, u64)>) -> Self {
        spans.sort_unstable_by_key(|r| r.0);
        Self::from_sorted_spans(&spans)
    }

    /// Builds directly from already-sorted, disjoint `(base, end)` spans with zero sort or copy.
    /// Uses Blood's iterative level-order builder (`victory_blood_eytz_build`) when tuple layout
    /// matches `[u64; 2]`.
    pub fn from_sorted_spans(spans: &[(u64, u64)]) -> Self {
        let n = spans.len();
        if n == 0 {
            return Self { e_bases: vec![0u64], e_ends: vec![0u64], e_devs: Vec::new(), n: 0 };
        }
        Self::from_sorted_spans_blood(spans)
    }

    /// Reference recursive Rust builder (baseline for benchmarks/fallback).
    pub fn from_sorted_spans_rust_rec(spans: &[(u64, u64)]) -> Self {
        let n = spans.len();
        let mut e_bases = vec![0u64; n + 1];
        let mut e_ends = vec![0u64; n + 1];
        fn build(
            src: &[(u64, u64)],
            k: usize,
            i: &mut usize,
            eb: &mut [u64],
            ee: &mut [u64],
        ) {
            if k <= src.len() {
                build(src, 2 * k, i, eb, ee);
                let (b, e) = src[*i];
                eb[k] = b;
                ee[k] = e;
                *i += 1;
                build(src, 2 * k + 1, i, eb, ee);
            }
        }
        let mut i = 0usize;
        build(spans, 1, &mut i, &mut e_bases, &mut e_ends);
        debug_assert_eq!(i, n);
        Self { e_bases, e_ends, e_devs: Vec::new(), n }
    }

    /// Iterative level-order Rust builder (baseline comparison).
    pub fn from_sorted_spans_rust_iter(spans: &[(u64, u64)]) -> Self {
        let n = spans.len();
        let mut e_bases = Vec::with_capacity(n + 1);
        let mut e_ends = Vec::with_capacity(n + 1);
        if n == 0 {
            e_bases.push(0);
            e_ends.push(0);
            return Self { e_bases, e_ends, e_devs: Vec::new(), n: 0 };
        }
        let eb: &mut [std::mem::MaybeUninit<u64>] = &mut e_bases.spare_capacity_mut()[..n + 1];
        let ee: &mut [std::mem::MaybeUninit<u64>] = &mut e_ends.spare_capacity_mut()[..n + 1];
        eb[0].write(0);
        ee[0].write(0);
        let fl = 63 - (n as u64).leading_zeros();
        let bot_start = 1usize << fl;
        let bottom = n + 1 - bot_start;
        for level in 0..fl {
            let count = 1usize << level;
            let h = fl - level;
            let stride = 1usize << h;
            let half = stride >> 1;
            let split = if bottom > half {
                ((bottom - half + stride - 1) >> h).min(count)
            } else {
                0
            };
            let mut i = stride - 1;
            for pos in 0..split {
                let (b, e) = spans[i];
                eb[count + pos].write(b);
                ee[count + pos].write(e);
                i += stride << 1;
            }
            let x = (split << h) + half;
            let mut i2 = x + bottom - 1;
            for pos in split..count {
                let (b, e) = spans[i2];
                eb[count + pos].write(b);
                ee[count + pos].write(e);
                i2 += stride;
            }
        }
        for pos in 0..bottom {
            let (b, e) = spans[pos << 1];
            eb[bot_start + pos].write(b);
            ee[bot_start + pos].write(e);
        }
        // SAFETY: slots `0..=n` were all initialized above.
        unsafe {
            e_bases.set_len(n + 1);
            e_ends.set_len(n + 1);
        }
        Self { e_bases, e_ends, e_devs: Vec::new(), n }
    }

    /// Iterative level-order Blood builder (`victory_blood_eytz_build`, zero-init skipped).
    pub fn from_sorted_spans_blood(spans: &[(u64, u64)]) -> Self {
        let n = spans.len();
        const PAIR_ORDER: bool = {
            let t: (u64, u64) = (1, 2);
            // SAFETY: both `(u64, u64)` and `[u64; 2]` are 16-byte POD types.
            let raw: [u64; 2] = unsafe { std::mem::transmute(t) };
            std::mem::size_of::<(u64, u64)>() == 16 && raw[0] == 1 && raw[1] == 2
        };
        if !PAIR_ORDER || n >= 0x4000_0000_0000_0000 {
            return Self::from_sorted_spans_rust_rec(spans);
        }
        let mut e_bases = Vec::<u64>::with_capacity(n + 1);
        let mut e_ends = Vec::<u64>::with_capacity(n + 1);
        // SAFETY: `spans` is `&[(u64, u64)]` verified to match `[u64; 2]` layout; Blood writes
        // every slot `0..=n` before returning 1 (never reads `e_bases`/`e_ends`).
        let ok = unsafe {
            victory_blood_eytz_build(
                spans.as_ptr().cast::<u64>(),
                n * 2,
                n as u64,
                e_bases.as_mut_ptr(),
                n + 1,
                e_ends.as_mut_ptr(),
                n + 1,
            ) == 1
        };
        assert!(ok, "victory_blood_eytz_build failed for n={n}");
        // SAFETY: `ok` guarantees slots `0..=n` were initialized by Blood.
        unsafe {
            e_bases.set_len(n + 1);
            e_ends.set_len(n + 1);
        }
        Self { e_bases, e_ends, e_devs: Vec::new(), n }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        (self.e_bases.len() + self.e_ends.len() + self.e_devs.len()) * std::mem::size_of::<u64>()
    }

    /// Search-only footprint (the `bases` array touched on every Eytzinger traversal step).
    #[inline]
    pub fn search_bytes(&self) -> usize {
        self.e_bases.len() * std::mem::size_of::<u64>()
    }

    /// Resolves a batch of addresses using Blood's 4-way interleaved branchless Eytzinger kernel.
    /// Writes `dev_base + (addr - base)` or [`RANGE_MISS`] into `out_dev`.
    #[inline]
    pub fn lookup_batch(&self, addrs: &[u64], out_dev: &mut [u64]) -> bool {
        if out_dev.len() < addrs.len() || self.e_devs.len() < self.n + 1 {
            return false;
        }
        // SAFETY: all slices are valid and live for the duration of the call.
        unsafe {
            victory_blood_range_eytz_batch(
                self.e_bases.as_ptr(),
                self.e_bases.len(),
                self.e_ends.as_ptr(),
                self.e_ends.len(),
                self.e_devs.as_ptr(),
                self.e_devs.len(),
                self.n as u64,
                addrs.as_ptr(),
                addrs.len(),
                out_dev.as_mut_ptr(),
                out_dev.len(),
            ) == 1
        }
    }

    /// Resolves a batch of `readable_end` queries using Blood's 4-way interleaved Eytzinger kernel.
    /// Writes the containing span's `end` address, or `0` if not readable.
    #[inline]
    pub fn readable_batch(&self, addrs: &[u64], out_end: &mut [u64]) -> bool {
        if out_end.len() < addrs.len() {
            return false;
        }
        // SAFETY: all slices are valid and live for the duration of the call.
        unsafe {
            victory_blood_range_readable_eytz_batch(
                self.e_bases.as_ptr(),
                self.e_bases.len(),
                self.e_ends.as_ptr(),
                self.e_ends.len(),
                self.n as u64,
                addrs.as_ptr(),
                addrs.len(),
                out_end.as_mut_ptr(),
                out_end.len(),
            ) == 1
        }
    }

    /// Clamps a batch of `(starts[i], req_ends[i])` probes against disjoint `PROT_NONE` spans.
    #[inline]
    pub fn cap_batch(&self, starts: &[u64], req_ends: &[u64], out_end: &mut [u64]) -> bool {
        if req_ends.len() < starts.len() || out_end.len() < starts.len() {
            return false;
        }
        // SAFETY: all slices are valid and live for the duration of the call.
        unsafe {
            victory_blood_range_cap_eytz_batch(
                self.e_bases.as_ptr(),
                self.e_bases.len(),
                self.e_ends.as_ptr(),
                self.e_ends.len(),
                self.n as u64,
                starts.as_ptr(),
                starts.len(),
                req_ends.as_ptr(),
                req_ends.len(),
                out_end.as_mut_ptr(),
                out_end.len(),
            ) == 1
        }
    }

    /// Single-query device-address lookup via Blood's zero-`setjmp` Eytzinger kernel.
    #[inline]
    pub fn lookup_one(&self, addr: u64) -> Option<u64> {
        if self.n == 0 || self.e_devs.len() < self.n + 1 {
            return None;
        }
        // SAFETY: all slices are valid and live for the duration of the call.
        let dev = unsafe {
            victory_blood_range_eytz_one(
                self.e_bases.as_ptr(),
                self.e_bases.len(),
                self.e_ends.as_ptr(),
                self.e_ends.len(),
                self.e_devs.as_ptr(),
                self.e_devs.len(),
                self.n as u64,
                addr,
            )
        };
        (dev != RANGE_MISS).then_some(dev)
    }

    /// Single-query `readable_end` lookup via Blood's zero-`setjmp` Eytzinger kernel.
    /// Returns the containing span's end address, or `None` if not readable.
    #[inline]
    pub fn readable_one(&self, addr: u64) -> Option<u64> {
        if self.n == 0 {
            return None;
        }
        // SAFETY: all slices are valid and live for the duration of the call.
        let end = unsafe {
            victory_blood_range_readable_eytz_one(
                self.e_bases.as_ptr(),
                self.e_bases.len(),
                self.e_ends.as_ptr(),
                self.e_ends.len(),
                self.n as u64,
                addr,
            )
        };
        (end != 0).then_some(end)
    }

    /// Single-query `readable_end` cap against disjoint `PROT_NONE` spans via Blood.
    #[inline]
    pub fn cap_one(&self, start: u64, req_end: u64) -> u64 {
        if self.n == 0 || start >= req_end {
            return req_end;
        }
        // SAFETY: all slices are valid and live for the duration of the call.
        unsafe {
            victory_blood_range_cap_eytz_one(
                self.e_bases.as_ptr(),
                self.e_bases.len(),
                self.e_ends.as_ptr(),
                self.e_ends.len(),
                self.n as u64,
                start,
                req_end,
            )
        }
    }
    /// Single-query branchless interval-overlap test against sorted disjoint spans via Blood.
    /// Returns `true` iff any span `[lo, hi)` overlaps `[start, end)`.
    #[inline]
    pub fn overlaps_one(&self, start: u64, end: u64) -> bool {
        if self.n == 0 || start >= end {
            return false;
        }
        // SAFETY: all slices are valid and live for the duration of the call.
        unsafe {
            victory_blood_range_eytz_overlaps_one(
                self.e_bases.as_ptr(),
                self.e_bases.len(),
                self.e_ends.as_ptr(),
                self.e_ends.len(),
                self.n as u64,
                start,
                end,
            ) == 1
        }
    }

    /// Single-query branchless containing-span lookup via Blood.
    /// Returns `Some((lo, hi))` iff `lo <= addr && addr < hi`.
    #[inline]
    pub fn span_one(&self, addr: u64) -> Option<(u64, u64)> {
        if self.n == 0 {
            return None;
        }
        let mut out = [0u64; 2];
        // SAFETY: all slices are valid and live for the duration of the call.
        let hit = unsafe {
            victory_blood_range_eytz_span_one(
                self.e_bases.as_ptr(),
                self.e_bases.len(),
                self.e_ends.as_ptr(),
                self.e_ends.len(),
                self.n as u64,
                addr,
                out.as_mut_ptr(),
                out.len(),
            )
        };
        (hit == 1).then_some((out[0], out[1]))
    }

    /// `lookup_one` and `span_one` in one tree walk: `Some((dev, lo, hi))` iff both answer.
    #[inline]
    pub fn lookup_span_one(&self, addr: u64) -> Option<(u64, u64, u64)> {
        if self.n == 0 || self.e_devs.len() < self.n + 1 {
            return None;
        }
        let mut out = [0u64; 3];
        // SAFETY: all slices are valid and live for the duration of the call.
        let hit = unsafe {
            victory_blood_range_eytz_lookup_span_one(
                self.e_bases.as_ptr(),
                self.e_bases.len(),
                self.e_ends.as_ptr(),
                self.e_ends.len(),
                self.e_devs.as_ptr(),
                self.e_devs.len(),
                self.n as u64,
                addr,
                out.as_mut_ptr(),
                out.len(),
            )
        };
        (hit == 1).then_some((out[0], out[1], out[2]))
    }
}

/// Rust twin of [`EytzRanges::lookup_span_one`] (same layout, one walk): the benchmark's baseline.
#[inline]
pub fn rust_eytz_lookup_span(e: &EytzRanges, addr: u64) -> Option<(u64, u64, u64)> {
    let n = e.n;
    if n == 0 || e.e_devs.len() < n + 1 {
        return None;
    }
    let mut k = 1usize;
    while k <= n {
        k = (k << 1) | usize::from(e.e_bases[k] <= addr);
    }
    let j = k >> (k.trailing_zeros() + 1);
    let hi = e.e_ends[j];
    if j == 0 || addr >= hi {
        return None;
    }
    let lo = e.e_bases[j];
    let dev = e.e_devs[j].wrapping_add(addr - lo);
    (dev != RANGE_MISS).then_some((dev, lo, hi))
}

/// Scalar `eytz_pred` for single-address fallback when batching isn't available.
#[inline]
pub fn rust_eytz_lookup(e: &EytzRanges, addr: u64) -> Option<u64> {
    if e.n == 0 {
        return None;
    }
    let mut k = 1usize;
    let n = e.n;
    while k <= n {
        k = (k << 1) | usize::from(e.e_bases[k] <= addr);
    }
    let j = k >> (k.trailing_zeros() + 1);
    (addr < e.e_ends[j]).then(|| e.e_devs[j] + (addr - e.e_bases[j]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_lookup(sorted: &[(u64, u64, u64)], addr: u64) -> u64 {
        let i = sorted.partition_point(|&(b, _, _)| b <= addr);
        if let Some(idx) = i.checked_sub(1) {
            let (b, e, d) = sorted[idx];
            if addr >= b && addr < e {
                return d + (addr - b);
            }
        }
        RANGE_MISS
    }

    fn ref_readable(sorted: &[(u64, u64)], addr: u64) -> u64 {
        let i = sorted.partition_point(|&(_, e)| e <= addr);
        if let Some(&(b, e)) = sorted.get(i) {
            if addr >= b {
                return e;
            }
        }
        0
    }

    fn ref_cap(sorted: &[(u64, u64)], start: u64, req_end: u64) -> u64 {
        if start >= req_end {
            return req_end;
        }
        let i = sorted.partition_point(|&(_, e)| e <= start);
        match sorted.get(i) {
            Some(&(lo, _)) if lo < req_end => lo.max(start),
            _ => req_end,
        }
    }

    fn ref_overlaps(sorted: &[(u64, u64)], start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        let i = sorted.partition_point(|&(_, e)| e <= start);
        sorted.get(i).is_some_and(|&(lo, _)| lo < end)
    }

    fn ref_span(sorted: &[(u64, u64)], addr: u64) -> Option<(u64, u64)> {
        let i = sorted.partition_point(|&(b, _)| b <= addr);
        let &(lo, hi) = i.checked_sub(1).and_then(|j| sorted.get(j))?;
        (addr < hi).then_some((lo, hi))
    }

    fn two_searches(e: &EytzRanges, a: u64) -> Option<(u64, u64, u64)> {
        let dev = e.lookup_one(a)?;
        let (lo, hi) = e.span_one(a)?;
        Some((dev, lo, hi))
    }

    fn next(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    /// `n` disjoint ranges of random length; about a quarter touch the one before.
    fn random_ranges(n: usize, first: u64, seed: &mut u64) -> Vec<(u64, u64, u64)> {
        let mut at = first;
        (0..n)
            .map(|_| {
                let r = next(seed);
                let lo = at + if r & 3 == 0 { 0 } else { (r >> 8) & 0xf_ffff };
                at = lo + 1 + ((r >> 32) & 0xf_ffff);
                (lo, at, next(seed) >> 16)
            })
            .collect()
    }

    #[test]
    fn fused_lookup_span_matches_two_searches_and_rust() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut cases = vec![
            Vec::new(),
            vec![(0, 1, 0)],
            vec![(0, u64::MAX, 7)],
            // The device address runs into the miss value, then wraps.
            vec![(0x1000, 0x2000, u64::MAX - 0x10), (0x2000, u64::MAX, 5)],
        ];
        for n in (1..=33).chain([127, 128, 513, 4096]) {
            for first in [0, 0x10_0000] {
                cases.push(random_ranges(n, first, &mut seed));
            }
        }
        for ranges in cases {
            let e = EytzRanges::from_tuples(ranges.clone());
            let top = ranges.last().map_or(0x1000, |r| r.1).saturating_add(0x1000);
            let mut addrs = vec![0, 1, 0x100f, 0x1010, 0x1011, u64::MAX - 1, u64::MAX];
            for &(b, end, _) in &ranges {
                addrs.extend([b.wrapping_sub(1), b, b + (end - b) / 2, end - 1, end]);
            }
            addrs.extend((0..512).map(|_| next(&mut seed) % top));
            for a in addrs {
                let i = ranges.partition_point(|r| r.0 <= a);
                let want = i
                    .checked_sub(1)
                    .map(|i| ranges[i])
                    .filter(|r| a < r.1)
                    .map(|(lo, hi, dev)| (dev.wrapping_add(a - lo), lo, hi))
                    .filter(|r| r.0 != RANGE_MISS);
                let n = ranges.len();
                assert_eq!(e.lookup_span_one(a), want, "fused n={n} a={a:#x}");
                assert_eq!(two_searches(&e, a), want, "two searches n={n} a={a:#x}");
                assert_eq!(rust_eytz_lookup_span(&e, a), want, "rust n={n} a={a:#x}");
            }
        }
        // A layout without device addresses has nothing to answer.
        let spans = EytzRanges::from_spans(vec![(1, 9)]);
        assert_eq!(spans.lookup_span_one(4), None);
        assert_eq!(rust_eytz_lookup_span(&spans, 4), None);
    }

    fn status_kib(key: &str) -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                let line = s.lines().find(|l| l.starts_with(key))?;
                line.split_whitespace().nth(1)?.parse().ok()
            })
            .unwrap_or(0)
    }

    /// Median ns a query of each arm; `dep` makes every address wait for the answer before it.
    #[test]
    #[ignore = "timing: run with --release"]
    fn bench_fused_lookup_span() {
        use std::hint::black_box;
        use std::time::Instant;

        const ROUNDS: usize = 21;
        const QUERIES: usize = 1 << 16;

        fn run(
            e: &EytzRanges,
            queries: &[u64],
            dep: bool,
            f: impl Fn(&EytzRanges, u64) -> Option<(u64, u64, u64)>,
        ) -> (f64, u64) {
            let mask = black_box(if dep { 0u64 } else { 1 });
            let mut acc = 0u64;
            let t = Instant::now();
            for &q in queries {
                let a = if dep { q ^ (acc & mask) } else { q };
                if let Some((dev, lo, hi)) = f(e, a) {
                    acc = acc.rotate_left(5) ^ dev ^ lo ^ hi;
                }
            }
            let ns = t.elapsed().as_nanos() as f64 / queries.len() as f64;
            (ns, black_box(acc))
        }

        let mut seed = 0x1234_5678_9abc_def1u64;
        for n in [64usize, 1024, 16384] {
            let ranges = random_ranges(n, 0x10_0000, &mut seed);
            let top = ranges[n - 1].1;
            let e = EytzRanges::from_tuples(ranges);
            let queries: Vec<u64> = (0..QUERIES).map(|_| next(&mut seed) % top).collect();
            let hits = queries.iter().filter(|&&a| e.lookup_span_one(a).is_some()).count();
            for dep in [false, true] {
                let rss = status_kib("VmRSS:");
                let mut ns: [Vec<f64>; 3] = Default::default();
                for round in 0..ROUNDS {
                    let mut sums = [0u64; 3];
                    for step in 0..3 {
                        let arm = (round + step) % 3;
                        let (t, sum) = match arm {
                            0 => run(&e, &queries, dep, two_searches),
                            1 => run(&e, &queries, dep, |e, a| e.lookup_span_one(a)),
                            _ => run(&e, &queries, dep, rust_eytz_lookup_span),
                        };
                        ns[arm].push(t);
                        sums[arm] = sum;
                    }
                    assert!(sums[0] == sums[1] && sums[1] == sums[2], "{sums:?}");
                }
                let [two, fused, rust] = ns.map(|mut v| {
                    v.sort_by(f64::total_cmp);
                    v[ROUNDS / 2]
                });
                eprintln!(
                    "n={n} {} hits={:.0}%: blood two {two:.2} ns | blood fused {fused:.2} ns (x{:.2}) | \
                     rust fused {rust:.2} ns (x{:.2})",
                    if dep { "dependent" } else { "independent" },
                    hits as f64 * 100.0 / QUERIES as f64,
                    two / fused,
                    two / rust,
                );
                eprintln!(
                    "  memory: layout {} B shared by all arms (walked {} B), queries {} B, \
                     out buffer 16 B two / 24 B fused / 0 B rust, RSS {rss} -> {} KiB, peak {} KiB",
                    e.allocated_bytes(),
                    e.search_bytes(),
                    std::mem::size_of_val(&queries[..]),
                    status_kib("VmRSS:"),
                    status_kib("VmHWM:"),
                );
            }
        }
    }

    #[test]
    fn parity_across_sizes_and_edges() {
        for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 32, 33, 127, 128, 513] {
            let mut ranges = Vec::with_capacity(n);
            let mut spans = Vec::with_capacity(n);
            for i in 0..n {
                let b = 0x10_0000u64 + (i as u64) * 0x3_0000;
                let e = b + 0x1_0000 + ((i as u64 % 3) * 0x4000);
                let d = 0xd000_0000u64 + (i as u64) * 0x10_0000;
                ranges.push((b, e, d));
                spans.push((b, e));
            }
            let flat = FlatRanges::from_tuples(ranges.clone());
            let eytz = EytzRanges::from_tuples(ranges.clone());
            let eytz_spans = EytzRanges::from_sorted_spans(&spans);

            let mut addrs = vec![0u64, 0x5_0000, 0xf_ffff, 0x10_0000, u64::MAX - 1];
            let mut req_ends = vec![0x1_0000, 0x10_0000, 0x20_0000, 0x30_0000, u64::MAX];
            for &(b, e, _) in &ranges {
                addrs.extend_from_slice(&[b - 1, b, b + 1, b + (e - b) / 2, e - 1, e, e + 1]);
                req_ends.extend_from_slice(&[b - 1, b + 0x8000, e, e + 0x2_0000, b, e + 1, e + 0x10_0000]);
            }

            let mut out_bs = vec![0u64; addrs.len()];
            let mut out_ey = vec![0u64; addrs.len()];
            let mut out_rd = vec![0u64; addrs.len()];
            let mut out_cp = vec![0u64; addrs.len()];

            assert!(flat.lookup_batch(&addrs, &mut out_bs));
            assert!(eytz.lookup_batch(&addrs, &mut out_ey));
            assert!(eytz.readable_batch(&addrs, &mut out_rd));
            assert!(eytz.cap_batch(&addrs, &req_ends, &mut out_cp));

            for q in 0..addrs.len() {
                let a = addrs[q];
                let exp = ref_lookup(&ranges, a);
                assert_eq!(out_bs[q], exp, "bsearch mismatch n={n} q={q} a={a:#x}");
                assert_eq!(out_ey[q], exp, "eytz mismatch n={n} q={q} a={a:#x}");
                let exp_rd = ref_readable(&spans, a);
                assert_eq!(out_rd[q], exp_rd, "readable mismatch n={n} q={q} a={a:#x}");
                let exp_cp = ref_cap(&spans, a, req_ends[q]);
                assert_eq!(out_cp[q], exp_cp, "cap mismatch n={n} q={q} a={a:#x}");
                assert_eq!(eytz.lookup_one(a).unwrap_or(RANGE_MISS), exp, "lookup_one mismatch n={n} q={q} a={a:#x}");
                assert_eq!(eytz.readable_one(a).unwrap_or(0), exp_rd, "readable_one mismatch n={n} q={q} a={a:#x}");
                assert_eq!(eytz.cap_one(a, req_ends[q]), exp_cp, "cap_one mismatch n={n} q={q} a={a:#x}");
                assert_eq!(eytz_spans.overlaps_one(a, req_ends[q]), ref_overlaps(&spans, a, req_ends[q]), "overlaps_one mismatch n={n} q={q}");
                assert_eq!(eytz_spans.span_one(a), ref_span(&spans, a), "span_one mismatch n={n} q={q} a={a:#x}");
                assert_eq!(rust_eytz_lookup(&eytz, a).unwrap_or(RANGE_MISS), exp);
            }

            if n <= 16 {
                let mut out_sm = vec![0u64; addrs.len()];
                assert!(flat.scan_small_batch(&addrs, &mut out_sm));
                for q in 0..addrs.len() {
                    assert_eq!(out_sm[q], ref_lookup(&ranges, addrs[q]), "small mismatch n={n} q={q}");
                }
            }
        }
    }
}
