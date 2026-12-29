//! Safe Rust wrappers for `blood/kernels/placed_fast.blood` (W6-17: `placed_view` /
//! `heap_scan` / `publish` hot loops).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported; `VICTORY_BLOOD_PLACED_FAST=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::heap_scan::SeenSlot;

pub const PF_FAIL: u64 = u64::MAX;
pub const PF_RADIX_BUCKETS: usize = 2048;

/// 16-byte emitted dirty/open descriptor job matching `PfHeapJob` in `placed_fast.blood`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PfHeapJob {
    pub idx: u32,
    pub w0: u32,
    pub w1: u32,
    pub w2: u32,
}

const _: () = {
    assert!(std::mem::size_of::<PfHeapJob>() == 16);
    assert!(std::mem::align_of::<PfHeapJob>() == 4);
};

unsafe extern "C" {
    fn victory_blood_placed_fast_anchor() -> u64;
    fn victory_blood_pf_heap_scan_32_avx2(
        heap: *const u8,
        heap_len: usize,
        seen: *const u8,
        seen_len: usize,
        base_idx: u64,
        count: u64,
        out_jobs: *mut PfHeapJob,
        out_jobs_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_pf_heap_scan_32_masked(
        heap: *const u8,
        heap_len: usize,
        seen: *const u8,
        seen_len: usize,
        skip_bits: *const u64,
        skip_bits_len: usize,
        base_idx: u64,
        count: u64,
        out_jobs: *mut PfHeapJob,
        out_jobs_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
    fn victory_blood_pf_merge_ranges(
        in_pairs: *const u64,
        in_pairs_len: usize,
        count: u64,
        scratch: *mut u64,
        scratch_len: usize,
        counts: *mut u32,
        counts_len: usize,
        out: *mut u64,
        out_len: usize,
    ) -> u64;
    fn victory_blood_pf_subtract_ranges(
        from_pairs: *const u64,
        from_pairs_len: usize,
        from_count: u64,
        cut_pairs: *const u64,
        cut_pairs_len: usize,
        cut_count: u64,
        out: *mut u64,
        out_len: usize,
    ) -> u64;
    fn victory_blood_pf_find_nz_u64(
        words: *const u64,
        words_len: usize,
        out_idx: *mut u32,
        out_idx_len: usize,
    ) -> u64;
    fn victory_blood_pf_fill_page_bdas(
        base: u64,
        count: u64,
        out: *mut u64,
        out_len: usize,
    ) -> u32;
    fn victory_blood_pf_overlap_scan(
        entries: *const u64,
        entries_len: usize,
        count: u64,
        q_start: u64,
        q_end: u64,
        out_keys: *mut u64,
        out_keys_len: usize,
    ) -> u64;
}

/// Ensures the linker retains all `placed_fast` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_placed_fast_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `placed_fast.blood`.
#[inline]
pub fn supported() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Parses `VICTORY_BLOOD_PLACED_FAST` (`0|off|false` disables; default ON when supported).
pub fn parse_enabled(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `placed_fast` Blood kernels are active (default ON on AVX2+BMI1+BMI2 CPUs).
#[inline]
pub fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_PLACED_FAST").ok().as_deref());
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

/// Scans an unmasked contiguous range of 32-byte descriptor slots via `u64x4` Blood kernel.
/// Returns `Some((more, emitted, high, next_offset))` or `None` on invalid lengths.
#[inline]
pub fn heap_scan_32_avx2_chunk(
    heap: &[u8],
    seen: &[SeenSlot],
    base_idx: usize,
    out_jobs: &mut [PfHeapJob],
) -> Option<(bool, usize, usize, usize)> {
    let count = seen.len();
    if heap.len() < count.checked_mul(32)? {
        return None;
    }
    let mut meta = [0u64; 3];
    // SAFETY: live slices with matching lengths; Blood validates all bounds upfront.
    let rc = unsafe {
        victory_blood_pf_heap_scan_32_avx2(
            heap.as_ptr(),
            heap.len(),
            seen.as_ptr().cast::<u8>(),
            std::mem::size_of_val(seen),
            base_idx as u64,
            count as u64,
            out_jobs.as_mut_ptr(),
            out_jobs.len(),
            meta.as_mut_ptr(),
            meta.len(),
        )
    };
    if rc == 2 {
        return None;
    }
    Some((rc == 1, meta[0] as usize, meta[1] as usize, meta[2] as usize))
}

/// Scans a contiguous range of 32-byte descriptor slots while skipping slots whose bit is set
/// in `skip_bits_ptr[..skip_bits_len]`.
///
/// # Safety
/// `skip_bits_ptr` must be valid for read-only access of `skip_bits_len` `u64` words (or null if
/// `skip_bits_len == 0`). On x86-64, callers may pass a live lock-free `AtomicU64` bitmap pointer
/// matching `heap_transient::bits_ptr()`.
#[inline]
pub unsafe fn heap_scan_32_masked_chunk_raw(
    heap: &[u8],
    seen: &[SeenSlot],
    skip_bits_ptr: *const u64,
    skip_bits_len: usize,
    base_idx: usize,
    out_jobs: &mut [PfHeapJob],
) -> Option<(bool, usize, usize, usize)> {
    let count = seen.len();
    if heap.len() < count.checked_mul(32)? {
        return None;
    }
    let mut meta = [0u64; 3];
    // SAFETY: caller upholds `skip_bits_ptr` validity; remaining slices are live with exact lengths.
    let rc = unsafe {
        victory_blood_pf_heap_scan_32_masked(
            heap.as_ptr(),
            heap.len(),
            seen.as_ptr().cast::<u8>(),
            std::mem::size_of_val(seen),
            skip_bits_ptr,
            skip_bits_len,
            base_idx as u64,
            count as u64,
            out_jobs.as_mut_ptr(),
            out_jobs.len(),
            meta.as_mut_ptr(),
            meta.len(),
        )
    };
    if rc == 2 {
        return None;
    }
    Some((rc == 1, meta[0] as usize, meta[1] as usize, meta[2] as usize))
}

/// Safe wrapper over [`heap_scan_32_masked_chunk_raw`] for non-atomic `skip_bits` slices.
#[inline]
pub fn heap_scan_32_masked_chunk(
    heap: &[u8],
    seen: &[SeenSlot],
    skip_bits: &[u64],
    base_idx: usize,
    out_jobs: &mut [PfHeapJob],
) -> Option<(bool, usize, usize, usize)> {
    // SAFETY: `skip_bits` is a live immutable slice.
    unsafe {
        heap_scan_32_masked_chunk_raw(
            heap,
            seen,
            skip_bits.as_ptr(),
            skip_bits.len(),
            base_idx,
            out_jobs,
        )
    }
}

/// Scans an entire masked `seen` range (`step == 32`) into `out`, looping automatically on scratch overflow.
///
/// # Safety
/// Same contract as [`heap_scan_32_masked_chunk_raw`] for `skip_bits_ptr`/`skip_bits_len`.
#[inline]
pub unsafe fn heap_scan_32_masked_into_raw<J>(
    heap: &[u8],
    seen: &[SeenSlot],
    skip_bits_ptr: *const u64,
    skip_bits_len: usize,
    base_idx: usize,
    out: &mut Vec<J>,
    build_job: &impl Fn(usize, [u32; 3]) -> J,
) -> Option<usize> {
    let count = seen.len();
    if count == 0 {
        return Some(0);
    }
    if heap.len() < count.checked_mul(32)? {
        return None;
    }
    let mut scratch = [PfHeapJob::default(); 256];
    let mut cur = 0usize;
    let mut high = 0usize;
    while cur < count {
        // SAFETY: caller guarantees `skip_bits_ptr` validity; `cur < count` keeps slice bounds valid.
        let (more, emitted, chunk_high, next) = unsafe {
            heap_scan_32_masked_chunk_raw(
                &heap[cur * 32..],
                &seen[cur..],
                skip_bits_ptr,
                skip_bits_len,
                base_idx + cur,
                &mut scratch,
            )
        }?;
        high = high.max(chunk_high);
        out.reserve(emitted);
        for job in &scratch[..emitted] {
            out.push(build_job(job.idx as usize, [job.w0, job.w1, job.w2]));
        }
        if !more {
            break;
        }
        debug_assert!(next > 0);
        cur += next;
    }
    Some(high)
}

/// Merges interleaved `[lo, hi]` half-open intervals in `in_pairs` into `out`, returning the
/// merged interval count, or `None` to fall back to Rust (`lo >= 1 << 22` or invalid lengths).
#[inline]
pub fn merge_ranges(
    in_pairs: &[u64],
    count: usize,
    scratch: &mut [u64],
    counts: &mut [u32],
    out: &mut [u64],
) -> Option<usize> {
    // SAFETY: live slices with explicit lengths; Blood validates all bounds upfront.
    let n = unsafe {
        victory_blood_pf_merge_ranges(
            in_pairs.as_ptr(),
            in_pairs.len(),
            count as u64,
            scratch.as_mut_ptr(),
            scratch.len(),
            counts.as_mut_ptr(),
            counts.len(),
            out.as_mut_ptr(),
            out.len(),
        )
    };
    (n != PF_FAIL).then_some(n as usize)
}

/// Subtracts sorted disjoint interleaved `[lo, hi]` intervals `cut_pairs` from `from_pairs`.
/// Returns output interval count, or `None` if `out` is too short or lengths are invalid.
#[inline]
pub fn subtract_ranges(
    from_pairs: &[u64],
    from_count: usize,
    cut_pairs: &[u64],
    cut_count: usize,
    out: &mut [u64],
) -> Option<usize> {
    // SAFETY: live slices with explicit lengths; Blood validates all bounds upfront.
    let n = unsafe {
        victory_blood_pf_subtract_ranges(
            from_pairs.as_ptr(),
            from_pairs.len(),
            from_count as u64,
            cut_pairs.as_ptr(),
            cut_pairs.len(),
            cut_count as u64,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    (n != PF_FAIL).then_some(n as usize)
}

/// Scans `words` using 2x-unrolled AVX2 `u64x4` (64 B/iter) and writes nonzero word indices to `out_idx`.
/// Returns emitted count, or `None` if `out_idx` overflows.
#[inline]
pub fn find_nz_u64(words: &[u64], out_idx: &mut [u32]) -> Option<usize> {
    // SAFETY: live slices with explicit lengths; Blood validates bounds upfront.
    unsafe { find_nz_u64_raw(words.as_ptr(), words.len(), out_idx) }
}

/// Raw-pointer variant of [`find_nz_u64`] for read-only scans of `AtomicU64` bitmaps.
///
/// # Safety
/// `words_ptr` must be valid for read-only access of `words_len` aligned `u64` words.
#[inline]
pub unsafe fn find_nz_u64_raw(words_ptr: *const u64, words_len: usize, out_idx: &mut [u32]) -> Option<usize> {
    // SAFETY: caller upholds `words_ptr` validity; `out_idx` is exclusive.
    let n = unsafe {
        victory_blood_pf_find_nz_u64(
            words_ptr,
            words_len,
            out_idx.as_mut_ptr(),
            out_idx.len(),
        )
    };
    (n != PF_FAIL).then_some(n as usize)
}

/// Fills `out[i] = base + i * 65536` for `0..count` via 2x-unrolled AVX2 `u64x4`.
/// Returns `false` if `out.len() < count`.
#[inline]
pub fn fill_page_bdas(base: u64, count: usize, out: &mut [u64]) -> bool {
    // SAFETY: live exclusive slice; Blood validates `out.len() >= count`.
    unsafe { victory_blood_pf_fill_page_bdas(base, count as u64, out.as_mut_ptr(), out.len()) == 1 }
}

/// Scans interleaved `(key, start, end)` triples against `[q_start, q_end)`.
/// Writes matching `key`s into `out_keys` and returns match count, or `None` on overflow.
#[inline]
pub fn overlap_scan(
    entries: &[u64],
    count: usize,
    q_start: u64,
    q_end: u64,
    out_keys: &mut [u64],
) -> Option<usize> {
    // SAFETY: live slices with explicit lengths; Blood validates bounds upfront.
    let n = unsafe {
        victory_blood_pf_overlap_scan(
            entries.as_ptr(),
            entries.len(),
            count as u64,
            q_start,
            q_end,
            out_keys.as_mut_ptr(),
            out_keys.len(),
        )
    };
    (n != PF_FAIL).then_some(n as usize)
}

/// Coalesces `ranges` in place using Blood's O(N) sorted-check + 2-pass 11-bit LSD radix sort
/// (`lo < 1 << 22`, covering all descriptor heap indices). Uses thread-local scratch buffers so
/// steady-state calls perform zero heap allocations. Returns `false` to request Rust fallback.
pub fn merge_ranges_usize(ranges: &mut Vec<(usize, usize)>) -> bool {
    let n = ranges.len();
    if n <= 1 {
        ranges.retain(|&(a, b)| a < b);
        return true;
    }
    struct Scratch {
        in_pairs: Vec<u64>,
        scratch: Vec<u64>,
        out: Vec<u64>,
        counts: Vec<u32>,
    }
    thread_local! {
        static SCR: std::cell::RefCell<Scratch> = const {
            std::cell::RefCell::new(Scratch {
                in_pairs: Vec::new(),
                scratch: Vec::new(),
                out: Vec::new(),
                counts: Vec::new(),
            })
        };
    }
    let need = n * 2;
    SCR.with(|cell| {
        let mut s = cell.borrow_mut();
        if s.in_pairs.len() < need {
            s.in_pairs.resize(need, 0);
        }
        if s.scratch.len() < need {
            s.scratch.resize(need, 0);
        }
        if s.out.len() < need {
            s.out.resize(need, 0);
        }
        if s.counts.len() < PF_RADIX_BUCKETS {
            s.counts.resize(PF_RADIX_BUCKETS, 0);
        }
        for (i, &(lo, hi)) in ranges.iter().enumerate() {
            s.in_pairs[i * 2] = lo as u64;
            s.in_pairs[i * 2 + 1] = hi as u64;
        }
        let Scratch { in_pairs, scratch, out, counts } = &mut *s;
        let Some(merged) = merge_ranges(&in_pairs[..need], n, &mut scratch[..need], &mut counts[..PF_RADIX_BUCKETS], &mut out[..need]) else {
            return false;
        };
        ranges.clear();
        ranges.reserve(merged);
        for i in 0..merged {
            ranges.push((out[i * 2] as usize, out[i * 2 + 1] as usize));
        }
        true
    })
}

/// Scans `words_ptr[..words_len]` via Blood AVX2 `u64x4` using a thread-local index buffer,
/// invoking `f(word_idx)` for each nonzero word. Returns `false` if the scratch buffer overflows.
///
/// # Safety
/// Same validity contract as [`find_nz_u64_raw`].
pub unsafe fn find_nz_u64_collect_raw(
    words_ptr: *const u64,
    words_len: usize,
    mut f: impl FnMut(usize),
) -> bool {
    if words_len == 0 {
        return true;
    }
    thread_local! {
        static IDX: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    IDX.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < words_len {
            buf.resize(words_len, 0);
        }
        // SAFETY: caller upholds `words_ptr` validity; `buf` is exclusive.
        let Some(n) = (unsafe { find_nz_u64_raw(words_ptr, words_len, &mut buf[..words_len]) }) else {
            return false;
        };
        for &w in &buf[..n] {
            f(w as usize);
        }
        true
    })
}

#[cfg(test)]
#[path = "placed_fast_tests.rs"]
mod tests;
