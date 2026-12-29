//! Safe Rust wrappers for `blood/kernels/heap_scan_v2.blood` (W10-07: AVX2 `vpmovmskb`
//! descriptor-heap scanning, non-zero/tag extraction, diffing, dirty-page filtering,
//! batch index computation, and owner matching).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_HEAP_SCAN_V2=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::heap_scan::{HeapJob, SeenSlot};

unsafe extern "C" {
    fn victory_blood_heap_scan_v2_anchor() -> u64;
    fn victory_blood_hsv2_scan_32_u8x32(
        heap: *const u8,
        heap_len: usize,
        seen: *const u8,
        seen_len: usize,
        base_idx: u64,
        count: u64,
        out_jobs: *mut HeapJob,
        out_jobs_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_hsv2_scan_32_masked(
        heap: *const u8,
        heap_len: usize,
        seen: *const u8,
        seen_len: usize,
        skip_bits: *const u64,
        skip_bits_len: usize,
        base_idx: u64,
        count: u64,
        out_jobs: *mut HeapJob,
        out_jobs_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_hsv2_nonzero_tag_32(
        heap: *const u8,
        heap_len: usize,
        base_idx: u64,
        count: u64,
        tag: u32,
        out_nz_bits: *mut u64,
        out_nz_bits_len: usize,
        out_tag_idx: *mut u32,
        out_tag_idx_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_hsv2_diff_32(
        cur: *const u8,
        cur_len: usize,
        prev: *const u8,
        prev_len: usize,
        base_idx: u64,
        count: u64,
        out_idx: *mut u32,
        out_idx_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
    fn victory_blood_hsv2_filter_dirty_pages(
        cur: *const u8,
        cur_len: usize,
        snap: *const u8,
        snap_len: usize,
        page_size: u64,
        page_count: u64,
        out_dirty_pages: *mut u32,
        out_dirty_pages_len: usize,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_hsv2_index_batch(
        addrs: *const u64,
        addrs_len: usize,
        is_addr: *const u8,
        is_addr_len: usize,
        spans: *const u32,
        spans_len: usize,
        start: u64,
        step: u64,
        count: u64,
        heap_user_slots: u64,
        out_words: *mut u64,
        out_words_len: usize,
    ) -> u32;
    fn victory_blood_hsv2_owners_match(
        addrs: *const u64,
        addrs_len: usize,
        target: u64,
    ) -> u32;
}

/// Ensures the linker retains all `heap_scan_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_heap_scan_v2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `heap_scan_v2.blood`.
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

static ON: AtomicU8 = AtomicU8::new(0);

/// Whether `heap_scan_v2` Blood kernels are enabled (default ON when supported;
/// `VICTORY_BLOOD_HEAP_SCAN_V2=0|off|false` disables).
#[inline]
pub fn enabled() -> bool {
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => enabled_cold(),
    }
}

#[cold]
fn enabled_cold() -> bool {
    let env_on = std::env::var("VICTORY_BLOOD_HEAP_SCAN_V2")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && supported();
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Scans `count` contiguous 32-byte descriptor slots via 8-slot-per-iter AVX2 `u8x32` `vpmovmskb`.
/// Returns `(more, emitted, high, next_offset)` or `None` if slice lengths are invalid.
#[inline]
pub fn scan_32_chunk(
    heap: &[u8],
    seen: &[SeenSlot],
    base_idx: usize,
    out_jobs: &mut [HeapJob],
) -> Option<(bool, usize, usize, usize)> {
    let count = seen.len();
    if heap.len() < count.checked_mul(32)? {
        return None;
    }
    let mut meta = [0u64; 3];
    // SAFETY: `heap` and `seen` are valid live slices (`SeenSlot` is `repr(C)`, 16 bytes),
    // `out_jobs` and `meta` are exclusive mutable slices, and Blood validates all lengths.
    let rc = unsafe {
        victory_blood_hsv2_scan_32_u8x32(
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

/// Scans an entire contiguous unmasked `seen` range (`step == 32`) into `out`,
/// looping automatically if the stack scratch buffer fills.
#[inline]
pub fn scan_32_into<J>(
    heap: &[u8],
    seen: &[SeenSlot],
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
    let mut scratch = [HeapJob::default(); 256];
    let mut cur = 0usize;
    let mut high = 0usize;
    while cur < count {
        let (more, emitted, chunk_high, next) = scan_32_chunk(
            &heap[cur * 32..],
            &seen[cur..],
            base_idx + cur,
            &mut scratch,
        )?;
        high = high.max(chunk_high);
        out.reserve(emitted);
        for job in &scratch[..emitted] {
            out.push(build_job(job.idx as usize, [job.w0, job.w1, job.w2]));
        }
        if !more {
            break;
        }
        cur += next;
    }
    Some(high)
}

/// Raw-pointer masked 32-byte descriptor-heap scanner (handles full-zero runs, full-one skips,
/// and partial words in one Blood call).
///
/// # Safety
/// `skip_bits_ptr..skip_bits_ptr + skip_bits_len` must be valid readable 8-byte-aligned memory.
#[inline]
pub unsafe fn scan_32_masked_chunk_raw(
    heap: &[u8],
    seen: &[SeenSlot],
    skip_bits_ptr: *const u64,
    skip_bits_len: usize,
    base_idx: usize,
    out_jobs: &mut [HeapJob],
) -> Option<(bool, usize, usize, usize)> {
    let count = seen.len();
    if heap.len() < count.checked_mul(32)? {
        return None;
    }
    let mut meta = [0u64; 3];
    // SAFETY: caller guarantees `skip_bits` is live for `skip_bits_len`; other slices are live/exclusive.
    let rc = unsafe {
        victory_blood_hsv2_scan_32_masked(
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

/// Safe wrapper over [`scan_32_masked_chunk_raw`] for non-atomic `skip_bits` slices.
#[inline]
pub fn scan_32_masked_chunk(
    heap: &[u8],
    seen: &[SeenSlot],
    skip_bits: &[u64],
    base_idx: usize,
    out_jobs: &mut [HeapJob],
) -> Option<(bool, usize, usize, usize)> {
    // SAFETY: `skip_bits` is a live Rust slice.
    unsafe {
        scan_32_masked_chunk_raw(
            heap,
            seen,
            skip_bits.as_ptr(),
            skip_bits.len(),
            base_idx,
            out_jobs,
        )
    }
}

/// Scans an entire masked `seen` range (`step == 32`) into `out`, coalescing zero `skip_bits`
/// runs inside Blood and looping on scratch overflow.
///
/// # Safety
/// `skip_bits_ptr..skip_bits_ptr + skip_bits_len` must be valid readable 8-byte-aligned memory.
#[inline]
pub unsafe fn scan_32_masked_into_raw<J>(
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
    let mut scratch = [HeapJob::default(); 256];
    let mut cur = 0usize;
    let mut high = 0usize;
    while cur < count {
        // SAFETY: caller guarantees `skip_bits` validity; sub-slices stay inside bounds.
        let (more, emitted, chunk_high, next) = unsafe {
            scan_32_masked_chunk_raw(
                &heap[cur * 32..],
                &seen[cur..],
                skip_bits_ptr,
                skip_bits_len,
                base_idx + cur,
                &mut scratch,
            )?
        };
        high = high.max(chunk_high);
        out.reserve(emitted);
        for job in &scratch[..emitted] {
            out.push(build_job(job.idx as usize, [job.w0, job.w1, job.w2]));
        }
        if !more {
            break;
        }
        cur += next;
    }
    Some(high)
}

/// Result of [`nonzero_tag_32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonZeroTagStats {
    pub high: usize,
    pub nz_count: u64,
    pub tag_count: u64,
    pub tag_overflow: bool,
}

/// Extracts non-zero bitmap bits (`bytes[0..12] != 0`) and matching tag slot indices (`w0 == tag`).
#[inline]
pub fn nonzero_tag_32(
    heap: &[u8],
    base_idx: usize,
    count: usize,
    tag: u32,
    out_nz_bits: &mut [u64],
    out_tag_idx: &mut [u32],
) -> Option<NonZeroTagStats> {
    if heap.len() < count.checked_mul(32)? {
        return None;
    }
    let mut meta = [0u64; 3];
    // SAFETY: all slices are live and exclusive; Blood checks all lengths upfront.
    let rc = unsafe {
        victory_blood_hsv2_nonzero_tag_32(
            heap.as_ptr(),
            heap.len(),
            base_idx as u64,
            count as u64,
            tag,
            out_nz_bits.as_mut_ptr(),
            out_nz_bits.len(),
            out_tag_idx.as_mut_ptr(),
            out_tag_idx.len(),
            meta.as_mut_ptr(),
            meta.len(),
        )
    };
    if rc == 2 {
        return None;
    }
    Some(NonZeroTagStats {
        high: meta[0] as usize,
        nz_count: meta[1],
        tag_count: meta[2],
        tag_overflow: rc == 1,
    })
}

/// Diffs `count` 32-byte descriptor slots between `cur` and `prev` (`bytes[0..12]`),
/// returning `(more, emitted, high, next_offset)`.
#[inline]
pub fn diff_32_chunk(
    cur: &[u8],
    prev: &[u8],
    base_idx: usize,
    count: usize,
    out_idx: &mut [u32],
) -> Option<(bool, usize, usize, usize)> {
    let need = count.checked_mul(32)?;
    if cur.len() < need || prev.len() < need {
        return None;
    }
    let mut meta = [0u64; 3];
    // SAFETY: all slices are live and exclusive; Blood checks all lengths upfront.
    let rc = unsafe {
        victory_blood_hsv2_diff_32(
            cur.as_ptr(),
            cur.len(),
            prev.as_ptr(),
            prev.len(),
            base_idx as u64,
            count as u64,
            out_idx.as_mut_ptr(),
            out_idx.len(),
            meta.as_mut_ptr(),
            meta.len(),
        )
    };
    if rc == 2 {
        return None;
    }
    Some((rc == 1, meta[0] as usize, meta[1] as usize, meta[2] as usize))
}

/// Filters `page_count` pages of size `page_size` bytes comparing `cur` vs `snap` with AVX2
/// `vpmovmskb`. Writes up to `out_dirty_pages.len()` indices and returns total dirty count.
#[inline]
pub fn filter_dirty_pages(
    cur: &[u8],
    snap: &[u8],
    page_size: usize,
    page_count: usize,
    out_dirty_pages: &mut [u32],
) -> Option<usize> {
    let total = page_size.checked_mul(page_count)?;
    if cur.len() < total || snap.len() < total {
        return None;
    }
    // SAFETY: slices are live and `out_dirty_pages` is exclusive; Blood checks all bounds.
    let dirty = unsafe {
        victory_blood_hsv2_filter_dirty_pages(
            cur.as_ptr(),
            cur.len(),
            snap.as_ptr(),
            snap.len(),
            page_size as u64,
            page_count as u64,
            out_dirty_pages.as_mut_ptr(),
            out_dirty_pages.len(),
        )
    };
    (dirty != u64::MAX).then_some(dirty as usize)
}

/// Batch descriptor-heap index computation. Returns `Some(true)` for Legacy verdict,
/// `Some(false)` for Heap verdict, or `None` on invalid slices.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn index_batch(
    addrs: &[u64],
    is_addr: &[u8],
    spans: &[u32],
    start: u64,
    step: u64,
    count: u32,
    heap_user_slots: u32,
    out_words: &mut [u64],
) -> Option<bool> {
    // SAFETY: slices are live and `out_words` is exclusive; Blood checks all bounds.
    let rc = unsafe {
        victory_blood_hsv2_index_batch(
            addrs.as_ptr(),
            addrs.len(),
            is_addr.as_ptr(),
            is_addr.len(),
            spans.as_ptr(),
            spans.len(),
            start,
            step,
            u64::from(count),
            u64::from(heap_user_slots),
            out_words.as_mut_ptr(),
            out_words.len(),
        )
    };
    match rc {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// Checks whether `target` is present in `addrs` using 4-wide `u64x4` comparison.
#[inline]
pub fn owners_match(addrs: &[u64], target: u64) -> bool {
    // SAFETY: `addrs` is a live slice; Blood has zero traps.
    unsafe { victory_blood_hsv2_owners_match(addrs.as_ptr(), addrs.len(), target) != 0 }
}
