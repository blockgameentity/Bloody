//! Safe Rust wrappers for `blood/kernels/vk_replay_v3.blood` (W11-08:
//! Patch #14 `u32x8.movemask` -> `vmovmskps` and `u8x32.movemask` -> `vpmovmskb`).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_VK_REPLAY_V3=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

unsafe extern "C" {
    fn victory_blood_vr3_anchor() -> u64;
    fn victory_blood_vr3_u32_diff_copy(
        cache: *mut u32,
        cache_len: usize,
        off: u64,
        data: *const u32,
        data_len: usize,
        len: u64,
    ) -> u32;
    fn victory_blood_vr3_push_diff_copy(
        cache: *mut u8,
        cache_len: usize,
        off: u64,
        data: *const u8,
        data_len: usize,
        len: u64,
    ) -> u32;
    fn victory_blood_vr3_desc_bind_diff(
        cache_sets: *const u64,
        cache_sets_len: usize,
        sets: *const u64,
        sets_len: usize,
        set_n: u64,
        cache_dyn: *const u32,
        cache_dyn_len: usize,
        dyn_offs: *const u32,
        dyn_offs_len: usize,
        dyn_n: u64,
    ) -> u32;
    fn victory_blood_vr3_elide_u32_binds(
        keys: *const u32,
        keys_len: usize,
        len: u64,
        out_keep_bits: *mut u8,
        out_keep_bits_len: usize,
    ) -> u64;
    fn victory_blood_vr3_dirty_u32_indices(
        prev: *const u32,
        prev_len: usize,
        curr: *const u32,
        curr_len: usize,
        len: u64,
        out_idx: *mut u32,
        out_idx_len: usize,
        max_out: u64,
    ) -> u64;
    fn victory_blood_vr3_dirty_u32_mask64(
        prev: *const u32,
        prev_len: usize,
        curr: *const u32,
        curr_len: usize,
        len: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_vr3_scan_tags(
        tags: *const u8,
        tags_len: usize,
        len: u64,
        out_barriers: *mut u32,
        out_barriers_len: usize,
        out_passes: *mut u32,
        out_passes_len: usize,
        out_work: *mut u32,
        out_work_len: usize,
        out_counts: *mut u64,
        out_counts_len: usize,
    ) -> u32;
    fn victory_blood_vr3_index_passes(
        tags: *const u8,
        tags_len: usize,
        len: u64,
        out_start: *mut u32,
        out_start_len: usize,
        out_end: *mut u32,
        out_end_len: usize,
        max_passes: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_vr3_scan_indirect_runs(
        kind: *const u8,
        kind_len: usize,
        buf_lo: *const u32,
        buf_lo_len: usize,
        buf_hi: *const u32,
        buf_hi_len: usize,
        len: u64,
        out_start: *mut u32,
        out_start_len: usize,
        out_len: *mut u32,
        out_len_len: usize,
        max_runs: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_vr3_dedup_images_v3(
        img_lo: *const u32,
        img_lo_len: usize,
        img_hi: *const u32,
        img_hi_len: usize,
        k0: *const u64,
        k0_len: usize,
        k1: *const u64,
        k1_len: usize,
        k2: *const u64,
        k2_len: usize,
        layout_qf: *const u64,
        layout_qf_len: usize,
        ss: *const u64,
        ss_len: usize,
        ds: *const u64,
        ds_len: usize,
        sa: *mut u64,
        sa_len: usize,
        da: *mut u64,
        da_len: usize,
        plain: *const u8,
        plain_len: usize,
        count: u64,
    ) -> u64;
}

/// Anchor symbol proving `vk_replay_v3.blood` is linked.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure zero-arg constant C ABI export.
    unsafe { victory_blood_vr3_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 for `vk_replay_v3`.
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

/// Whether `vk_replay_v3` Blood kernels are enabled (default ON when AVX2+BMI1+BMI2
/// are supported; `VICTORY_BLOOD_VK_REPLAY_V3=0|off|false` disables).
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
    let env_on = !std::env::var("VICTORY_BLOOD_VK_REPLAY_V3")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && supported();
    if on {
        let _ = anchor();
    }
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// `u32x8.movemask` (`vmovmskps`) compare-and-copy without reloading on mismatch.
/// Returns `true` if `cache[off..off+data.len()] == data`, else updates `cache` and returns `false`.
#[inline]
pub fn u32_diff_copy(cache: &mut [u32], off: usize, data: &[u32]) -> bool {
    // SAFETY: `cache` and `data` are disjoint valid slices; Blood validates bounds.
    unsafe {
        victory_blood_vr3_u32_diff_copy(
            cache.as_mut_ptr(),
            cache.len(),
            off as u64,
            data.as_ptr(),
            data.len(),
            data.len() as u64,
        ) != 0
    }
}

/// `u8x32.movemask` (`vpmovmskb`) compare-and-copy without reloading on mismatch.
/// Returns `true` if `cache[off..off+data.len()] == data`, else updates `cache` and returns `false`.
#[inline]
pub fn push_diff_copy(cache: &mut [u8], off: usize, data: &[u8]) -> bool {
    // SAFETY: `cache` and `data` are disjoint valid slices; Blood validates bounds.
    unsafe {
        victory_blood_vr3_push_diff_copy(
            cache.as_mut_ptr(),
            cache.len(),
            off as u64,
            data.as_ptr(),
            data.len(),
            data.len() as u64,
        ) != 0
    }
}

/// `u64x4` sets + `u32x8.movemask` dynamic-offset equality check.
#[inline]
pub fn desc_bind_diff(
    cache_sets: &[u64],
    sets: &[u64],
    cache_dyn: &[u32],
    dyn_offs: &[u32],
) -> bool {
    // SAFETY: all slices are valid with exact lengths.
    unsafe {
        victory_blood_vr3_desc_bind_diff(
            cache_sets.as_ptr(),
            cache_sets.len(),
            sets.as_ptr(),
            sets.len(),
            sets.len() as u64,
            cache_dyn.as_ptr(),
            cache_dyn.len(),
            dyn_offs.as_ptr(),
            dyn_offs.len(),
            dyn_offs.len() as u64,
        ) != 0
    }
}

/// Computes packed keep-bitmask bytes (`bit (i & 7)` set iff `i == 0 || keys[i] != keys[i-1]`).
/// Returns total kept count, or `None` if `out_keep_bits` is shorter than `keys.len().div_ceil(8)`.
#[inline]
pub fn elide_u32_binds(keys: &[u32], out_keep_bits: &mut [u8]) -> Option<usize> {
    // SAFETY: `keys` and `out_keep_bits` are disjoint valid slices; Blood checks output length.
    let kept = unsafe {
        victory_blood_vr3_elide_u32_binds(
            keys.as_ptr(),
            keys.len(),
            keys.len() as u64,
            out_keep_bits.as_mut_ptr(),
            out_keep_bits.len(),
        )
    };
    (kept != u64::MAX).then_some(kept as usize)
}

/// Collects indices of differing `u32` slots between `prev` and `curr`.
/// Returns the total count of differing slots (at most `out_idx.len()` written).
#[inline]
pub fn dirty_u32_indices(prev: &[u32], curr: &[u32], out_idx: &mut [u32]) -> usize {
    let len = prev.len().min(curr.len());
    // SAFETY: all slices are disjoint valid slices.
    unsafe {
        victory_blood_vr3_dirty_u32_indices(
            prev.as_ptr(),
            prev.len(),
            curr.as_ptr(),
            curr.len(),
            len as u64,
            out_idx.as_mut_ptr(),
            out_idx.len(),
            out_idx.len() as u64,
        ) as usize
    }
}

/// Returns the exact 64-bit dirty bitmask for up to 64 `u32` slots.
#[inline]
pub fn dirty_u32_mask64(prev: &[u32], curr: &[u32]) -> u64 {
    let len = prev.len().min(curr.len()).min(64);
    // SAFETY: valid slices with exact lengths.
    unsafe {
        victory_blood_vr3_dirty_u32_mask64(
            prev.as_ptr(),
            prev.len(),
            curr.as_ptr(),
            curr.len(),
            len as u64,
        )
    }
}

/// Tag scan counts: `[barriers, passes, work, bind_gfx, clears, begin_cond]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TagScanCounts {
    pub barriers: usize,
    pub passes: usize,
    pub work: usize,
    pub bind_gfx: usize,
    pub clears: usize,
    pub begin_cond: usize,
}

/// Single-pass `u8x32.movemask` command-tag scan collecting barrier, pass, and work indices.
#[inline]
pub fn scan_tags(
    tags: &[u8],
    out_barriers: &mut [u32],
    out_passes: &mut [u32],
    out_work: &mut [u32],
) -> TagScanCounts {
    let mut c = [0u64; 6];
    // SAFETY: all slices are disjoint valid slices.
    let _ = unsafe {
        victory_blood_vr3_scan_tags(
            tags.as_ptr(),
            tags.len(),
            tags.len() as u64,
            out_barriers.as_mut_ptr(),
            out_barriers.len(),
            out_passes.as_mut_ptr(),
            out_passes.len(),
            out_work.as_mut_ptr(),
            out_work.len(),
            c.as_mut_ptr(),
            c.len(),
        )
    };
    TagScanCounts {
        barriers: c[0] as usize,
        passes: c[1] as usize,
        work: c[2] as usize,
        bind_gfx: c[3] as usize,
        clears: c[4] as usize,
        begin_cond: c[5] as usize,
    }
}

/// Single-pass `u8x32.movemask` render-pass command range indexer.
/// Returns total number of passes found (at most `out_start.len().min(out_end.len())` written).
#[inline]
pub fn index_passes(tags: &[u8], out_start: &mut [u32], out_end: &mut [u32]) -> usize {
    let max_passes = out_start.len().min(out_end.len());
    // SAFETY: all slices are disjoint valid slices.
    unsafe {
        victory_blood_vr3_index_passes(
            tags.as_ptr(),
            tags.len(),
            tags.len() as u64,
            out_start.as_mut_ptr(),
            out_start.len(),
            out_end.as_mut_ptr(),
            out_end.len(),
            max_passes as u64,
        ) as usize
    }
}

/// Batch indirect-draw / dispatch coalescing scan over `(kind, buf_lo, buf_hi)`.
/// Returns total number of runs found (at most `out_start.len().min(out_len.len())` written).
#[inline]
pub fn scan_indirect_runs(
    kind: &[u8],
    buf_lo: &[u32],
    buf_hi: &[u32],
    out_start: &mut [u32],
    out_len: &mut [u32],
) -> usize {
    let len = kind.len().min(buf_lo.len()).min(buf_hi.len());
    let max_runs = out_start.len().min(out_len.len());
    // SAFETY: all slices are disjoint valid slices.
    unsafe {
        victory_blood_vr3_scan_indirect_runs(
            kind.as_ptr(),
            kind.len(),
            buf_lo.as_ptr(),
            buf_lo.len(),
            buf_hi.as_ptr(),
            buf_hi.len(),
            len as u64,
            out_start.as_mut_ptr(),
            out_start.len(),
            out_len.as_mut_ptr(),
            out_len.len(),
            max_runs as u64,
        ) as usize
    }
}

/// 8-wide `u32x8.movemask` prefiltered mixed-layout image barrier dedup (`count <= 64`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn dedup_images_v3(
    img_lo: &[u32],
    img_hi: &[u32],
    k0: &[u64],
    k1: &[u64],
    k2: &[u64],
    layout_qf: &[u64],
    ss: &[u64],
    ds: &[u64],
    sa: &mut [u64],
    da: &mut [u64],
    plain: &[u8],
    count: usize,
) -> Option<u64> {
    if count > 64 {
        return None;
    }
    // SAFETY: all slices are valid and disjoint; Blood validates every length upfront.
    let keep = unsafe {
        victory_blood_vr3_dedup_images_v3(
            img_lo.as_ptr(),
            img_lo.len(),
            img_hi.as_ptr(),
            img_hi.len(),
            k0.as_ptr(),
            k0.len(),
            k1.as_ptr(),
            k1.len(),
            k2.as_ptr(),
            k2.len(),
            layout_qf.as_ptr(),
            layout_qf.len(),
            ss.as_ptr(),
            ss.len(),
            ds.as_ptr(),
            ds.len(),
            sa.as_mut_ptr(),
            sa.len(),
            da.as_mut_ptr(),
            da.len(),
            plain.as_ptr(),
            plain.len(),
            count as u64,
        )
    };
    (keep != u64::MAX || count == 64).then_some(keep)
}
