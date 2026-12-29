//! Safe Rust wrappers for `blood/kernels/vk_replay_v2.blood`.
//!
//! Zero-trap, 100%-safe AVX2 kernels for `victory-vulkan`'s remaining pure-Rust
//! command-stream replay loops:
//! - `translate_enhanced`: full `enhanced_memory_barrier_full` including `sync_none` + `slim_v2`
//! - `reduce_memory`: full `reduce_memory_barriers_v2` including `tight_v2` + `slim_v2`
//! - `dedup_images_mixed`: zero-collision exact mixed-`old_layout` image barrier dedup
//! - `fold_images`: single-pass AVX2 classify/drop/fold core for `same_layout_v2`
//! - `push_diff_copy`: AVX2 32-byte compare-and-copy for `PushCache`
//! - `desc_bind_diff`: AVX2 compare for `DescBind` sets and dynamic offsets

pub const ENH_FLAG_DROP_CROSS_R2R: u32 = 1 << 0;
pub const ENH_FLAG_SYNC_NONE: u32 = 1 << 1;
pub const ENH_FLAG_EXACT_INDIRECT: u32 = 1 << 2;
pub const ENH_FLAG_SLIM_V2: u32 = 1 << 3;

pub const RED_FLAG_TIGHT: u32 = 1 << 0;
pub const RED_FLAG_TIGHT_V2: u32 = 1 << 1;
pub const RED_FLAG_SLIM_V2: u32 = 1 << 2;

pub const FOLD_FLAG_DROP_R2R: u32 = 1 << 0;
pub const FOLD_FLAG_TIGHT: u32 = 1 << 1;

pub const FOLD_IMG_PLAIN: u8 = 1 << 0;
pub const FOLD_IMG_WAS_ATT: u8 = 1 << 1;
pub const FOLD_IMG_IS_ATT_LAYOUT: u8 = 1 << 2;

pub const FOLD_ACT_DROP: u8 = 0;
pub const FOLD_ACT_KEEP: u8 = 1;
pub const FOLD_ACT_FOLD_ATT: u8 = 2;
pub const FOLD_ACT_LOWER_NON_ATT: u8 = 3;

unsafe extern "C" {
    fn victory_blood_vr2_anchor() -> u64;
    fn victory_blood_vr2_translate_enhanced(
        raw: *const u32,
        raw_len: usize,
        count: u64,
        flags: u32,
        out: *mut u64,
        out_len: usize,
        stats: *mut u64,
        stats_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_vr2_reduce_memory(
        src_s: *mut u64,
        src_s_len: usize,
        dst_s: *mut u64,
        dst_s_len: usize,
        src_a: *mut u64,
        src_a_len: usize,
        dst_a: *mut u64,
        dst_a_len: usize,
        count: u64,
        flags: u32,
        scratch: *mut u64,
        scratch_len: usize,
        out_counts: *mut u64,
        out_counts_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_vr2_dedup_images_mixed(
        img: *const u64,
        img_len: usize,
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
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_vr2_fold_images(
        mem_ss: *const u64,
        mem_ss_len: usize,
        mem_ds: *const u64,
        mem_ds_len: usize,
        mem_sa: *const u64,
        mem_sa_len: usize,
        mem_da: *const u64,
        mem_da_len: usize,
        m_count: u64,
        im_ss: *const u64,
        im_ss_len: usize,
        im_ds: *const u64,
        im_ds_len: usize,
        im_sa: *const u64,
        im_sa_len: usize,
        im_da: *const u64,
        im_da_len: usize,
        im_flags: *const u8,
        im_flags_len: usize,
        i_count: u64,
        drop_flags: u32,
        scratch: *mut u64,
        scratch_len: usize,
        out_action: *mut u8,
        out_action_len: usize,
        out_att: *mut u64,
        out_att_len: usize,
    ) -> u32;
    fn victory_blood_vr2_push_diff_copy(
        cache: *mut u8,
        cache_len: usize,
        off: u64,
        data: *const u8,
        data_len: usize,
        len: u64,
    ) -> u32;
    fn victory_blood_vr2_desc_bind_diff(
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
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 for `vk_replay_v2`.
#[inline]
pub fn supported() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Anchor symbol proving `vk_replay_v2.blood` is linked.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure zero-arg constant C ABI export.
    unsafe { victory_blood_vr2_anchor() }
}

/// Output of [`translate_enhanced`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnhancedResult {
    /// `0` = None, `1` = `Barrier::Memory`, `2` = `Barrier::MemoryScoped`.
    pub kind: u64,
    pub widened_without_bit: bool,
    pub src_stage: u64,
    pub dst_stage: u64,
    pub src_access: u64,
    pub dst_access: u64,
    pub indirect_omitted: bool,
    /// `[r2r_batch, r2r_empty, sn_skip, sn_narrow, zero_sync, all_stage, no_acc, ds_read, cross_stage, half_r2r_dropped]`.
    pub stats: [u64; 10],
}

/// Translates D3D12 Enhanced Barrier masks with full `sync_none` + `slim_v2` support.
#[inline]
pub fn translate_enhanced(barriers: &[[u32; 4]], flags: u32) -> Option<EnhancedResult> {
    let mut out = [0u64; 7];
    let mut stats = [0u64; 10];
    let raw_ptr = barriers.as_ptr().cast::<u32>();
    let raw_len = barriers.len().checked_mul(4)?;
    // SAFETY: `barriers` is contiguous `[u32; 4]`, `out` and `stats` are disjoint owned arrays.
    let ok = unsafe {
        victory_blood_vr2_translate_enhanced(
            raw_ptr,
            raw_len,
            barriers.len() as u64,
            flags,
            out.as_mut_ptr(),
            out.len(),
            stats.as_mut_ptr(),
            stats.len(),
        )
    };
    (ok != 0).then_some(EnhancedResult {
        kind: out[0],
        widened_without_bit: out[1] != 0,
        src_stage: out[2],
        dst_stage: out[3],
        src_access: out[4],
        dst_access: out[5],
        indirect_omitted: out[6] != 0,
        stats,
    })
}

/// Scratch buffer reused across [`reduce_memory`] and [`fold_images`] calls.
#[derive(Default)]
pub struct ReplayScratch {
    words: Vec<u64>,
}

impl ReplayScratch {
    #[inline]
    pub fn ensure(&mut self, needed: usize) -> &mut [u64] {
        if self.words.len() < needed {
            self.words.resize(needed.max(64), 0);
        }
        &mut self.words[..needed]
    }
}

/// Reduces SoA memory barriers in place, returning `(new_len, subsumed, merged, mem_read_merged)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn reduce_memory(
    src_s: &mut [u64],
    dst_s: &mut [u64],
    src_a: &mut [u64],
    dst_a: &mut [u64],
    count: usize,
    flags: u32,
    scratch: &mut ReplayScratch,
) -> Option<(usize, usize, usize, usize)> {
    if count > src_s.len() || count > dst_s.len() || count > src_a.len() || count > dst_a.len() {
        return None;
    }
    let sc = scratch.ensure(count.checked_mul(5)?);
    let mut out_counts = [0u64; 4];
    // SAFETY: all slices are disjoint and lengths match the validated pointers.
    let ok = unsafe {
        victory_blood_vr2_reduce_memory(
            src_s.as_mut_ptr(),
            src_s.len(),
            dst_s.as_mut_ptr(),
            dst_s.len(),
            src_a.as_mut_ptr(),
            src_a.len(),
            dst_a.as_mut_ptr(),
            dst_a.len(),
            count as u64,
            flags,
            sc.as_mut_ptr(),
            sc.len(),
            out_counts.as_mut_ptr(),
            out_counts.len(),
        )
    };
    (ok != 0).then_some((
        out_counts[0] as usize,
        out_counts[1] as usize,
        out_counts[2] as usize,
        out_counts[3] as usize,
    ))
}

/// Coalesces and subsumes up to 64 plain same-layout `ImageMemoryBarrier2` entries
/// with mixed `old_layout` and `src_queue_family_index` values.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn dedup_images_mixed(
    img: &[u64],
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
        victory_blood_vr2_dedup_images_mixed(
            img.as_ptr(),
            img.len(),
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

/// Result of [`fold_images`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoldResult {
    pub att_src_stage: u64,
    pub att_dst_stage: u64,
    pub att_src_access: u64,
    pub att_dst_access: u64,
    pub att_count: usize,
    pub non_att_count: usize,
    pub dropped: usize,
    pub r2r_dropped: usize,
}

/// Single-pass AVX2 classify/drop/fold core for `same_layout_v2::fold_after_rewrite`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fold_images(
    mem_ss: &[u64],
    mem_ds: &[u64],
    mem_sa: &[u64],
    mem_da: &[u64],
    m_count: usize,
    im_ss: &[u64],
    im_ds: &[u64],
    im_sa: &[u64],
    im_da: &[u64],
    im_flags: &[u8],
    i_count: usize,
    drop_flags: u32,
    scratch: &mut ReplayScratch,
    out_action: &mut [u8],
) -> Option<FoldResult> {
    if out_action.len() < i_count {
        return None;
    }
    let sc = scratch.ensure(m_count.checked_mul(4)?.max(1));
    let mut out_att = [0u64; 8];
    // SAFETY: all slices are valid and disjoint; Blood validates every length upfront.
    let ok = unsafe {
        victory_blood_vr2_fold_images(
            mem_ss.as_ptr(),
            mem_ss.len(),
            mem_ds.as_ptr(),
            mem_ds.len(),
            mem_sa.as_ptr(),
            mem_sa.len(),
            mem_da.as_ptr(),
            mem_da.len(),
            m_count as u64,
            im_ss.as_ptr(),
            im_ss.len(),
            im_ds.as_ptr(),
            im_ds.len(),
            im_sa.as_ptr(),
            im_sa.len(),
            im_da.as_ptr(),
            im_da.len(),
            im_flags.as_ptr(),
            im_flags.len(),
            i_count as u64,
            drop_flags,
            sc.as_mut_ptr(),
            sc.len(),
            out_action.as_mut_ptr(),
            out_action.len(),
            out_att.as_mut_ptr(),
            out_att.len(),
        )
    };
    (ok != 0).then_some(FoldResult {
        att_src_stage: out_att[0],
        att_dst_stage: out_att[1],
        att_src_access: out_att[2],
        att_dst_access: out_att[3],
        att_count: out_att[4] as usize,
        non_att_count: out_att[5] as usize,
        dropped: out_att[6] as usize,
        r2r_dropped: out_att[7] as usize,
    })
}

/// AVX2 32-byte compare-and-copy for `PushCache::check_and_store`.
/// Returns `true` if `cache[off..off+data.len()] == data`, else copies `data` and returns `false`.
#[inline]
pub fn push_diff_copy(cache: &mut [u8], off: usize, data: &[u8]) -> bool {
    // SAFETY: `cache` is exclusively borrowed, `data` is disjoint, Blood validates bounds.
    unsafe {
        victory_blood_vr2_push_diff_copy(
            cache.as_mut_ptr(),
            cache.len(),
            off as u64,
            data.as_ptr(),
            data.len(),
            data.len() as u64,
        ) != 0
    }
}

/// AVX2 compare for `DescBind::check_and_store`.
/// Returns `true` if both `sets` and `dyn_offs` match exactly.
#[inline]
pub fn desc_bind_diff(
    cache_sets: &[u64],
    sets: &[u64],
    cache_dyn: &[u32],
    dyn_offs: &[u32],
) -> bool {
    let set_n = sets.len();
    let dyn_n = dyn_offs.len();
    // SAFETY: all slices are valid with exact lengths.
    unsafe {
        victory_blood_vr2_desc_bind_diff(
            cache_sets.as_ptr(),
            cache_sets.len(),
            sets.as_ptr(),
            sets.len(),
            set_n as u64,
            cache_dyn.as_ptr(),
            cache_dyn.len(),
            dyn_offs.as_ptr(),
            dyn_offs.len(),
            dyn_n as u64,
        ) != 0
    }
}
