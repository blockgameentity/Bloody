//! Safe Rust wrappers for `blood/kernels/barrier_v2.blood`.
//!
//! Zero-trap, 100%-safe AVX2 Blood kernels for W7-14:
//! - `later_back_images`: exact `title_barrier::later::back_with_images` backward scan
//! - `lower_batch`: branchless batch `title_barrier::columns::lower_with`
//! - `ranges_intersect_aos`: direct interleaved `(start, len)` overlap check
//! - `ranges_cover_aos`: direct interleaved `(start, len)` coverage check
//! - `ranges_merge_aos`: linear O(n+m) sorted-disjoint merge on `(start, len)` pairs
//! - `barriers_disjoint_images`: AVX2 4x4 tiled image-handle collision check
//! - `dedup_images_mixed`: exact mixed-`old_layout` image dedup with AVX2 handle+layout screening

pub const DEP_NONE: u64 = u64::MAX;
pub const DEP_IMG_TAG: u64 = 1 << 49;

unsafe extern "C" {
    fn victory_blood_bv2_anchor() -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bv2_later_back_images(
        ev_kind: *const u8,
        ev_kind_len: usize,
        ev_arg: *const u64,
        ev_arg_len: usize,
        ev_n: u64,
        deps_packed: *const u64,
        deps_packed_len: usize,
        deps_vis: *const u64,
        deps_vis_len: usize,
        deps_n: u64,
        out_at_cmd: *mut u32,
        out_at_cmd_len: usize,
        out_at_first: *mut u32,
        out_at_first_len: usize,
        out_cols: *mut u16,
        out_cols_len: usize,
        out_preserved: *mut u64,
        out_preserved_len: usize,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bv2_lower_batch(
        src_s: *const u64,
        src_s_len: usize,
        dst_s: *const u64,
        dst_s_len: usize,
        src_a: *const u64,
        src_a_len: usize,
        dst_a: *const u64,
        dst_a_len: usize,
        n: u64,
        exact_gfx: u32,
        out_packed: *mut u64,
        out_packed_len: usize,
        out_vis: *mut u64,
        out_vis_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
    fn victory_blood_bv2_ranges_intersect_aos(
        a: *const u64,
        a_len: usize,
        na: u64,
        b: *const u64,
        b_len: usize,
        nb: u64,
    ) -> u32;
    fn victory_blood_bv2_ranges_cover_aos(
        sup: *const u64,
        sup_len: usize,
        nsup: u64,
        sub: *const u64,
        sub_len: usize,
        nsub: u64,
    ) -> u32;
    fn victory_blood_bv2_ranges_merge_aos(
        a: *const u64,
        a_len: usize,
        na: u64,
        b: *const u64,
        b_len: usize,
        nb: u64,
        out: *mut u64,
        out_len: usize,
        cap: u64,
    ) -> u64;
    fn victory_blood_bv2_barriers_disjoint_images(
        prev: *const u64,
        prev_len: usize,
        prev_n: u64,
        next: *const u64,
        next_len: usize,
        next_n: u64,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bv2_dedup_images_mixed(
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
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 for `barrier_v2`.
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

/// Anchor symbol proving `barrier_v2.blood` is linked.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure zero-arg constant C ABI export.
    unsafe { victory_blood_bv2_anchor() }
}

/// Packs a global `Dep` entry for [`later_back_images`].
#[inline]
pub const fn pack_global_dep(src_exec: u16, dst_exec: u16, writes: u16, exact: bool) -> u64 {
    (src_exec as u64)
        | ((dst_exec as u64) << 16)
        | ((writes as u64) << 32)
        | ((exact as u64) << 48)
}

/// Packs a modeled `DepEntry::Image(src_exec)` for [`later_back_images`].
#[inline]
pub const fn pack_image_dep(src_exec: u16) -> u64 {
    (src_exec as u64) | DEP_IMG_TAG
}

/// Runs `title_barrier::later::back_with_images` in Blood.
/// Returns `Some((at_cnt, preserved))`, or `None` on invalid buffer sizes.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn later_back_images(
    ev_kind: &[u8],
    ev_arg: &[u64],
    ev_n: usize,
    deps_packed: &[u64],
    deps_vis: &[u64],
    deps_n: usize,
    out_at_cmd: &mut [u32],
    out_at_first: &mut [u32],
    out_cols: &mut [u16],
) -> Option<(usize, u64)> {
    let mut preserved = [0u64; 1];
    // SAFETY: all slices are live and disjoint; Blood validates every length upfront.
    let cnt = unsafe {
        victory_blood_bv2_later_back_images(
            ev_kind.as_ptr(),
            ev_kind.len(),
            ev_arg.as_ptr(),
            ev_arg.len(),
            ev_n as u64,
            deps_packed.as_ptr(),
            deps_packed.len(),
            deps_vis.as_ptr(),
            deps_vis.len(),
            deps_n as u64,
            out_at_cmd.as_mut_ptr(),
            out_at_cmd.len(),
            out_at_first.as_mut_ptr(),
            out_at_first.len(),
            out_cols.as_mut_ptr(),
            out_cols.len(),
            preserved.as_mut_ptr(),
            preserved.len(),
        )
    };
    (cnt != u64::MAX).then_some((cnt as usize, preserved[0]))
}

/// Branchless batch `title_barrier::columns::lower_with`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn lower_batch(
    src_s: &[u64],
    dst_s: &[u64],
    src_a: &[u64],
    dst_a: &[u64],
    exact_gfx: bool,
    out_packed: &mut [u64],
    out_vis: &mut [u64],
    out_meta: &mut [u64],
) -> bool {
    let n = src_s.len();
    // SAFETY: all slices are live and disjoint; Blood checks every slice len >= n.
    unsafe {
        victory_blood_bv2_lower_batch(
            src_s.as_ptr(),
            src_s.len(),
            dst_s.as_ptr(),
            dst_s.len(),
            src_a.as_ptr(),
            src_a.len(),
            dst_a.as_ptr(),
            dst_a.len(),
            n as u64,
            u32::from(exact_gfx),
            out_packed.as_mut_ptr(),
            out_packed.len(),
            out_vis.as_mut_ptr(),
            out_vis.len(),
            out_meta.as_mut_ptr(),
            out_meta.len(),
        ) != 0
    }
}

const _: () = {
    assert!(std::mem::size_of::<(u64, u64)>() == 16);
    assert!(std::mem::offset_of!((u64, u64), 0) == 0);
    assert!(std::mem::offset_of!((u64, u64), 1) == 8);
};

/// Direct interleaved `(start, len)` overlap check (zero SoA unpack).
#[inline]
pub fn ranges_intersect_aos(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    let a_ptr = a.as_ptr().cast::<u64>();
    let b_ptr = b.as_ptr().cast::<u64>();
    // SAFETY: `[(u64, u64)]` is contiguous `[u64; 2]` pairs with length `2 * len()`.
    unsafe {
        victory_blood_bv2_ranges_intersect_aos(
            a_ptr,
            a.len().saturating_mul(2),
            a.len() as u64,
            b_ptr,
            b.len().saturating_mul(2),
            b.len() as u64,
        ) != 0
    }
}

/// Direct interleaved `(start, len)` sorted-disjoint coverage check.
#[inline]
pub fn ranges_cover_aos(sup: &[(u64, u64)], sub: &[(u64, u64)]) -> bool {
    let sup_ptr = sup.as_ptr().cast::<u64>();
    let sub_ptr = sub.as_ptr().cast::<u64>();
    // SAFETY: `[(u64, u64)]` is contiguous `[u64; 2]` pairs with length `2 * len()`.
    unsafe {
        victory_blood_bv2_ranges_cover_aos(
            sup_ptr,
            sup.len().saturating_mul(2),
            sup.len() as u64,
            sub_ptr,
            sub.len().saturating_mul(2),
            sub.len() as u64,
        ) != 0
    }
}

/// Linear O(n+m) sorted-disjoint merge directly on interleaved `(start, len)` pairs.
/// Returns `Some(merged_len)` or `None` if merged result exceeds `out.len()`.
#[inline]
pub fn ranges_merge_aos(
    a: &[(u64, u64)],
    b: &[(u64, u64)],
    out: &mut [(u64, u64)],
) -> Option<usize> {
    let a_ptr = a.as_ptr().cast::<u64>();
    let b_ptr = b.as_ptr().cast::<u64>();
    let out_ptr = out.as_mut_ptr().cast::<u64>();
    // SAFETY: slices are disjoint contiguous `[u64; 2]` pairs.
    let n = unsafe {
        victory_blood_bv2_ranges_merge_aos(
            a_ptr,
            a.len().saturating_mul(2),
            a.len() as u64,
            b_ptr,
            b.len().saturating_mul(2),
            b.len() as u64,
            out_ptr,
            out.len().saturating_mul(2),
            out.len() as u64,
        )
    };
    (n != u64::MAX).then_some(n as usize)
}

/// AVX2 4x4 tiled image-handle disjointness check for `stream::can_coalesce_barriers`.
#[inline]
pub fn barriers_disjoint_images(prev: &[u64], next: &[u64]) -> bool {
    // SAFETY: both slices are live with exact lengths.
    unsafe {
        victory_blood_bv2_barriers_disjoint_images(
            prev.as_ptr(),
            prev.len(),
            prev.len() as u64,
            next.as_ptr(),
            next.len(),
            next.len() as u64,
        ) != 0
    }
}

/// Exact mixed-`old_layout` image barrier coalescing + subsumption with AVX2 handle+layout screening.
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
    // SAFETY: all slices are live and disjoint; Blood validates every length upfront.
    let keep = unsafe {
        victory_blood_bv2_dedup_images_mixed(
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
