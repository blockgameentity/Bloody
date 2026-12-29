//! Safe Rust wrappers for `blood/kernels/barrier_fast_v3.blood` (W10-03).
//!
//! Zero-trap, 100%-safe AVX2 Blood kernels using Patch #13 `vpmovmskb`.
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_BARRIER_V3=0|off|false` disables.

use std::sync::OnceLock;

pub const DEP_NONE: u64 = u64::MAX;
pub const DEP_IMG_TAG: u64 = 1 << 49;

unsafe extern "C" {
    fn victory_blood_barrier_fast_v3_anchor() -> u64;
    fn victory_blood_bf3_ledger_dedup(soa: *mut u64, soa_len: usize, n: u64) -> u64;
    fn victory_blood_bf3_ledger_flush_single_dedup(
        soa: *mut u64,
        soa_len: usize,
        n: u64,
        d_packed: u64,
        d_vis: u64,
    ) -> u64;
    fn victory_blood_bf3_ledger_flush_batch_dedup(
        soa: *mut u64,
        soa_len: usize,
        n: u64,
        batch_soa: *const u64,
        batch_soa_len: usize,
        bn: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bf3_later_back_v3(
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
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bf3_later_back_images_v3(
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
    fn victory_blood_bf3_lower_batch_v3(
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
    fn victory_blood_bf3_ranges_intersect_aos(
        a: *const u64,
        a_len: usize,
        na: u64,
        b: *const u64,
        b_len: usize,
        nb: u64,
    ) -> u32;
    fn victory_blood_bf3_ranges_cover_aos(
        sup: *const u64,
        sup_len: usize,
        nsup: u64,
        sub: *const u64,
        sub_len: usize,
        nsub: u64,
    ) -> u32;
    fn victory_blood_bf3_ranges_merge_aos(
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
    fn victory_blood_bf3_drop_split_begins_v3(
        barriers: *mut u32,
        barriers_len: usize,
        count: u64,
    ) -> u64;
}

const _: () = {
    assert!(std::mem::size_of::<(u64, u64)>() == 16);
    assert!(std::mem::offset_of!((u64, u64), 0) == 0);
    assert!(std::mem::offset_of!((u64, u64), 1) == 8);
    assert!(std::mem::size_of::<[u32; 4]>() == 16);
};

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `barrier_fast_v3.blood`.
#[inline]
pub fn supported() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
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

/// Parses `VICTORY_BLOOD_BARRIER_V3`: default ON unless `0|off|false`.
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `barrier_fast_v3` dispatch is enabled on this host.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = supported()
            && parse_enabled(std::env::var("VICTORY_BLOOD_BARRIER_V3").ok().as_deref());
        if on {
            let _ = anchor();
        }
        on
    })
}

/// Anchor symbol proving `barrier_fast_v3.blood` is linked.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_barrier_fast_v3_anchor() }
}

/// AVX2 `u64x4` in-place `Ledger::dedup`.
#[inline]
pub fn ledger_dedup(soa: &mut [u64], n: usize) -> usize {
    // SAFETY: `soa` is live and exclusive; Blood checks `soa.len() >= 128 && n <= 64`.
    unsafe { victory_blood_bf3_ledger_dedup(soa.as_mut_ptr(), soa.len(), n as u64) as usize }
}

/// Fused 4-wide AVX2 single-global-barrier `Ledger::flush` + `u64x4` dedup.
#[inline]
pub fn ledger_flush_single_dedup(soa: &mut [u64], n: usize, d_packed: u64, d_vis: u64) -> usize {
    // SAFETY: `soa` is live and exclusive; Blood checks bounds upfront.
    unsafe {
        victory_blood_bf3_ledger_flush_single_dedup(
            soa.as_mut_ptr(),
            soa.len(),
            n as u64,
            d_packed,
            d_vis,
        ) as usize
    }
}

/// Fused multi-barrier global `Ledger::flush` + `u64x4` dedup.
/// `batch_soa` holds `bn` interleaved `(d_packed, d_vis)` pairs.
#[inline]
pub fn ledger_flush_batch_dedup(soa: &mut [u64], n: usize, batch_soa: &[u64], bn: usize) -> Option<usize> {
    // SAFETY: slices are disjoint and live; Blood validates `soa.len() >= 128` and `2*bn <= batch_soa.len()`.
    let out = unsafe {
        victory_blood_bf3_ledger_flush_batch_dedup(
            soa.as_mut_ptr(),
            soa.len(),
            n as u64,
            batch_soa.as_ptr(),
            batch_soa.len(),
            bn as u64,
        )
    };
    (out != u64::MAX).then_some(out as usize)
}

/// Runs `title_barrier::later::back` using Patch #13 `vpmovmskb` backward scan.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn later_back(
    ev_kind: &[u8],
    ev_arg: &[u64],
    ev_n: usize,
    deps_packed: &[u64],
    deps_vis: &[u64],
    deps_n: usize,
    out_at_cmd: &mut [u32],
    out_at_first: &mut [u32],
    out_cols: &mut [u16],
) -> Option<usize> {
    // SAFETY: all slices are live and disjoint; Blood validates every length upfront.
    let cnt = unsafe {
        victory_blood_bf3_later_back_v3(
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
        )
    };
    (cnt != u64::MAX).then_some(cnt as usize)
}

/// Runs `title_barrier::later::back_with_images` using Patch #13 `vpmovmskb` backward scan.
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
        victory_blood_bf3_later_back_images_v3(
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

/// 4-wide AVX2 `u64x4` batch `title_barrier::columns::lower_with`.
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
        victory_blood_bf3_lower_batch_v3(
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

/// Direct interleaved `(start, len)` overlap check (zero SoA unpack).
#[inline]
pub fn ranges_intersect_aos(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    // SAFETY: `[(u64, u64)]` has identical layout to contiguous `[u64; 2]` pairs.
    unsafe {
        victory_blood_bf3_ranges_intersect_aos(
            a.as_ptr().cast::<u64>(),
            a.len().saturating_mul(2),
            a.len() as u64,
            b.as_ptr().cast::<u64>(),
            b.len().saturating_mul(2),
            b.len() as u64,
        ) != 0
    }
}

/// Direct interleaved `(start, len)` sorted-disjoint coverage check (zero SoA unpack).
#[inline]
pub fn ranges_cover_aos(sup: &[(u64, u64)], sub: &[(u64, u64)]) -> bool {
    // SAFETY: `[(u64, u64)]` has identical layout to contiguous `[u64; 2]` pairs.
    unsafe {
        victory_blood_bf3_ranges_cover_aos(
            sup.as_ptr().cast::<u64>(),
            sup.len().saturating_mul(2),
            sup.len() as u64,
            sub.as_ptr().cast::<u64>(),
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
    // SAFETY: disjoint contiguous `[u64; 2]` pairs.
    let n = unsafe {
        victory_blood_bf3_ranges_merge_aos(
            a.as_ptr().cast::<u64>(),
            a.len().saturating_mul(2),
            a.len() as u64,
            b.as_ptr().cast::<u64>(),
            b.len().saturating_mul(2),
            b.len() as u64,
            out.as_mut_ptr().cast::<u64>(),
            out.len().saturating_mul(2),
            out.len() as u64,
        )
    };
    (n != u64::MAX).then_some(n as usize)
}

/// AVX2 `u32x8` in-place compaction of droppable split-begin barriers.
/// Returns the kept entry count, or `None` on invalid input.
#[inline]
pub fn drop_split_begins(barriers: &mut [[u32; 4]]) -> Option<usize> {
    let count = barriers.len();
    // SAFETY: `[[u32; 4]]` is contiguous `u32` words of length `4 * count`.
    let kept = unsafe {
        victory_blood_bf3_drop_split_begins_v3(
            barriers.as_mut_ptr().cast::<u32>(),
            count.saturating_mul(4),
            count as u64,
        )
    };
    (kept != u64::MAX).then_some(kept as usize)
}
