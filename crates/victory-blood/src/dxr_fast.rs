//! Safe Rust wrappers for `blood/kernels/dxr_fast.blood` (W8-14).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_DXR_FAST=0|off|false` disables.

use std::sync::OnceLock;

pub const DXR_FAIL: u64 = u64::MAX;
pub const INSTANCE_BYTES: usize = 64;
pub const ELEMENT_BYTES: usize = 80;
pub const REHYDRATE_BYTES: usize = 48;
pub const MISSED_KEPT: usize = 8;

/// Summary counts produced by [`resolve_instances`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolveStats {
    pub seen: u32,
    pub missed: u32,
    pub degenerate: u32,
    pub empty: u32,
    pub missed_kept: u32,
}

unsafe extern "C" {
    fn victory_blood_dxr_fast_anchor() -> u64;
    fn victory_blood_dxr_resolve_instances(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
        table: *const u64,
        table_len: usize,
        count: u64,
        entries: u64,
        out_stats: *mut u32,
        out_stats_len: usize,
        out_missed: *mut u64,
        out_missed_len: usize,
    ) -> u32;
    fn victory_blood_dxr_diff_instances(
        prev: *const u8,
        prev_len: usize,
        curr: *const u8,
        curr_len: usize,
        count: u64,
        out_indices: *mut u32,
        out_indices_len: usize,
        out_bits: *mut u64,
        out_bits_len: usize,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_dxr_refused_overlaps(
        dests: *const u64,
        dests_len: usize,
        ends: *const u64,
        ends_len: usize,
        has_size: *const u8,
        has_size_len: usize,
        count: u64,
        kept_dests: *mut u64,
        kept_dests_len: usize,
        kept_ends: *mut u64,
        kept_ends_len: usize,
        out_refused: *mut u32,
        out_refused_len: usize,
    ) -> u64;
    fn victory_blood_dxr_extract_build_dests(
        raw: *const u8,
        raw_len: usize,
        count: u64,
        out_dests: *mut u64,
        out_dests_len: usize,
    ) -> u64;
    fn victory_blood_dxr_extract_rehydrate_dests(
        raw: *const u8,
        raw_len: usize,
        count: u64,
        out_dests: *mut u64,
        out_dests_len: usize,
    ) -> u64;
    fn victory_blood_dxr_scratch_stats(
        raw: *const u8,
        raw_len: usize,
        count: u64,
        out_stats: *mut u64,
        out_stats_len: usize,
    ) -> u32;
    fn victory_blood_dxr_packed_index_max_base(
        raw: *const u8,
        raw_len: usize,
        blocks: u64,
        out_max: *mut u64,
        out_max_len: usize,
    ) -> u32;
    fn victory_blood_dxr_pack_blas_table(
        titles: *const u64,
        titles_len: usize,
        hosts: *const u64,
        hosts_len: usize,
        count: u64,
        out: *mut u64,
        out_len: usize,
    ) -> u32;
}

/// Ensures the linker retains all `dxr_fast` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_dxr_fast_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `dxr_fast.blood`.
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

/// Parses `VICTORY_BLOOD_DXR_FAST`: default ON unless `0|off|false`.
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether Blood `dxr_fast` dispatch is enabled on this host.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        supported() && parse_enabled(std::env::var("VICTORY_BLOOD_DXR_FAST").ok().as_deref())
    })
}

/// Translates `count` 64-byte D3D12 instance records from `src` into Vulkan
/// records in `dst`, resolving BLAS addresses via sorted `(title, host)` pairs
/// in `table` (`entries * 2` u64s).
///
/// `out_missed` receives up to `min(out_missed.len(), 8)` distinct missed title
/// addresses. Returns `None` if slice lengths are insufficient.
pub fn resolve_instances(
    src: &[u8],
    dst: &mut [u8],
    table: &[u64],
    count: usize,
    entries: usize,
    out_missed: &mut [u64],
) -> Option<ResolveStats> {
    let mut stats = [0u32; 5];
    let ok = unsafe {
        victory_blood_dxr_resolve_instances(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            table.as_ptr(),
            table.len(),
            count as u64,
            entries as u64,
            stats.as_mut_ptr(),
            stats.len(),
            out_missed.as_mut_ptr(),
            out_missed.len(),
        )
    };
    (ok == 1).then_some(ResolveStats {
        seen: stats[0],
        missed: stats[1],
        degenerate: stats[2],
        empty: stats[3],
        missed_kept: stats[4],
    })
}

/// Diffs `count` 64-byte instance records between `prev` and `curr` using AVX2
/// 256-bit loads.
///
/// If `out_indices` is non-empty, its length must be `>= count`.
/// If `out_bits` is non-empty, its length must be `>= count.div_ceil(64)`.
/// Returns the total number of dirty instances, or `None` on invalid lengths.
pub fn diff_instances(
    prev: &[u8],
    curr: &[u8],
    count: usize,
    out_indices: &mut [u32],
    out_bits: &mut [u64],
) -> Option<usize> {
    let dirty = unsafe {
        victory_blood_dxr_diff_instances(
            prev.as_ptr(),
            prev.len(),
            curr.as_ptr(),
            curr.len(),
            count as u64,
            out_indices.as_mut_ptr(),
            out_indices.len(),
            out_bits.as_mut_ptr(),
            out_bits.len(),
        )
    };
    (dirty != DXR_FAIL).then_some(dirty as usize)
}

/// Exact `dxr_bounds::refused` pairwise overlap check over `(dest, end)` spans.
/// `kept_dests`, `kept_ends`, and `out_refused` must each have length `>= count`.
/// Returns the count of refused indices written to `out_refused`.
pub fn refused_overlaps(
    dests: &[u64],
    ends: &[u64],
    has_size: &[u8],
    count: usize,
    kept_dests: &mut [u64],
    kept_ends: &mut [u64],
    out_refused: &mut [u32],
) -> Option<usize> {
    let n = unsafe {
        victory_blood_dxr_refused_overlaps(
            dests.as_ptr(),
            dests.len(),
            ends.as_ptr(),
            ends.len(),
            has_size.as_ptr(),
            has_size.len(),
            count as u64,
            kept_dests.as_mut_ptr(),
            kept_dests.len(),
            kept_ends.as_mut_ptr(),
            kept_ends.len(),
            out_refused.as_mut_ptr(),
            out_refused.len(),
        )
    };
    (n != DXR_FAIL).then_some(n as usize)
}

/// Extracts plausible build destinations from `count` 80-byte `Element` records.
pub fn extract_build_dests(raw: &[u8], count: usize, out_dests: &mut [u64]) -> Option<usize> {
    let n = unsafe {
        victory_blood_dxr_extract_build_dests(
            raw.as_ptr(),
            raw.len(),
            count as u64,
            out_dests.as_mut_ptr(),
            out_dests.len(),
        )
    };
    (n != DXR_FAIL).then_some(n as usize)
}

/// Extracts plausible rehydrate destinations from `count` 48-byte `Rehydrate` records.
pub fn extract_rehydrate_dests(raw: &[u8], count: usize, out_dests: &mut [u64]) -> Option<usize> {
    let n = unsafe {
        victory_blood_dxr_extract_rehydrate_dests(
            raw.as_ptr(),
            raw.len(),
            count as u64,
            out_dests.as_mut_ptr(),
            out_dests.len(),
        )
    };
    (n != DXR_FAIL).then_some(n as usize)
}

/// Computes `(sum, peak)` of `scratch` (`u64` at byte offset 40) across `count`
/// 80-byte `Element` records with saturating addition.
pub fn scratch_stats(raw: &[u8], count: usize) -> Option<(u64, u64)> {
    let mut out = [0u64; 2];
    let ok = unsafe {
        victory_blood_dxr_scratch_stats(
            raw.as_ptr(),
            raw.len(),
            count as u64,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    (ok == 1).then_some((out[0], out[1]))
}

/// Computes the maximum base index across `blocks` 16-byte packed-index block
/// records starting at `raw[0]` (offset 12 of the packed index buffer).
pub fn packed_index_max_base(raw: &[u8], blocks: usize) -> Option<u64> {
    let mut out = [0u64; 1];
    let ok = unsafe {
        victory_blood_dxr_packed_index_max_base(
            raw.as_ptr(),
            raw.len(),
            blocks as u64,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    (ok == 1).then_some(out[0])
}

/// Packs parallel `(titles, hosts)` slices into interleaved `[title, host]` u64 pairs.
pub fn pack_blas_table(titles: &[u64], hosts: &[u64], count: usize, out: &mut [u64]) -> bool {
    unsafe {
        victory_blood_dxr_pack_blas_table(
            titles.as_ptr(),
            titles.len(),
            hosts.as_ptr(),
            hosts.len(),
            count as u64,
            out.as_mut_ptr(),
            out.len(),
        ) == 1
    }
}
