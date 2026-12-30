//! Safe Rust wrappers for `blood/kernels/dxr_fast_v2.blood` (W12-04).
//!
//! Uses Patch #13 (`vpmovmskb`), Patch #14 (`vmovmskps`/`vpshufb`), and
//! Patch #15 (`vblendvps`/`vpblendvb`) for zero-trap AVX2 DXR instance
//! resolution and acceleration-structure prep.
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_DXR_V2=0|off|false` disables.

use std::sync::OnceLock;

pub const DXR2_FAIL: u64 = u64::MAX;
pub const INSTANCE_BYTES: usize = 64;
pub const ELEMENT_BYTES: usize = 80;
pub const MISSED_KEPT: usize = 8;

/// Summary counts produced by [`resolve_instances`] and [`resolve_instances_swisstable`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolveStats {
    pub seen: u32,
    pub missed: u32,
    pub degenerate: u32,
    pub empty: u32,
    pub missed_kept: u32,
}

/// Reusable power-of-two mirrored SwissTable for O(1) BLAS VA resolution.
#[derive(Clone, Debug, Default)]
pub struct BlasSwissTable {
    pub ctrl: Vec<u8>,
    pub keys: Vec<u64>,
    pub vals: Vec<u64>,
    pub mask: u64,
    pub len: usize,
}

impl BlasSwissTable {
    /// Builds (or rebuilds in place) from interleaved `[title, host]` pairs.
    /// Skips entries with `title == 0` or `host == 0`.
    pub fn rebuild(&mut self, pairs: &[u64], entries: usize) -> bool {
        if pairs.len() < entries.saturating_mul(2) {
            return false;
        }
        // Keep load factor <= 0.50 (minimum 32 slots).
        let cap = entries.saturating_mul(2).max(32).next_power_of_two();
        self.mask = (cap - 1) as u64;
        self.ctrl.resize(cap + 32, 0x80);
        self.keys.resize(cap, 0);
        self.vals.resize(cap, 0);
        let n = unsafe {
            victory_blood_dxr2_build_swisstable(
                pairs.as_ptr(),
                pairs.len(),
                entries as u64,
                self.ctrl.as_mut_ptr(),
                self.ctrl.len(),
                self.keys.as_mut_ptr(),
                self.keys.len(),
                self.vals.as_mut_ptr(),
                self.vals.len(),
                self.mask,
            )
        };
        if n == DXR2_FAIL {
            self.len = 0;
            return false;
        }
        self.len = n as usize;
        true
    }
}

unsafe extern "C" {
    fn victory_blood_dxr2_anchor() -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_dxr2_resolve_instances(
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
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_dxr2_build_swisstable(
        pairs: *const u64,
        pairs_len: usize,
        entries: u64,
        ctrl: *mut u8,
        ctrl_len: usize,
        keys: *mut u64,
        keys_len: usize,
        vals: *mut u64,
        vals_len: usize,
        mask: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_dxr2_resolve_instances_swisstable(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
        ctrl: *const u8,
        ctrl_len: usize,
        keys: *const u64,
        keys_len: usize,
        vals: *const u64,
        vals_len: usize,
        mask: u64,
        count: u64,
        out_stats: *mut u32,
        out_stats_len: usize,
        out_missed: *mut u64,
        out_missed_len: usize,
    ) -> u32;
    fn victory_blood_dxr2_diff_instances(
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
    fn victory_blood_dxr2_refused_overlaps(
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
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_dxr2_plan_build_batches(
        top: *const u8,
        top_len: usize,
        dst: *const u64,
        dst_len: usize,
        src: *const u64,
        src_len: usize,
        scratch: *const u64,
        scratch_len: usize,
        count: u64,
        out_starts: *mut u32,
        out_starts_len: usize,
        out_ends: *mut u32,
        out_ends_len: usize,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_dxr2_plan_op_batches(
        kind: *const u8,
        kind_len: usize,
        dst_s: *const u64,
        dst_s_len: usize,
        dst_e: *const u64,
        dst_e_len: usize,
        src_s: *const u64,
        src_s_len: usize,
        src_e: *const u64,
        src_e_len: usize,
        scr_s: *const u64,
        scr_s_len: usize,
        scr_e: *const u64,
        scr_e_len: usize,
        count: u64,
        out_starts: *mut u32,
        out_starts_len: usize,
    ) -> u64;
    fn victory_blood_dxr2_ranges_overlap_any(
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        count: u64,
        q_start: u64,
        q_end: u64,
    ) -> u64;
    fn victory_blood_dxr2_pack_blas_table_bytes(
        titles: *const u64,
        titles_len: usize,
        hosts: *const u64,
        hosts_len: usize,
        count: u64,
        out: *mut u8,
        out_len: usize,
    ) -> u32;
    fn victory_blood_dxr2_filter_plausible_dests(
        raw: *const u8,
        raw_len: usize,
        count: u64,
        out_dests: *mut u64,
        out_dests_len: usize,
    ) -> u64;
}

/// Ensures the linker retains all `dxr_fast_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_dxr2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `dxr_fast_v2.blood`.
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

/// Parses `VICTORY_BLOOD_DXR_V2`: default ON unless `0|off|false`.
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether Blood `dxr_fast_v2` dispatch is enabled on this host.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        supported() && parse_enabled(std::env::var("VICTORY_BLOOD_DXR_V2").ok().as_deref())
    })
}

/// 8-wide AVX2 batch instance resolver (`vmovmskps` + `vblendvps` + `vpblendvb` +
/// branchless `cmov` binary search).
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
        victory_blood_dxr2_resolve_instances(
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

/// 8-wide AVX2 batch instance resolver backed by an O(1) [`BlasSwissTable`].
pub fn resolve_instances_swisstable(
    src: &[u8],
    dst: &mut [u8],
    table: &BlasSwissTable,
    count: usize,
    out_missed: &mut [u64],
) -> Option<ResolveStats> {
    let mut stats = [0u32; 5];
    let ok = unsafe {
        victory_blood_dxr2_resolve_instances_swisstable(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            table.ctrl.as_ptr(),
            table.ctrl.len(),
            table.keys.as_ptr(),
            table.keys.len(),
            table.vals.as_ptr(),
            table.vals.len(),
            table.mask,
            count as u64,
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

/// AVX2 dirty-instance differ using `u8x32.movemask` (`vpmovmskb`) + `vptest`.
pub fn diff_instances(
    prev: &[u8],
    curr: &[u8],
    count: usize,
    out_indices: &mut [u32],
    out_bits: &mut [u64],
) -> Option<usize> {
    let dirty = unsafe {
        victory_blood_dxr2_diff_instances(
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
    (dirty != DXR2_FAIL).then_some(dirty as usize)
}

/// Exact `dxr_bounds::refused` with O(1) bbox fast-reject + 2x-unrolled AVX2 `u64x4`.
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
        victory_blood_dxr2_refused_overlaps(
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
    (n != DXR2_FAIL).then_some(n as usize)
}

/// AVX2 `u64x4` handle-conflict batch planner (`plan_build_batches_into`).
pub fn plan_build_batches(
    top: &[u8],
    dst: &[u64],
    src: &[u64],
    scratch: &[u64],
    count: usize,
    out_starts: &mut [u32],
    out_ends: &mut [u32],
) -> Option<usize> {
    let n = unsafe {
        victory_blood_dxr2_plan_build_batches(
            top.as_ptr(),
            top.len(),
            dst.as_ptr(),
            dst.len(),
            src.as_ptr(),
            src.len(),
            scratch.as_ptr(),
            scratch.len(),
            count as u64,
            out_starts.as_mut_ptr(),
            out_starts.len(),
            out_ends.as_mut_ptr(),
            out_ends.len(),
        )
    };
    (n != DXR2_FAIL).then_some(n as usize)
}

/// AVX2 `u64x4` byte-range conflict batch planner (`dxr_record::plan_op_batches`).
#[allow(clippy::too_many_arguments)]
pub fn plan_op_batches(
    kind: &[u8],
    dst_s: &[u64],
    dst_e: &[u64],
    src_s: &[u64],
    src_e: &[u64],
    scr_s: &[u64],
    scr_e: &[u64],
    count: usize,
    out_starts: &mut [u32],
) -> Option<usize> {
    let n = unsafe {
        victory_blood_dxr2_plan_op_batches(
            kind.as_ptr(),
            kind.len(),
            dst_s.as_ptr(),
            dst_s.len(),
            dst_e.as_ptr(),
            dst_e.len(),
            src_s.as_ptr(),
            src_s.len(),
            src_e.as_ptr(),
            src_e.len(),
            scr_s.as_ptr(),
            scr_s.len(),
            scr_e.as_ptr(),
            scr_e.len(),
            count as u64,
            out_starts.as_mut_ptr(),
            out_starts.len(),
        )
    };
    (n != DXR2_FAIL).then_some(n as usize)
}

/// Returns the first index whose `[starts[j], ends[j])` overlaps `[q_start, q_end)`.
pub fn ranges_overlap_any(
    starts: &[u64],
    ends: &[u64],
    count: usize,
    q_start: u64,
    q_end: u64,
) -> Option<usize> {
    let idx = unsafe {
        victory_blood_dxr2_ranges_overlap_any(
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            count as u64,
            q_start,
            q_end,
        )
    };
    (idx != DXR2_FAIL).then_some(idx as usize)
}

/// AVX2 `u64x4` 4-entry (64B) interleaved `(title, host)` byte packer.
pub fn pack_blas_table_bytes(titles: &[u64], hosts: &[u64], count: usize, out: &mut [u8]) -> bool {
    unsafe {
        victory_blood_dxr2_pack_blas_table_bytes(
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

/// 8-wide plausible-destination extractor using `vpshufb` + `vmovmskps`.
pub fn filter_plausible_dests(raw: &[u8], count: usize, out_dests: &mut [u64]) -> Option<usize> {
    let n = unsafe {
        victory_blood_dxr2_filter_plausible_dests(
            raw.as_ptr(),
            raw.len(),
            count as u64,
            out_dests.as_mut_ptr(),
            out_dests.len(),
        )
    };
    (n != DXR2_FAIL).then_some(n as usize)
}
