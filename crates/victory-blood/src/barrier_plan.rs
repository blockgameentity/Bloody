//! Safe Rust wrappers for `blood/kernels/barrier_plan.blood`.
//!
//! Zero-`setjmp`, 100%-safe AVX2/branchless kernels for `victory-vulkan`
//! enhanced barrier translation, memory barrier reduction/merging, same-layout
//! image barrier filtering, and `frame_graph::elide` window scanning.

pub const UNMODELLED: u64 = u64::MAX;

pub const FLAG_DROP_CROSS_R2R: u32 = 1 << 0;
pub const FLAG_SYNC_NONE: u32 = 1 << 1;
pub const FLAG_EXACT_INDIRECT: u32 = 1 << 2;

pub const REDUCE_TIGHT: u32 = 1 << 0;
pub const REDUCE_TIGHT_V2: u32 = 1 << 1;

pub const IMG_DROP_R2R: u32 = 1 << 0;
pub const IMG_TIGHT: u32 = 1 << 1;

pub const EV_WORK: u8 = 0;
pub const EV_EDGE: u8 = 1;
pub const EV_DEP_NONTITLE: u8 = 2;
pub const EV_DEP_TITLE: u8 = 3;
pub const EV_GLOBAL: u8 = 4;
pub const EV_SAME_IMG: u8 = 5;
pub const EV_FORGET_NON: u8 = 6;
pub const EV_FORGET_TITLE: u8 = 7;
pub const EV_MUST_KEEP: u8 = 0x80;
pub const EV_LEFT_OUT: u8 = 1;

/// Output of [`translate_enhanced`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EnhancedResult {
    /// `0 = None`, `1 = Memory`, `2 = MemoryScoped`.
    pub kind: u64,
    pub widened_without_bit: bool,
    pub indirect_omitted: bool,
    pub src_stage: u64,
    pub dst_stage: u64,
    pub src_access: u64,
    pub dst_access: u64,
    /// `[r2r_dropped_in_batch, r2r_dropped_empty, sync_none_skipped,
    /// sync_none_narrower, skip_zero_sync, skip_all_stage, skip_no_access,
    /// skip_ds_read, skip_cross_stage]`.
    pub stats: [u64; 9],
}

unsafe extern "C" {
    fn victory_blood_barrier_plan_anchor() -> u64;
    fn victory_blood_barrier_translate_enhanced(
        raw: *const u32,
        raw_len: usize,
        count: u64,
        flags: u32,
        out: *mut u64,
        out_len: usize,
        stats: *mut u64,
        stats_len: usize,
    ) -> u32;
    fn victory_blood_barrier_expand_stages_batch(
        stages: *const u64,
        stages_len: usize,
        out: *mut u64,
        out_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_barrier_reduce_memory(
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
    fn victory_blood_barrier_same_layout_images(
        mem_ss: *const u64,
        mem_ss_len: usize,
        mem_ds: *const u64,
        mem_ds_len: usize,
        mem_sa: *const u64,
        mem_sa_len: usize,
        mem_da: *const u64,
        mem_da_len: usize,
        mem_count: u64,
        im_ss: *const u64,
        im_ss_len: usize,
        im_ds: *const u64,
        im_ds_len: usize,
        im_sa: *const u64,
        im_sa_len: usize,
        im_da: *const u64,
        im_da_len: usize,
        im_plain: *const u8,
        im_plain_len: usize,
        im_count: u64,
        flags: u32,
        scratch: *mut u64,
        scratch_len: usize,
        keep: *mut u8,
        keep_len: usize,
        out_counts: *mut u64,
        out_counts_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_barrier_elide_scan(
        kinds: *const u8,
        kinds_len: usize,
        ss: *const u64,
        ss_len: usize,
        ds: *const u64,
        ds_len: usize,
        sa: *const u64,
        sa_len: usize,
        da: *const u64,
        da_len: usize,
        exec_s: *const u64,
        exec_s_len: usize,
        exec_d: *const u64,
        exec_d_len: usize,
        n: u64,
        max_win: u64,
        flags: *mut u8,
        flags_len: usize,
        out_stats: *mut u64,
        out_stats_len: usize,
    ) -> u32;
}

/// Ensures the linker retains the `barrier_plan` `@c_fn` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory dereference.
    unsafe { victory_blood_barrier_plan_anchor() }
}

/// Whether this CPU supports the AVX2 + BMI1 instructions used by the kernels.
pub fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Translates a batch of D3D12 enhanced barriers `&[[u32; 4]]` in Blood.
#[inline]
pub fn translate_enhanced(barriers: &[[u32; 4]], flags: u32) -> Option<EnhancedResult> {
    let mut out = [0u64; 7];
    let mut stats = [0u64; 9];
    let raw_ptr = barriers.as_ptr().cast::<u32>();
    let raw_len = barriers.len() * 4;
    // SAFETY: `[u32; 4]` is tightly packed as 4 `u32`s; all slices match their lengths.
    let ok = unsafe {
        victory_blood_barrier_translate_enhanced(
            raw_ptr,
            raw_len,
            barriers.len() as u64,
            flags,
            out.as_mut_ptr(),
            out.len(),
            stats.as_mut_ptr(),
            stats.len(),
        ) == 1
    };
    ok.then_some(EnhancedResult {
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

/// Batch expands `VkPipelineStageFlags2` values (`UNMODELLED` on unmodelled bits).
#[inline]
pub fn expand_stages_batch(stages: &[u64], out: &mut [u64]) -> bool {
    // SAFETY: valid slice pointers and lengths; `out` is exclusive.
    unsafe {
        victory_blood_barrier_expand_stages_batch(
            stages.as_ptr(),
            stages.len(),
            out.as_mut_ptr(),
            out.len(),
        ) == 1
    }
}

/// Packed scratch buffer reused across [`reduce_memory`] and [`same_layout_images`] calls.
#[derive(Default)]
pub struct ReduceScratch {
    pub buf: Vec<u64>,
}

impl ReduceScratch {
    #[inline]
    pub fn ensure(&mut self, n: usize) {
        let need = n * 5;
        if self.buf.len() < need {
            self.buf.resize(need, 0);
        }
    }
}

/// Flat SoA `reduce_memory_barriers_v2`. Returns `Some((new_len, subsumed, merged))`.
#[inline]
pub fn reduce_memory(
    src_s: &mut [u64],
    dst_s: &mut [u64],
    src_a: &mut [u64],
    dst_a: &mut [u64],
    count: usize,
    flags: u32,
    scratch: &mut ReduceScratch,
) -> Option<(usize, usize, usize)> {
    scratch.ensure(count);
    let mut out_counts = [0u64; 3];
    // SAFETY: all slices are live, mutually exclusive, and at least `count` (`5*count` for scratch).
    let ok = unsafe {
        victory_blood_barrier_reduce_memory(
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
            scratch.buf.as_mut_ptr(),
            scratch.buf.len(),
            out_counts.as_mut_ptr(),
            out_counts.len(),
        ) == 1
    };
    ok.then_some((out_counts[0] as usize, out_counts[1] as usize, out_counts[2] as usize))
}

/// Flat SoA `same_layout_images_tight`. Returns `Some((dropped, r2r_dropped))`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn same_layout_images(
    mem_ss: &[u64],
    mem_ds: &[u64],
    mem_sa: &[u64],
    mem_da: &[u64],
    mem_count: usize,
    im_ss: &[u64],
    im_ds: &[u64],
    im_sa: &[u64],
    im_da: &[u64],
    im_plain: &[u8],
    im_count: usize,
    flags: u32,
    scratch: &mut ReduceScratch,
    keep: &mut [u8],
) -> Option<(usize, usize)> {
    scratch.ensure(mem_count);
    let mut out_counts = [0u64; 2];
    // SAFETY: all slices are live, mutually exclusive for mut outputs, with matching lengths.
    let ok = unsafe {
        victory_blood_barrier_same_layout_images(
            mem_ss.as_ptr(),
            mem_ss.len(),
            mem_ds.as_ptr(),
            mem_ds.len(),
            mem_sa.as_ptr(),
            mem_sa.len(),
            mem_da.as_ptr(),
            mem_da.len(),
            mem_count as u64,
            im_ss.as_ptr(),
            im_ss.len(),
            im_ds.as_ptr(),
            im_ds.len(),
            im_sa.as_ptr(),
            im_sa.len(),
            im_da.as_ptr(),
            im_da.len(),
            im_plain.as_ptr(),
            im_plain.len(),
            im_count as u64,
            flags,
            scratch.buf.as_mut_ptr(),
            scratch.buf.len(),
            keep.as_mut_ptr(),
            keep.len(),
            out_counts.as_mut_ptr(),
            out_counts.len(),
        ) == 1
    };
    ok.then_some((out_counts[0] as usize, out_counts[1] as usize))
}

/// Flat SoA two-pass `frame_graph::elide` window scan.
/// Returns `Some((judged, by_later, drop_count))`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn elide_scan(
    kinds: &[u8],
    ss: &[u64],
    ds: &[u64],
    sa: &[u64],
    da: &[u64],
    exec_s: &[u64],
    exec_d: &[u64],
    n: usize,
    max_win: usize,
    flags: &mut [u8],
) -> Option<(usize, usize, usize)> {
    let mut out_stats = [0u64; 3];
    // SAFETY: all slices are live and at least `n` elements long; `flags` and `out_stats` exclusive.
    let ok = unsafe {
        victory_blood_barrier_elide_scan(
            kinds.as_ptr(),
            kinds.len(),
            ss.as_ptr(),
            ss.len(),
            ds.as_ptr(),
            ds.len(),
            sa.as_ptr(),
            sa.len(),
            da.as_ptr(),
            da.len(),
            exec_s.as_ptr(),
            exec_s.len(),
            exec_d.as_ptr(),
            exec_d.len(),
            n as u64,
            max_win as u64,
            flags.as_mut_ptr(),
            flags.len(),
            out_stats.as_mut_ptr(),
            out_stats.len(),
        ) == 1
    };
    ok.then_some((out_stats[0] as usize, out_stats[1] as usize, out_stats[2] as usize))
}
