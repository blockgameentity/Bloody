//! Safe Rust wrappers for `blood/kernels/stream_opt_v2.blood` (W10-04:
//! `victory-vulkan`'s `stream/`, `stream_opt/`, and `record_lean/` hot loops
//! using Patch #13 `std.simd.u8x32.movemask` / `vpmovmskb`, `u64x4`, and
//! branchless GPR bitmasks).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_STREAM_V2=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Pure state other than `BindPipeline(GRAPHICS)`.
pub const TAG_PURE: u8 = 0x00;
/// `BindPipeline(GRAPHICS)` — pure state, but not skippable by `pass_lean::empty`.
pub const TAG_BIND_GFX: u8 = 0x01;
/// `ClearTarget`.
pub const TAG_CLEAR: u8 = 0x02;
/// `Barrier`.
pub const TAG_BARRIER: u8 = 0x04;
/// `EndRendering`.
pub const TAG_END_RENDER: u8 = 0x08;
/// `BeginTarget`.
pub const TAG_BEGIN_TGT: u8 = 0x10;
/// `BeginRendering`.
pub const TAG_BEGIN_REND: u8 = 0x20;
/// Outside-pass work skipped by `pass_lean::empty` (`CopyMemory`, `Dispatch*`,
/// `CopyImageRegion`, `CopyDepthFromImage`, `CopyImageToBuffer`).
pub const TAG_OUTSIDE_OK: u8 = 0x40;
/// All other draws, copies, clears, accel, ambient, queries, and `EndConditional`.
pub const TAG_OTHER: u8 = 0x7F;
/// `BeginConditional` — the sole tag with bit 7 set (`vpmovmskb` finds it in 1 op!).
pub const TAG_BEGIN_COND: u8 = 0x80;

/// Memory barrier kind byte for [`coalesce_mem_batch`].
pub const MEM_KIND_FULL: u8 = 1;
/// Scoped memory barrier kind byte for [`coalesce_mem_batch`].
pub const MEM_KIND_SCOPED: u8 = 2;

unsafe extern "C" {
    fn victory_blood_stream_opt_v2_anchor() -> u64;
    fn victory_blood_sov2_last_cond(tags: *const u8, tags_len: usize, len: u64) -> u64;
    fn victory_blood_sov2_next_non_pure(
        tags: *const u8,
        tags_len: usize,
        start: u64,
        len: u64,
    ) -> u64;
    fn victory_blood_sov2_pass_lean_empty(
        tags: *const u8,
        tags_len: usize,
        begin: u64,
        len: u64,
    ) -> u32;
    fn victory_blood_sov2_mergeable_target(
        tags: *const u8,
        tags_len: usize,
        end_idx: u64,
        len: u64,
    ) -> u64;
    fn victory_blood_sov2_count_tags(
        tags: *const u8,
        tags_len: usize,
        len: u64,
        out_counts: *mut u64,
        out_counts_len: usize,
    ) -> u32;
    fn victory_blood_sov2_find_image_handle(
        handles: *const u64,
        handles_len: usize,
        len: u64,
        target: u64,
    ) -> u64;
    fn victory_blood_sov2_disjoint_images(
        prev: *const u64,
        prev_len: usize,
        prev_n: u64,
        next: *const u64,
        next_len: usize,
        next_n: u64,
    ) -> u32;
    fn victory_blood_sov2_vertex_eq_u64x4(
        cache: *const u64,
        cache_len: usize,
        incoming: *const u64,
        incoming_len: usize,
        pairs: u64,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_sov2_coalesce_mem_batch(
        kind: *mut u8,
        kind_len: usize,
        src_s: *mut u64,
        src_s_len: usize,
        dst_s: *mut u64,
        dst_s_len: usize,
        src_a: *mut u64,
        src_a_len: usize,
        dst_a: *mut u64,
        dst_a_len: usize,
        count: u64,
        v3: u32,
        scratch: *mut u64,
        scratch_len: usize,
    ) -> u64;
}

/// Ensures the linker retains all `stream_opt_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure constant C ABI export.
    unsafe { victory_blood_stream_opt_v2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `stream_opt_v2.blood`.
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

/// Whether `stream_opt_v2` Blood kernels are enabled (default ON when supported;
/// `VICTORY_BLOOD_STREAM_V2=0|off|false` disables).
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
    let env_on = std::env::var("VICTORY_BLOOD_STREAM_V2")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && supported();
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Reverse 4x-unrolled `u8x32.movemask` scan returning the highest index with
/// [`TAG_BEGIN_COND`] (`bit 7 == 1`), or `None`.
#[inline]
pub fn last_cond(tags: &[u8]) -> Option<usize> {
    // SAFETY: `tags` is a valid slice; Blood clamps to `tags.len()`.
    let idx = unsafe { victory_blood_sov2_last_cond(tags.as_ptr(), tags.len(), tags.len() as u64) };
    (idx != u64::MAX).then_some(idx as usize)
}

/// Forward 2x-unrolled `u8x32.movemask` scan returning the first index in `start..tags.len()`
/// with a non-pure-state tag (`tag >= 2`), or `None`.
#[inline]
pub fn next_non_pure(tags: &[u8], start: usize) -> Option<usize> {
    // SAFETY: `tags` is a valid slice; Blood bounds-checks `start` and `len`.
    let idx = unsafe {
        victory_blood_sov2_next_non_pure(tags.as_ptr(), tags.len(), start as u64, tags.len() as u64)
    };
    (idx != u64::MAX).then_some(idx as usize)
}

/// Exact `pass_lean::empty` check over compact command tags via `u8x32.movemask`.
#[inline]
pub fn pass_lean_empty(tags: &[u8], begin: usize) -> bool {
    // SAFETY: `tags` is a valid slice; Blood bounds-checks `begin + 1` and `len`.
    unsafe {
        victory_blood_sov2_pass_lean_empty(tags.as_ptr(), tags.len(), begin as u64, tags.len() as u64)
            != 0
    }
}

/// Fused two-phase `u8x32.movemask` check for `mergeable_same_target` over command tags.
/// Returns `Some(next_begin_idx)` when `tags[end_idx]` is `TAG_END_RENDER` followed only by
/// pure state, a `TAG_BEGIN_TGT`, and no immediate `TAG_CLEAR`/`TAG_BARRIER`.
#[inline]
pub fn mergeable_target(tags: &[u8], end_idx: usize) -> Option<usize> {
    // SAFETY: `tags` is a valid slice; Blood bounds-checks every access.
    let idx = unsafe {
        victory_blood_sov2_mergeable_target(
            tags.as_ptr(),
            tags.len(),
            end_idx as u64,
            tags.len() as u64,
        )
    };
    (idx != u64::MAX).then_some(idx as usize)
}

/// Branchless single-pass tag census:
/// `[barriers, clears, begin_target, end_rendering, begin_cond, bind_gfx]`.
#[inline]
pub fn count_tags(tags: &[u8]) -> [u64; 6] {
    let mut out = [0u64; 6];
    // SAFETY: `tags` and `out` are disjoint valid slices.
    unsafe {
        victory_blood_sov2_count_tags(
            tags.as_ptr(),
            tags.len(),
            tags.len() as u64,
            out.as_mut_ptr(),
            out.len(),
        );
    }
    out
}

/// 2x-unrolled AVX2 `u64x4` lookup of `target` in `handles`.
#[inline]
pub fn find_image_handle(handles: &[u64], target: u64) -> Option<usize> {
    // SAFETY: `handles` is a valid slice; Blood clamps to `handles.len()`.
    let idx = unsafe {
        victory_blood_sov2_find_image_handle(
            handles.as_ptr(),
            handles.len(),
            handles.len() as u64,
            target,
        )
    };
    (idx != u64::MAX).then_some(idx as usize)
}

/// Unbounded AVX2 `u64x4` check that `prev` and `next` share no image handles.
#[inline]
pub fn disjoint_images(prev: &[u64], next: &[u64]) -> bool {
    // SAFETY: `prev` and `next` are valid slices with exact lengths.
    unsafe {
        victory_blood_sov2_disjoint_images(
            prev.as_ptr(),
            prev.len(),
            prev.len() as u64,
            next.as_ptr(),
            next.len(),
            next.len() as u64,
        ) != 0
    }
}

/// 2x-unrolled AVX2 `u64x4` equality check for `pairs` `(buffer, offset)` pairs.
#[inline]
pub fn vertex_eq_u64x4(cache: &[u64], incoming: &[u64], pairs: usize) -> bool {
    // SAFETY: Blood validates `cache.len() >= 2 * pairs && incoming.len() >= 2 * pairs`.
    unsafe {
        victory_blood_sov2_vertex_eq_u64x4(
            cache.as_ptr(),
            cache.len(),
            incoming.as_ptr(),
            incoming.len(),
            pairs as u64,
        ) != 0
    }
}

/// In-place AVX2 `u64x4` coalescing + subsumption for mixed `Barrier::Memory` (`kind == 1`)
/// and `Barrier::MemoryScoped` (`kind == 2`). Returns the compacted length.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn coalesce_mem_batch(
    kind: &mut [u8],
    src_s: &mut [u64],
    dst_s: &mut [u64],
    src_a: &mut [u64],
    dst_a: &mut [u64],
    count: usize,
    v3: bool,
    scratch: &mut [u64],
) -> Option<usize> {
    if count > kind.len()
        || count > src_s.len()
        || count > dst_s.len()
        || count > src_a.len()
        || count > dst_a.len()
        || scratch.len() < count.checked_mul(5)?
    {
        return None;
    }
    // SAFETY: all slices are disjoint and validated upfront.
    let out_n = unsafe {
        victory_blood_sov2_coalesce_mem_batch(
            kind.as_mut_ptr(),
            kind.len(),
            src_s.as_mut_ptr(),
            src_s.len(),
            dst_s.as_mut_ptr(),
            dst_s.len(),
            src_a.as_mut_ptr(),
            src_a.len(),
            dst_a.as_mut_ptr(),
            dst_a.len(),
            count as u64,
            u32::from(v3),
            scratch.as_mut_ptr(),
            scratch.len(),
        )
    };
    (out_n != u64::MAX).then_some(out_n as usize)
}
