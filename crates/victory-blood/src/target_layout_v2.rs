//! Safe Rust wrappers for `blood/kernels/target_layout_v2.blood` (W10-06: AVX2 + BMI1 + BMI2
//! image-layout tracking, SwissTable handle lookup, subresource hazard scanning, and batch
//! commit/check loops using Patch #13's `std.simd.u8x32.movemask` / `vpmovmskb`).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_TARGET_LAYOUT_V2=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub const TL2_HASH_K: u64 = 0x9e37_79b9_7f4a_7c15;
pub const TL2_NOT_FOUND: u64 = u64::MAX;
pub const TL2_FAIL: u64 = u64::MAX;
pub const TL2_CTRL_EMPTY: u8 = 0xff;
pub const TL2_CTRL_DELETED: u8 = 0x80;
pub const TL2_GROUP_WIDTH: usize = 32;

/// Hash function matching `tl2_hash` in `blood/kernels/target_layout_v2.blood`.
#[inline]
pub fn tl2_hash(k: u64) -> u64 {
    let m = k.wrapping_mul(TL2_HASH_K);
    m ^ (m >> 32)
}

/// 7-bit SwissTable fingerprint matching `tl2_h2` in `blood/kernels/target_layout_v2.blood`.
#[inline]
pub fn tl2_h2(h: u64) -> u8 {
    ((h >> 25) & 0x7f) as u8
}

/// Packs `(layout_raw, writer)` into the `u64` metadata word used by `target_layout_v2.blood`.
#[inline]
pub fn pack_meta(layout_raw: i32, writer: u8) -> u64 {
    (layout_raw as u32 as u64) | ((writer as u64) << 32)
}

/// Unpacks `(layout_raw, writer)` from a `u64` metadata word.
#[inline]
pub fn unpack_meta(meta: u64) -> (i32, u8) {
    ((meta & 0xffff_ffff) as u32 as i32, ((meta >> 32) & 0xff) as u8)
}

/// Result of [`diff_layouts_u8`] / [`diff_meta_u8x32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiffResult {
    /// Total differing entries found across the full input range.
    pub total: usize,
    /// Number of indices written to `out_indices`.
    pub written: usize,
}

/// Result of [`scan_subres_dirty_u8`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubresScan {
    /// Index of first differing subresource (`count` when all match `expected`).
    pub first_dirty: usize,
    /// Total number of differing subresources.
    pub dirty_count: usize,
}

/// Result of [`insert_probe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertSlot {
    /// Key already lives at `slot`.
    Existing(usize),
    /// Key should be inserted at empty or deleted `slot`.
    Vacant(usize),
}

/// Result of [`check_seen_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeenCheck {
    Match,
    Mismatch,
    Invalid,
}

unsafe extern "C" {
    fn victory_blood_target_layout_v2_anchor() -> u64;
    fn victory_blood_tl2_probe_slot(
        ctrl: *const u8, ctrl_len: usize, keys: *const u64, keys_len: usize, mask: u64, key: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_tl2_lookup_batch(
        ctrl: *const u8, ctrl_len: usize, keys: *const u64, keys_len: usize, mask: u64,
        queries: *const u64, queries_len: usize, count: u64,
        out_slots: *mut u64, out_slots_len: usize,
    ) -> u64;
    fn victory_blood_tl2_insert_probe(
        ctrl: *const u8, ctrl_len: usize, keys: *const u64, keys_len: usize, mask: u64, key: u64,
    ) -> u64;
    fn victory_blood_tl2_scan_handle_u64x4(
        keys: *const u64, keys_len: usize, count: u64, needle: u64,
    ) -> u64;
    fn victory_blood_tl2_diff_layouts_u8(
        old_layouts: *const u8, old_len: usize, new_layouts: *const u8, new_len: usize,
        count: u64, out_indices: *mut u32, out_len: usize,
    ) -> u64;
    fn victory_blood_tl2_diff_masks_u8(
        old_layouts: *const u8, old_len: usize, new_layouts: *const u8, new_len: usize,
        count: u64, out_bits: *mut u64, out_len: usize,
    ) -> u64;
    fn victory_blood_tl2_diff_meta_u8x32(
        old_meta: *const u64, old_len: usize, new_meta: *const u64, new_len: usize,
        count: u64, out_indices: *mut u32, out_len: usize,
    ) -> u64;
    fn victory_blood_tl2_scan_subres_dirty_u8(
        subres: *const u8, subres_len: usize, count: u64, expected: u8,
        out_bits: *mut u64, out_len: usize,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_tl2_effective_writers_batch(
        meta: *const u64, meta_len: usize, ce: *const u64, ce_len: usize, ge: *const u64, ge_len: usize,
        count: u64, now_ce: u64, now_ge: u64, out_eff: *mut u8, out_eff_len: usize,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_tl2_check_seen_batch(
        ctrl: *const u8, ctrl_len: usize, keys: *const u64, keys_len: usize,
        meta: *const u64, meta_len: usize, ce: *const u64, ce_len: usize, ge: *const u64, ge_len: usize,
        mask: u64, now_ce: u64, now_ge: u64,
        q_keys: *const u64, q_keys_len: usize, q_seen: *const u64, q_seen_len: usize, q_count: u64,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_tl2_commit_merge_batch(
        dst_ctrl: *mut u8, dst_ctrl_len: usize, dst_keys: *mut u64, dst_keys_len: usize,
        dst_meta: *mut u64, dst_meta_len: usize, dst_ce: *mut u64, dst_ce_len: usize,
        dst_ge: *mut u64, dst_ge_len: usize, dst_mask: u64,
        src_keys: *const u64, src_keys_len: usize, src_meta: *const u64, src_meta_len: usize,
        src_ce: *const u64, src_ce_len: usize, src_ge: *const u64, src_ge_len: usize,
        src_count: u64, params: *const u64, params_len: usize,
        state_io: *mut u64, state_io_len: usize,
    ) -> u64;
}

/// Ensures the linker retains all `target_layout_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_target_layout_v2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `target_layout_v2.blood`.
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

/// Whether `target_layout_v2` Blood kernels are enabled (default ON when supported;
/// `VICTORY_BLOOD_TARGET_LAYOUT_V2=0|off|false` disables).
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
    let env_on = std::env::var("VICTORY_BLOOD_TARGET_LAYOUT_V2")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && supported();
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// 32-way AVX2 SwissTable single-handle lookup (`ctrl.len() >= cap + 32`, `keys.len() >= cap`).
#[inline]
pub fn probe_slot(ctrl: &[u8], keys: &[u64], mask: u64, key: u64) -> Option<usize> {
    // SAFETY: live slices with lengths; Blood validates all invariants and has zero traps.
    let s = unsafe {
        victory_blood_tl2_probe_slot(
            ctrl.as_ptr(),
            ctrl.len(),
            keys.as_ptr(),
            keys.len(),
            mask,
            key,
        )
    };
    (s != TL2_NOT_FOUND).then_some(s as usize)
}

/// Batch 32-way AVX2 SwissTable handle lookup. Returns hit count if valid.
#[inline]
pub fn lookup_batch(
    ctrl: &[u8],
    keys: &[u64],
    mask: u64,
    queries: &[u64],
    out_slots: &mut [u64],
) -> Option<usize> {
    let count = queries.len().min(out_slots.len());
    // SAFETY: live slices with lengths; `out_slots` is exclusive.
    let hits = unsafe {
        victory_blood_tl2_lookup_batch(
            ctrl.as_ptr(),
            ctrl.len(),
            keys.as_ptr(),
            keys.len(),
            mask,
            queries.as_ptr(),
            queries.len(),
            count as u64,
            out_slots.as_mut_ptr(),
            out_slots.len(),
        )
    };
    (hits != TL2_FAIL).then_some(hits as usize)
}

/// 32-way AVX2 SwissTable insert/update probe.
#[inline]
pub fn insert_probe(ctrl: &[u8], keys: &[u64], mask: u64, key: u64) -> Option<InsertSlot> {
    // SAFETY: live slices with lengths; Blood validates all invariants.
    let raw = unsafe {
        victory_blood_tl2_insert_probe(
            ctrl.as_ptr(),
            ctrl.len(),
            keys.as_ptr(),
            keys.len(),
            mask,
            key,
        )
    };
    if raw == TL2_NOT_FOUND {
        return None;
    }
    let slot = (raw & 0x7fff_ffff_ffff_ffff) as usize;
    if (raw >> 63) != 0 {
        Some(InsertSlot::Existing(slot))
    } else {
        Some(InsertSlot::Vacant(slot))
    }
}

/// 4-wide `u64x4` linear handle scan for small flat tables.
#[inline]
pub fn scan_handle_u64x4(keys: &[u64], needle: u64) -> Option<usize> {
    // SAFETY: live slice with length; Blood clamps to `keys.len()`.
    let idx = unsafe {
        victory_blood_tl2_scan_handle_u64x4(keys.as_ptr(), keys.len(), keys.len() as u64, needle)
    };
    (idx != TL2_NOT_FOUND).then_some(idx as usize)
}

/// 32 B/iter `u8x32.movemask` layout diff & transition collector.
#[inline]
pub fn diff_layouts_u8(
    old_layouts: &[u8],
    new_layouts: &[u8],
    out_indices: &mut [u32],
) -> Option<DiffResult> {
    let count = old_layouts.len().min(new_layouts.len());
    // SAFETY: live slices with lengths; `out_indices` is exclusive.
    let packed = unsafe {
        victory_blood_tl2_diff_layouts_u8(
            old_layouts.as_ptr(),
            old_layouts.len(),
            new_layouts.as_ptr(),
            new_layouts.len(),
            count as u64,
            out_indices.as_mut_ptr(),
            out_indices.len(),
        )
    };
    if packed == TL2_FAIL {
        return None;
    }
    Some(DiffResult {
        total: (packed >> 32) as usize,
        written: (packed & 0xffff_ffff) as usize,
    })
}

/// 64 B/iter `u8x32.movemask` dirty bitmask builder. Returns total differing count.
#[inline]
pub fn diff_masks_u8(
    old_layouts: &[u8],
    new_layouts: &[u8],
    out_bits: &mut [u64],
) -> Option<usize> {
    let count = old_layouts.len().min(new_layouts.len());
    // SAFETY: live slices with lengths; `out_bits` is exclusive.
    let total = unsafe {
        victory_blood_tl2_diff_masks_u8(
            old_layouts.as_ptr(),
            old_layouts.len(),
            new_layouts.as_ptr(),
            new_layouts.len(),
            count as u64,
            out_bits.as_mut_ptr(),
            out_bits.len(),
        )
    };
    (total != TL2_FAIL).then_some(total as usize)
}

/// Packed `(layout, writer)` 64-bit state diff collector (4 entries per 256-bit vector).
#[inline]
pub fn diff_meta_u8x32(
    old_meta: &[u64],
    new_meta: &[u64],
    out_indices: &mut [u32],
) -> Option<DiffResult> {
    let count = old_meta.len().min(new_meta.len());
    // SAFETY: live slices with lengths; `out_indices` is exclusive.
    let packed = unsafe {
        victory_blood_tl2_diff_meta_u8x32(
            old_meta.as_ptr(),
            old_meta.len(),
            new_meta.as_ptr(),
            new_meta.len(),
            count as u64,
            out_indices.as_mut_ptr(),
            out_indices.len(),
        )
    };
    if packed == TL2_FAIL {
        return None;
    }
    Some(DiffResult {
        total: (packed >> 32) as usize,
        written: (packed & 0xffff_ffff) as usize,
    })
}

/// 128 B/iter 4x-unrolled `u8x32.movemask` subresource hazard scan.
/// Pass `out_bits = None` for scan-only mode.
#[inline]
pub fn scan_subres_dirty_u8(
    subres: &[u8],
    expected: u8,
    out_bits: Option<&mut [u64]>,
) -> Option<SubresScan> {
    let (ptr, len) = match out_bits {
        Some(buf) => (buf.as_mut_ptr(), buf.len()),
        None => (std::ptr::NonNull::<u64>::dangling().as_ptr(), 0),
    };
    // SAFETY: live `subres`; when `out_bits` is `None`, `len == 0` so Blood never dereferences `ptr`.
    let packed = unsafe {
        victory_blood_tl2_scan_subres_dirty_u8(
            subres.as_ptr(),
            subres.len(),
            subres.len() as u64,
            expected,
            ptr,
            len,
        )
    };
    if packed == TL2_FAIL {
        return None;
    }
    Some(SubresScan {
        first_dirty: (packed & 0xffff_ffff) as usize,
        dirty_count: (packed >> 32) as usize,
    })
}

/// Batch `TargetState::effective_writer` over packed `meta`.
#[inline]
pub fn effective_writers_batch(
    meta: &[u64],
    ce: &[u64],
    ge: &[u64],
    now_ce: u64,
    now_ge: u64,
    out_eff: &mut [u8],
) -> Option<usize> {
    let count = meta.len().min(ce.len()).min(ge.len()).min(out_eff.len());
    // SAFETY: live slices with lengths; `out_eff` is exclusive.
    let rc = unsafe {
        victory_blood_tl2_effective_writers_batch(
            meta.as_ptr(),
            meta.len(),
            ce.as_ptr(),
            ce.len(),
            ge.as_ptr(),
            ge.len(),
            count as u64,
            now_ce,
            now_ge,
            out_eff.as_mut_ptr(),
            out_eff.len(),
        )
    };
    (rc != TL2_FAIL).then_some(rc as usize)
}

/// Fused ahead-of-time lookahead check (`target_layout_ahead::Entry::check`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn check_seen_batch(
    ctrl: &[u8],
    keys: &[u64],
    meta: &[u64],
    ce: &[u64],
    ge: &[u64],
    mask: u64,
    now_ce: u64,
    now_ge: u64,
    q_keys: &[u64],
    q_seen: &[u64],
) -> SeenCheck {
    let q_count = q_keys.len().min(q_seen.len());
    // SAFETY: live slices with lengths; Blood validates all invariants.
    let rc = unsafe {
        victory_blood_tl2_check_seen_batch(
            ctrl.as_ptr(),
            ctrl.len(),
            keys.as_ptr(),
            keys.len(),
            meta.as_ptr(),
            meta.len(),
            ce.as_ptr(),
            ce.len(),
            ge.as_ptr(),
            ge.len(),
            mask,
            now_ce,
            now_ge,
            q_keys.as_ptr(),
            q_keys.len(),
            q_seen.as_ptr(),
            q_seen.len(),
            q_count as u64,
        )
    };
    match rc {
        1 => SeenCheck::Match,
        0 => SeenCheck::Mismatch,
        _ => SeenCheck::Invalid,
    }
}

/// Parameters controlling [`commit_merge_batch`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CommitParams {
    pub skip_zero: bool,
    pub rebase: Option<(u64, u64, u64, u64)>, // (plan_ce, plan_ge, now_ce, now_ge)
}

/// Fused batch commit merge into a flat SwissTable.
/// Updates `occupied` on exit; returns number of merged entries, or `None` if growth is needed.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn commit_merge_batch(
    dst_ctrl: &mut [u8],
    dst_keys: &mut [u64],
    dst_meta: &mut [u64],
    dst_ce: &mut [u64],
    dst_ge: &mut [u64],
    dst_mask: u64,
    src_keys: &[u64],
    src_meta: &[u64],
    src_ce: &[u64],
    src_ge: &[u64],
    params: CommitParams,
    occupied: &mut usize,
    max_occupied: usize,
) -> Option<usize> {
    let src_count = src_keys
        .len()
        .min(src_meta.len())
        .min(src_ce.len())
        .min(src_ge.len());
    let (has_rebase, plan_ce, plan_ge, now_ce, now_ge) = match params.rebase {
        Some((pc, pg, nc, ng)) => (1u64, pc, pg, nc, ng),
        None => (0u64, 0, 0, 0, 0),
    };
    let raw_params = [
        u64::from(params.skip_zero),
        has_rebase,
        plan_ce,
        plan_ge,
        now_ce,
        now_ge,
    ];
    let mut state_io = [*occupied as u64, max_occupied as u64];
    // SAFETY: live slices with lengths; destination buffers and `state_io` are exclusive.
    let merged = unsafe {
        victory_blood_tl2_commit_merge_batch(
            dst_ctrl.as_mut_ptr(),
            dst_ctrl.len(),
            dst_keys.as_mut_ptr(),
            dst_keys.len(),
            dst_meta.as_mut_ptr(),
            dst_meta.len(),
            dst_ce.as_mut_ptr(),
            dst_ce.len(),
            dst_ge.as_mut_ptr(),
            dst_ge.len(),
            dst_mask,
            src_keys.as_ptr(),
            src_keys.len(),
            src_meta.as_ptr(),
            src_meta.len(),
            src_ce.as_ptr(),
            src_ce.len(),
            src_ge.as_ptr(),
            src_ge.len(),
            src_count as u64,
            raw_params.as_ptr(),
            raw_params.len(),
            state_io.as_mut_ptr(),
            state_io.len(),
        )
    };
    *occupied = state_io[0] as usize;
    (merged != TL2_FAIL).then_some(merged as usize)
}
