//! Rust bindings for `blood/kernels/table_store_v2.blood` (W11-05):
//! 8-wide / 16-wide AVX2 `vmovmskps` split-tag probing and slot selection for
//! `table_shared_wide.rs`, 32-way `vpmovmskb` control-byte lookup, 8-wide fused
//! Acquire-atomic epoch + volatile validation, and single-line / 8-way `recent` probing.
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_TABLE_STORE_V2=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::root_args::RecentProbe;
use crate::table_shared::KEY_BUCKETS;
use crate::table_shared_ops::TsoTex;
use crate::table_shared_v2::EpochsVol;

pub const NOT_FOUND: u32 = u32::MAX;
pub const RECENT8_WAYS: usize = 8;

/// Result of [`wide8_put_slot`] / [`wide16_put_slot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WideSlot {
    /// Existing matching table at slot index.
    Existing(usize),
    /// Empty slot at slot index.
    Empty(usize),
    /// Full set; evict victim slot index.
    Evict(usize),
}

unsafe extern "C" {
    fn victory_blood_table_store_v2_anchor() -> u64;
    fn victory_blood_tsv2_wide8_find(
        tags_lo: *const u32,
        tags_lo_len: usize,
        tags_hi: *const u32,
        tags_hi_len: usize,
        set_base: u64,
        table: u64,
    ) -> u32;
    fn victory_blood_tsv2_wide16_find(
        tags_lo: *const u32,
        tags_lo_len: usize,
        tags_hi: *const u32,
        tags_hi_len: usize,
        set_base: u64,
        table: u64,
    ) -> u32;
    fn victory_blood_tsv2_wide8_put_slot(
        tags_lo: *const u32,
        tags_lo_len: usize,
        tags_hi: *const u32,
        tags_hi_len: usize,
        set_base: u64,
        table: u64,
        rr_hint: u32,
    ) -> u32;
    fn victory_blood_tsv2_wide16_put_slot(
        tags_lo: *const u32,
        tags_lo_len: usize,
        tags_hi: *const u32,
        tags_hi_len: usize,
        set_base: u64,
        table: u64,
        rr_hint: u32,
    ) -> u32;
    fn victory_blood_tsv2_wide32_ctrl_find(
        ctrl: *const u8,
        ctrl_len: usize,
        tags: *const u64,
        tags_len: usize,
        mask: u64,
        table: u64,
    ) -> u32;
    fn victory_blood_tsv2_wide_validate_epochs_8(
        tex: *const TsoTex,
        tex_len: usize,
        key_epochs: *const u32,
        key_epochs_len: usize,
    ) -> u32;
    fn victory_blood_tsv2_wide_validate_epochs_gpr8(
        tex: *const TsoTex,
        tex_len: usize,
        key_epochs: *const u32,
        key_epochs_len: usize,
    ) -> u32;
    fn victory_blood_tsv2_recent4_probe_avx2(
        set_bytes: *const u8,
        set_bytes_len: usize,
        key: u64,
        frame: u32,
    ) -> u32;
    fn victory_blood_tsv2_recent4_probe_gpr(
        set_bytes: *const u8,
        set_bytes_len: usize,
        key: u64,
        frame: u32,
    ) -> u32;
    fn victory_blood_tsv2_recent4_victim_gpr(
        set_bytes: *const u8,
        set_bytes_len: usize,
        key: u64,
        frame: u32,
    ) -> u32;
    fn victory_blood_tsv2_recent8_probe(
        keys: *const u64,
        keys_len: usize,
        frames: *const u32,
        frames_len: usize,
        key: u64,
        frame: u32,
    ) -> u32;
    fn victory_blood_tsv2_recent8_victim(
        keys: *const u64,
        keys_len: usize,
        frames: *const u32,
        frames_len: usize,
        key: u64,
        frame: u32,
    ) -> u32;
}

/// Ensures the linker retains all `table_store_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_table_store_v2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `table_store_v2.blood`.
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

/// Whether `table_store_v2` Blood kernels are enabled (default ON when supported;
/// `VICTORY_BLOOD_TABLE_STORE_V2=0|off|false` disables).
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
    let env_on = std::env::var("VICTORY_BLOOD_TABLE_STORE_V2")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && supported();
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Bijective 64-bit split tag matching `table_store_v2.blood`.
#[inline]
pub const fn split_tag(table: u64) -> (u32, u32) {
    let rot = table.rotate_right(5);
    (rot as u32, (rot >> 32) as u32)
}

#[inline]
fn decode_wide_slot(rc: u32) -> Option<WideSlot> {
    if rc == NOT_FOUND {
        return None;
    }
    let slot = (rc & 0x3fff_ffff) as usize;
    match rc >> 30 {
        0 => Some(WideSlot::Existing(slot)),
        2 => Some(WideSlot::Empty(slot)),
        1 => Some(WideSlot::Evict(slot)),
        _ => None,
    }
}

/// Exact 8-way AVX2 `vmovmskps` tag lookup.
#[inline]
pub fn wide8_find(tags_lo: &[u32], tags_hi: &[u32], set_base: usize, table: u64) -> Option<usize> {
    // SAFETY: slice lengths passed explicitly and bounds-checked inside Blood.
    let rc = unsafe {
        victory_blood_tsv2_wide8_find(
            tags_lo.as_ptr(),
            tags_lo.len(),
            tags_hi.as_ptr(),
            tags_hi.len(),
            set_base as u64,
            table,
        )
    };
    (rc != NOT_FOUND).then_some(rc as usize)
}

/// Exact 16-way AVX2 `vmovmskps` tag lookup (checks 64 B `tags_lo` line before touching `tags_hi`).
#[inline]
pub fn wide16_find(tags_lo: &[u32], tags_hi: &[u32], set_base: usize, table: u64) -> Option<usize> {
    // SAFETY: slice lengths passed explicitly and bounds-checked inside Blood.
    let rc = unsafe {
        victory_blood_tsv2_wide16_find(
            tags_lo.as_ptr(),
            tags_lo.len(),
            tags_hi.as_ptr(),
            tags_hi.len(),
            set_base as u64,
            table,
        )
    };
    (rc != NOT_FOUND).then_some(rc as usize)
}

/// Exact 8-way AVX2 `vmovmskps` put-slot selector.
#[inline]
pub fn wide8_put_slot(
    tags_lo: &[u32],
    tags_hi: &[u32],
    set_base: usize,
    table: u64,
    rr_hint: u32,
) -> Option<WideSlot> {
    // SAFETY: slice lengths passed explicitly and bounds-checked inside Blood.
    let rc = unsafe {
        victory_blood_tsv2_wide8_put_slot(
            tags_lo.as_ptr(),
            tags_lo.len(),
            tags_hi.as_ptr(),
            tags_hi.len(),
            set_base as u64,
            table,
            rr_hint,
        )
    };
    decode_wide_slot(rc)
}

/// Exact 16-way AVX2 `vmovmskps` put-slot selector.
#[inline]
pub fn wide16_put_slot(
    tags_lo: &[u32],
    tags_hi: &[u32],
    set_base: usize,
    table: u64,
    rr_hint: u32,
) -> Option<WideSlot> {
    // SAFETY: slice lengths passed explicitly and bounds-checked inside Blood.
    let rc = unsafe {
        victory_blood_tsv2_wide16_put_slot(
            tags_lo.as_ptr(),
            tags_lo.len(),
            tags_hi.as_ptr(),
            tags_hi.len(),
            set_base as u64,
            table,
            rr_hint,
        )
    };
    decode_wide_slot(rc)
}

/// 32-way AVX2 `vpmovmskb` control-byte lookup (supports `CTRL_DELETED = 0x80`).
#[inline]
pub fn wide32_ctrl_find(ctrl: &[u8], tags: &[u64], mask: u64, table: u64) -> Option<usize> {
    // SAFETY: slice lengths passed explicitly and bounds-checked inside Blood.
    let rc = unsafe {
        victory_blood_tsv2_wide32_ctrl_find(
            ctrl.as_ptr(),
            ctrl.len(),
            tags.as_ptr(),
            tags.len(),
            mask,
            table,
        )
    };
    (rc != NOT_FOUND).then_some(rc as usize)
}

/// Fused 8-wide AVX2 `vmovmskps` Acquire-atomic epoch + volatile scan.
///
/// # Safety
/// `tex_ptr` must cover `tex_len` initialized [`TsoTex`] values; `key_epochs_ptr` must cover
/// at least [`KEY_BUCKETS`] live `u32` elements.
#[inline]
pub unsafe fn validate_epochs_8_raw(
    tex_ptr: *const TsoTex,
    tex_len: usize,
    key_epochs_ptr: *const u32,
) -> EpochsVol {
    if tex_len == 0 {
        return EpochsVol::ValidClean;
    }
    // SAFETY: caller guarantees valid slices.
    match unsafe { victory_blood_tsv2_wide_validate_epochs_8(tex_ptr, tex_len, key_epochs_ptr, KEY_BUCKETS) } {
        1 => EpochsVol::ValidClean,
        2 => EpochsVol::ValidVolatile,
        _ => EpochsVol::Stale,
    }
}

/// Fused 8-wide pure-GPR Acquire-atomic epoch + volatile scan (zero `vzeroupper`).
///
/// # Safety
/// Same as [`validate_epochs_8_raw`].
#[inline]
pub unsafe fn validate_epochs_gpr8_raw(
    tex_ptr: *const TsoTex,
    tex_len: usize,
    key_epochs_ptr: *const u32,
) -> EpochsVol {
    if tex_len == 0 {
        return EpochsVol::ValidClean;
    }
    // SAFETY: caller guarantees valid slices.
    match unsafe { victory_blood_tsv2_wide_validate_epochs_gpr8(tex_ptr, tex_len, key_epochs_ptr, KEY_BUCKETS) } {
        1 => EpochsVol::ValidClean,
        2 => EpochsVol::ValidVolatile,
        _ => EpochsVol::Stale,
    }
}

#[inline]
fn decode_recent4(raw: u32) -> RecentProbe {
    let w = (raw & 3) as usize;
    if raw & 4 != 0 {
        RecentProbe::Hit(w)
    } else if raw & 8 != 0 {
        RecentProbe::Refilled(w)
    } else {
        RecentProbe::Absent(w)
    }
}

/// Single-pointer 48 B `Set` AVX2 `vmovmskps` 4-way probe for `table_store_recent`.
///
/// # Safety
/// `set_ptr` must point to at least 48 readable bytes (`[u64; 4]` keys + `[u32; 4]` frames).
#[inline]
pub unsafe fn recent4_probe_avx2_raw(set_ptr: *const u8, key: u64, frame: u32) -> RecentProbe {
    // SAFETY: caller guarantees 48 readable bytes at `set_ptr`.
    decode_recent4(unsafe { victory_blood_tsv2_recent4_probe_avx2(set_ptr, 48, key, frame) })
}

/// Single-pointer 48 B `Set` pure-GPR 4-way probe for `table_store_recent` (zero `vzeroupper`).
///
/// # Safety
/// `set_ptr` must point to at least 48 readable bytes (`[u64; 4]` keys + `[u32; 4]` frames).
#[inline]
pub unsafe fn recent4_probe_gpr_raw(set_ptr: *const u8, key: u64, frame: u32) -> RecentProbe {
    // SAFETY: caller guarantees 48 readable bytes at `set_ptr`.
    decode_recent4(unsafe { victory_blood_tsv2_recent4_probe_gpr(set_ptr, 48, key, frame) })
}

/// Single-pointer 48 B `Set` pure-GPR 4-way victim selector for `table_store_recent`.
///
/// # Safety
/// `set_ptr` must point to at least 48 readable bytes (`[u64; 4]` keys + `[u32; 4]` frames).
#[inline]
pub unsafe fn recent4_victim_gpr_raw(set_ptr: *const u8, key: u64, frame: u32) -> usize {
    // SAFETY: caller guarantees 48 readable bytes at `set_ptr`.
    (unsafe { victory_blood_tsv2_recent4_victim_gpr(set_ptr, 48, key, frame) } & 3) as usize
}

/// 8-way AVX2 `Recent` probe.
///
/// # Safety
/// `keys` must cover 8 readable `u64`s and `frames` must cover 8 readable `u32`s.
#[inline]
pub unsafe fn recent8_probe_raw(keys: *const u64, frames: *const u32, key: u64, frame: u32) -> RecentProbe {
    // SAFETY: caller guarantees 8-element arrays.
    let raw = unsafe {
        victory_blood_tsv2_recent8_probe(keys, RECENT8_WAYS, frames, RECENT8_WAYS, key, frame)
    };
    let w = (raw & 7) as usize;
    if raw & 8 != 0 {
        RecentProbe::Hit(w)
    } else if raw & 16 != 0 {
        RecentProbe::Refilled(w)
    } else {
        RecentProbe::Absent(w)
    }
}

/// Safe wrapper around [`recent8_probe_raw`].
#[inline]
pub fn recent8_probe(keys: &[u64; RECENT8_WAYS], frames: &[u32; RECENT8_WAYS], key: u64, frame: u32) -> RecentProbe {
    // SAFETY: fixed-size arrays guarantee valid 8-element pointers.
    unsafe { recent8_probe_raw(keys.as_ptr(), frames.as_ptr(), key, frame) }
}

/// 8-way AVX2 `Recent` victim selector.
///
/// # Safety
/// `keys` must cover 8 readable `u64`s and `frames` must cover 8 readable `u32`s.
#[inline]
pub unsafe fn recent8_victim_raw(keys: *const u64, frames: *const u32, key: u64, frame: u32) -> usize {
    // SAFETY: caller guarantees 8-element arrays.
    (unsafe { victory_blood_tsv2_recent8_victim(keys, RECENT8_WAYS, frames, RECENT8_WAYS, key, frame) } & 7) as usize
}

/// Safe wrapper around [`recent8_victim_raw`].
#[inline]
pub fn recent8_victim(keys: &[u64; RECENT8_WAYS], frames: &[u32; RECENT8_WAYS], key: u64, frame: u32) -> usize {
    // SAFETY: fixed-size arrays guarantee valid 8-element pointers.
    unsafe { recent8_victim_raw(keys.as_ptr(), frames.as_ptr(), key, frame) }
}
