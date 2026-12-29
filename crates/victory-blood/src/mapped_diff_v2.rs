//! Safe Rust wrappers for `blood/kernels/mapped_diff_v2.blood` (W9-14).
//!
//! Uses Patch #13's `std.simd.u8x32.movemask` (`vpmovmskb`) for exact 32-byte diff masks,
//! fused compare+copy snapshot creation, in-place shadow update, and 2D strided dirty-box scans.
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_MAPPED_DIFF_V2=0|off|false` disables.

use std::sync::OnceLock;

pub const MDV2_EQUAL: u64 = u64::MAX;
const MDV2_MAX_LEN: usize = 0x0000_ffff_ffff_ffff;

/// Inclusive 2D dirty bounding box returned by [`changed_rows_2d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyBox2D {
    pub y_lo: usize,
    pub y_hi: usize,
    pub x_lo: usize,
    pub x_hi: usize,
}

unsafe extern "C" {
    fn victory_blood_mapped_diff_v2_anchor() -> u64;
    fn victory_blood_mdv2_changed_span(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
        last: *mut u64,
        last_len: usize,
    ) -> u64;
    fn victory_blood_mdv2_find_first(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
    ) -> u64;
    fn victory_blood_mdv2_copy_and_find_last(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
        first: u64,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_mdv2_diff_copy_in_place(
        now: *const u8,
        now_len: usize,
        shadow: *mut u8,
        shadow_len: usize,
        last: *mut u64,
        last_len: usize,
    ) -> u64;
    fn victory_blood_mdv2_changed_rows_2d(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
        rows: u64,
        row_bytes: u64,
        pitch: u64,
        out_box: *mut u64,
        out_box_len: usize,
    ) -> u32;
}

/// Ensures the linker retains all `mapped_diff_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_mapped_diff_v2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `mapped_diff_v2.blood`.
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

/// Default ON when [`supported`]; `VICTORY_BLOOD_MAPPED_DIFF_V2=0|off|false` disables.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !supported() {
            return false;
        }
        match std::env::var("VICTORY_BLOOD_MAPPED_DIFF_V2") {
            Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"),
            Err(_) => true,
        }
    })
}

/// First and last differing byte (inclusive) over the shorter length, or `None` when equal.
#[inline]
pub fn changed_span(now: &[u8], then: &[u8]) -> Option<(usize, usize)> {
    let len = now.len().min(then.len());
    if len == 0 || len > MDV2_MAX_LEN {
        return None;
    }
    let mut last = 0u64;
    // SAFETY: both pointers are live for `len` bytes, `last` is one exclusive word.
    let first = unsafe {
        victory_blood_mdv2_changed_span(now.as_ptr(), len, then.as_ptr(), len, &raw mut last, 1)
    };
    (first != MDV2_EQUAL).then_some((first as usize, last as usize))
}

/// First differing byte over the shorter length, or `None` when equal.
#[inline]
pub fn find_first(now: &[u8], then: &[u8]) -> Option<usize> {
    let len = now.len().min(then.len());
    if len == 0 || len > MDV2_MAX_LEN {
        return None;
    }
    // SAFETY: both pointers are live for `len` bytes.
    let first = unsafe { victory_blood_mdv2_find_first(now.as_ptr(), len, then.as_ptr(), len) };
    (first != MDV2_EQUAL).then_some(first as usize)
}

/// Fused compare + copy into a newly allocated snapshot `Vec<u8>`.
///
/// - Equal: allocates nothing, writes nothing, returns `None`.
/// - Dirty: allocates an uninitialized `Vec<u8>` (no zero-fill), fills `dst[0..first]` from
///   `then` and `dst[first..len]` from `now` while finding exact `last` in one fused AVX2 pass.
#[inline]
pub fn changed_span_snapshot(now: &[u8], then: &[u8]) -> Option<(Vec<u8>, (usize, usize))> {
    let len = now.len().min(then.len());
    if len == 0 || len > MDV2_MAX_LEN {
        return None;
    }
    let first = find_first(&now[..len], &then[..len])?;
    let mut dst: Vec<u8> = Vec::with_capacity(len);
    // SAFETY: `now` and `then` are live for `len` bytes, `dst` has capacity `len` and is
    // exclusively owned, and the Blood kernel writes every byte in `0..len` without reading `dst`.
    let last = unsafe {
        victory_blood_mdv2_copy_and_find_last(
            now.as_ptr(),
            len,
            then.as_ptr(),
            len,
            first as u64,
            dst.as_mut_ptr(),
            len,
        )
    };
    if last == MDV2_EQUAL || (last as usize) < first || (last as usize) >= len {
        return None;
    }
    // SAFETY: all `0..len` bytes were initialized by `victory_blood_mdv2_copy_and_find_last`.
    unsafe { dst.set_len(len) };
    Some((dst, (first, last as usize)))
}

/// Fused compare + copy into a caller-supplied buffer `dst` (must be at least `min(now, then)` bytes).
/// Returns `Some((first, last))` when dirty (having populated `dst[0..len]`), or `None` when equal
/// (leaving `dst` untouched).
#[inline]
pub fn changed_span_copy_into(now: &[u8], then: &[u8], dst: &mut [u8]) -> Option<(usize, usize)> {
    let len = now.len().min(then.len());
    if len == 0 || len > MDV2_MAX_LEN || dst.len() < len {
        return None;
    }
    let first = find_first(&now[..len], &then[..len])?;
    // SAFETY: all pointers are live for `len` bytes and `dst` is exclusive.
    let last = unsafe {
        victory_blood_mdv2_copy_and_find_last(
            now.as_ptr(),
            len,
            then.as_ptr(),
            len,
            first as u64,
            dst.as_mut_ptr(),
            len,
        )
    };
    if last == MDV2_EQUAL {
        return None;
    }
    Some((first, last as usize))
}

/// Fused compare + update-in-place on `shadow`.
/// - Equal: 0 writes to `shadow`, returns `None`.
/// - Dirty: copies changed chunks of `now[first..len]` into `shadow`, returns `Some((first, last))`.
#[inline]
pub fn diff_copy_in_place(now: &[u8], shadow: &mut [u8]) -> Option<(usize, usize)> {
    let len = now.len().min(shadow.len());
    if len == 0 || len > MDV2_MAX_LEN {
        return None;
    }
    let mut last = 0u64;
    // SAFETY: `now` is live for `len` bytes, `shadow` is exclusive for `len` bytes, `last` is 1 word.
    let first = unsafe {
        victory_blood_mdv2_diff_copy_in_place(
            now.as_ptr(),
            len,
            shadow.as_mut_ptr(),
            len,
            &raw mut last,
            1,
        )
    };
    (first != MDV2_EQUAL).then_some((first as usize, last as usize))
}

/// Exact inclusive 2D dirty bounding box over `rows` rows of `row_bytes` live bytes separated by
/// `pitch` bytes (completely ignoring padding bytes `[row_bytes..pitch]`).
/// Returns `Some(Ok(None))` when equal, `Some(Ok(Some(box)))` when dirty, or `None` on invalid input.
#[inline]
pub fn changed_rows_2d(
    now: &[u8],
    then: &[u8],
    rows: usize,
    row_bytes: usize,
    pitch: usize,
) -> Option<Option<DirtyBox2D>> {
    if pitch < row_bytes || row_bytes > MDV2_MAX_LEN || pitch > MDV2_MAX_LEN {
        return None;
    }
    if rows == 0 || row_bytes == 0 {
        return Some(None);
    }
    let len = now.len().min(then.len());
    let total = (rows - 1).checked_mul(pitch)?.checked_add(row_bytes)?;
    if total > len || len > MDV2_MAX_LEN {
        return None;
    }
    let mut out = [0u64; 4];
    // SAFETY: `now` and `then` are live for `len` bytes; `out` is 4 exclusive `u64` words.
    let rc = unsafe {
        victory_blood_mdv2_changed_rows_2d(
            now.as_ptr(),
            len,
            then.as_ptr(),
            len,
            rows as u64,
            row_bytes as u64,
            pitch as u64,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    match rc {
        0 => Some(None),
        1 => Some(Some(DirtyBox2D {
            y_lo: out[0] as usize,
            y_hi: out[1] as usize,
            x_lo: out[2] as usize,
            x_hi: out[3] as usize,
        })),
        _ => None,
    }
}
