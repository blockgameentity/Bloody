//! Safe Rust wrappers for `blood/kernels/mapped_diff_v3.blood` (W13-02).
//!
//! Zero-spill AVX2 + Patch #13-16 (`vpmovmskb`, `vpblendvb`, `vpsadbw`, `vpavgb`) diff,
//! fused copy-and-diff snapshot creation, in-place shadow update, 2D strided dirty-box
//! (including fused copy-into and SAD-tolerance variants), and rounding byte average.
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_MAPPED_DIFF_V3=0|off|false` disables.

use std::sync::OnceLock;

use crate::mapped_diff_v2::DirtyBox2D;

pub const MDV3_EQUAL: u64 = u64::MAX;
const MDV3_MAX_LEN: usize = 0x0000_ffff_ffff_ffff;

unsafe extern "C" {
    fn victory_blood_mapped_diff_v3_anchor() -> u64;
    fn victory_blood_mdv3_changed_span(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
        last: *mut u64,
        last_len: usize,
    ) -> u64;
    fn victory_blood_mdv3_find_first(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
    ) -> u64;
    fn victory_blood_mdv3_copy_and_find_last(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
        first: u64,
        dst: *mut u8,
        dst_len: usize,
    ) -> u64;
    fn victory_blood_mdv3_diff_copy_in_place(
        now: *const u8,
        now_len: usize,
        shadow: *mut u8,
        shadow_len: usize,
        last: *mut u64,
        last_len: usize,
    ) -> u64;
    fn victory_blood_mdv3_changed_rows_2d(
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
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_mdv3_changed_rows_2d_copy_into(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
        rows: u64,
        row_bytes: u64,
        pitch: u64,
        dst: *mut u8,
        dst_len: usize,
        out_box: *mut u64,
        out_box_len: usize,
    ) -> u32;
    fn victory_blood_mdv3_sad_u8(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
    ) -> u64;
    fn victory_blood_mdv3_sad_exceeds(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
        max_sad: u64,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_mdv3_changed_rows_2d_sad(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
        rows: u64,
        row_bytes: u64,
        pitch: u64,
        row_tol: u64,
        out_box: *mut u64,
        out_box_len: usize,
    ) -> u32;
    fn victory_blood_mdv3_blend_masked_u8(
        now: *const u8,
        now_len: usize,
        dst: *mut u8,
        dst_len: usize,
        mask: *const u8,
        mask_len: usize,
    ) -> u64;
    fn victory_blood_mdv3_avg_u8(
        a: *const u8,
        a_len: usize,
        b: *const u8,
        b_len: usize,
        out: *mut u8,
        out_len: usize,
    ) -> u32;
}

/// Ensures the linker retains all `mapped_diff_v3` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_mapped_diff_v3_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `mapped_diff_v3.blood`.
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

/// Default ON when [`supported`]; `VICTORY_BLOOD_MAPPED_DIFF_V3=0|off|false` disables.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !supported() {
            return false;
        }
        match std::env::var("VICTORY_BLOOD_MAPPED_DIFF_V3") {
            Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"),
            Err(_) => true,
        }
    })
}

/// First and last differing byte (inclusive) over the shorter length, or `None` when equal.
#[inline]
pub fn changed_span(now: &[u8], then: &[u8]) -> Option<(usize, usize)> {
    let len = now.len().min(then.len());
    if len == 0 || len > MDV3_MAX_LEN {
        return None;
    }
    let mut last = 0u64;
    // SAFETY: both pointers are live for `len` bytes, `last` is one exclusive word.
    let first = unsafe {
        victory_blood_mdv3_changed_span(now.as_ptr(), len, then.as_ptr(), len, &raw mut last, 1)
    };
    (first != MDV3_EQUAL).then_some((first as usize, last as usize))
}

/// First differing byte over the shorter length, or `None` when equal.
#[inline]
pub fn find_first(now: &[u8], then: &[u8]) -> Option<usize> {
    let len = now.len().min(then.len());
    if len == 0 || len > MDV3_MAX_LEN {
        return None;
    }
    // SAFETY: both pointers are live for `len` bytes.
    let first = unsafe { victory_blood_mdv3_find_first(now.as_ptr(), len, then.as_ptr(), len) };
    (first != MDV3_EQUAL).then_some(first as usize)
}

/// Fused compare + copy into a newly allocated snapshot `Vec<u8>`.
/// Equal: allocates nothing, returns `None`.
#[inline]
pub fn changed_span_snapshot(now: &[u8], then: &[u8]) -> Option<(Vec<u8>, (usize, usize))> {
    let len = now.len().min(then.len());
    if len == 0 || len > MDV3_MAX_LEN {
        return None;
    }
    let first = find_first(&now[..len], &then[..len])?;
    let mut dst: Vec<u8> = Vec::with_capacity(len);
    // SAFETY: `now`/`then` are live for `len`, `dst` has capacity `len` and is initialized
    // completely across `0..len` by `victory_blood_mdv3_copy_and_find_last`.
    let last = unsafe {
        victory_blood_mdv3_copy_and_find_last(
            now.as_ptr(),
            len,
            then.as_ptr(),
            len,
            first as u64,
            dst.as_mut_ptr(),
            len,
        )
    };
    if last == MDV3_EQUAL || (last as usize) < first || (last as usize) >= len {
        return None;
    }
    // SAFETY: all `0..len` bytes were written by the kernel.
    unsafe { dst.set_len(len) };
    Some((dst, (first, last as usize)))
}

/// Fused compare + copy into caller-supplied `dst`. Returns `None` if equal (`dst` untouched).
#[inline]
pub fn changed_span_copy_into(now: &[u8], then: &[u8], dst: &mut [u8]) -> Option<(usize, usize)> {
    let len = now.len().min(then.len());
    if len == 0 || len > MDV3_MAX_LEN || dst.len() < len {
        return None;
    }
    let first = find_first(&now[..len], &then[..len])?;
    // SAFETY: all pointers are live for `len` bytes and `dst` is exclusive.
    let last = unsafe {
        victory_blood_mdv3_copy_and_find_last(
            now.as_ptr(),
            len,
            then.as_ptr(),
            len,
            first as u64,
            dst.as_mut_ptr(),
            len,
        )
    };
    (last != MDV3_EQUAL).then_some((first, last as usize))
}

/// Fused compare + update-in-place on `shadow` (zero writes when equal, zero reloads when dirty).
#[inline]
pub fn diff_copy_in_place(now: &[u8], shadow: &mut [u8]) -> Option<(usize, usize)> {
    let len = now.len().min(shadow.len());
    if len == 0 || len > MDV3_MAX_LEN {
        return None;
    }
    let mut last = 0u64;
    // SAFETY: `now` is live for `len`, `shadow` is exclusive for `len`, `last` is 1 word.
    let first = unsafe {
        victory_blood_mdv3_diff_copy_in_place(
            now.as_ptr(),
            len,
            shadow.as_mut_ptr(),
            len,
            &raw mut last,
            1,
        )
    };
    (first != MDV3_EQUAL).then_some((first as usize, last as usize))
}

/// Exact inclusive 2D dirty bounding box ignoring padding `[row_bytes..pitch]`.
/// `None` = invalid input; `Some(None)` = clean; `Some(Some(box))` = dirty.
#[inline]
pub fn changed_rows_2d(
    now: &[u8],
    then: &[u8],
    rows: usize,
    row_bytes: usize,
    pitch: usize,
) -> Option<Option<DirtyBox2D>> {
    if pitch < row_bytes || row_bytes > MDV3_MAX_LEN || pitch > MDV3_MAX_LEN {
        return None;
    }
    if rows == 0 || row_bytes == 0 {
        return Some(None);
    }
    let len = now.len().min(then.len());
    let total = (rows - 1).checked_mul(pitch)?.checked_add(row_bytes)?;
    if total > len || len > MDV3_MAX_LEN {
        return None;
    }
    let mut out = [0u64; 4];
    // SAFETY: `now`/`then` are live for `len`, `out` is 4 exclusive `u64` words.
    let rc = unsafe {
        victory_blood_mdv3_changed_rows_2d(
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

/// Fused single-pass 2D dirty bounding box + snapshot copy into `dst`.
/// `None` = invalid input; `Some(None)` = clean (`dst` untouched); `Some(Some(box))` = dirty (`dst[..len]` filled).
#[inline]
pub fn changed_rows_2d_copy_into(
    now: &[u8],
    then: &[u8],
    rows: usize,
    row_bytes: usize,
    pitch: usize,
    dst: &mut [u8],
) -> Option<Option<DirtyBox2D>> {
    if pitch < row_bytes || row_bytes > MDV3_MAX_LEN || pitch > MDV3_MAX_LEN {
        return None;
    }
    if rows == 0 || row_bytes == 0 {
        return Some(None);
    }
    let len = now.len().min(then.len());
    if dst.len() < len || len > MDV3_MAX_LEN {
        return None;
    }
    let total = (rows - 1).checked_mul(pitch)?.checked_add(row_bytes)?;
    if total > len {
        return None;
    }
    let mut out = [0u64; 4];
    // SAFETY: `now`/`then` are live for `len`, `dst` is exclusive for `len`, `out` is 4 words.
    let rc = unsafe {
        victory_blood_mdv3_changed_rows_2d_copy_into(
            now.as_ptr(),
            len,
            then.as_ptr(),
            len,
            rows as u64,
            row_bytes as u64,
            pitch as u64,
            dst.as_mut_ptr(),
            len,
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

/// Fused single-pass 2D dirty bounding box + newly allocated snapshot `Vec<u8>`.
/// Equal: allocates nothing, returns `None`.
#[inline]
pub fn changed_rows_2d_snapshot(
    now: &[u8],
    then: &[u8],
    rows: usize,
    row_bytes: usize,
    pitch: usize,
) -> Option<(Vec<u8>, DirtyBox2D)> {
    let len = now.len().min(then.len());
    if len == 0 || len > MDV3_MAX_LEN || pitch < row_bytes || rows == 0 || row_bytes == 0 {
        return None;
    }
    let total = (rows - 1).checked_mul(pitch)?.checked_add(row_bytes)?;
    if total > len {
        return None;
    }
    let mut dst: Vec<u8> = Vec::with_capacity(len);
    let mut out = [0u64; 4];
    // SAFETY: `now`/`then` are live for `len`, `dst` has capacity `len` and when `rc == 1`
    // every byte in `0..len` is written by `victory_blood_mdv3_changed_rows_2d_copy_into`.
    let rc = unsafe {
        victory_blood_mdv3_changed_rows_2d_copy_into(
            now.as_ptr(),
            len,
            then.as_ptr(),
            len,
            rows as u64,
            row_bytes as u64,
            pitch as u64,
            dst.as_mut_ptr(),
            len,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    if rc != 1 {
        return None;
    }
    // SAFETY: `rc == 1` guarantees all `0..len` bytes were initialized.
    unsafe { dst.set_len(len) };
    Some((
        dst,
        DirtyBox2D {
            y_lo: out[0] as usize,
            y_hi: out[1] as usize,
            x_lo: out[2] as usize,
            x_hi: out[3] as usize,
        },
    ))
}

/// Exact horizontal L1 byte difference `sum |now[i] - then[i]|` using Patch #16 `vpsadbw`.
#[inline]
pub fn sad_u8(now: &[u8], then: &[u8]) -> Option<u64> {
    if now.len() != then.len() || now.len() > MDV3_MAX_LEN {
        return None;
    }
    if now.is_empty() {
        return Some(0);
    }
    // SAFETY: both slices are live for `now.len()` bytes.
    Some(unsafe { victory_blood_mdv3_sad_u8(now.as_ptr(), now.len(), then.as_ptr(), then.len()) })
}

/// Early-exit Patch #16 `vpsadbw` tolerance check: `Some(true)` iff `SAD(now, then) > max_sad`.
#[inline]
pub fn sad_exceeds(now: &[u8], then: &[u8], max_sad: u64) -> Option<bool> {
    if now.len() != then.len() || now.len() > MDV3_MAX_LEN {
        return None;
    }
    if now.is_empty() {
        return Some(false);
    }
    // SAFETY: both slices are live for `now.len()` bytes.
    match unsafe {
        victory_blood_mdv3_sad_exceeds(now.as_ptr(), now.len(), then.as_ptr(), then.len(), max_sad)
    } {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// 2D strided dirty bounding box ignoring row padding and rows whose L1 diff `<= row_tol`.
#[inline]
pub fn changed_rows_2d_sad(
    now: &[u8],
    then: &[u8],
    rows: usize,
    row_bytes: usize,
    pitch: usize,
    row_tol: u64,
) -> Option<Option<DirtyBox2D>> {
    if pitch < row_bytes || row_bytes > MDV3_MAX_LEN || pitch > MDV3_MAX_LEN {
        return None;
    }
    if rows == 0 || row_bytes == 0 {
        return Some(None);
    }
    let len = now.len().min(then.len());
    let total = (rows - 1).checked_mul(pitch)?.checked_add(row_bytes)?;
    if total > len || len > MDV3_MAX_LEN {
        return None;
    }
    let mut out = [0u64; 4];
    // SAFETY: `now`/`then` are live for `len`, `out` is 4 exclusive words.
    let rc = unsafe {
        victory_blood_mdv3_changed_rows_2d_sad(
            now.as_ptr(),
            len,
            then.as_ptr(),
            len,
            rows as u64,
            row_bytes as u64,
            pitch as u64,
            row_tol,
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

/// Branchless Patch #15 `vpblendvb` + Patch #13 `vpmovmskb` masked byte update.
/// Returns the exact number of bytes where `(mask[i] & 0x80) != 0`.
#[inline]
pub fn blend_masked_u8(now: &[u8], dst: &mut [u8], mask: &[u8]) -> Option<usize> {
    let n = now.len();
    if dst.len() != n || mask.len() != n || n > MDV3_MAX_LEN {
        return None;
    }
    if n == 0 {
        return Some(0);
    }
    // SAFETY: all slices are live for `n` bytes and `dst` is exclusive.
    let c = unsafe {
        victory_blood_mdv3_blend_masked_u8(
            now.as_ptr(),
            n,
            dst.as_mut_ptr(),
            n,
            mask.as_ptr(),
            n,
        )
    };
    Some(c as usize)
}

/// Patch #16 `vpavgb` unsigned rounding byte average: `out[i] = (a[i] + b[i] + 1) >> 1`.
#[inline]
pub fn avg_u8(a: &[u8], b: &[u8], out: &mut [u8]) -> bool {
    let n = a.len();
    if b.len() != n || out.len() != n || n > MDV3_MAX_LEN {
        return false;
    }
    if n == 0 {
        return true;
    }
    // SAFETY: all slices are live for `n` bytes and `out` is exclusive.
    unsafe {
        victory_blood_mdv3_avg_u8(a.as_ptr(), n, b.as_ptr(), n, out.as_mut_ptr(), n) == 1
    }
}
