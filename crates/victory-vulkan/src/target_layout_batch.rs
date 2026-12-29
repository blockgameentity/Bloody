//! Batch image-layout diffing, subresource hazard scanning, and effective-writer
//! resolution accelerated by `victory_blood::target_layout_v2` (Patch #13 AVX2 `vpmovmskb`).

use ash::vk;

use super::{TargetState, TargetWriter};

/// Minimum slice length where AVX2 Blood `u8x32.movemask` beats scalar Rust for byte diff/scans.
const BLOOD_U8_MIN: usize = 64;
/// Minimum slice length where AVX2 Blood `u64x4` beats scalar Rust for packed state diffs/writers.
const BLOOD_META_MIN: usize = 16;

/// Packs `(layout, writer)` into the `u64` word expected by `victory_blood::target_layout_v2`.
#[inline]
pub fn pack_state_meta(layout: vk::ImageLayout, writer: TargetWriter) -> u64 {
    victory_blood::target_layout_v2::pack_meta(layout.as_raw(), writer.0)
}

/// Collects indices where `old_layouts[i] != new_layouts[i]` into `out_indices`, returning
/// `(total_diffs, written)`. Uses AVX2 Blood `u8x32.movemask` (`vpmovmskb`) for `len >= 64`.
#[inline]
pub fn diff_layout_bytes(
    old_layouts: &[u8],
    new_layouts: &[u8],
    out_indices: &mut [u32],
) -> (usize, usize) {
    let count = old_layouts.len().min(new_layouts.len());
    if count >= BLOOD_U8_MIN
        && victory_blood::target_layout_v2::enabled()
        && let Some(r) = victory_blood::target_layout_v2::diff_layouts_u8(
            &old_layouts[..count],
            &new_layouts[..count],
            out_indices,
        )
    {
        return (r.total, r.written);
    }
    let mut total = 0usize;
    let mut written = 0usize;
    for i in 0..count {
        if old_layouts[i] != new_layouts[i] {
            total += 1;
            if written < out_indices.len() {
                out_indices[written] = i as u32;
                written += 1;
            }
        }
    }
    (total, written)
}

/// Builds a 1-bit-per-image dirty bitmask in `out_bits` for `old_layouts[i] != new_layouts[i]`,
/// returning total differing count. Uses AVX2 Blood `u8x32.movemask` (`vpmovmskb`) for `len >= 64`.
#[inline]
pub fn diff_layout_masks(old_layouts: &[u8], new_layouts: &[u8], out_bits: &mut [u64]) -> usize {
    let count = old_layouts.len().min(new_layouts.len());
    let need_words = count.div_ceil(64);
    if out_bits.len() < need_words {
        return 0;
    }
    if count >= BLOOD_U8_MIN
        && victory_blood::target_layout_v2::enabled()
        && let Some(total) = victory_blood::target_layout_v2::diff_masks_u8(
            &old_layouts[..count],
            &new_layouts[..count],
            out_bits,
        )
    {
        return total;
    }
    for w in &mut out_bits[..need_words] {
        *w = 0;
    }
    let mut total = 0usize;
    for i in 0..count {
        if old_layouts[i] != new_layouts[i] {
            out_bits[i >> 6] |= 1u64 << (i & 63);
            total += 1;
        }
    }
    total
}

/// Collects indices where packed `(layout, writer)` state words differ, returning `(total, written)`.
/// Uses AVX2 Blood `u64x4` for `len >= 16`.
#[inline]
pub fn diff_packed_states(
    old_meta: &[u64],
    new_meta: &[u64],
    out_indices: &mut [u32],
) -> (usize, usize) {
    let count = old_meta.len().min(new_meta.len());
    if count >= BLOOD_META_MIN
        && victory_blood::target_layout_v2::enabled()
        && let Some(r) = victory_blood::target_layout_v2::diff_meta_u8x32(
            &old_meta[..count],
            &new_meta[..count],
            out_indices,
        )
    {
        return (r.total, r.written);
    }
    let mut total = 0usize;
    let mut written = 0usize;
    for i in 0..count {
        if old_meta[i] != new_meta[i] {
            total += 1;
            if written < out_indices.len() {
                out_indices[written] = i as u32;
                written += 1;
            }
        }
    }
    (total, written)
}

/// Scans `subres` against `expected`, optionally writing a 1-bit-per-subresource dirty bitmask.
/// Returns `(first_dirty, dirty_count)` (`first_dirty == subres.len()` when uniform).
/// Uses AVX2 Blood 128 B/iter `u8x32.movemask` (`vpmovmskb`) for `len >= 64`.
#[inline]
pub fn scan_subresource_layouts(
    subres: &[u8],
    expected: u8,
    out_bits: Option<&mut [u64]>,
) -> (usize, usize) {
    if subres.len() >= BLOOD_U8_MIN && victory_blood::target_layout_v2::enabled() {
        let mut out_bits = out_bits;
        if let Some(scan) = victory_blood::target_layout_v2::scan_subres_dirty_u8(
            subres,
            expected,
            out_bits.as_deref_mut(),
        ) {
            return (scan.first_dirty, scan.dirty_count);
        }
        return scan_subresource_layouts_scalar(subres, expected, out_bits);
    }
    scan_subresource_layouts_scalar(subres, expected, out_bits)
}

fn scan_subresource_layouts_scalar(
    subres: &[u8],
    expected: u8,
    out_bits: Option<&mut [u64]>,
) -> (usize, usize) {
    let need_words = subres.len().div_ceil(64);
    let mut first = subres.len();
    let mut dirty = 0usize;
    if let Some(bits) = out_bits {
        for w in bits.iter_mut().take(need_words) {
            *w = 0;
        }
        for (i, &b) in subres.iter().enumerate() {
            if b != expected {
                if first == subres.len() {
                    first = i;
                }
                dirty += 1;
                if (i >> 6) < bits.len() {
                    bits[i >> 6] |= 1u64 << (i & 63);
                }
            }
        }
    } else {
        for (i, &b) in subres.iter().enumerate() {
            if b != expected {
                if first == subres.len() {
                    first = i;
                }
                dirty += 1;
            }
        }
    }
    (first, dirty)
}

/// Resolves effective [`TargetWriter`] masks for a batch of packed `(layout, writer)` entries.
/// Uses Blood batch loop for `len >= 16`.
#[inline]
pub fn resolve_effective_writers(
    meta: &[u64],
    compute_epochs: &[u64],
    graphics_epochs: &[u64],
    now_compute_epoch: u64,
    now_graphics_epoch: u64,
    out_eff: &mut [u8],
) {
    let count = meta
        .len()
        .min(compute_epochs.len())
        .min(graphics_epochs.len())
        .min(out_eff.len());
    if count >= BLOOD_META_MIN
        && victory_blood::target_layout_v2::enabled()
        && victory_blood::target_layout_v2::effective_writers_batch(
            &meta[..count],
            &compute_epochs[..count],
            &graphics_epochs[..count],
            now_compute_epoch,
            now_graphics_epoch,
            &mut out_eff[..count],
        )
        .is_some()
    {
        return;
    }
    for i in 0..count {
        let (layout_raw, writer_raw) = victory_blood::target_layout_v2::unpack_meta(meta[i]);
        let st = TargetState::new(
            vk::ImageLayout::from_raw(layout_raw),
            TargetWriter(writer_raw),
            compute_epochs[i],
            graphics_epochs[i],
        );
        out_eff[i] = st.effective_writer(now_compute_epoch, now_graphics_epoch).0;
    }
}
