//! What a view's description says about the window a stamp writes: the mip a
//! committed view starts at and the byte window of a buffer view. Split out of
//! `stamp.rs` (line cap); pure functions of the view's words.

/// A committed resource's view mip (`MipSlice` for a UAV, `MostDetailedMip` for an SRV), or 0
/// where `VICTORY_VIEW_MIP` turns it off: `0` both (the old rule: every committed view showed mip
/// 0, so a depth pyramid's four UAVs of mips 0..3 all wrote mip 0), `uav` / `srv` only that side.
#[inline]
pub(super) fn committed_mip(mip: u32, unordered: bool) -> u32 {
    // bit 0 = uav, bit 1 = srv, bit 2 = initialized
    static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let m = {
        let v = MODE.load(std::sync::atomic::Ordering::Relaxed);
        if v != 0 { v } else { init_committed_mip(&MODE) }
    };
    let on = if unordered { m & 1 != 0 } else { m & 2 != 0 };
    if on { mip } else { 0 }
}

#[cold]
fn init_committed_mip(slot: &std::sync::atomic::AtomicU8) -> u8 {
    let v = match std::env::var("VICTORY_VIEW_MIP").as_deref() {
        Ok("0") => 4,
        Ok("uav") => 4 | 1,
        Ok("srv") => 4 | 2,
        _ => 4 | 3,
    };
    slot.store(v, std::sync::atomic::Ordering::Relaxed);
    v
}

/// Extracts `MipSlice` from a `D3D12_UNORDERED_ACCESS_VIEW_DESC` (`TEXTURE2D` = 4,
/// `TEXTURE2DARRAY` = 5, `TEXTURE3D` = 8), where the union starts at word 2.
pub(super) fn uav_first_mip(view: &[u32]) -> u32 {
    match *view {
        [_, 4 | 5 | 8, mip, ..] => mip.min(15),
        _ => 0,
    }
}


/// Computes `(first_byte_offset, view_byte_size, element_stride)` for a D3D12
/// SRV (`unordered = false`) or UAV (`unordered = true`) buffer view descriptor.
/// Returns `(0, total_size_u32, 0)` for non-buffer views or unknown formats.
pub(crate) fn buffer_view_window(unordered: bool, desc: &[u32], total_size: u64) -> (u64, u32, u32) {
    if desc.len() < 9 || desc[1] != 1 {
        return (0, total_size.min(u64::from(u32::MAX)) as u32, 0);
    }
    let (start, count, stride, flags) = if unordered {
        (2usize, desc[4], desc[5], desc[8])
    } else {
        (4usize, desc[6], desc[7], desc[8])
    };
    let mut typed_dxgi = 0;
    let element = if stride > 0 {
        u64::from(stride)
    } else if flags & 1 != 0 {
        4
    } else {
        note_typed_format(unordered, desc[0]);
        typed_dxgi = desc[0];
        crate::resource::element(desc[0]).map_or(0, |(bytes, _)| bytes)
    };
    if element == 0 {
        return (0, total_size.min(u64::from(u32::MAX)) as u32, 0);
    }
    let first = u64::from(desc[start]) | (u64::from(desc[start + 1]) << 32);
    let first_bytes = first.saturating_mul(element);
    let offset = if total_size == 0 || first_bytes < total_size {
        first_bytes
    } else {
        0
    };
    let rem = total_size.saturating_sub(offset);
    let view_bytes = u64::from(count).saturating_mul(element);
    let byte_size = if view_bytes > 0 && (total_size == 0 || view_bytes <= rem) {
        view_bytes
    } else {
        rem
    };
    (
        offset,
        byte_size.min(u64::from(u32::MAX)) as u32,
        // `VICTORY_TYPED_FORMAT=1`: a typed view of sub-dword channels adds its format code.
        super::typed_format::tag_stride(element.min(u64::from(u32::MAX)) as u32, typed_dxgi),
    )
}

/// Census of typed buffer views by DXGI format (once per format and side, `info`): the translator
/// reads every `buffer_load_format_*` as whole dwords per channel (`emitter/buffer_access.rs`), which
/// is wrong for a view of 16-bit channels (`R16G16_UINT` read by `buffer_load_format_xy` would give
/// one packed dword and a zero). b13's `PS_Textured_Eight` light-cluster LUT is such a candidate:
/// read the `typed buffer view: format seen` lines for sub-dword channel formats (DXGI 33..=40,
/// 54..=59, 61..=65, 85/86 and 115).
fn note_typed_format(unordered: bool, dxgi: u32) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEEN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    let (word, bit) = (usize::from(unordered) * 2 + usize::from(dxgi >= 64), 1u64 << (dxgi & 63));
    if dxgi >= 128 || SEEN[word].fetch_or(bit, Ordering::Relaxed) & bit != 0 {
        return;
    }
    let element = crate::resource::element(dxgi).map(|(bytes, _)| bytes);
    let code = super::typed_format::code_of_dxgi(dxgi);
    tracing::info!(dxgi, unordered, element_bytes = ?element, code, stamped = code != 0 && super::typed_format::enabled(), "typed buffer view: format seen");
}

/// The element stride stamped into a constant-buffer view's `word6` (`VICTORY_CBV_STRIDE`, default 16,
/// `=0` the old zero). A D3D12 constant buffer is an array of 16-byte vectors; the console's V# says so,
/// and a shader indexing it with `buffer_load_dword ... idxen` (`CS_MaterialTilesInitial`'s class
/// table: element `3 * class + 2`, `offset:4`, 48 bytes per class) scales the index by that stride.
/// With 0 the emitter fell back to the access width (4 bytes for a dword load), so every class read
/// the wrong dword (b18: the 768-byte table at `+0x16a0` showed `stride=0`).
#[inline]
pub(crate) fn cbv_stride() -> u32 {
    static STRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
    let v = STRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if v != u32::MAX {
        return v;
    }
    init_cbv_stride(&STRIDE)
}

#[cold]
fn init_cbv_stride(slot: &std::sync::atomic::AtomicU32) -> u32 {
    let v = std::env::var("VICTORY_CBV_STRIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    slot.store(v, std::sync::atomic::Ordering::Relaxed);
    v
}
