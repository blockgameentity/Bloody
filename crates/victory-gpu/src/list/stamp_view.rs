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

/// `VICTORY_VIEW_UAV_1D_MIP` (default on, `=0` = old: `TEXTURE1D` and `TEXTURE1DARRAY` UAVs drop `MipSlice`).
fn uav_1d_mip_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_UAV_1D_MIP").is_none_or(|v| v != "0"))
}

static UAV_1D_MIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Stamps of `TEXTURE1D` / `TEXTURE1DARRAY` UAVs with `MipSlice > 0` (`imgview.uav_1d_mip`).
pub(crate) fn uav_1d_mip() -> u64 {
    UAV_1D_MIP.load(std::sync::atomic::Ordering::Relaxed)
}

/// Extracts `MipSlice` from a `D3D12_UNORDERED_ACCESS_VIEW_DESC` (`TEXTURE1D` = 2,
/// `TEXTURE1DARRAY` = 3, `TEXTURE2D` = 4, `TEXTURE2DARRAY` = 5, `TEXTURE3D` = 8),
/// where the union starts at word 2.
pub(super) fn uav_first_mip(view: &[u32]) -> u32 {
    let mip = uav_first_mip_with(view, true);
    if mip != 0 && matches!(view.get(1), Some(2 | 3)) {
        // Counted with the switch off too: 0 for a whole run = the title makes no such view.
        let n = UAV_1D_MIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            tracing::info!(n, dim = view[1], mip, "a 1D or 1D-array UAV has MipSlice > 0");
        }
        return if uav_1d_mip_on() { mip } else { 0 };
    }
    mip
}

fn uav_first_mip_with(view: &[u32], d1_on: bool) -> u32 {
    match *view {
        [_, 4 | 5 | 8, mip, ..] => mip.min(15),
        [_, 2 | 3, mip, ..] if d1_on => mip.min(15),
        _ => 0,
    }
}

/// `VICTORY_VIEW_MIP_PLANE` (default on, `=0` = old: committed depth/stencil SRVs drop `MostDetailedMip`).
fn plane_mip_on() -> bool {
    static ON: std::sync::atomic::OnceLock<bool> = std::sync::atomic::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_MIP_PLANE").is_none_or(|v| v != "0"))
}

static PLANE_MIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Stamps of committed depth/stencil SRVs with `MostDetailedMip > 0` (`imgview.plane_mip`).
pub(crate) fn plane_mip() -> u64 {
    PLANE_MIP.load(std::sync::atomic::Ordering::Relaxed)
}

/// First level for a committed SRV (`Plane::Default`, `Depth`, or `Stencil`).
pub(super) fn srv_first_mip(plane: crate::target::Plane, desc: &[u32]) -> u32 {
    let mip = committed_mip(crate::resource::first_mip(desc), false);
    if plane != crate::target::Plane::Default && mip != 0 {
        // Counted with the switch off too: 0 for a whole run = the title makes no such view.
        let n = PLANE_MIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            tracing::info!(n, ?plane, mip, dxgi = desc[0], "a committed depth/stencil SRV starts past level 0");
        }
        return if plane_mip_on() { mip } else { 0 };
    }
    srv_first_mip_with(plane, mip, true)
}

fn srv_first_mip_with(plane: crate::target::Plane, mip: u32, plane_on: bool) -> u32 {
    if plane == crate::target::Plane::Default || plane_on { mip } else { 0 }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uav_1d_and_1d_array_views_keep_their_mip_slice() {
        for dim in [2, 3, 4, 5, 8] {
            assert_eq!(uav_first_mip(&[28, dim, 3, 0, 1]), 3, "dim {dim}");
            assert_eq!(uav_first_mip(&[28, dim, 99, 0, 1]), 15, "dim {dim} clamped");
        }
        // Old rule dropped dims 2 and 3 while keeping 4, 5, 8.
        for dim in [2, 3] {
            assert_eq!(uav_first_mip_with(&[28, dim, 3, 0, 1], false), 0, "old dim {dim}");
        }
        for dim in [4, 5, 8] {
            assert_eq!(uav_first_mip_with(&[28, dim, 3, 0, 1], false), 3, "old dim {dim}");
        }
        // Buffer (1), multisampled (6, 7), and short descriptors yield 0.
        assert_eq!(uav_first_mip(&[28, 1, 3, 0, 1]), 0);
        assert_eq!(uav_first_mip(&[28, 6, 3, 0, 1]), 0);
        assert_eq!(uav_first_mip(&[28, 7, 3, 0, 1]), 0);
        assert_eq!(uav_first_mip(&[28, 2]), 0);
    }

    #[test]
    fn committed_depth_and_stencil_srvs_keep_most_detailed_mip() {
        use crate::target::Plane;
        // R24_UNORM_X8_TYPELESS (46) = Depth, X24_TYPELESS_G8_UINT (47) = Stencil.
        for (dxgi, plane) in [(28, Plane::Default), (46, Plane::Depth), (47, Plane::Stencil)] {
            assert_eq!(srv_first_mip(plane, &[dxgi, 4, 0x1688, 0, 2, 1, 0, 0]), 2, "dxgi {dxgi}");
        }
        // Old rule kept Default and dropped Depth/Stencil.
        assert_eq!(srv_first_mip_with(Plane::Default, 2, false), 2);
        assert_eq!(srv_first_mip_with(Plane::Depth, 2, false), 0);
        assert_eq!(srv_first_mip_with(Plane::Stencil, 2, false), 0);
    }
}
