//! A D3D12 pipeline stream's blend and depth-stencil subobjects, as the
//! register words a console description carries (`CB_BLEND0_CONTROL`,
//! `DB_DEPTH_CONTROL` / `DB_STENCIL_CONTROL` / `DB_STENCILREFMASK`), so one
//! decoder (`victory_vulkan::translate::gfx10_blend`,
//! `victory_vulkan::depth_stencil`) serves both kinds of pipeline.
//!
//! On Linux a stream's state was never read: its pipelines drew opaque with a
//! fixed depth test. The legal screen's vignette overlay (pixel
//! `c68fe7ddd58938cd`, 5 draws, `blend=-` in the frame dump) is such a
//! pipeline, and drawn opaque it replaced the background under it with its
//! own nearly transparent black.

/// `D3D12_BLEND` as the hardware's blend factor.
pub(crate) fn factor(d3d: u32) -> Option<u32> {
    Some(match d3d {
        1..=11 => d3d - 1,
        14 => 13, // BLEND_FACTOR: constant colour
        15 => 14,
        16..=19 => d3d - 1, // SRC1_COLOR .. INV_SRC1_ALPHA
        20..=21 => d3d - 1, // ALPHA_FACTOR, INV_ALPHA_FACTOR: the constant's alpha
        _ => return None,
    })
}

/// `D3D12_BLEND_OP` as the hardware's combine function.
pub(crate) fn combine(d3d: u32) -> Option<u32> {
    Some(match d3d {
        1 => 0, // ADD
        2 => 1, // SUBTRACT
        3 => 4, // REV_SUBTRACT
        4 => 2, // MIN
        5 => 3, // MAX
        _ => return None,
    })
}

const BLEND_OFF: u32 = 0x8000_0000;

/// One `D3D12_RENDER_TARGET_BLEND_DESC` (10 words) as `CB_BLENDn_CONTROL`.
fn encode_target(rt: [u32; 10]) -> Option<u32> {
    if rt[0] == 0 {
        return Some(BLEND_OFF);
    }
    let [_, _, src, dst, op, src_a, dst_a, op_a, _, _] = rt;
    Some(
        BLEND_OFF // DISABLE_ROP3
            | 1 << 30 // ENABLE
            | 1 << 29 // SEPARATE_ALPHA_BLEND
            | factor(src)?
            | combine(op)? << 5
            | factor(dst)? << 8
            | factor(src_a)? << 16
            | combine(op_a)? << 21
            | factor(dst_a)? << 24,
    )
}

/// Target 0 of a `D3D12_BLEND_DESC` at `data` as `CB_BLEND0_CONTROL`:
/// `0x8000_0000` (off) when blending is off, `None` for a factor or
/// operation with no hardware equal.
///
/// # Safety
///
/// `data` must point at a whole `D3D12_BLEND_DESC` (2 + 8 x 10 words).
pub(crate) unsafe fn blend(data: *const u8) -> Option<u32> {
    // SAFETY: the caller vouches for the description; target 0 is words 2..12.
    let rt: [u32; 10] = unsafe { data.add(8).cast::<[u32; 10]>().read_unaligned() };
    encode_target(rt)
}

/// Targets 1..7 of a `D3D12_BLEND_DESC` at `data` when `IndependentBlendEnable`
/// (offset 4) is non-zero. Trailing disabled targets (`0x8000_0000`) are trimmed
/// so an all-off MRT allocates nothing.
///
/// # Safety
///
/// `data` must point at a whole `D3D12_BLEND_DESC` (2 + 8 x 10 words).
pub(crate) unsafe fn blend_rest(data: *const u8) -> std::sync::Arc<[u32]> {
    // SAFETY: the caller vouches for the whole description (328 bytes).
    let indep = unsafe { data.add(4).cast::<u32>().read_unaligned() } != 0;
    let rt0_on = unsafe { data.add(8).cast::<u32>().read_unaligned() } != 0;
    if !indep {
        if rt0_on {
            super::independent_blend::note_non_indep_rt0_on();
        }
        return std::sync::Arc::default();
    }
    super::independent_blend::note_indep();
    let mut rest = [BLEND_OFF; 7];
    for (i, slot) in rest.iter_mut().enumerate() {
        // SAFETY: target `i + 1` starts at byte `8 + (i + 1) * 40`.
        let rt: [u32; 10] = unsafe { data.add(8 + (i + 1) * 40).cast::<[u32; 10]>().read_unaligned() };
        *slot = match encode_target(rt) {
            Some(word) => word,
            None => {
                super::independent_blend::note_unsupported_target();
                BLEND_OFF
            }
        };
    }
    let len = rest.iter().rposition(|&w| w != BLEND_OFF).map_or(0, |last| last + 1);
    if len == 0 {
        return std::sync::Arc::default();
    }
    super::independent_blend::note_indep_applied();
    std::sync::Arc::from(&rest[..len])
}

/// Every target's `RenderTargetWriteMask`, in target order: one byte each,
/// D3D12's own (1 red, 2 green, 4 blue, 8 alpha).
///
/// # Safety
///
/// `data` must point at a whole `D3D12_BLEND_DESC` (2 + 8 x 10 words).
pub(crate) unsafe fn writes(data: *const u8) -> [u8; 8] {
    // SAFETY: the caller vouches for the description: the targets start at
    // byte 8 and are 40 bytes each, and a target's mask is its byte 36.
    unsafe { std::array::from_fn(|i| *data.add(8 + i * 40 + 36)) }
}

/// `D3D12_STENCIL_OP` as the hardware's stencil op.
pub(crate) fn stencil_op(d3d: u32) -> u32 {
    match d3d {
        2 => 1, // ZERO
        3 => 3, // REPLACE (the test value)
        4 => 5, // INCR_SAT
        5 => 6, // DECR_SAT
        6 => 7, // INVERT
        7 => 8, // INCR (wraps)
        8 => 9, // DECR (wraps)
        _ => 0, // KEEP
    }
}

/// A `D3D12_DEPTH_STENCIL_DESC` (`has_bounds_field: false`, subobject 11) or
/// `D3D12_DEPTH_STENCIL_DESC1` (`has_bounds_field: true`, subobject 21, with
/// `DepthBoundsTestEnable` at offset 52) at `data` as
/// `[DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_STENCILREFMASK]`.
///
/// # Safety
///
/// `data` must point at a whole description of that kind.
pub(crate) unsafe fn depth_stencil_with_bounds(data: *const u8, has_bounds_field: bool) -> [u32; 3] {
    // SAFETY: the caller vouches for the description: DepthEnable,
    // DepthWriteMask, DepthFunc, StencilEnable, read and write masks (bytes),
    // then two faces of four words each, and (for DESC1) DepthBoundsTestEnable at +52.
    let w: [u32; 4] = unsafe { data.cast::<[u32; 4]>().read_unaligned() };
    let masks: [u8; 2] = unsafe { data.add(16).cast::<[u8; 2]>().read_unaligned() };
    let faces: [u32; 8] = unsafe { data.add(20).cast::<[u32; 8]>().read_unaligned() };
    let bounds_on = has_bounds_field
        && unsafe { data.add(52).cast::<u32>().read_unaligned() } != 0;
    // D3D12 compare func 0 (unstated) defaults to LESS_OR_EQUAL (GFX10 = 3), not NEVER (0).
    let func = |d3d: u32| if d3d == 0 { 3 } else { (d3d - 1).min(7) };
    let [depth_on, write, depth_func, stencil_on] = w;
    let (front, back) = (&faces[..4], &faces[4..]);
    let control = u32::from(stencil_on != 0)
        | u32::from(depth_on != 0) << 1
        | u32::from(write != 0) << 2
        | u32::from(bounds_on) << 3
        | func(depth_func) << 4
        | 1 << 7 // BACKFACE_ENABLE: the back face has its own function
        | func(front[3]) << 8
        | func(back[3]) << 20;
    let ops = |f: &[u32]| stencil_op(f[0]) | stencil_op(f[2]) << 4 | stencil_op(f[1]) << 8;
    let stencil = ops(front) | ops(back) << 12;
    let refmask = u32::from(masks[0]) << 8 | u32::from(masks[1]) << 16 | 1 << 24;
    [control, stencil, refmask]
}

/// A `D3D12_DEPTH_STENCIL_DESC` (subobject 11, no bounds field) at `data` as
/// `[DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_STENCILREFMASK]`.
///
/// # Safety
///
/// `data` must point at a whole `D3D12_DEPTH_STENCIL_DESC` (52 bytes).
pub(crate) unsafe fn depth_stencil(data: *const u8) -> [u32; 3] {
    // SAFETY: forwarded to depth_stencil_with_bounds without reading offset 52.
    unsafe { depth_stencil_with_bounds(data, false) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straight alpha blending is the console's `0xe5010504` word.
    #[test]
    fn alpha_blending_is_scaleforms_word() {
        let _serial = crate::test_serial::lock();
        let mut desc = [0u32; 82];
        desc[2..12].copy_from_slice(&[1, 0, 5, 6, 1, 2, 6, 1, 0, 0xf]);
        // SAFETY: a whole description.
        let word = unsafe { blend(desc.as_ptr().cast()) };
        assert_eq!(word, Some(0xe501_0504));
        desc[2] = 0;
        assert_eq!(unsafe { blend(desc.as_ptr().cast()) }, Some(0x8000_0000));
    }

    /// Depth off, stencil off, everything ALWAYS is the UI's `0x007007f0`;
    /// a stencil EQUAL increment is the mask writer's.
    #[test]
    fn depth_stencil_words() {
        let _serial = crate::test_serial::lock();
        let mut bytes = [0u8; 52];
        let put = |b: &mut [u8; 52], at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        put(&mut bytes, 8, 8); // DepthFunc ALWAYS
        for face in [20, 36] {
            put(&mut bytes, face, 1);
            put(&mut bytes, face + 4, 1);
            put(&mut bytes, face + 8, 1);
            put(&mut bytes, face + 12, 8);
        }
        // SAFETY: a whole description.
        assert_eq!(unsafe { depth_stencil(bytes.as_ptr()) }[0], 0x0070_07f0);
        put(&mut bytes, 12, 1); // StencilEnable
        bytes[16] = 0xff;
        bytes[17] = 0xff;
        for face in [20, 36] {
            put(&mut bytes, face + 8, 7); // pass: INCR
            put(&mut bytes, face + 12, 3); // EQUAL
        }
        let [d, s, m] = unsafe { depth_stencil(bytes.as_ptr()) };
        assert_eq!((d, s, m), (0x0020_02f1, 0x0008_0080, 0x01ff_ff00));
    }
}
